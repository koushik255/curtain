"""Scene search: which films have this scene, when the exact frame isn't ours.

curtain_ml/scene_modal.py embeds every 8th frame of every film with DINOv2
(pretrained or fine-tuned scene-v2-base-lora) into <dir>/vectors.npy (fp16) or
<dir>/vectors_i8.npy (pre-whitened int8) plus <dir>/frames.json ([film, frame
file] a row, grouped by film), optional <dir>/whitening.npz (ZCA power-whitening
mean, W, i8_scale), and optional <dir>/scene.faiss (IVF2048,PQ96x4fs, ~82 MB).

When scene.faiss + vectors_i8.npy are present on CPU, vectors_i8.npy is memory-
mapped (saving ~1.1 GB RAM), scene.faiss pulls the top-1000 candidate frames in
~1.3 ms (220x faster than brute-force), and exact INT8 reranking preserves 100%
of brute-force accuracy.

A query trims black bars and batches [trimmed, horizontally flipped] through
DINOv2 in one forward pass, applies ZCA whitening to each view, and averages
them into a single query vector.

Benchmarks on all 655 held-out web stills (2026-12-25, dense-8):
- Pretrained DINOv2 ViT-B/14 (raw):               web-misses #1 120/180 (66.7%), online-v1 #1 419/475 (88.2%)
- scene-v2-base-lora + ZCA(0.25) + TTA + IVF-PQ:  web-misses #1 132/180 (73.3%), online-v1 #1 429/475 (90.3%), 1.3 ms scan
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

# DINOv2 size by vector width (curtain_ml/scene_modal.py BACKBONES)
BACKBONES = {384: "vit_small_patch14_dinov2.lvd142m", 768: "vit_base_patch14_dinov2.lvd142m",
             1024: "vit_large_patch14_dinov2.lvd142m"}
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SCENE_NPROBE = int(os.environ.get("CURTAIN_SCENE_NPROBE", 256))
SCENE_CANDIDATES = int(os.environ.get("CURTAIN_SCENE_CANDIDATES", 1000))


def trim_bars(image: Image.Image, thresh: int = 16) -> Image.Image:
    """Trim black letterbox/pillarbox bars from web stills without over-cropping dark scenes."""
    arr = np.asarray(image.convert("RGB"))
    h, w, _ = arr.shape
    ys = np.where(arr.max(axis=(1, 2)) > thresh)[0]
    xs = np.where(arr.max(axis=(0, 2)) > thresh)[0]
    if len(ys) < 16 or len(xs) < 16:
        return image
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    if (y1 - y0) * (x1 - x0) < 0.35 * h * w:
        return image
    return image.crop((x0, y0, x1, y1))


class SceneSearch:
    def __init__(self, index_dir: Path, model: str = "pretrained"):
        """model: "pretrained" or a scene_modal checkpoint (scene.pt)."""
        import timm

        index_dir = Path(index_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Optional ZCA power-whitening parameters (pre-applied to vectors_i8.npy when present)
        self._zca_mean: np.ndarray | None = None
        self._zca_W: np.ndarray | None = None
        self._i8_scale: float = 1.0
        whitening_path = index_dir / "whitening.npz"
        if whitening_path.exists():
            wdata = np.load(whitening_path)
            self._zca_mean = np.ascontiguousarray(wdata["mean"], dtype=np.float32)
            self._zca_W = np.ascontiguousarray(wdata["W"], dtype=np.float32)
            if "i8_scale" in wdata:
                self._i8_scale = float(wdata["i8_scale"])

        i8_path = index_dir / "vectors_i8.npy"
        faiss_path = index_dir / "scene.faiss"
        self._vectors_gpu = None
        self._vectors_cpu = None
        self._vectors_i8 = None
        self._faiss_index = None

        if self.device.type != "cuda" and faiss_path.exists() and i8_path.exists():
            import faiss
            self._faiss_index = faiss.read_index(str(faiss_path))
            if hasattr(self._faiss_index, "nprobe"):
                self._faiss_index.nprobe = SCENE_NPROBE
            # Memory-map INT8 bank (~1.15 GB stays on disk; rerank touches only ~1000 rows)
            self._vectors_i8 = np.load(i8_path, mmap_mode="r")
            dim = self._vectors_i8.shape[1]
        elif i8_path.exists():
            raw_i8 = np.load(i8_path)
            dim = raw_i8.shape[1]
            if self.device.type == "cuda":
                self._vectors_gpu = torch.from_numpy((raw_i8.astype(np.float32) / self._i8_scale).astype(np.float16)).to(self.device)
            else:
                self._vectors_i8 = np.ascontiguousarray(raw_i8, dtype=np.int8)
        else:
            raw_vectors = np.load(index_dir / "vectors.npy")
            dim = raw_vectors.shape[1]
            if self.device.type == "cuda":
                self._vectors_gpu = torch.from_numpy(np.ascontiguousarray(raw_vectors, dtype=np.float16)).to(self.device)
            else:
                # Keep fp16 in host RAM (half the memory) and widen per L3-sized chunk on search.
                self._vectors_cpu = np.ascontiguousarray(raw_vectors, dtype=np.float16)

        backbone = BACKBONES[dim]
        if model != "pretrained":
            state = torch.load(model, map_location="cpu", weights_only=False)
            backbone = state.get("backbone", backbone)
            self.model = timm.create_model(backbone, pretrained=False, num_classes=0, img_size=SIZE)
            self.model.load_state_dict(state["model"])
        else:
            self.model = timm.create_model(backbone, pretrained=True, num_classes=0, img_size=SIZE)
        self.model = self.model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)

        frames = json.loads((index_dir / "frames.json").read_text())
        self.films = sorted({film for film, _ in frames})
        film_of = np.searchsorted(np.array(self.films), np.array([film for film, _ in frames])).astype(np.int32)
        if np.any(np.diff(film_of) < 0):
            raise RuntimeError(f"{index_dir}/frames.json is not grouped by film")
        self._film_of = film_of
        self.spans = np.searchsorted(film_of, np.arange(len(self.films) + 1))
        self.frame_files = [name for _, name in frames]

    def _prep(self, image: Image.Image) -> np.ndarray:
        small = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR, reducing_gap=2.0)
        x = (np.asarray(small, dtype=np.float32) / 255.0 - MEAN) / STD
        return x.transpose(2, 0, 1)

    @torch.inference_mode()
    def embed(self, image: Image.Image, tta: bool = True) -> np.ndarray:
        rgb = image.convert("RGB")
        if tta:
            trimmed = trim_bars(rgb)
            batch_np = np.stack([self._prep(trimmed), self._prep(ImageOps.mirror(trimmed))])
        else:
            batch_np = self._prep(rgb)[None]
        tensor = torch.from_numpy(batch_np).to(self.device)
        if self.device.type == "cuda":
            tensor = tensor.to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16):
                vecs = self.model(tensor).float().cpu().numpy()
        else:
            vecs = self.model(tensor).numpy()
        vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        if self._zca_mean is not None and self._zca_W is not None:
            vecs = (vecs - self._zca_mean) @ self._zca_W
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        q = vecs.mean(axis=0)
        return (q / max(float(np.linalg.norm(q)), 1e-8)).astype(np.float32)

    def search(self, image: Image.Image, top: int = 20) -> list[tuple[str, float, str]]:
        """[(film, score, its best frame's file)] best first."""
        q = self.embed(image)
        if self._faiss_index is not None:
            _, I = self._faiss_index.search(np.ascontiguousarray(q[None], dtype=np.float32), SCENE_CANDIDATES)
            valid = I[0][I[0] >= 0]
            if len(valid) == 0:
                return []
            q_scaled = q * np.float32(1.0 / self._i8_scale)
            exact = np.asarray(self._vectors_i8[valid], dtype=np.float32) @ q_scaled
            order = np.argsort(-exact)
            out: list[tuple[str, float, str]] = []
            seen: set[int] = set()
            for pos in order:
                idx = int(valid[pos])
                fid = int(self._film_of[idx])
                if fid in seen:
                    continue
                seen.add(fid)
                out.append((self.films[fid], float(exact[pos]), self.frame_files[idx]))
                if len(out) >= top:
                    break
            return out

        if self._vectors_gpu is not None:
            with torch.inference_mode():
                q_t = torch.from_numpy(q).to(device=self.device, dtype=torch.float16)
                sims = (self._vectors_gpu @ q_t).float().cpu().numpy()
        elif self._vectors_i8 is not None:
            n = len(self._vectors_i8)
            sims = np.empty(n, dtype=np.float32)
            q_scaled = q * np.float32(1.0 / self._i8_scale)
            chunk = 4096
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                sims[start:end] = self._vectors_i8[start:end].astype(np.float32) @ q_scaled
        else:
            n = len(self._vectors_cpu)
            sims = np.empty(n, dtype=np.float32)
            q_t = torch.from_numpy(q)
            chunk = 8192
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                sims[start:end] = (torch.from_numpy(self._vectors_cpu[start:end]).float() @ q_t).numpy()
        best = np.maximum.reduceat(sims, self.spans[:-1])
        out = []
        for f in np.argsort(-best)[:top]:
            a, b = self.spans[f], self.spans[f + 1]
            out.append((self.films[f], float(best[f]), self.frame_files[a + int(sims[a:b].argmax())]))
        return out
