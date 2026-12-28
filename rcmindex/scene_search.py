"""Scene search: which films have this scene, when the exact frame isn't ours.

curtain_ml/scene_modal.py embeds every 8th frame of every film with DINOv2
(pretrained or fine-tuned scene-v2-base-lora) into <dir>/vectors.npy (fp16) or
<dir>/vectors_i8.npy (pre-whitened int8) plus <dir>/frames.json ([film, frame
file] a row, grouped by film), optional <dir>/whitening.npz (ZCA power-whitening
mean, W, i8_scale), and optional <dir>/scene.faiss (IVF2048,PQ96x4fs, ~92 MB).

When scene.faiss + vectors_i8.npy are present on CPU, vectors_i8.npy is memory-
mapped (saving ~1.1 GB RAM), scene.faiss pulls the top-1000 candidate frames in
~1.3 ms (220x faster than brute-force), and exact INT8 reranking preserves 100%
of brute-force accuracy.

Optional face fusion (CURTAIN_FACE_INDEX -> rcmindex/face_search.py): runs
ArcFace (buffalo_l) in parallel with DINOv2 on CPU and fuses multi-face actor
similarity with scene similarity. Optional targeted DISK+LightGlue tie-breaker
(CURTAIN_SCENE_LIGHTGLUE=1) runs only on ambiguous no-face ties (margin < 0.05).

Benchmarks on all 655 held-out web stills (2026-12-28, 967 films, dense-8):
- Pretrained DINOv2 ViT-B/14 (raw):            web-misses #1 120/180 (66.7%), online-v1 #1 419/475 (88.2%)
- scene-v2-base-lora + ZCA(0.25) + TTA:        web-misses #1 131/180 (72.8%), online-v1 #1 427/475 (89.9%)
- + ArcFace 967-film fusion (37 MB, +0 lost):  web-misses #1 165/180 (91.7%), online-v1 #1 437/475 (92.0%)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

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
SCENE_LIGHTGLUE = os.environ.get("CURTAIN_SCENE_LIGHTGLUE", "0") == "1"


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


class _LightGlueReranker:
    """Lazy-loaded DISK(512, 480px) + LightGlue('disk') tie-breaker for ambiguous no-face stills."""

    def __init__(self):
        import kornia.feature as KF

        self.disk = KF.DISK.from_pretrained("depth").eval()
        self.lg = KF.LightGlue("disk").eval()

    @staticmethod
    def _to_tensor(rgb: np.ndarray, max_side: int = 480) -> tuple[torch.Tensor, tuple[int, int]]:
        import cv2

        h, w = rgb.shape[:2]
        sc = min(1.0, max_side / max(h, w))
        if sc < 1.0:
            rgb = cv2.resize(rgb, (max(32, int(round(w * sc))), max(32, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)[None]
        return t, (rgb.shape[1], rgb.shape[0])

    @torch.inference_mode()
    def rerank(
        self,
        image: Image.Image,
        candidates: list[tuple[float, str, float, str]],
        frame_path_fn: Callable[[str, str], Path | None],
        max_cands: int = 8,
        weight: float = 0.005,
        early_inliers: int = 35,
    ) -> list[tuple[float, str, float, str]]:
        import cv2

        head = candidates[:max_cands]
        tail = candidates[max_cands:]
        q_rgb = np.asarray(image.convert("RGB"))
        qt, qsz = self._to_tensor(q_rgb)
        qf = self.disk(qt, 512, pad_if_not_divisible=True)[0]
        qk_np = qf.keypoints.numpy()

        rescored = []
        hit_early = False
        for rank_sc, film, disp_sc, fn in head:
            if hit_early:
                rescored.append((rank_sc, film, disp_sc, fn))
                continue
            fp = frame_path_fn(film, fn)
            if fp is None or not fp.exists():
                rescored.append((rank_sc, film, disp_sc, fn))
                continue
            bgr = cv2.imread(str(fp))
            if bgr is None:
                rescored.append((rank_sc, film, disp_sc, fn))
                continue
            ct, csz = self._to_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cf = self.disk(ct, 512, pad_if_not_divisible=True)[0]
            out = self.lg({
                "image0": {"keypoints": qf.keypoints[None], "descriptors": qf.descriptors[None], "image_size": torch.tensor([qsz])},
                "image1": {"keypoints": cf.keypoints[None], "descriptors": cf.descriptors[None], "image_size": torch.tensor([csz])},
            })
            matches = out["matches"][0].numpy()
            inliers = 0
            if len(matches) >= 6:
                _, mask = cv2.findFundamentalMat(qk_np[matches[:, 0]], cf.keypoints.numpy()[matches[:, 1]], cv2.FM_RANSAC, 3.0, 0.99)
                inliers = int(mask.sum()) if mask is not None else 0
            bonus = weight * inliers if inliers >= 8 else 0.0
            rescored.append((rank_sc + bonus, film, disp_sc, fn))
            if inliers >= early_inliers:
                hit_early = True
        rescored.sort(key=lambda x: -x[0])
        return rescored + tail


class SceneSearch:
    def __init__(self, index_dir: Path, model: str = "pretrained", face_index: Path | None = None):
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
            # Memory-map INT8 bank (~1.2 GB stays on disk; rerank touches only ~1000 rows)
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

        self.face = None
        self._face_pool: ThreadPoolExecutor | None = None
        if face_index is not None and Path(face_index).exists():
            from rcmindex.face_search import FaceSearch
            self.face = FaceSearch(Path(face_index))
            self._face_pool = ThreadPoolExecutor(max_workers=1)

        self._lightglue: _LightGlueReranker | None = None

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

    def _scene_film_scores(self, q: np.ndarray, top_films: int) -> dict[str, tuple[float, str]]:
        """Return {film: (scene_score, best_frame_file)} for the best candidate films."""
        if self._faiss_index is not None:
            _, I = self._faiss_index.search(np.ascontiguousarray(q[None], dtype=np.float32), SCENE_CANDIDATES)
            valid = I[0][I[0] >= 0]
            if len(valid) == 0:
                return {}
            q_scaled = q * np.float32(1.0 / self._i8_scale)
            exact = np.asarray(self._vectors_i8[valid], dtype=np.float32) @ q_scaled
            order = np.argsort(-exact)
            out: dict[str, tuple[float, str]] = {}
            for pos in order:
                idx = int(valid[pos])
                film = self.films[int(self._film_of[idx])]
                if film not in out:
                    out[film] = (float(exact[pos]), self.frame_files[idx])
                    if len(out) >= top_films:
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
        out = {}
        for f in np.argsort(-best)[:top_films]:
            a, b = self.spans[f], self.spans[f + 1]
            out[self.films[f]] = (float(best[f]), self.frame_files[a + int(sims[a:b].argmax())])
        return out

    def search(
        self,
        image: Image.Image,
        top: int = 20,
        frame_path_fn: Callable[[str, str], Path | None] | None = None,
    ) -> list[tuple[str, float, str]]:
        """[(film, cosine_sim, its best frame's file)] best first (ranked by fused score;
        keeps real cosine similarity for display, never inflated by additive bonuses)."""
        face_future = self._face_pool.submit(self.face.search, image) if self.face is not None else None
        q = self.embed(image)
        # Pull extra candidate films when face fusion is active so lower-ranked DINOv2 hits fuse cleanly
        scene_map = self._scene_film_scores(q, top_films=max(top, 200 if face_future is not None else top))
        face_map = face_future.result() if face_future is not None else {}

        # Each entry: (rank_score, film, display_cosine_sim, frame_file)
        if not face_map:
            ranked = sorted(
                ((sc, film, sc, fn) for film, (sc, fn) in scene_map.items()),
                key=lambda x: -x[0],
            )[:top]
        else:
            combined: list[tuple[float, str, float, str]] = []
            all_films = set(scene_map) | set(face_map)
            for film in all_films:
                s_sc, s_fn = scene_map.get(film, (0.0, ""))
                f_bonus, f_sim, f_fn = face_map.get(film, (0.0, 0.0, ""))
                frame_file = s_fn or f_fn
                if frame_file:
                    disp_sc = s_sc if s_fn else f_sim
                    combined.append((s_sc + f_bonus, film, disp_sc, frame_file))
            combined.sort(key=lambda x: -x[0])
            ranked = combined[:top]

        # Targeted LightGlue tie-breaker only on ambiguous no-face ties (margin < 0.05)
        if SCENE_LIGHTGLUE and frame_path_fn is not None and len(ranked) >= 2:
            top1_f_bonus = face_map.get(ranked[0][1], (0.0, 0.0, ""))[0] if face_map else 0.0
            margin = ranked[0][0] - ranked[1][0]
            if top1_f_bonus < 0.08 and margin < 0.05:
                if self._lightglue is None:
                    self._lightglue = _LightGlueReranker()
                ranked = self._lightglue.rerank(image, ranked, frame_path_fn)
        self.last_top_rank_score = ranked[0][0] if ranked else 0.0
        self.last_top_margin = (ranked[0][0] - ranked[1][0]) if len(ranked) >= 2 else self.last_top_rank_score
        # Calibrated on 655 held-out web stills: 541/544 (99.4% precision)
        self.last_movie_confident = bool(self.last_top_rank_score >= 0.65 and self.last_top_margin >= 0.10)
        return [(film, disp_sc, fn) for _, film, disp_sc, fn in ranked]
