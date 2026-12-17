"""Scene model: name the film from a moment that isn't in our footage.

The frame model (curtain_ml/gpu_training.py) finds the exact frame: it is
trained so that even neighbouring frames of one shot score apart. Most web
images whose film is not in the site's 20 results are moments we don't have
at all (publicity stills, other angles, colour copies of black-and-white
films; benchmarks/web_search_oracle.py, checked by eye). Our footage does
have the same scene: the same set, costumes, people and grade, a few seconds
or a minute away. This model is trained for that: DINOv2 ViT-S/14 at 224 px,
where a frame's positives are the frames of its film within WINDOW frames
(60 s at 2 fps), other films are negatives, and the same film's other scenes
are neither. The query side gets the frame model's hard augmentations plus
the web regrades (GpuCombinedAugmenter(web_colour=True)).

Data: datasets/f500-r3-all on the curtain-reindex volume (train_modal's
sample of ~1,000 frames of each of the 840 films), also the scene index the
evaluation searches (one vector a frame; a film's score is its best frame).

    .venv/bin/python -m modal run --detach curtain_ml/scene_modal.py::prepare
    .venv/bin/python -m modal run --detach curtain_ml/scene_modal.py::train --name scene-v1
    .venv/bin/python -m modal run curtain_ml/scene_modal.py::evaluate --model pretrained
    .venv/bin/python -m modal run curtain_ml/scene_modal.py::evaluate --model scene-v1

Each GPU function's timeout caps its spend (DOLLARS_PER_HOUR, max_dollars).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import modal

from curtain_ml.train_modal import app, dataset_key, ensure_dataset, volume

ROOT = Path(__file__).resolve().parents[1]
KEY = dataset_key(500, 3, True)
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
SIZE = 224
WINDOW = 120  # frames (2 fps): the same scene
# Modal rates (2026-11): A100-80GB $2.50/h, L4 $0.80/h, $0.0473/core/h, $0.008/GiB/h.
TRAIN_RATE = 2.50 + 24 * 0.0473 + 64 * 0.008
EMBED_RATE = 0.80 + 8 * 0.0473 + 32 * 0.008

scene_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.8.0", "torchvision==0.23.0", "timm==1.0.15", "huggingface_hub>=0.30,<1", "safetensors>=0.5", "numpy>=2.2,<3",
                    "pillow>=11,<13")
    .env({"HF_HOME": "/root/hf"})  # not the volume: its open files block volume.reload
    .add_local_python_source("curtain_ml")
)


def frame_number(name: str) -> int:
    return int(Path(name).stem.split("_")[-1])


def backbone(pretrained: bool = True):
    import timm
    return timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0, img_size=SIZE)


def load_model(model: str, device):
    """'pretrained' (DINOv2 as released) or a training run's name."""
    import torch
    net = backbone(pretrained=model == "pretrained")
    if model != "pretrained":
        state = torch.load(f"/vol/training_runs/{model}/scene.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
    return net.to(device).eval()


def unpack(target: Path) -> dict[str, list[Path]]:
    """datasets/KEY/<film>.tar -> target/<film>/; returns each film's frames by number."""
    import tarfile
    from concurrent.futures import ThreadPoolExecutor

    tars = sorted(Path(f"/vol/datasets/{KEY}").glob("*.tar"))

    def one(tar_path: Path) -> tuple[str, list[Path]]:
        folder = target / tar_path.stem
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path) as tar:
            tar.extractall(folder, filter="data")
        return tar_path.stem, sorted(folder.iterdir(), key=lambda p: frame_number(p.name))

    with ThreadPoolExecutor(32) as pool:
        return dict(pool.map(one, tars))


@app.function(image=modal.Image.debian_slim(python_version="3.12").add_local_python_source("curtain_ml"), cpu=0.25, timeout=3 * 60 * 60,
              volumes={"/vol": volume})
def prepare_all() -> str:
    return ensure_dataset(500, 3, True)


@app.function(image=scene_image, gpu="A100-80GB", cpu=24, memory=65536, timeout=60 * 60,
              volumes={"/vol": volume})
def train_scene(name: str, options: dict) -> dict:
    import bisect
    import math
    import random
    import time

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    from curtain_ml.gpu_augmentations import GpuCombinedAugmenter, pad_frames
    from curtain_ml.gpu_training import decode

    started = time.monotonic()
    volume.reload()
    films = unpack(Path("/tmp/data"))
    names = sorted(films)
    numbers = {f: [frame_number(p.name) for p in films[f]] for f in names}
    print(f"unpacked {sum(map(len, films.values())):,} frames of {len(names)} films "
          f"in {time.monotonic() - started:.0f}s", flush=True)

    def pairs_for(epoch: int) -> list[tuple[int, int, int]]:
        """(film, frame, partner): every frame with a random other frame of
        its film within WINDOW, by frame number."""
        rng = random.Random(epoch)
        out = []
        for f, name in enumerate(names):
            nums = numbers[name]
            for i, n in enumerate(nums):
                lo, hi = bisect.bisect_left(nums, n - WINDOW), bisect.bisect_right(nums, n + WINDOW)
                choices = [j for j in range(lo, hi) if j != i]
                if choices:
                    out.append((f, i, rng.choice(choices)))
        rng.shuffle(out)
        return out

    class Pairs(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, k):
            f, i, j = self.items[k]
            paths = films[names[f]]
            return decode(paths[i]), decode(paths[j]), f, numbers[names[f]][i], numbers[names[f]][j]

    def collate(batch):
        anchors, partners, f, a, b = zip(*batch)
        return (list(anchors) + list(partners), torch.tensor(f + f),
                torch.tensor(a + b, dtype=torch.long))

    device = torch.device("cuda")
    model = backbone().to(device)
    # Only the top half trains (and is checkpointed): ~1.6x faster, and keeps
    # more of what DINOv2 already knows.
    frozen = options["frozen_blocks"]
    for module in (model.patch_embed, *model.blocks[:frozen]):
        module.requires_grad_(False)
    model.cls_token.requires_grad_(False); model.pos_embed.requires_grad_(False)
    model.set_grad_checkpointing(True)
    augmenter = GpuCombinedAugmenter(SIZE, 4, hard=True, web_colour=True)
    pairs_per_batch = options["batch_pairs"]
    steps_per_epoch = len(pairs_for(0)) // pairs_per_batch
    total = steps_per_epoch * options["epochs"]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=options["learning_rate"], weight_decay=0.05)
    warmup = min(300, total // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    out_dir = Path(f"/vol/training_runs/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 1
    if (out_dir / "last.pt").exists():
        state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); start_epoch = state["epoch"] + 1
        print(f"resuming after epoch {state['epoch']}", flush=True)
    temperature = options["temperature"]
    history = []
    for epoch in range(start_epoch, options["epochs"] + 1):
        loader = DataLoader(Pairs(pairs_for(epoch)), batch_size=pairs_per_batch, shuffle=False, drop_last=True,
                            num_workers=22, collate_fn=collate, prefetch_factor=2, persistent_workers=False)
        model.train()
        t0, total_loss, steps = time.monotonic(), 0.0, 0
        for images, film, number in loader:
            film, number = film.to(device), number.to(device)
            full, query = augmenter(images, device)[:2]  # index-side full frame, query-side crop
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = F.normalize(model(query).float(), dim=1)
                k = F.normalize(model(full).float(), dim=1)
            logits = q @ k.T / temperature
            same_film = film[:, None] == film[None, :]
            near = (number[:, None] - number[None, :]).abs() <= WINDOW
            positive = same_film & near
            counted = positive | ~same_film  # the same film's other scenes are left out
            logits = logits.masked_fill(~counted, float("-inf"))
            loss = -(torch.logsumexp(logits.masked_fill(~positive, float("-inf")), dim=1)
                     - torch.logsumexp(logits, dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            total_loss += loss.item(); steps += 1
            if steps % 400 == 0:  # a timeout loses at most 400 steps
                torch.save({"model": model.state_dict(), "backbone": BACKBONE, "size": SIZE, "options": options,
                            "epoch": epoch - 1, "step": steps}, out_dir / "scene.pt")
                volume.commit()
            if steps % 50 == 0:
                print(f"  epoch {epoch}: step {steps}/{steps_per_epoch}, loss {total_loss / steps:.4f}, "
                      f"{steps * pairs_per_batch * 2 / (time.monotonic() - t0):.0f} frames/s", flush=True)
        history.append({"epoch": epoch, "loss": total_loss / max(1, steps), "seconds": time.monotonic() - t0})
        print(json.dumps(history[-1]), flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch}, out_dir / "last.pt")
        torch.save({"model": model.state_dict(), "backbone": BACKBONE, "size": SIZE, "options": options,
                    "epoch": epoch}, out_dir / "scene.pt")
        with open(out_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(history[-1]) + "\n")
        volume.commit()
    return {"history": history}


@app.function(image=scene_image, gpu="L4", cpu=8, memory=32768, timeout=60 * 60, volumes={"/vol": volume})
def embed_and_rank(model_name: str, queries: dict[str, bytes], top: int = 100) -> dict:
    """Embed every frame of datasets/KEY (saved to scene_index/<model>/ and
    reused) and each query (a whole image, squashed to SIZE like the training
    full view); returns each query's best films [(film, score)] best first."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    device = torch.device("cuda")
    model = load_model(model_name, device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def load(source) -> torch.Tensor:
        with Image.open(source) as im:
            im = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR, reducing_gap=2.0)
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)

    @torch.inference_mode()
    def embed(batch: list[torch.Tensor]) -> np.ndarray:
        x = (torch.stack(batch).to(device).float() / 255 - mean) / std
        with torch.autocast("cuda", dtype=torch.float16):
            return F.normalize(model(x).float(), dim=1).cpu().numpy().astype(np.float16)

    index_dir = Path(f"/vol/scene_index/{model_name}")
    volume.reload()
    if (index_dir / "vectors.npy").exists():
        vectors = np.load(index_dir / "vectors.npy")
        frames = json.loads((index_dir / "frames.json").read_text())
    else:
        started = time.monotonic()
        films = unpack(Path("/tmp/data"))
        frames = [(film, p.name) for film in sorted(films) for p in films[film]]
        paths = [p for film in sorted(films) for p in films[film]]
        vectors = np.empty((len(paths), backbone(False).num_features), dtype=np.float16)
        pool = ThreadPoolExecutor(8)
        batches = [paths[s:s + 256] for s in range(0, len(paths), 256)]
        loaded = pool.map(lambda b: [load(p) for p in b], batches)
        for n, (s, batch) in enumerate(zip(range(0, len(paths), 256), loaded)):
            vectors[s:s + len(batch)] = embed(batch)
            if n % 200 == 0:
                print(f"  {s + len(batch):,}/{len(paths):,} frames, {time.monotonic() - started:.0f}s", flush=True)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", vectors)
        (index_dir / "frames.json").write_text(json.dumps(frames))
        volume.commit()
        print(f"embedded {len(paths):,} frames in {time.monotonic() - started:.0f}s", flush=True)
    film_names = sorted({f for f, _ in frames})
    film_of = np.searchsorted(np.array(film_names), np.array([f for f, _ in frames]))  # frames are by film
    spans = np.searchsorted(film_of, np.arange(len(film_names) + 1))
    bank = torch.from_numpy(vectors).to(device)
    film_t = torch.from_numpy(film_of).to(device)
    out = {}
    ids = list(queries)
    for s in range(0, len(ids), 64):
        chunk = ids[s:s + 64]
        q = torch.from_numpy(embed([load(io.BytesIO(queries[i])) for i in chunk])).to(device)
        sims = (q @ bank.T).float()  # [q, frames]
        best = torch.full((len(chunk), len(film_names)), -2.0, device=device)
        best.scatter_reduce_(1, film_t.expand(len(chunk), -1), sims, reduce="amax")
        sims = sims.cpu().numpy()
        best = best.cpu().numpy()
        for row, qid in enumerate(chunk):
            rows = []
            for f in np.argsort(-best[row])[:top]:  # each film with its best frame
                a, b = spans[f], spans[f + 1]
                rows.append((film_names[f], float(best[row, f]), frames[a + int(sims[row, a:b].argmax())][1]))
            out[qid] = rows
    return out


BACKBONES = {"small": "vit_small_patch14_dinov2.lvd142m", "base": "vit_base_patch14_dinov2.lvd142m",
             "large": "vit_large_patch14_dinov2.lvd142m"}


CHUNK = 100  # films a saved part


@app.function(image=scene_image, gpu="A100-80GB", cpu=24, memory=65536, timeout=60 * 60, volumes={"/vol": volume})
def embed_dense(stride: int, sizes: list[str], limit: int = 0) -> dict:
    """Every stride-th frame of every film (indexed and unindexed footage,
    validation films too), decoded once and embedded by each DINOv2 size
    (pretrained) to scene_index/dense-<stride>/<size>/vectors.npy, with one
    frames.json ([film, frame file] a row, grouped by film) beside them."""
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from curtain_ml.train_modal import SOURCES, UNINDEXED

    started = time.monotonic()
    volume.reload()
    paths = sorted(Path(f"/vol/{SOURCES}").glob("*/*.tar"))
    indexed = {p.stem for p in paths}
    paths += sorted(p for p in Path(f"/vol/{UNINDEXED}").glob("*.tar") if p.stem not in indexed)
    paths.sort(key=lambda p: p.stem)
    if limit:  # a smoke test
        paths = paths[:limit]
    device = torch.device("cuda")
    models = {s: timm.create_model(BACKBONES[s], pretrained=True, num_classes=0, img_size=SIZE).to(device).eval().half()
              for s in sizes}
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def one(path: Path) -> tuple[str, list[str], np.ndarray]:
        with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as tar:
            members = sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: frame_number(m.name))
            keep = members[stride // 2::stride]
            images = np.empty((len(keep), SIZE, SIZE, 3), dtype=np.uint8)
            for k, m in enumerate(keep):
                with Image.open(io.BytesIO(tar.extractfile(m).read())) as im:
                    im.draft("RGB", (SIZE * 2, SIZE * 2))
                    images[k] = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR,
                                                                     reducing_gap=2.0))
        return path.stem, [Path(m.name).name for m in keep], images

    root = Path(f"/vol/scene_index/dense-{stride}" + (f"-test{limit}" if limit else ""))
    chunks = [paths[i:i + CHUNK] for i in range(0, len(paths), CHUNK)]

    def done(c: int) -> bool:
        return all((root / "parts" / f"{s}-{c:03d}.npy").exists() for s in sizes)

    todo = [p for c, chunk in enumerate(chunks) if not done(c) for p in chunk]
    print(f"{len(paths) - len(todo)} films already embedded, {len(todo)} to go", flush=True)

    def bounded(pool, ahead: int = 24):
        # pool.map would decode every film before the GPU catches up (~300 MB each)
        pending = [pool.submit(one, p) for p in todo[:ahead]]
        for k in range(len(todo)):
            if k + ahead < len(todo):
                pending.append(pool.submit(one, todo[k + ahead]))
            yield pending[k].result()
            pending[k] = None

    (root / "parts").mkdir(parents=True, exist_ok=True)
    frames, parts, waited, n = [], {s: [] for s in sizes}, 0.0, 0
    with ThreadPoolExecutor(20) as pool, torch.inference_mode():
        stream = bounded(pool)
        for c, chunk in enumerate(chunks):
            if done(c):
                continue
            for _ in chunk:
                t0 = time.monotonic()
                film, names, images = next(stream)
                waited += time.monotonic() - t0
                frames += [(film, name) for name in names]
                for s0 in range(0, len(images), 512):
                    x = torch.from_numpy(images[s0:s0 + 512]).to(device).permute(0, 3, 1, 2).half() / 255
                    x = (x - mean.half()) / std.half()
                    for s, model in models.items():
                        parts[s].append(F.normalize(model(x).float(), dim=1).cpu().numpy().astype(np.float16))
                n += 1
                if n % 25 == 0:
                    print(f"  {n}/{len(todo)} films, {len(frames):,} frames, {time.monotonic() - started:.0f}s "
                          f"({waited:.0f}s waiting for decoding)", flush=True)
            for s in sizes:  # this chunk's vectors survive a timeout
                np.save(root / "parts" / f"{s}-{c:03d}.npy", np.concatenate(parts[s]))
            (root / "parts" / f"frames-{c:03d}.json").write_text(json.dumps(frames))
            volume.commit()
            frames, parts = [], {s: [] for s in sizes}
    frames = [row for c in range(len(chunks)) for row in json.loads((root / "parts" / f"frames-{c:03d}.json").read_text())]
    for s in sizes:
        (root / s).mkdir(parents=True, exist_ok=True)
        np.save(root / s / "vectors.npy", np.concatenate([np.load(root / "parts" / f"{s}-{c:03d}.npy")
                                                          for c in range(len(chunks))]))
        (root / s / "frames.json").write_text(json.dumps(frames))
    volume.commit()
    return {"films": len(paths), "frames": len(frames), "seconds": time.monotonic() - started}


@app.function(image=scene_image, gpu="A100-80GB", cpu=24, memory=65536, timeout=60 * 60,
              volumes={"/vol": volume})
def train_scene_v2(name: str, options: dict) -> dict:
    """Level-2 same-scene + web-still trainer on DINOv2 ViT-B/14:
    - Freezes all 12 ViT-B/14 blocks, trains LoRA (rank=16) on qkv/proj of the
      last 4 blocks (merged back into standard timm weights on save -> zero
      inference overhead).
    - Mines similarity-filtered cross-angle pairs (0.60 <= pretrained_cos <= 0.88
      within +/-40 frames) using frozen pretrained ViT-B/14 at startup.
    - Mixes 50% exact-frame web-augmented pairs (crops, web_colour, 50% hflip,
      monochrome) + 50% cross-angle same-scene pairs, plus pretrained anchor
      preservation loss so LVD-142M open-world semantics are never overwritten.
    """
    import bisect
    import math
    import random
    import time

    import numpy as np
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    from curtain_ml.gpu_augmentations import GpuCombinedAugmenter, pad_frames
    from curtain_ml.gpu_training import decode

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.scale = alpha / rank
            self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + (F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale)

        def merge_to_linear(self) -> nn.Linear:
            merged = nn.Linear(self.base.in_features, self.base.out_features,
                               bias=self.base.bias is not None, device="cpu")
            with torch.no_grad():
                w = self.base.weight.detach().float().cpu()
                delta = (self.lora_b.detach().float().cpu() @ self.lora_a.detach().float().cpu()) * self.scale
                merged.weight.copy_(w + delta)
                if self.base.bias is not None:
                    merged.bias.copy_(self.base.bias.detach().float().cpu())
            return merged

    def export_merged_state(model: nn.Module) -> dict:
        # Return a plain timm ViT-B/14 state_dict with LoRA folded into qkv/proj.
        sd = {}
        for k, v in model.state_dict().items():
            if ".lora_a" in k or ".lora_b" in k or ".base." in k:
                continue
            sd[k] = v.detach().cpu()
        for idx, blk in enumerate(model.blocks):
            for attr in ("qkv", "proj"):
                mod = getattr(blk.attn, attr)
                if isinstance(mod, LoRALinear):
                    merged = mod.merge_to_linear()
                    sd[f"blocks.{idx}.attn.{attr}.weight"] = merged.weight
                    if merged.bias is not None:
                        sd[f"blocks.{idx}.attn.{attr}.bias"] = merged.bias
        return sd

    started = time.monotonic()
    volume.reload()
    films = unpack(Path("/tmp/data"))
    names = sorted(films)
    numbers = {f: [frame_number(p.name) for p in films[f]] for f in names}
    all_paths = [p for f in names for p in films[f]]
    film_offsets = {}
    off = 0
    for f in names:
        film_offsets[f] = (off, len(films[f]))
        off += len(films[f])
    print(f"unpacked {len(all_paths):,} frames of {len(names)} films in {time.monotonic() - started:.0f}s", flush=True)

    device = torch.device("cuda")
    bb_name = BACKBONES["base"]
    model = timm.create_model(bb_name, pretrained=True, num_classes=0, img_size=SIZE).to(device).eval()

    # Step 1: Embed all unpacked frames once with frozen pretrained ViT-B/14 (~2 min on A100)
    # to mine clean cross-angle pairs (0.60 <= cos <= 0.88) AND provide anchor targets!
    t_pre = time.monotonic()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    class RawFrames(Dataset):
        def __len__(self):
            return len(all_paths)

        def __getitem__(self, i):
            img = decode(all_paths[i]).unsqueeze(0).float()
            return F.interpolate(img, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0].to(torch.uint8)

    pre_vecs = np.empty((len(all_paths), 768), dtype=np.float16)
    pre_loader = DataLoader(RawFrames(), batch_size=512, shuffle=False, num_workers=22, prefetch_factor=2)
    pos = 0
    with torch.inference_mode():
        for imgs in pre_loader:
            imgs = imgs.to(device, non_blocking=True).float() / 255.0
            imgs = (imgs - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = F.normalize(model(imgs).float(), dim=1)
            pre_vecs[pos:pos + len(imgs)] = v.cpu().numpy().astype(np.float16)
            pos += len(imgs)
    print(f"pre-embedded {len(all_paths):,} frames with pretrained ViT-B/14 in {time.monotonic() - t_pre:.1f}s", flush=True)

    # Step 2: Mine similarity-filtered cross-angle same-scene partners per frame!
    lo_sim = float(options.get("lo_sim", 0.60))
    hi_sim = float(options.get("hi_sim", 0.88))
    win = int(options.get("window", 60))
    cross_partners: dict[int, list[int]] = {}
    t_mine = time.monotonic()
    for f in names:
        st, cnt = film_offsets[f]
        nums = numbers[f]
        v = np.asarray(pre_vecs[st:st + cnt], dtype=np.float32)
        for i in range(cnt):
            lo = bisect.bisect_left(nums, nums[i] - win)
            hi = bisect.bisect_right(nums, nums[i] + win)
            if hi - lo <= 1:
                continue
            sims = v[lo:hi] @ v[i]
            good = [st + lo + j for j in range(hi - lo) if (lo + j != i) and (lo_sim <= float(sims[j]) <= hi_sim)]
            if good:
                cross_partners[st + i] = good
    print(f"mined cross-angle partners for {len(cross_partners):,}/{len(all_paths):,} frames in {time.monotonic() - t_mine:.1f}s", flush=True)

    # Step 3: Freeze entire ViT-B/14 and inject LoRA (rank=16) on last `lora_blocks` blocks
    for p in model.parameters():
        p.requires_grad_(False)
    lora_blocks = int(options.get("lora_blocks", 4))
    rank = int(options.get("lora_rank", 16))
    for blk in model.blocks[-lora_blocks:]:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank=rank, alpha=float(rank)).to(device)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank=rank, alpha=float(rank)).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable LoRA params: {trainable:,} across last {lora_blocks} blocks (rank={rank})", flush=True)

    film_id_of = np.empty(len(all_paths), dtype=np.int32)
    for fi, f in enumerate(names):
        st, cnt = film_offsets[f]
        film_id_of[st:st + cnt] = fi

    def make_epoch_items(epoch: int) -> list[tuple[int, int]]:
        rng = random.Random(epoch * 1009 + 7)
        cross_prob = float(options.get("cross_prob", 0.5))
        items = []
        for idx in range(len(all_paths)):
            cands = cross_partners.get(idx)
            if cands and rng.random() < cross_prob:
                items.append((idx, rng.choice(cands)))
            else:
                items.append((idx, idx))  # exact-frame web-augmented pair!
        rng.shuffle(items)
        return items

    class ScenePairs(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, k):
            a, b = self.items[k]
            anc = F.interpolate(decode(all_paths[a]).unsqueeze(0).float(), size=(SIZE, SIZE),
                                mode="bilinear", align_corners=False)[0].to(torch.uint8)
            return anc, decode(all_paths[b]), int(film_id_of[a]), a, b

    def collate_pairs(batch):
        anc, pos_im, fids, a_i, b_i = zip(*batch)
        return (torch.stack(anc), pad_frames(list(pos_im)),
                torch.tensor(fids, dtype=torch.long), torch.tensor(a_i, dtype=torch.long),
                torch.tensor(b_i, dtype=torch.long))

    augmenter = GpuCombinedAugmenter(SIZE, 4, hard=True, web_colour=True)
    pairs_per_batch = int(options.get("batch_pairs", 256))
    epochs = int(options.get("epochs", 2))
    steps_per_epoch = len(all_paths) // pairs_per_batch
    total_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=float(options.get("learning_rate", 1.5e-4)), weight_decay=0.05)
    warmup = min(200, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    out_dir = Path(f"/vol/training_runs/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tau = float(options.get("temperature", 0.05))
    anchor_w = float(options.get("anchor_weight", 0.35))
    history = []

    for epoch in range(1, epochs + 1):
        loader = DataLoader(ScenePairs(make_epoch_items(epoch)), batch_size=pairs_per_batch, shuffle=False,
                            drop_last=True, num_workers=22, collate_fn=collate_pairs, prefetch_factor=2)
        model.train()
        t0, tot_loss, tot_nce, tot_anc, steps = time.monotonic(), 0.0, 0.0, 0.0, 0
        for anc_imgs, pos_imgs, fids, a_idx, b_idx in loader:
            fids = fids.to(device, non_blocking=True)
            anc_t = anc_imgs.to(device, non_blocking=True).float() / 255.0
            anc_t = (anc_t - mean) / std

            # Query side: web-degraded positive (crop + web_colour + blur/JPEG + 50% hflip + 15% monochrome!)
            _, pos_aug = augmenter(pos_imgs, device)[:2]
            flip_mask = torch.rand(len(pos_aug), device=device) < 0.5
            if flip_mask.any():
                pos_aug = torch.where(flip_mask[:, None, None, None], pos_aug.flip(-1), pos_aug)
            # 15% monochrome / desaturated query (handles B&W stills of colour films)
            gray_mask = torch.rand(len(pos_aug), device=device) < 0.15
            if gray_mask.any():
                # Convert back to [0,1] luminance, re-normalize
                p01 = pos_aug * std + mean
                lum = (0.299 * p01[:, 0:1] + 0.587 * p01[:, 1:2] + 0.114 * p01[:, 2:3]).expand_as(p01)
                lum_n = (lum - mean) / std
                pos_aug = torch.where(gray_mask[:, None, None, None], lum_n, pos_aug)

            pre_a = torch.from_numpy(pre_vecs[a_idx.numpy()]).to(device, dtype=torch.float32)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                za = F.normalize(model(anc_t).float(), dim=1)
                zp = F.normalize(model(pos_aug).float(), dim=1)

            logits = (zp @ za.T) / tau
            same_film = fids[:, None] == fids[None, :]
            eye = torch.eye(len(fids), device=device, dtype=torch.bool)
            logits = logits.masked_fill(same_film & ~eye, float("-inf"))
            labels = torch.arange(len(fids), device=device)
            loss_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            loss_anc = (1.0 - (za * pre_a).sum(dim=1)).mean()
            loss = loss_nce + anchor_w * loss_anc

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()

            tot_loss += loss.item(); tot_nce += loss_nce.item(); tot_anc += loss_anc.item(); steps += 1
            if steps % 200 == 0 or steps == steps_per_epoch:
                print(
                    f"  epoch {epoch}: step {steps}/{steps_per_epoch} | "
                    f"loss={tot_loss/steps:.4f} (nce={tot_nce/steps:.4f}, anc={tot_anc/steps:.4f}) | "
                    f"{steps * pairs_per_batch * 2 / (time.monotonic() - t0):.0f} frames/s",
                    flush=True,
                )
        row = {"epoch": epoch, "loss": tot_loss / steps, "nce": tot_nce / steps,
               "anc": tot_anc / steps, "seconds": time.monotonic() - t0}
        history.append(row)
        print(json.dumps(row), flush=True)
        ckpt = {"model": export_merged_state(model), "backbone": bb_name, "size": SIZE,
                "options": options, "epoch": epoch}
        torch.save(ckpt, out_dir / f"scene-ep{epoch}.pt")
        torch.save(ckpt, out_dir / "scene.pt")
        volume.commit()
    return {"history": history}


@app.function(image=scene_image, gpu="A100-80GB", cpu=24, memory=65536, timeout=60 * 60, volumes={"/vol": volume})
def embed_dense_custom(model_name: str, stride: int = 8) -> dict:
    """Embed every stride-th frame of all films with a trained ViT-B/14 scene.pt
    checkpoint to /vol/scene_index/dense-<stride>/<model_name>/vectors.npy."""
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from curtain_ml.train_modal import SOURCES, UNINDEXED

    started = time.monotonic()
    volume.reload()
    state = torch.load(f"/vol/training_runs/{model_name}/scene.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda")
    model = timm.create_model(state["backbone"], pretrained=False, num_classes=0, img_size=SIZE)
    model.load_state_dict(state["model"])
    model = model.to(device).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1).half()
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1).half()

    paths = sorted(Path(f"/vol/{SOURCES}").glob("*/*.tar"))
    indexed = {p.stem for p in paths}
    paths += sorted(p for p in Path(f"/vol/{UNINDEXED}").glob("*.tar") if p.stem not in indexed)
    paths.sort(key=lambda p: p.stem)

    def one(path: Path) -> tuple[str, list[str], np.ndarray]:
        with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as tar:
            members = sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: frame_number(m.name))
            keep = members[stride // 2::stride]
            images = np.empty((len(keep), SIZE, SIZE, 3), dtype=np.uint8)
            for k, m in enumerate(keep):
                with Image.open(io.BytesIO(tar.extractfile(m).read())) as im:
                    im.draft("RGB", (SIZE * 2, SIZE * 2))
                    images[k] = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR, reducing_gap=2.0))
        return path.stem, [Path(m.name).name for m in keep], images

    def bounded(pool, ahead: int = 24):
        pending = [pool.submit(one, p) for p in paths[:ahead]]
        for k in range(len(paths)):
            if k + ahead < len(paths):
                pending.append(pool.submit(one, paths[k + ahead]))
            yield pending[k].result()
            pending[k] = None

    frames, vec_parts = [], []
    with ThreadPoolExecutor(20) as pool, torch.inference_mode():
        for n, (film, fnames, images) in enumerate(bounded(pool), 1):
            frames += [(film, fn) for fn in fnames]
            for s0 in range(0, len(images), 512):
                x = torch.from_numpy(images[s0:s0 + 512]).to(device).permute(0, 3, 1, 2).half() / 255
                x = (x - mean) / std
                vec_parts.append(F.normalize(model(x).float(), dim=1).cpu().numpy().astype(np.float16))
            if n % 50 == 0 or n == len(paths):
                print(f"  embedded {n}/{len(paths)} films, {len(frames):,} frames ({time.monotonic() - started:.0f}s)", flush=True)

    out_dir = Path(f"/vol/scene_index/dense-{stride}/{model_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "vectors.npy", np.concatenate(vec_parts, axis=0))
    (out_dir / "frames.json").write_text(json.dumps(frames))
    volume.commit()
    return {"films": len(paths), "frames": len(frames), "seconds": time.monotonic() - started}


@app.function(image=scene_image, gpu="A100-80GB", cpu=24, memory=65536, timeout=30 * 60, volumes={"/vol": volume})
def eval_compare_v2(model_name: str, q_base: dict[str, bytes], q_v2: dict[str, bytes],
                    targets: list[str], cohorts: list[str], aliases: dict[str, str]) -> dict:
    """Fast head-to-head comparison of pretrained ViT-B/14 vs `model_name` on all
    ~817k frames of datasets/f500-r3-all streaming directly from tar in memory
    (zero overlayfs disk extraction -> ~3-4 min on A100), evaluating raw + trim
    + max(trim,flip) + ZCA power-whitening (0.25, 0.35, 0.40)."""
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F
    from PIL import Image

    started = time.monotonic()
    volume.reload()
    tars = sorted(Path(f"/vol/datasets/{KEY}").glob("*.tar"))
    film_names = [p.stem for p in tars]

    device = torch.device("cuda")
    m_base = timm.create_model(BACKBONES["base"], pretrained=True, num_classes=0, img_size=SIZE).to(device).eval().half()
    state = torch.load(f"/vol/training_runs/{model_name}/scene.pt", map_location="cpu", weights_only=False)
    m_v2 = timm.create_model(state["backbone"], pretrained=False, num_classes=0, img_size=SIZE)
    m_v2.load_state_dict(state["model"])
    m_v2 = m_v2.to(device).eval().half()

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1).half()
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1).half()

    def decode_tar(path: Path) -> tuple[str, np.ndarray]:
        with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as tar:
            members = sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: frame_number(m.name))
            images = np.empty((len(members), SIZE, SIZE, 3), dtype=np.uint8)
            for k, m in enumerate(members):
                with Image.open(io.BytesIO(tar.extractfile(m).read())) as im:
                    im.draft("RGB", (SIZE * 2, SIZE * 2))
                    images[k] = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR, reducing_gap=2.0))
        return path.stem, images

    def bounded(pool, ahead: int = 24):
        pending = [pool.submit(decode_tar, p) for p in tars[:ahead]]
        for k in range(len(tars)):
            if k + ahead < len(tars):
                pending.append(pool.submit(decode_tar, tars[k + ahead]))
            yield pending[k].result()
            pending[k] = None

    vb_parts, vv_parts, fid_parts = [], [], []
    total_frames = 0
    with ThreadPoolExecutor(20) as pool, torch.inference_mode():
        for fi, (fname, images) in enumerate(bounded(pool)):
            cnt = len(images)
            total_frames += cnt
            fid_parts.append(np.full(cnt, fi, dtype=np.int64))
            for s0 in range(0, cnt, 512):
                x = torch.from_numpy(images[s0:s0 + 512]).to(device).permute(0, 3, 1, 2).half() / 255.0
                x = (x - mean) / std
                vb_parts.append(F.normalize(m_base(x).float(), dim=1).cpu().numpy().astype(np.float16))
                vv_parts.append(F.normalize(m_v2(x).float(), dim=1).cpu().numpy().astype(np.float16))
            if (fi + 1) % 100 == 0 or (fi + 1) == len(tars):
                print(f"  {fi + 1}/{len(tars)} films, {total_frames:,} frames ({time.monotonic() - started:.0f}s)", flush=True)

    v_base = np.concatenate(vb_parts, axis=0)
    v_v2 = np.concatenate(vv_parts, axis=0)
    film_of = np.concatenate(fid_parts, axis=0)
    print(f"embedded both models ({len(v_base):,} frames) in {time.monotonic() - started:.1f}s", flush=True)

    # Canonical alias mapping
    canon_films = [aliases.get(f, f) for f in film_names]
    uniq_canon = sorted(set(canon_films))
    c_idx = {c: i for i, c in enumerate(uniq_canon)}
    canon_of = np.array([c_idx[canon_films[f]] for f in film_of], dtype=np.int64)
    canon_of_t = torch.from_numpy(canon_of).to(device)
    canon_targets = [aliases.get(t, t) for t in targets]
    cohorts_arr = np.array(cohorts)

    def eval_bank(label: str, bank_np: np.ndarray, q_bytes: dict[str, bytes]) -> list[dict]:
        qs = {k: np.frombuffer(b, dtype=np.float32).reshape(-1, 768) for k, b in q_bytes.items()}
        rows = []

        def run_one(tag: str, mean_v: np.ndarray | None = None, W_v: np.ndarray | None = None):
            bank_t = torch.from_numpy(bank_np).to(device)
            if mean_v is not None and W_v is not None:
                mt = torch.from_numpy(mean_v).to(device)
                Wt = torch.from_numpy(W_v).to(device)
                # Transform in chunks on GPU
                out_b = torch.empty_like(bank_t)
                for s in range(0, len(bank_t), 65536):
                    y = (bank_t[s:s + 65536].float() - mt) @ Wt
                    out_b[s:s + 65536] = F.normalize(y, dim=1).half()
                bank_t = out_b
            scores_map = {}
            for k, q_np in qs.items():
                qt = torch.from_numpy(q_np).to(device)
                if mean_v is not None and W_v is not None:
                    mt = torch.from_numpy(mean_v).to(device)
                    Wt = torch.from_numpy(W_v).to(device)
                    qt = F.normalize((qt - mt) @ Wt, dim=1)
                qt = qt.half()
                best = torch.full((len(qt), len(uniq_canon)), -2.0, device=device, dtype=torch.float32)
                for s in range(0, len(bank_t), 65536):
                    sims = (qt @ bank_t[s:s + 65536].T).float()
                    idx = canon_of_t[s:s + 65536].expand(len(qt), -1)
                    best.scatter_reduce_(1, idx, sims, reduce="amax")
                scores_map[k] = best.cpu().numpy()

            combos = [
                (f"{tag} orig", scores_map["orig"]),
                (f"{tag} trim", scores_map["trim"]),
                (f"{tag} max(trim,flip)", np.maximum(scores_map["trim"], scores_map["flip"])),
                (f"{tag} 0.5(trim+flip)", 0.5 * (scores_map["trim"] + scores_map["flip"])),
            ]
            for cname, sc in combos:
                order = np.argsort(-sc, axis=1)
                ranks = np.full(len(targets), 99999, dtype=np.int32)
                for i, ct in enumerate(canon_targets):
                    if ct in c_idx:
                        pos_i = np.flatnonzero(order[i] == c_idx[ct])
                        if len(pos_i):
                            ranks[i] = int(pos_i[0]) + 1
                rec = {"name": f"{label} {cname}"}
                parts = []
                for coh in ("v2", "v1"):
                    m = cohorts_arr == coh
                    r = ranks[m]
                    n = int(m.sum())
                    r1, r5, r20 = int((r == 1).sum()), int((r <= 5).sum()), int((r <= 20).sum())
                    rec[coh] = [r1, r5, r20, n]
                    parts.append(f"{coh}: #1={r1}/{n} ({100*r1/n:.1f}%) @5={r5} @20={r20}")
                print(f"{rec['name']:42s} | " + " | ".join(parts), flush=True)
                rows.append(rec)

        run_one("raw")
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(bank_np), size=min(150_000, len(bank_np)), replace=False)
        xs = np.asarray(bank_np[sample_idx], dtype=np.float32)
        mu = xs.mean(axis=0)
        xc = xs - mu
        cov = (xc.T @ xc) / len(xc)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-4)
        for alpha in (0.25, 0.35, 0.40):
            W = ((eigvecs * (eigvals ** (-alpha))) @ eigvecs.T).astype(np.float32)
            run_one(f"ZCA({alpha:.2f})", mu.astype(np.float32), W)
        return rows

    res_base = eval_bank("pretrained-base", v_base, q_base)
    res_v2 = eval_bank(model_name, v_v2, q_v2)
    return {"pretrained": res_base, "v2": res_v2, "seconds": time.monotonic() - started}


@app.local_entrypoint()
def compare_v2(model: str = "scene-v2-base-lora", max_dollars: float = 1.0) -> None:
    import numpy as np

    scratch = Path("/home/koushik/.gemini/antigravity-cli/brain/64a697f9-668c-4f6d-af98-80901d3c96ac/scratch")
    c_base = np.load(scratch / "scene_eval_cache.npz", allow_pickle=True)
    c_v2 = np.load(scratch / "scene_v2_eval_cache.npz", allow_pickle=True)
    q_base = {k: np.ascontiguousarray(c_base[f"emb_{k}"], dtype=np.float32).tobytes() for k in ("orig", "trim", "flip")}
    q_v2 = {k: np.ascontiguousarray(c_v2[f"emb_{k}"], dtype=np.float32).tobytes() for k in ("orig", "trim", "flip")}
    targets = [str(x) for x in c_base["targets"]]
    cohorts = [str(x) for x in c_base["cohorts"]]
    alias_path = ROOT / "rcmindex/film_aliases.json"
    aliases = {k: v["is"] for k, v in json.loads(alias_path.read_text()).items()} if alias_path.exists() else {}
    timeout = int(max_dollars / TRAIN_RATE * 3600)
    print(f"compare_v2 {model} vs pretrained-base on f500-r3-all: capped at ${max_dollars:.2f} ({timeout / 60:.1f} min)")
    out = eval_compare_v2.with_options(timeout=timeout, retries=0).remote(model, q_base, q_v2, targets, cohorts, aliases)
    (scratch / "compare_v2_results.json").write_text(json.dumps(out, indent=2))
    print(f"done in {out['seconds']:.1f}s -> saved compare_v2_results.json")


@app.local_entrypoint()
def train_v2(name: str = "scene-v2-base-lora", epochs: int = 2, batch_pairs: int = 256,
             learning_rate: float = 1.5e-4, temperature: float = 0.05, lora_blocks: int = 4,
             lora_rank: int = 16, anchor_weight: float = 0.35, cross_prob: float = 0.5,
             max_dollars: float = 3.5) -> None:
    timeout = int(max_dollars / TRAIN_RATE * 3600)
    print(f"{name}: capped at ${max_dollars:.2f} ({timeout / 3600:.2f} h of A100)")
    options = {
        "epochs": epochs, "batch_pairs": batch_pairs, "learning_rate": learning_rate,
        "temperature": temperature, "lora_blocks": lora_blocks, "lora_rank": lora_rank,
        "anchor_weight": anchor_weight, "cross_prob": cross_prob,
    }
    print(train_scene_v2.with_options(timeout=timeout, retries=0).remote(name, options))


@app.function(image=scene_image, gpu="L4", cpu=8, memory=32768, timeout=30 * 60, volumes={"/vol": volume})
def embed_dense_shard(model_name: str, stride: int, shard_idx: int, film_names: list[str]) -> dict:
    """Embed one shard of films (every stride-th frame) on an L4 GPU and save
    to /vol/scene_index/dense-<stride>/<model_name>/shards/shard-XX.{npy,json}."""
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import timm
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from curtain_ml.train_modal import SOURCES, UNINDEXED

    started = time.monotonic()
    volume.reload()
    out_dir = Path(f"/vol/scene_index/dense-{stride}/{model_name}/shards")
    npy_path = out_dir / f"shard-{shard_idx:02d}.npy"
    json_path = out_dir / f"frames-{shard_idx:02d}.json"
    if npy_path.exists() and json_path.exists():
        n = len(json.loads(json_path.read_text()))
        print(f"shard {shard_idx:02d}: already done ({n:,} frames)", flush=True)
        return {"shard": shard_idx, "frames": n, "seconds": 0.0}

    tar_map = {p.stem: p for p in Path(f"/vol/{SOURCES}").glob("*/*.tar")}
    for p in Path(f"/vol/{UNINDEXED}").glob("*.tar"):
        tar_map.setdefault(p.stem, p)
    paths = [tar_map[f] for f in film_names if f in tar_map]
    missing = [f for f in film_names if f not in tar_map]
    if missing:
        print(f"shard {shard_idx:02d}: WARNING missing {len(missing)} tars: {missing[:5]}", flush=True)

    state = torch.load(f"/vol/training_runs/{model_name}/scene.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda")
    model = timm.create_model(state["backbone"], pretrained=False, num_classes=0, img_size=SIZE)
    model.load_state_dict(state["model"])
    model = model.to(device).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1).half()
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1).half()

    def one(path: Path) -> tuple[str, list[str], np.ndarray]:
        with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as tar:
            members = sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: frame_number(m.name))
            keep = members[stride // 2::stride]
            images = np.empty((len(keep), SIZE, SIZE, 3), dtype=np.uint8)
            for k, m in enumerate(keep):
                with Image.open(io.BytesIO(tar.extractfile(m).read())) as im:
                    im.draft("RGB", (SIZE * 2, SIZE * 2))
                    images[k] = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR, reducing_gap=2.0))
        return path.stem, [Path(m.name).name for m in keep], images

    def bounded(pool, ahead: int = 12):
        pending = [pool.submit(one, p) for p in paths[:ahead]]
        for k in range(len(paths)):
            if k + ahead < len(paths):
                pending.append(pool.submit(one, paths[k + ahead]))
            yield pending[k].result()
            pending[k] = None

    frames, vec_parts = [], []
    with ThreadPoolExecutor(8) as pool, torch.inference_mode():
        for n, (film, fnames, images) in enumerate(bounded(pool), 1):
            frames += [(film, fn) for fn in fnames]
            for s0 in range(0, len(images), 256):
                x = torch.from_numpy(images[s0:s0 + 256]).to(device).permute(0, 3, 1, 2).half() / 255.0
                x = (x - mean) / std
                vec_parts.append(F.normalize(model(x).float(), dim=1).cpu().numpy().astype(np.float16))
            if n % 25 == 0 or n == len(paths):
                print(f"  shard {shard_idx:02d}: {n}/{len(paths)} films, {len(frames):,} frames ({time.monotonic() - started:.0f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, np.concatenate(vec_parts, axis=0))
    json_path.write_text(json.dumps(frames))
    volume.commit()
    return {"shard": shard_idx, "films": len(paths), "frames": len(frames), "seconds": time.monotonic() - started}


@app.local_entrypoint()
def dense_sharded(model: str = "scene-v2-base-lora", stride: int = 8, shards: int = 8, max_dollars: float = 2.5) -> None:
    """Embed the active dense-8 films in parallel across `shards` L4 GPUs."""
    base_frames = ROOT / f".local/scene-index/dense-{stride}/base/frames.json"
    film_names = sorted({f for f, _ in json.loads(base_frames.read_text())})
    chunk = (len(film_names) + shards - 1) // shards
    groups = [film_names[i * chunk:(i + 1) * chunk] for i in range(shards)]
    groups = [g for g in groups if g]
    per_shard_timeout = int((max_dollars / len(groups)) / EMBED_RATE * 3600)
    print(f"dense-{stride} {model}: {len(film_names)} films across {len(groups)} L4 shards "
          f"(capped at ${max_dollars:.2f} total, {per_shard_timeout / 60:.1f} min/shard)")
    fn = embed_dense_shard.with_options(timeout=per_shard_timeout, retries=0)
    results = list(fn.starmap([(model, stride, idx, g) for idx, g in enumerate(groups)]))
    total_frames = sum(r["frames"] for r in results)
    max_s = max(r["seconds"] for r in results)
    print(f"DONE: {total_frames:,} frames across {len(results)} shards (wall {max_s:.0f}s)")


@app.local_entrypoint()
def dense_custom(model: str = "scene-v2-base-lora", stride: int = 8, max_dollars: float = 2.5) -> None:
    timeout = int(max_dollars / TRAIN_RATE * 3600)
    print(f"dense-{stride} {model}: capped at ${max_dollars:.2f} ({timeout / 3600:.2f} h of A100)")
    print(embed_dense_custom.with_options(timeout=timeout, retries=0).remote(model, stride))


@app.local_entrypoint()
def dense(stride: int = 8, sizes: str = "small,base", max_dollars: float = 6.0, limit: int = 0) -> None:
    timeout = int(max_dollars / TRAIN_RATE * 3600)
    print(f"dense-{stride} {sizes}: capped at ${max_dollars:.2f} ({timeout / 3600:.2f} h of A100)")
    print(embed_dense.with_options(timeout=timeout, retries=0).remote(stride, sizes.split(","), limit))


@app.local_entrypoint()
def prepare() -> None:
    print(prepare_all.remote())


@app.local_entrypoint()
def train(name: str, epochs: int = 1, batch_pairs: int = 512, learning_rate: float = 3e-5,
          temperature: float = 0.07, frozen_blocks: int = 6, max_dollars: float = 5.0) -> None:
    timeout = int(max_dollars / TRAIN_RATE * 3600)
    print(f"{name}: capped at ${max_dollars:.2f} ({timeout / 3600:.2f} h of A100)")
    options = {"epochs": epochs, "batch_pairs": batch_pairs, "learning_rate": learning_rate,
               "temperature": temperature, "frozen_blocks": frozen_blocks}
    print(train_scene.with_options(timeout=timeout, retries=0).remote(name, options))


@app.local_entrypoint()
def evaluate(model: str = "pretrained", max_dollars: float = 1.5) -> None:
    """Rank films for the web-search-v2 misses and every online-v1 query; writes
    .local/benchmarks/scene/<model>.json."""
    queries = {}
    for p in sorted((ROOT / ".local/benchmarks/web-search-v2/misses-site/img").glob("*.q.jpg")):
        queries["v2/" + p.name[:-len(".q.jpg")]] = p.read_bytes()
    for p in sorted((ROOT / ".local/benchmarks/online-v1/queries").glob("*.jpg")):
        queries["v1/" + p.stem] = p.read_bytes()
    timeout = int(max_dollars / EMBED_RATE * 3600)
    print(f"{len(queries)} queries; capped at ${max_dollars:.2f} ({timeout / 3600:.2f} h of L4)")
    result = embed_and_rank.with_options(timeout=timeout, retries=0).remote(model, queries)
    target = ROOT / ".local/benchmarks/scene" / f"{model}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result))
    print(f"wrote {target}")
