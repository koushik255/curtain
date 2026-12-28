"""Face prototype index for Curtain: extract recurring ArcFace (buffalo_l) face
embeddings from every ~24th frame of all 967 films on Modal L4 GPUs.

Each film's detected faces (det_score >= 0.60, min side >= 32 px) are greedily
clustered (cosine >= 0.55) into up to 80 recurring face prototypes, capturing
each actor at their exact age, hair, lighting, and makeup in that specific film.
Across 967 films this produces ~40-60k prototypes (~40-60 MB FP16) for <0.5 ms
exact CPU cosine search fused with DINOv2 scene search.

    .venv/bin/python -m modal run curtain_ml/face_modal.py::extract_sharded --shards 8 --max-dollars 2.5
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import modal

from curtain_ml.train_modal import SOURCES, UNINDEXED, app, volume

ROOT = Path(__file__).resolve().parents[1]
EMBED_RATE = 0.80 + 8 * 0.0473 + 32 * 0.008  # L4 + 8 CPU + 32 GiB (~$1.43/h)

face_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .uv_pip_install(
        "onnxruntime-gpu==1.22.0",
        "opencv-python-headless>=4.10,<5",
        "scikit-image>=0.24",
        "numpy>=2.0,<3",
        "pillow>=11,<13",
        "onnx",
        "requests",
        "tqdm",
    )
    .run_commands("pip install --no-deps 'insightface>=2.0'")
    .env({"INSIGHTFACE_HOME": "/root/.insightface"})
    .add_local_python_source("curtain_ml")
)


def frame_number(name: str) -> int:
    return int(Path(name).stem.split("_")[-1])


def cluster_film_faces(
    embs: list, scores: list[float], frame_names: list[str], thr: float = 0.55, max_clusters: int = 80
) -> tuple[list, list[int], list[str]]:
    """Greedy cosine clustering of one film's faces -> (centroids, counts, best_frames)."""
    import numpy as np

    if not embs:
        return [], [], []
    # Seed clusters with highest-confidence (crispest, most frontal) faces first
    order = np.argsort(-np.asarray(scores, dtype=np.float32))
    sums: list[np.ndarray] = []
    centroids: list[np.ndarray] = []
    counts: list[int] = []
    best_frames: list[str] = []
    best_scores: list[float] = []

    for idx in order:
        v = embs[int(idx)]
        sc = float(scores[int(idx)])
        fn = frame_names[int(idx)]
        if centroids:
            sims = np.asarray(centroids, dtype=np.float32) @ v
            best_c = int(np.argmax(sims))
            if float(sims[best_c]) >= thr:
                sums[best_c] = sums[best_c] + v
                nm = float(np.linalg.norm(sums[best_c]))
                if nm > 1e-8:
                    centroids[best_c] = sums[best_c] / nm
                counts[best_c] += 1
                if sc > best_scores[best_c]:
                    best_scores[best_c] = sc
                    best_frames[best_c] = fn
                continue
        sums.append(v.copy())
        centroids.append(v.copy())
        counts.append(1)
        best_frames.append(fn)
        best_scores.append(sc)

    # Prefer recurring cast faces (count >= 2); fall back to singletons if a film has few
    ranked = sorted(range(len(counts)), key=lambda c: (counts[c] >= 2, counts[c], best_scores[c]), reverse=True)
    recurring = [c for c in ranked if counts[c] >= 2]
    keep = recurring[:max_clusters] if len(recurring) >= 20 else ranked[:min(max_clusters, 40)]
    return [centroids[c] for c in keep], [counts[c] for c in keep], [best_frames[c] for c in keep]


@app.function(image=face_image, gpu="L4", cpu=8, memory=32768, timeout=30 * 60, volumes={"/vol": volume})
def extract_face_shard(run_name: str, stride: int, shard_idx: int, film_names: list[str]) -> dict:
    """Extract clustered ArcFace prototypes for one shard of films on an L4 GPU."""
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np
    from insightface.app import FaceAnalysis

    started = time.monotonic()
    volume.reload()
    out_dir = Path(f"/vol/face_index/{run_name}/shards")
    out_path = out_dir / f"shard-{shard_idx:02d}.npz"
    if out_path.exists():
        d = np.load(out_path, allow_pickle=True)
        n_proto = len(d["vectors"])
        print(f"shard {shard_idx:02d}: already done ({n_proto:,} prototypes)", flush=True)
        return {"shard": shard_idx, "films": len(film_names), "prototypes": n_proto, "seconds": 0.0}

    face_app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    face_app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.55)
    det_prov = face_app.det_model.session.get_providers()
    rec_prov = face_app.models["recognition"].session.get_providers()
    print(f"shard {shard_idx:02d}: det={det_prov[0]}, rec={rec_prov[0]}", flush=True)
    if "CUDAExecutionProvider" not in det_prov or "CUDAExecutionProvider" not in rec_prov:
        raise RuntimeError(f"CUDAExecutionProvider not active! det={det_prov}, rec={rec_prov}")

    tar_map = {p.stem: p for p in Path(f"/vol/{SOURCES}").glob("*/*.tar")}
    for p in Path(f"/vol/{UNINDEXED}").glob("*.tar"):
        tar_map.setdefault(p.stem, p)
    paths = [tar_map[f] for f in film_names if f in tar_map]

    def decode_tar(path: Path) -> tuple[str, list[str], list[np.ndarray]]:
        with tarfile.open(fileobj=io.BytesIO(path.read_bytes())) as tar:
            members = sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: frame_number(m.name))
            keep = members[stride // 2::stride]
            fnames, imgs = [], []
            for m in keep:
                raw = np.frombuffer(tar.extractfile(m).read(), dtype=np.uint8)
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is not None:
                    fnames.append(Path(m.name).name)
                    imgs.append(bgr)
        return path.stem, fnames, imgs

    def bounded(pool, ahead: int = 8):
        pending = [pool.submit(decode_tar, p) for p in paths[:ahead]]
        for k in range(len(paths)):
            if k + ahead < len(paths):
                pending.append(pool.submit(decode_tar, paths[k + ahead]))
            yield pending[k].result()
            pending[k] = None

    all_vecs = []
    all_film_idx = []
    all_counts = []
    all_frames = []
    seen_films = []
    total_frames = 0
    total_raw_faces = 0

    with ThreadPoolExecutor(6) as pool:
        for fi, (film, fnames, imgs) in enumerate(bounded(pool)):
            seen_films.append(film)
            film_embs, film_scores, film_fnames = [], [], []
            for fn, bgr in zip(fnames, imgs):
                total_frames += 1
                faces = face_app.get(bgr)
                for f in faces:
                    x1, y1, x2, y2 = f.bbox
                    if float(f.det_score) >= 0.60 and min(x2 - x1, y2 - y1) >= 32:
                        film_embs.append(f.normed_embedding.astype(np.float32))
                        film_scores.append(float(f.det_score))
                        film_fnames.append(fn)
            total_raw_faces += len(film_embs)
            cents, cnts, bframes = cluster_film_faces(film_embs, film_scores, film_fnames)
            for c, cnt, bf in zip(cents, cnts, bframes):
                all_vecs.append(c)
                all_film_idx.append(fi)
                all_counts.append(cnt)
                all_frames.append(bf)
            if (fi + 1) % 25 == 0 or (fi + 1) == len(paths):
                print(
                    f"  shard {shard_idx:02d}: {fi + 1}/{len(paths)} films, {total_frames:,} frames, "
                    f"{total_raw_faces:,} faces -> {len(all_vecs):,} protos ({time.monotonic() - started:.0f}s)",
                    flush=True,
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    vecs_arr = np.stack(all_vecs).astype(np.float16) if all_vecs else np.zeros((0, 512), dtype=np.float16)
    np.savez(
        out_path,
        vectors=vecs_arr,
        film_idx=np.array(all_film_idx, dtype=np.int32),
        counts=np.array(all_counts, dtype=np.int32),
        frame_names=np.array(all_frames),
        film_names=np.array(seen_films),
    )
    volume.commit()
    return {
        "shard": shard_idx,
        "films": len(seen_films),
        "frames": total_frames,
        "raw_faces": total_raw_faces,
        "prototypes": len(vecs_arr),
        "seconds": time.monotonic() - started,
    }


@app.local_entrypoint()
def extract_sharded(
    run_name: str = "buffalo_l-s32-967",
    stride: int = 32,
    shards: int = 20,
    max_dollars: float = 5.5,
) -> None:
    """Extract clustered ArcFace prototypes across all films in the active scene index."""
    base_frames = ROOT / ".local/scene-index/dense-8/scene-v2-base-lora-973/frames.json"
    film_names = sorted({f for f, _ in json.loads(base_frames.read_text())})
    chunk = (len(film_names) + shards - 1) // shards
    groups = [film_names[i * chunk:(i + 1) * chunk] for i in range(shards)]
    groups = [g for g in groups if g]
    per_shard_timeout = int((max_dollars / len(groups)) / EMBED_RATE * 3600)
    print(
        f"{run_name}: {len(film_names)} films (stride={stride}) across {len(groups)} L4 shards "
        f"(capped at ${max_dollars:.2f} total, {per_shard_timeout / 60:.1f} min/shard)"
    )
    fn = extract_face_shard.with_options(timeout=per_shard_timeout, retries=0)
    results = list(fn.starmap([(run_name, stride, idx, g) for idx, g in enumerate(groups)]))
    tot_p = sum(r["prototypes"] for r in results)
    tot_f = sum(r["raw_faces"] for r in results)
    max_s = max(r["seconds"] for r in results)
    print(f"DONE: {tot_f:,} raw faces -> {tot_p:,} prototypes across {len(results)} shards (wall {max_s:.0f}s)")
