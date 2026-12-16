"""Build a compact LZ4-deduplicated global-only FAISS FastScan index for Pass-0.

Walks each movie's whole-frame vectors (slot 49) with a small sliding window
(default last 32 kept keyframes, cosine >= 0.92). Duplicate frames are skipped
in FAISS and recorded in a compact CSR back-reference table so shot-reverse-shot
repeats can still be expanded to exact timestamps during refinement.

For 844 movies (12.15M frames), produces:
  - global-lz4-ivf4096-pq32x4fs.faiss  (~134 MB, 0.11 ms single-query search)
  - global-lz4-backrefs.npz            (~27 MB CSR backref table)

    .venv/bin/python -m rcmindex.build_global_index \
        --faiss-dir .local/faiss-repvgg-a0-v1-fs-i8
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np

GLOBAL_INDEX_NAME = "global-lz4-ivf4096-pq32x4fs.faiss"
BACKREFS_NAME = "global-lz4-backrefs.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--faiss-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=32, help="LZ4 sliding window of recent kept frames per movie")
    parser.add_argument("--threshold", type=float, default=0.92, help="cosine threshold to deduplicate onto a recent frame")
    parser.add_argument("--lists", type=int, default=4096)
    parser.add_argument("--train-size", type=int, default=250_000)
    args = parser.parse_args()

    t0 = time.monotonic()
    faiss.omp_set_num_threads(16)
    cat_path = args.faiss_dir / "catalog.json"
    cat = json.loads(cat_path.read_text())
    movies = cat["movies"]
    scale = float(cat.get("vector_scale", 1.0))
    has_merged = bool(movies) and "vectors" in movies[0]

    kept_vecs_list: list[np.ndarray] = []
    kept_ids_list: list[np.ndarray] = []
    backrefs: dict[int, list[int]] = {}
    total_frames = 0
    total_kept = 0

    for i_m, m in enumerate(movies, 1):
        n = m["frames"]
        first = m["first"]
        if has_merged:
            arr = np.load(m["vectors"], mmap_mode="r")
            g = np.asarray(arr[:, 49, :], dtype=np.float32) * (1.0 / scale)
        else:
            arr = np.load(m["global"], mmap_mode="r")
            g = np.asarray(arr, dtype=np.float32) * (1.0 / scale)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)

        kept_g = np.empty((n, 128), dtype=np.float32)
        kept_fid = np.empty(n, dtype=np.int64)
        kept_g[0] = g[0]
        kept_fid[0] = first
        k = 1
        win = args.window
        thr = args.threshold
        for i in range(1, n):
            lo = max(0, k - win)
            sims = kept_g[lo:k] @ g[i]
            bj = int(np.argmax(sims))
            if float(sims[bj]) >= thr:
                rep = int(kept_fid[lo + bj])
                backrefs.setdefault(rep, []).append(first + i)
            else:
                kept_g[k] = g[i]
                kept_fid[k] = first + i
                k += 1

        kept_vecs_list.append(kept_g[:k].copy())
        kept_ids_list.append(kept_fid[:k].copy())
        total_frames += n
        total_kept += k
        if i_m % 100 == 0 or i_m == len(movies):
            print(
                f"[{time.monotonic() - t0:5.1f}s] {i_m:3d}/{len(movies)} movies | "
                f"kept {total_kept:,}/{total_frames:,} ({total_kept / total_frames:.1%})",
                flush=True,
            )

    vecs = np.concatenate(kept_vecs_list, axis=0)
    ids = np.concatenate(kept_ids_list, axis=0)
    del kept_vecs_list, kept_ids_list

    # Pack backrefs into sorted CSR arrays (rep_ids, offsets, members) for fast O(log N) lookup.
    rep_ids = np.array(sorted(backrefs.keys()), dtype=np.int32)
    offsets = np.empty(len(rep_ids) + 1, dtype=np.int32)
    offsets[0] = 0
    members_flat: list[int] = []
    for idx_r, rep in enumerate(rep_ids):
        lst = backrefs[int(rep)]
        members_flat.extend(lst)
        offsets[idx_r + 1] = len(members_flat)
    members = np.array(members_flat, dtype=np.int32)

    br_path = args.faiss_dir / BACKREFS_NAME
    np.savez(br_path, rep_ids=rep_ids, offsets=offsets, members=members)
    print(f"[{time.monotonic() - t0:5.1f}s] wrote {br_path} ({br_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Train and build IVF-PQ32x4fs global-only index
    idx = faiss.index_factory(128, f"IVF{args.lists}_HNSW32,PQ32x4fs", faiss.METRIC_INNER_PRODUCT)
    rng = np.random.default_rng(0)
    samp = vecs[rng.choice(len(vecs), min(args.train_size, len(vecs)), replace=False)]
    print(f"[{time.monotonic() - t0:5.1f}s] training IVF{args.lists}_HNSW32,PQ32x4fs on {len(samp):,} vectors...", flush=True)
    idx.train(samp)
    del samp
    idx.add_with_ids(vecs, ids)

    out_path = args.faiss_dir / GLOBAL_INDEX_NAME
    faiss.write_index(idx, str(out_path))
    print(
        f"[{time.monotonic() - t0:5.1f}s] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, "
        f"{idx.ntotal:,} vectors, {total_frames / idx.ntotal:.2f}x LZ4 dedup)",
        flush=True,
    )


if __name__ == "__main__":
    main()
