"""Build an LZ4-deduplicated FAISS PQ32x4fs tile index using the exact keyframes
selected by build_global_index.py (global-lz4-backrefs.npz).

Instead of indexing all 607.5M tile vectors (14.6 GB), indexes only the ~5.42M
visually distinct keyframes x 50 vectors = ~270.8M vectors (~6.5 GB, 2.24x smaller),
while keeping all 12.15M dense frames in the INT8 .npy files for backref expansion
and exact refinement.

    nice -n 10 .venv/bin/python -u -m rcmindex.build_lz4_tile_index \
        --src-faiss-dir .local/faiss-repvgg-a0-v1-fs-i8 \
        --out-dir .local/faiss-repvgg-a0-v1-lz4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import faiss
import numpy as np

GLOBAL_VIEW = 63
TILE_LZ4_INDEX_NAME = "tiles4-global-lz4-ivf16384-pq32x4fs.faiss"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-faiss-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lists", type=int, default=16384)
    parser.add_argument("--train-frames", type=int, default=30_000)
    args = parser.parse_args()

    t0 = time.monotonic()
    def note(msg: str) -> None:
        print(f"[{time.monotonic() - t0:6.0f}s] {msg}", flush=True)

    faiss.omp_set_num_threads(16)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cat = json.loads((args.src_faiss_dir / "catalog.json").read_text())
    movies = cat["movies"]
    scale = float(cat.get("vector_scale", 1.0))
    inv_scale = np.float32(1.0 / scale)
    has_merged = bool(movies) and "vectors" in movies[0]
    total_frames = sum(m["frames"] for m in movies)

    # Identify kept keyframes = all frames NOT listed in global-lz4-backrefs.npz["members"].
    br_src = args.src_faiss_dir / "global-lz4-backrefs.npz"
    br = np.load(br_src)
    skipped = np.zeros(total_frames, dtype=bool)
    skipped[br["members"]] = True
    kept_mask = ~skipped
    total_kept_frames = int(kept_mask.sum())
    total_kept_vecs = total_kept_frames * 50
    note(
        f"{len(movies)} movies, keeping {total_kept_frames:,}/{total_frames:,} keyframes "
        f"({total_kept_frames / total_frames:.1%}) -> {total_kept_vecs:,} vectors"
    )

    # Copy global Pass-0 index & backref table into out_dir so out_dir is self-contained.
    for fname in ("global-lz4-ivf4096-pq32x4fs.faiss", "global-lz4-backrefs.npz"):
        src_f = args.src_faiss_dir / fname
        dst_f = args.out_dir / fname
        if src_f.is_file() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)

    # Write catalog.json pointing to the new LZ4 tile index & marking tile_lz4=True.
    cat["index"] = TILE_LZ4_INDEX_NAME
    cat["tile_lz4"] = True
    (args.out_dir / "catalog.json").write_text(json.dumps(cat))

    def load_movie_rows(m: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = len(rows)
        if has_merged:
            arr = np.load(m["vectors"], mmap_mode="r")
            blk = np.asarray(arr[rows], dtype=np.float32)  # [r, 50, 128]
            if scale != 1.0:
                blk *= inv_scale
            t = blk[:, :49, :]
            w = blk[:, 49, :]
        else:
            tiles = np.load(m["tiles"], mmap_mode="r")
            whole = np.load(m["global"], mmap_mode="r")
            t = np.asarray(tiles[rows], dtype=np.float32)
            w = np.asarray(whole[rows], dtype=np.float32)
            if scale != 1.0:
                t *= inv_scale
                w *= inv_scale
        frame = (m["first"] + rows).astype(np.int64)
        ids = np.concatenate([(frame[:, None] * 64 + np.arange(49)).ravel(), frame * 64 + GLOBAL_VIEW])
        vecs = np.concatenate([t.reshape(r * 49, 128), w], axis=0)
        return np.ascontiguousarray(vecs, dtype=np.float32), ids

    # Sample training vectors from kept keyframes
    rng = np.random.default_rng(0)
    sample = []
    for m in movies:
        m_kept = np.flatnonzero(kept_mask[m["first"]:m["first"] + m["frames"]])
        if len(m_kept) == 0:
            continue
        k_s = max(1, min(len(m_kept), args.train_frames * len(m_kept) // total_kept_frames))
        pick = np.sort(rng.choice(m_kept, k_s, replace=False))
        sample.append(load_movie_rows(m, pick)[0])
    sample_mat = np.concatenate(sample, axis=0)
    del sample
    note(f"training IVF{args.lists}_HNSW32,PQ32x4fs on {len(sample_mat):,} sampled vectors")

    index = faiss.index_factory(128, f"IVF{args.lists}_HNSW32,PQ32x4fs", faiss.METRIC_INNER_PRODUCT)
    index.train(sample_mat)
    del sample_mat
    note("trained")

    # Add kept keyframes movie-by-movie in 4096-frame chunks
    added = 0
    for idx_m, m in enumerate(movies, 1):
        m_kept = np.flatnonzero(kept_mask[m["first"]:m["first"] + m["frames"]])
        for start in range(0, len(m_kept), 4096):
            rows = m_kept[start:start + 4096]
            x, ids = load_movie_rows(m, rows)
            index.add_with_ids(x, ids)
            added += len(ids)
        if idx_m % 20 == 0 or idx_m == len(movies):
            note(f"added {idx_m:3d}/{len(movies)} movies, {added:,}/{total_kept_vecs:,} vectors")

    out_path = args.out_dir / TILE_LZ4_INDEX_NAME
    tmp_path = out_path.with_suffix(".tmp.faiss")
    faiss.write_index(index, str(tmp_path))
    os.replace(tmp_path, out_path)
    note(f"wrote {out_path} ({out_path.stat().st_size / 1e9:.2f} GB, {index.ntotal:,} vectors)")


if __name__ == "__main__":
    main()
