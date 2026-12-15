"""Convert two-file FP16 rcmindex embeddings (.npy + .global.npy) into
single-file INT8 arrays ([frames, 50, 128], scale=254.0 -> [-0.5, +0.5]).

Halves disk usage (146 GB -> ~73 GB), halves open file handles (1,688 -> 844),
and halves random NVMe seeks per candidate frame during exact re-scoring, with
~0.00087 mean cosine error on normalized RepVGG-A0 embeddings.

    .venv/bin/python -m rcmindex.quantize_embeddings \
        --src .local/rcmindex-runs-repvgg-a0-v1 \
        --dst .local/rcmindex-runs-repvgg-a0-v1-int8 \
        --catalog-in .local/faiss-repvgg-a0-v1-fs/catalog.json \
        --catalog-out .local/faiss-repvgg-a0-v1-fs-i8/catalog.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

INT8_SCALE = 254.0  # maps [-0.5, +0.5] -> [-127, +127]


def convert_movie(entry: dict, src_root: Path, dst_root: Path, scale: float) -> tuple[dict, int, int]:
    tiles_path = Path(entry["tiles"])
    whole_path = Path(entry["global"])
    rel = tiles_path.resolve().relative_to(src_root.resolve())
    out_path = (dst_root / rel).with_suffix(".all.i8.npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Copy small metadata files (.records.json, .json) alongside if present.
    for suffix in (".records.json", ".json"):
        meta = tiles_path.with_suffix(suffix)
        if meta.exists():
            dst_meta = (dst_root / rel).with_suffix(suffix)
            if not dst_meta.exists():
                shutil.copy2(meta, dst_meta)

    if not out_path.exists():
        tiles = np.load(tiles_path, mmap_mode="r")
        whole = np.load(whole_path, mmap_mode="r")
        n = len(tiles)
        if len(whole) != n:
            raise RuntimeError(f"Frame count mismatch for {entry['movie']}: {n} vs {len(whole)}")
        tmp_path = out_path.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.int8, shape=(n, 50, 128))
        chunk = 2048
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            t_f32 = np.asarray(tiles[start:end], dtype=np.float32)
            w_f32 = np.asarray(whole[start:end], dtype=np.float32)
            out[start:end, :49] = np.clip(np.rint(t_f32 * scale), -127, 127).astype(np.int8)
            out[start:end, 49] = np.clip(np.rint(w_f32 * scale), -127, 127).astype(np.int8)
        out.flush()
        del out
        os.replace(tmp_path, out_path)

    in_bytes = tiles_path.stat().st_size + whole_path.stat().st_size
    out_bytes = out_path.stat().st_size
    updated = {k: v for k, v in entry.items() if k not in ("tiles", "global")}
    updated["vectors"] = str(out_path)
    return updated, in_bytes, out_bytes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--catalog-in", type=Path, required=True)
    parser.add_argument("--catalog-out", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=INT8_SCALE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.monotonic()
    catalog = json.loads(args.catalog_in.read_text())
    movies = catalog["movies"]
    args.dst.mkdir(parents=True, exist_ok=True)
    args.catalog_out.parent.mkdir(parents=True, exist_ok=True)

    updated_movies = [None] * len(movies)
    tot_in = tot_out = done = 0

    def job(idx_entry):
        idx, entry = idx_entry
        return idx, convert_movie(entry, args.src, args.dst, args.scale)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, (entry_out, ib, ob) in pool.map(job, enumerate(movies)):
            updated_movies[idx] = entry_out
            tot_in += ib
            tot_out += ob
            done += 1
            if done % 50 == 0 or done == len(movies):
                dt = time.monotonic() - t0
                print(
                    f"[{dt:5.0f}s] {done:3d}/{len(movies)} movies | "
                    f"{tot_in / 1e9:.1f} GB -> {tot_out / 1e9:.1f} GB",
                    flush=True,
                )

    catalog["movies"] = updated_movies
    catalog["vector_scale"] = args.scale
    args.catalog_out.write_text(json.dumps(catalog))
    print(f"Wrote {args.catalog_out} ({args.catalog_out.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
