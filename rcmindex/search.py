"""Tile search: FAISS candidates, then exact re-scoring from the fp16 vectors.

A query is one image embedding or several (the crop plus its pieces). Each
is searched in the IVF-PQ index; the union of candidate frames is re-scored
exactly from the memory-mapped rcmindex arrays (best of the frame's 49 tiles
and whole-frame vector, per query image). A frame's score is the better of
the mean over all query images (crops match piece by piece) and the whole
query's score minus WHOLE_HANDICAP (uncropped screenshots match as a whole).
"""

from __future__ import annotations

import json
import operator
import os
import resource
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

from rcmindex import shots

# The index the site and benchmarks search; CURTAIN_FAISS_DIR picks another
# (build_faiss.py --out), e.g. one built from a new model's arrays.
FAISS_DIR = Path(os.environ.get("CURTAIN_FAISS_DIR", Path(__file__).resolve().parents[1] / ".local/faiss"))
EXCLUSIONS_FILE = Path(os.environ.get("CURTAIN_SOURCE_EXCLUSIONS", Path(__file__).with_name("excluded_sources.json")))
# On-disk copy of tiles4-global-ivf16384-pq32.faiss (rcmindex/ondisk_faiss.py):
# its inverted lists (~14 GB of PQ codes and ids) live in the .ivfdata file
# beside it and are memory-mapped, so they sit in the page cache, not the heap.
# Opened with IO_FLAG_READ_ONLY (the .ivfdata is mapped read-only either way);
# IO_FLAG_MMAP on this format segfaults on search with faiss 1.15.1.
INDEX_NAME = "tiles4-global-ivf16384-pq32.ondisk.faiss"
GLOBAL_INDEX_NAME = "global-lz4-ivf4096-pq32x4fs.faiss"
GLOBAL_BACKREFS_NAME = "global-lz4-backrefs.npz"
# On the 400-query benchmark, mean-only scoring found 52.5% of full frames and
# whole-only 13.2% of crops; max(whole - 0.1, mean) keeps 93.5% and 48.0%.
WHOLE_HANDICAP = 0.1
READ_THREADS = 8
# FAISS tiles per query image; their frames are re-scored exactly. 128 tiles
# often cover only a few frames (a frame has 50 vectors), so a shot whose
# frame differs in a small region (a turned head) can miss the cut. 512 reads
# ~4x the frames (~2,200 vs ~600): FAISS + re-scoring ~110 ms vs ~70 ms on
# this machine. rank_query.py shows where the right frame lands.
# Override with CURTAIN_CANDIDATES.
CANDIDATES = int(os.environ.get("CURTAIN_CANDIDATES", 512))
# FAISS's approximate (PQ) scores can drop the right frame while keeping one
# a few frames away in the same shot (2 fps), so the NEIGHBOUR_TOP best
# re-scored frames also bring in their frames within NEIGHBOURS either side.
# A Godfather shot whose frame differs only in the face: right frame at #2
# instead of not fetched; ~100 more frames to read, ~5 ms.
NEIGHBOUR_TOP = 50
NEIGHBOURS = 4
READERS = ThreadPoolExecutor(READ_THREADS)


def pieces(image: Image.Image) -> list[Image.Image]:
    """Four overlapping corner pieces of a query, each 60% of its width and height."""
    w, h = image.size
    pw, ph = int(w * 0.6), int(h * 0.6)
    return [image.crop((x, y, x + pw, y + ph)) for y in (0, h - ph) for x in (0, w - pw)]


# Letterbox bars: whole rows/columns at an edge that are uniformly black. A dark
# scene still has a highlight or noise somewhere along a full row; JPEG ringing
# next to the picture can lift a bar's last row, which then just stays.
BAR_MAX, BAR_STD = 28, 4.0
BAR_MIN = 0.02  # thinner than this (of the side) is a dark edge, not a bar


def trim_bars(image: Image.Image) -> Image.Image:
    """The query without black letterbox/pillarbox bars (unchanged if none, or
    if they would leave less than a quarter of a side, e.g. a black frame)."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)

    def bars(lines: np.ndarray) -> int:
        count = 0
        for line in lines:
            if line.max() > BAR_MAX or line.std() > BAR_STD:
                break
            count += 1
        return count if count >= BAR_MIN * len(lines) else 0
    h, w = gray.shape
    top, bottom, left, right = bars(gray), bars(gray[::-1]), bars(gray.T), bars(gray.T[::-1])
    if h - top - bottom < h / 4:
        top = bottom = 0
    if w - left - right < w / 4:
        left = right = 0
    return image.crop((left, top, w - right, h - bottom)) if top or bottom or left or right else image


# Index tiles cover frame-shaped regions (a quarter of each side) squashed to
# 192x192, so a sliver much taller or wider than a frame is searched as a strip
# of overlapping frame-shaped pieces rather than squashed whole.
FRAME_ASPECT = 16 / 9
MAX_STRIPS = 8


def strips(image: Image.Image) -> list[Image.Image] | None:
    """Frame-shaped pieces along a sliver at half-piece steps, or None if the
    image is roughly frame-shaped (then the corner pieces apply)."""
    w, h = image.size
    tall = w / h < FRAME_ASPECT / 2
    if not tall and w / h <= FRAME_ASPECT * 2:
        return None
    side, length = (w, h) if tall else (h, w)
    piece = side / FRAME_ASPECT if tall else side * FRAME_ASPECT
    count = min(MAX_STRIPS, max(2, int(np.ceil((length - piece) / (piece / 2))) + 1))
    starts = np.linspace(0, length - piece, count).round().astype(int)
    size = int(round(piece))
    return [image.crop((0, s, w, s + size)) if tall else image.crop((s, 0, s + size, h)) for s in starts]


def levels(image: Image.Image) -> Image.Image:
    """Each channel stretched so its 1st-99th percentile spans 0-255: auto
    levels, which also takes out a colour cast."""
    # 256-bin histogram + LUT matches np.percentile on uint8 pixels exactly
    # without converting the whole image to float32 or running quickselect.
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    n = rgb.width * rgb.height
    if n == 0:
        return rgb
    hist = rgb.histogram()
    t_lo, t_hi = 0.01 * (n - 1), 0.99 * (n - 1)
    lo_f, lo_c = int(t_lo), int(np.ceil(t_lo))
    hi_f, hi_c = int(t_hi), int(np.ceil(t_hi))
    w_lo, w_hi = t_lo - lo_f, t_hi - hi_f
    vals = np.arange(256, dtype=np.float32)
    lut: list[int] = []
    for c in range(3):
        cdf = np.cumsum(hist[c * 256 : (c + 1) * 256])
        v0 = float(np.searchsorted(cdf, lo_f + 1))
        v1 = float(np.searchsorted(cdf, lo_c + 1))
        low = v0 + w_lo * (v1 - v0)
        u0 = float(np.searchsorted(cdf, hi_f + 1))
        u1 = float(np.searchsorted(cdf, hi_c + 1))
        high = u0 + w_hi * (u1 - u0)
        mapped = np.clip((vals - low) / max(high - low, 1.0) * 255.0, 0.0, 255.0).astype(np.uint8)
        lut.extend(mapped.tolist())
    return rgb.point(lut)


def grid(image: Image.Image, n: int = 3, size: float = 0.45) -> list[Image.Image]:
    """An n x n grid of overlapping pieces, each `size` of the width and height."""
    w, h = image.size
    pw, ph = int(w * size), int(h * size)
    return [image.crop((x, y, x + pw, y + ph))
            for y in np.linspace(0, h - ph, n).astype(int) for x in np.linspace(0, w - pw, n).astype(int)]


# The levels reading (benchmark_ideas.py, 470 queries on 63 films): exact
# frame 348 -> 356 with the original model (colour-shifted 13 -> 19 of 40),
# but 401 -> 399 with colour-ft-v1, which already ignores grading. Turn it off
# (CURTAIN_COLOUR_READING=0) with a colour-robust model's index.
COLOUR_READING = os.environ.get("CURTAIN_COLOUR_READING", "1") != "0"


def fast_query_sets(image: Image.Image) -> list[list[Image.Image]]:
    """Minimal fast-pass readings: the upload + 4 overlapping corner pieces
    (plus trimmed bars only when letterboxing is detected)."""
    sets = [[image, *pieces(image)]]
    trimmed = trim_bars(image)
    if trimmed is not image:
        sets.append([trimmed, *pieces(trimmed)])
    return sets


def query_sets(image: Image.Image, colour: bool = COLOUR_READING, finer: bool = True) -> list[list[Image.Image]]:
    """Readings of one query, each a list of images to embed with the whole
    first: as uploaded with its corner pieces; then, only where they apply,
    with letterbox bars trimmed, and as a sliver's frame-shaped strips; then
    with auto levels (colour) and with a 3x3 grid of smaller pieces (finer;
    exact frame 348 -> 353 and 401 -> 406, mostly wide crops and subtitles).
    search() keeps each frame's best score over the readings, so a reading
    that does not apply (a dark scene's black edge trimmed, bars that are part
    of the indexed frame) cannot push the right frame down."""
    sets = [[image, *pieces(image)]]
    trimmed = trim_bars(image)
    if trimmed is not image:
        sets.append([trimmed, *pieces(trimmed)])
    for reading in [image] if trimmed is image else [image, trimmed]:
        if parts := strips(reading):
            sets.append([reading, *parts])
    if colour:
        balanced = levels(image)
        sets.append([balanced, *pieces(balanced)])
    if finer:
        sets.append([image, *grid(image)])
    return sets


class FrameNames(Sequence):
    """catalog.json "names" ("<collection>/<movie>/<frame>.jpg" in frame-id
    order), stored as one fixed-width bytes array of frame filenames plus the
    per-movie spans; 7M separate Python strings took about 1 GB."""

    def __init__(self, movies: list[dict], names: list[str]):
        self.movies = [m["movie"] for m in movies]
        self.firsts = np.array([m["first"] for m in movies], dtype=np.int64)
        files = []
        for m in movies:
            if m["first"] != len(files):
                raise RuntimeError("Catalog frame ids are not contiguous.")
            prefix = m["movie"] + "/"
            for name in names[m["first"]:m["first"] + m["frames"]]:
                if not name.startswith(prefix) or "/" in name[len(prefix):]:
                    raise RuntimeError(f"Invalid frame name {name}.")
                files.append(name[len(prefix):].encode())
        if len(files) != len(names):
            raise RuntimeError("Catalog names and movies disagree.")
        self.files = np.array(files, dtype=np.bytes_)  # sorted within each movie

    def __len__(self) -> int:
        return len(self.files)

    def row(self, index: int) -> int:
        row = operator.index(index)
        if row < 0:
            row += len(self.files)
        if not 0 <= row < len(self.files):
            raise IndexError("frame id out of range")
        return row

    def movie_of(self, index: int) -> int:
        """Position in catalog["movies"] of the movie holding this frame."""
        return int(np.searchsorted(self.firsts, self.row(index), side="right")) - 1

    def filename(self, index: int) -> str:
        return self.files[self.row(index)].decode()

    def find(self, start: int, count: int, filename: str) -> int | None:
        """Frame id of filename within the span [start, start + count), if present."""
        try:
            key = filename.encode()
        except UnicodeEncodeError:
            return None
        if not key or len(key) > self.files.itemsize or key.endswith(b"\0"):
            return None
        span = self.files[start:start + count]
        row = int(np.searchsorted(span, key))
        return start + row if row < len(span) and span[row] == key else None

    def __getitem__(self, index: int) -> str:
        return f"{self.movies[self.movie_of(index)]}/{self.filename(index)}"


def shot_ids(movies: list[dict]) -> np.ndarray:
    """Shot id of every frame id, ascending through the catalog (rcmindex.shots'
    maps); a film without a map has one shot per frame."""
    out = np.empty(sum(m["frames"] for m in movies), dtype=np.int32)
    next_id = 0
    for m in movies:
        shot = shots.load(m["movie"], m["frames"])
        if shot is None:
            shot = np.arange(m["frames"], dtype=np.int32)
        out[m["first"]:m["first"] + m["frames"]] = shot + next_id
        next_id += int(shot[-1]) + 1
    return out


def shot_span(engine: dict, frame: int) -> tuple[int, int]:
    """First and last frame id of the shot holding frame."""
    shot = engine["shot"]
    return (int(np.searchsorted(shot, shot[frame], side="left")),
            int(np.searchsorted(shot, shot[frame], side="right")) - 1)


def by_shot(engine: dict, ranked: list[tuple]) -> list[tuple]:
    """ranked (entries whose first item is a frame id), keeping only the first of each shot."""
    seen = set()
    out = []
    for entry in ranked:
        shot = int(engine["shot"][entry[0]])
        if shot not in seen:
            seen.add(shot)
            out.append(entry)
    return out


def load(directory: Path = FAISS_DIR, nprobe: int = 64) -> dict:
    catalog = json.loads((directory / "catalog.json").read_text())
    movies = catalog["movies"]
    # Each movie maps two .npy files (tiles + whole); raise soft FD limit so
    # large catalogs (800+ movies) do not fail with EMFILE under default 1024.
    has_merged = bool(movies) and "vectors" in movies[0]
    need_fds = len(movies) * (1 if has_merged else 2) + 512
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < need_fds and (hard == resource.RLIM_INFINITY or hard > soft):
        target = need_fds if hard == resource.RLIM_INFINITY else min(hard, need_fds)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except ValueError:
            pass
    index_name = catalog.get("index", INDEX_NAME)
    index_path = directory / index_name
    if not index_path.exists():
        index_path = directory / INDEX_NAME
    # OnDiskInvertedLists (.ondisk.faiss) must be opened with IO_FLAG_READ_ONLY
    # (IO_FLAG_MMAP segfaults on it in faiss 1.15.1); single-file FastScan
    # (.faiss) indexes support IO_FLAG_MMAP natively (or full RAM if CURTAIN_FAISS_MMAP=0).
    if index_path.name.endswith(".ondisk.faiss"):
        io_flags = faiss.IO_FLAG_READ_ONLY
    elif os.environ.get("CURTAIN_FAISS_MMAP", "1") != "0":
        io_flags = faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY
    else:
        io_flags = 0
    index = faiss.read_index(str(index_path), io_flags)
    faiss.extract_index_ivf(index).nprobe = nprobe
    names = FrameNames(movies, catalog.pop("names"))
    excluded = json.loads(EXCLUSIONS_FILE.read_text())
    if not isinstance(excluded, dict) or not all(isinstance(k, str) and isinstance(v, str) for k,v in excluded.items()):
        raise ValueError('Source exclusions must map collection/movie names to reasons')
    vector_scale = float(catalog.get("vector_scale", 1.0))
    if has_merged:
        vectors = [np.load(m["vectors"], mmap_mode="r") for m in movies]
        vector_dtype = vectors[0].dtype
        tiles = whole = None
    else:
        vectors = None
        tiles = [np.load(m["tiles"], mmap_mode="r") for m in movies]
        whole = [np.load(m["global"], mmap_mode="r") for m in movies]
        vector_dtype = tiles[0].dtype if tiles else np.dtype(np.float16)
    global_index = None
    global_backrefs = None
    g_path = directory / GLOBAL_INDEX_NAME
    if g_path.is_file():
        # ~134 MB: load straight into RAM for sub-millisecond Pass-0 searches.
        global_index = faiss.read_index(str(g_path))
        faiss.extract_index_ivf(global_index).nprobe = 32
        br_path = directory / GLOBAL_BACKREFS_NAME
        if br_path.is_file():
            br = np.load(br_path)
            global_backrefs = (br["rep_ids"], br["offsets"], br["members"])
    return {
        "excluded_sources": excluded,
        "active_movies": np.array([m['movie'] not in excluded for m in movies], dtype=bool),
        "shot": shot_ids(movies),
        "index": index,
        "tile_lz4": bool(catalog.get("tile_lz4", False)),
        "global_index": global_index,
        "global_backrefs": global_backrefs,
        "names": names,
        "movies": movies,
        "stride": catalog["id_stride"],
        "firsts": np.array([m["first"] for m in movies]),
        "ends": np.array([m["first"] + m["frames"] for m in movies]),
        "vectors": vectors,
        "vector_scale": vector_scale,
        "vector_dtype": vector_dtype,
        "tiles": tiles,
        "whole": whole,
    }


def global_backrefs(engine: dict, frame: int) -> list[int]:
    """Frames deduplicated onto `frame` in the LZ4 global index, if any."""
    br = engine.get("global_backrefs")
    if br is None:
        return []
    rep_ids, offsets, members = br
    pos = int(np.searchsorted(rep_ids, frame))
    if pos < len(rep_ids) and int(rep_ids[pos]) == frame:
        return [int(f) for f in members[offsets[pos]:offsets[pos + 1]]]
    return []


def search_global(engine: dict, query: np.ndarray, candidates: int = 24,
                  top: int = 10, nprobe: int = 32) -> list[tuple[int, float]]:
    """Ultra-fast (~0.11 ms FAISS) Pass-0 whole-frame search over the LZ4
    global-only index, followed by exact rescoring of the top `candidates` frames."""
    g_index = engine.get("global_index")
    if g_index is None:
        return []
    q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
    params = faiss.SearchParametersIVF(nprobe=nprobe)
    _, ids = g_index.search(q, candidates, params=params)
    frames = active_frames(engine, np.unique(ids[ids >= 0]))
    if len(frames) == 0:
        return []
    # Exact-rescore only the ~24 frames (~150 KB total) using their full tile+global vectors.
    sc = rescore(engine, [q], frames)[0]
    order = np.argsort(-sc)[:top]
    return [(int(frames[i]), float(sc[i])) for i in order]


def active_frames(engine: dict, frames: np.ndarray) -> np.ndarray:
    """Keep stable stored frame IDs while excluding audited bad source spans."""
    active = engine.get('active_movies')
    if active is None:
        return frames
    movie = np.searchsorted(engine['firsts'], frames, side='right') - 1
    return frames[active[movie]]


def frame_active(engine: dict, index: int) -> bool:
    return bool(len(active_frames(engine, np.array([index], dtype=np.int64))))


def _frame_vectors_into(engine: dict, frames: np.ndarray, dtype: np.dtype) -> np.ndarray:
    movie = np.searchsorted(engine["firsts"], frames, side="right") - 1
    rows = frames - engine["firsts"][movie]
    out = np.empty((len(frames), 50, 128), dtype=dtype)
    merged = engine.get("vectors")

    def read(chunk: np.ndarray) -> None:
        for m in np.unique(movie[chunk]):
            pick = chunk[movie[chunk] == m]  # rows ascending: sorted reads from the mmap
            if merged is not None:
                out[pick] = merged[m][rows[pick]]
            else:
                out[pick, :49] = engine["tiles"][m][rows[pick]]
                out[pick, 49] = engine["whole"][m][rows[pick]]
    list(READERS.map(read, np.array_split(np.lexsort((rows, movie)), READ_THREADS)))
    return out


def frame_vectors(engine: dict, frames: np.ndarray) -> np.ndarray:
    """[len(frames), 50, 128] float32: 49 tiles then the whole frame.

    The arrays don't fit in RAM, so most rows are page faults on the NVMe;
    READERS threads fault in parallel (4x faster than one at a time)."""
    out = _frame_vectors_into(engine, frames, np.float32)
    scale = engine.get("vector_scale", 1.0)
    if scale != 1.0:
        out *= np.float32(1.0 / scale)
    return out


_RESCORE_CHUNK = 128  # 128 frames * 50 * 128 * 4 B = 3.2 MiB -> stays L3-resident


def scores(vectors: np.ndarray, queries: np.ndarray | list[np.ndarray], scale: float = 1.0) -> np.ndarray:
    """Exact score of each frame's [50, 128] vectors (int8, fp16, or fp32) for
    queries (the whole image first), or [readings, frames] for a list of readings.
    Scores in L3-cache-sized chunks using PyTorch's F16C/MKL path when present."""
    readings = queries if isinstance(queries, list) else [queries]
    views = np.ascontiguousarray(np.concatenate(readings), dtype=np.float32)
    if scale != 1.0:
        views = views * np.float32(1.0 / scale)
    n_frames = len(vectors)
    n_views = len(views)
    best = np.empty((n_frames, n_views), dtype=np.float32)

    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and n_frames > 0:
        if torch.cuda.is_available() and n_frames >= 256:
            # GPU FP16 Tensor Core rescoring (~5x faster than CPU for large candidate sets).
            with torch.inference_mode():
                vt_gpu = torch.from_numpy(views.T).to(device="cuda", dtype=torch.float16).contiguous()
                gpu_chunk = 4096
                for start in range(0, n_frames, gpu_chunk):
                    end = min(start + gpu_chunk, n_frames)
                    src = torch.from_numpy(np.ascontiguousarray(vectors[start:end]))
                    v_gpu = src.to(device="cuda", dtype=torch.float16, non_blocking=True)
                    best[start:end] = (
                        (v_gpu.reshape(-1, 128) @ vt_gpu)
                        .reshape(end - start, 50, n_views)
                        .amax(dim=1)
                        .float()
                        .cpu()
                        .numpy()
                    )
        else:
            vt = torch.from_numpy(views.T).contiguous()
            for start in range(0, n_frames, _RESCORE_CHUNK):
                end = min(start + _RESCORE_CHUNK, n_frames)
                chunk = torch.from_numpy(np.ascontiguousarray(vectors[start:end])).float()
                best[start:end] = (chunk.reshape(-1, 128) @ vt).reshape(end - start, 50, n_views).max(dim=1).values.numpy()
    elif n_frames > 0:
        vt = np.ascontiguousarray(views.T)
        for start in range(0, n_frames, _RESCORE_CHUNK):
            end = min(start + _RESCORE_CHUNK, n_frames)
            chunk = np.asarray(vectors[start:end], dtype=np.float32)
            best[start:end] = (chunk.reshape(-1, 128) @ vt).reshape(end - start, 50, n_views).max(axis=1)

    bounds = np.cumsum([0, *map(len, readings)])
    out = np.stack([np.maximum(best[:, a] - WHOLE_HANDICAP, best[:, a:b].mean(axis=1))
                    for a, b in zip(bounds, bounds[1:])])
    return out if isinstance(queries, list) else out[0]


def rescore(engine: dict, queries: np.ndarray | list[np.ndarray], frames: np.ndarray) -> np.ndarray:
    """Exact score of each frame id for queries (the whole image first).
    Reads native dtype (int8 or fp16) directly from mmap and widens to fp32
    per L3-resident chunk inside scores()."""
    dtype = engine.get("vector_dtype", np.float16)
    scale = engine.get("vector_scale", 1.0)
    return scores(_frame_vectors_into(engine, frames, dtype), queries, scale=scale)


def neighbours(engine: dict, frames: np.ndarray, reach: int = NEIGHBOURS) -> np.ndarray:
    """Frame ids within reach of each frame, in the same movie."""
    movie = np.searchsorted(engine["firsts"], frames, side="right") - 1
    near = [np.clip(frames + d, engine["firsts"][movie], engine["ends"][movie] - 1)
            for d in range(-reach, reach + 1)]
    return active_frames(engine, np.unique(np.concatenate(near)))


def candidate_frames(engine: dict, queries: np.ndarray | list[np.ndarray],
                     count: int = CANDIDATES, nprobe: int | None = None,
                     neighbour_top: int = NEIGHBOUR_TOP,
                     max_rescore: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(frame ids, exact scores): the frames of the count FAISS tiles per
    query image, plus the neighbours of the best neighbour_top of them. Given
    several readings of a query (query_sets), every candidate is scored for
    every reading and keeps its best score; the neighbours are those of each
    reading's best. The readings share most candidates, so each frame's
    vectors are read once (~2x faster than a search per reading, 4 readings)."""
    readings = queries if isinstance(queries, list) else [queries]
    readings = [np.ascontiguousarray(q, dtype=np.float32) for q in readings]
    # Deduplicate identical query vectors across readings (e.g. the whole image
    # shared by the 4-piece, 3x3 grid, and strip readings) before FAISS lookup.
    all_q = np.concatenate(readings)
    seen_q: set[bytes] = set()
    unique_rows = []
    for row in all_q:
        key = row.tobytes()
        if key not in seen_q:
            seen_q.add(key)
            unique_rows.append(row)
    unique_q = np.ascontiguousarray(unique_rows, dtype=np.float32)
    if nprobe is not None:
        params = faiss.SearchParametersIVF(nprobe=nprobe)
        dists, ids = engine["index"].search(unique_q, count, params=params)
    else:
        dists, ids = engine["index"].search(unique_q, count)
    valid = ids >= 0
    raw_frames = ids[valid] // engine["stride"]
    if max_rescore is not None and len(raw_frames) > 0:
        uniq_f, inv = np.unique(raw_frames, return_inverse=True)
        active = engine.get("active_movies")
        if active is not None:
            movie = np.searchsorted(engine["firsts"], uniq_f, side="right") - 1
            keep_mask = active[movie]
        else:
            keep_mask = np.ones(len(uniq_f), dtype=bool)
        if int(keep_mask.sum()) > max_rescore:
            # Rank candidate frames by summed positive PQ score across views
            # (rewards frames hit by multiple query pieces) before NVMe reads.
            pq_scores = np.zeros(len(uniq_f), dtype=np.float32)
            np.add.at(pq_scores, inv, np.maximum(dists[valid], 0.0))
            pq_scores[~keep_mask] = -1.0
            top_idx = np.argpartition(-pq_scores, max_rescore)[:max_rescore]
            frames = np.sort(uniq_f[top_idx])
        else:
            frames = uniq_f[keep_mask]
    else:
        frames = active_frames(engine, np.unique(raw_frames))
    if len(frames) == 0:
        return frames, np.empty(0, dtype=np.float32)

    each = rescore(engine, readings, frames)  # [readings, frames]
    if neighbour_top <= 0:
        return frames, each.max(axis=0)
    best = np.unique(frames[np.argsort(-each, axis=1)[:, :neighbour_top]])
    extra_parts = [neighbours(engine, best)]
    if engine.get("tile_lz4") and engine.get("global_backrefs") is not None:
        # Expand LZ4 back-references for the top-scored representatives so
        # unconfirmed crops can still rank deduplicated frames accurately.
        top_reps = np.unique(frames[np.argsort(-each, axis=1)[:, :min(20, neighbour_top)]])
        br_frames = [f for rep in top_reps for f in global_backrefs(engine, int(rep))]
        if br_frames:
            extra_parts.append(active_frames(engine, np.array(br_frames, dtype=np.int64)))
    extra = np.setdiff1d(np.unique(np.concatenate(extra_parts)), frames)
    if len(extra) == 0:
        return frames, each.max(axis=0)
    return (np.concatenate([frames, extra]),
            np.concatenate([each.max(axis=0), rescore(engine, readings, extra).max(axis=0)]))


def search(engine: dict, queries: np.ndarray | list[np.ndarray], candidates: int = CANDIDATES,
           top: int = 5, nprobe: int | None = None,
           neighbour_top: int = NEIGHBOUR_TOP,
           max_rescore: int | None = None) -> list[tuple[int, float]]:
    """queries: [q, 128] unit vectors for one search, the whole query image
    first, then its pieces; or a list of those, one per reading (query_sets).
    Returns [(frame id, score)] best first."""
    if not isinstance(queries, list):
        queries = np.ascontiguousarray(queries, dtype=np.float32)
    frames, score = candidate_frames(engine, queries, candidates, nprobe=nprobe,
                                     neighbour_top=neighbour_top, max_rescore=max_rescore)
    order = np.argsort(-score)[:top]
    return [(int(frames[i]), float(score[i])) for i in order]
