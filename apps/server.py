from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
import operator
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from collections.abc import Iterator, Sequence

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, request, send_file, stream_with_context, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

from curtain_ml.model import CurtainEncoder
from curtain_ml.training import reference_transform
from curtain_ml.retrieval import normalize_rows
from curtain_ml.provenance import LABELS, EXPLANATION, category, load_split, movie_key
from rcmindex import align
from rcmindex import search as tile_search
from rcmindex.film_aliases import canonical
from rcmindex.data_paths import ORIGINAL_DIRS, WEBP


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_ROOT = PROJECT_ROOT / ".local"
# The query encoder; it must be the model whose arrays built CURTAIN_FAISS_DIR.
DEFAULT_CHECKPOINT = Path(os.environ.get("CURTAIN_CHECKPOINT",
                                         LOCAL_ROOT / "trained_models/combined-rocm-50k-v1/best.pt"))
# Frame folders per index collection, and the older per-frame records that
# carry timestamps.
FRAME_ROOTS = ORIGINAL_DIRS
SMALL_FRAMES = WEBP  # <collection>/<movie>/<frame>.webp
TIMESTAMP_RECORDS = {
    "full-curtain": LOCAL_ROOT / "trained_indexes/l4-50k-crop-v1",
    "l4-50k-lbfive": LOCAL_ROOT / "trained_indexes/l4-50k-lbfive-crop-v1",
}
# Below this, the best match is shown with a low-confidence note. On the crop
# benchmark it flags ~45% of wrong-movie answers and ~11% of right ones.
WEAK_SCORE = 0.70
# Shown on the page: the aligned candidates (confirmed first), then the rest
# in search order. On the 63-film benchmark the right frame is in the top 20
# more often than first, so a near miss is still a scroll away.
RESULTS = 20
# The best frames are checked with SIFT alignment and the confirmed ones moved
# to the front (validation suite: exact frame 62 -> 76 of 110 with 10). The
# first ALIGN_FIRST go at once; only if none is confirmed are the rest of the
# top ALIGN_CANDIDATES checked, so a found frame costs what it did (~170-230 ms
# for 10) and a miss ~450 ms more (~670 ms for 40; SIFT is ~50 ms per uncached
# frame, align.frame_features caches them).
# Override with CURTAIN_ALIGN_CANDIDATES.
ALIGN_FAST = int(os.environ.get("CURTAIN_ALIGN_FAST", 2))
ALIGN_FIRST = 10
ALIGN_CANDIDATES = int(os.environ.get("CURTAIN_ALIGN_CANDIDATES", 40))
# Fast-first query cascade: try the 5-view base reading with smaller nprobe/candidates
# first; if SIFT confirms a frame, refine and return immediately (~2-3x faster).
# Otherwise fall back to all readings + full FAISS + top-40 SIFT + DINOv2 scene search.
FAST_CASCADE = os.environ.get("CURTAIN_FAST_CASCADE", "1") != "0"
PASS0_ENABLED = os.environ.get("CURTAIN_PASS0", "1") != "0"
FAST_NPROBE = int(os.environ.get("CURTAIN_FAST_NPROBE", 16))
FAST_CANDIDATES = int(os.environ.get("CURTAIN_FAST_CANDIDATES", 96))
FAST_NEIGHBOUR_TOP = int(os.environ.get("CURTAIN_FAST_NEIGHBOUR_TOP", 0))
FAST_MAX_RESCORE = int(os.environ.get("CURTAIN_FAST_MAX_RESCORE", 64))
FAST_STRONG_POINTS = 30
ORB_FAST = os.environ.get("CURTAIN_ORB_FAST", "1") != "0"
ORB_STRONG_POINTS = 30
ORB_SMART_REFINE_POINTS = 200
_NORM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_NORM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
# Scene search (rcmindex/scene_search.py): after the confirmed matches, the
# films with the most similar scene, for screenshots of moments we don't have
# (stills, other angles). Off unless CURTAIN_SCENE_INDEX names an index folder;
# CURTAIN_SCENE_MODEL is "pretrained" or a scene.pt checkpoint.
SCENE_INDEX = os.environ.get("CURTAIN_SCENE_INDEX")
SCENE_MODEL = os.environ.get("CURTAIN_SCENE_MODEL", "pretrained")
FACE_INDEX = os.environ.get("CURTAIN_FACE_INDEX")
WEAK_POINTS = 30  # with_scenes: a confirmed match under this may be a shared set
# Search by shot (the page's toggle): the best SHOT_FRAMES frames, one per
# shot (rcmindex.shots), so the results are ALIGN_CANDIDATES different shots
# instead of runs of neighbouring frames. On The Godfather Part II (200
# queries, no tight crops) the right shot came first in 191 vs the exact frame
# in 162, and was among the top 5 shots in all 200.
SHOT_FRAMES = 400
BACKBONE_LABELS = {
    "resnet18": "ResNet-18",
    "repvgg_a0": "RepVGG-A0",
    "repvgg_a1": "RepVGG-A1",
}
align_pool = ThreadPoolExecutor(os.cpu_count() or 8)
search_lock = threading.Lock()
BENCHMARK_ROOT = LOCAL_ROOT / "benchmarks"
BENCHMARK_SUITE = BENCHMARK_ROOT / "validation-v1"
BENCHMARK_RESULTS = BENCHMARK_ROOT / "results"
BENCHMARK_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class FrameRecords(Sequence):
    """Per-frame records, built on demand from compact arrays instead of 7M
    stored dicts: {"movie", "source", "filename", "frame_number",
    "timestamp_seconds"} for each frame id."""

    def __init__(self, names: tile_search.FrameNames, entries: list[tuple[str, str]],
                 timestamps: np.ndarray, other_timestamps: dict[int, object]):
        self.names = names              # frame filenames and movie spans
        self.entries = entries          # (movie id, source) per catalog movie
        self.timestamps = timestamps    # float64 seconds, NaN where unknown
        self.other_timestamps = other_timestamps  # rare values a float can't hold

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict:
        row = self.names.row(index)
        movie, source = self.entries[self.names.movie_of(row)]
        filename = self.names.filename(row)
        seconds = self.timestamps[row]
        if row in self.other_timestamps:
            timestamp = self.other_timestamps[row]
        else:
            timestamp = None if math.isnan(seconds) else float(seconds)
        return {
            "movie": movie,
            "source": source,
            "filename": filename,
            "frame_number": int(Path(filename).stem.rsplit("_", 1)[1]),
            "timestamp_seconds": timestamp,
        }


class TrainedSearchEngine:
    def __init__(self, checkpoint: Path):
        # Load the model, the FAISS tile index and per-frame records.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = CurtainEncoder.from_checkpoint(checkpoint, self.device).fuse_for_inference()
        self.backbone_label = BACKBONE_LABELS.get(self.model.backbone_name, self.model.backbone_name)
        self.ort_session = None
        self.ort_input_name = None
        onnx_path = checkpoint.with_name("query.onnx")
        if self.device.type == "cpu" and onnx_path.is_file() and os.environ.get("CURTAIN_USE_ORT", "1") != "0":
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                # Physical cores avoid AVX2 L1/L2 hyperthread contention (~2x faster than logical threads).
                so.intra_op_num_threads = max(1, (os.cpu_count() or 8) // 2)
                so.inter_op_num_threads = 1
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.ort_session = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
                self.ort_input_name = self.ort_session.get_inputs()[0].name
            except Exception:
                self.ort_session = None
        self.transform = reference_transform(self.model.image_size)
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        split = load_split(checkpoint, checkpoint_hash, PROJECT_ROOT)
        self.search_index = tile_search.load()

        self.movies = []
        self.movie_lookup = {}
        self.source_dirs = {}
        self.source_spans = {}
        known = {}
        names = self.search_index["names"]  # compact "<collection>/<movie>/<frame>.jpg" by frame id
        entries = []
        frame_timestamps = np.full(len(names), np.nan)
        other_timestamps = {}
        for entry in self.search_index["movies"]:
            collection, name = entry["movie"].split("/")
            if Path(name).name != name or collection not in FRAME_ROOTS:
                raise RuntimeError(f"Invalid movie entry {entry['movie']}.")
            start, count = entry["first"], entry["frames"]
            source = entry["movie"]
            self.source_dirs[source] = (FRAME_ROOTS[collection].resolve(), name)
            self.source_spans[source] = (start, count)
            timestamps = {}
            old = TIMESTAMP_RECORDS[collection] / name / "records.json"
            if old.exists():
                timestamps = {r["filename"]: r["timestamp_seconds"] for r in json.loads(old.read_text())}

            film = canonical(name)  # rcmindex/film_aliases.json: duplicates list as one film
            key = movie_key(film)
            movie = known.get(key)
            if movie is None:
                title, separator, year = film.rpartition("_")
                if not separator or not year.isdigit():
                    title, year = film, ""
                status = category(film, split)
                movie = {
                    "id": film,
                    "title": title.replace("_", " "),
                    "year": int(year) if year else None,
                    "frames": 0,
                    "spans": [],
                    "training_status": status,
                    "training_label": LABELS[status],
                }
                known[key] = movie
                self.movies.append(movie)
            self.movie_lookup[name] = movie
            self.movie_lookup.setdefault(film, movie)
            movie["spans"].append((start, count))
            movie["frames"] += count
            entries.append((movie["id"], source))
            if timestamps:
                for row in range(start, start + count):
                    seconds = timestamps.get(names.filename(row))
                    if type(seconds) is float and not math.isnan(seconds):
                        frame_timestamps[row] = seconds
                    elif seconds is not None:
                        other_timestamps[row] = seconds
        self.records = FrameRecords(names, entries, frame_timestamps, other_timestamps)
        if not self.records:
            raise RuntimeError("No frames loaded.")
        self.vectors = self.search_index["index"].ntotal
        active_spans = {(entry['first'], entry['frames']) for entry, active in
                        zip(self.search_index['movies'], self.search_index['active_movies']) if active}
        for movie in self.movies:
            movie['spans'] = [span for span in movie['spans'] if span in active_spans]
            movie['frames'] = sum(count for _, count in movie['spans'])
            movie['active'] = bool(movie['spans'])
        self.movies = [movie for movie in self.movies if movie['active']]
        self.searchable_frames = sum(movie['frames'] for movie in self.movies)
        self.catalog = [dict(movie, active=True) for movie in self.movies]
        self.scene = None
        if SCENE_INDEX:
            from rcmindex.scene_search import SceneSearch
            self.scene = SceneSearch(
                Path(SCENE_INDEX),
                SCENE_MODEL,
                face_index=Path(FACE_INDEX) if FACE_INDEX else None,
            )
            # Scene films by folder name, searchable sources only (not excluded_sources.json).
            self.film_source = {entry["movie"].split("/", 1)[1]: entry["movie"] for entry, active in
                                zip(self.search_index["movies"], self.search_index["active_movies"]) if active}

    def public_result(self, index: int, score: float,
                      alignment: tuple[int, list[float] | None, tuple[int, int]] | None = None,
                      query_size: tuple[int, int] | None = None, shots: bool = False,
                      scene: bool = False, movie_confident: bool = False) -> dict:
        # Convert an internal matrix row into the JSON shown by the web UI.
        record = dict(self.records[index])
        if alignment:
            points, matrix, (width, height) = alignment
            # matrix maps uploaded-image pixels to frame pixels (CSS matrix order).
            record.update(points=points, confirmed=points >= align.VERIFIED_POINTS, matrix=matrix,
                          frame_width=width, frame_height=height)
            if matrix and query_size:
                # Where the upload sits: its corners in frame pixels.
                a, b, c, d, e, f = matrix
                qw, qh = query_size
                record["box"] = [[a * x + c * y + e, b * x + d * y + f]
                                 for x, y in ((0, 0), (qw, 0), (qw, qh), (0, qh))]
        movie = self.movie_lookup[record["movie"]]
        record.update(index=index, score=score, title=movie["title"], year=movie["year"],
                      training_status=movie['training_status'], training_label=movie['training_label'],
                      image=url_for("frame_image", index=index, w=640),
                      thumbnail=url_for("frame_image", index=index, w=320),
                      full_image=url_for("frame_image", index=index))
        if scene:  # a frame of the same scene, not this exact moment
            record["match"] = "scene"
        if movie_confident:
            record["movie_confident"] = True
        if shots:
            first, last = tile_search.shot_span(self.search_index, index)
            record.update(shot_start_seconds=self.records[first]["timestamp_seconds"],
                          shot_end_seconds=self.records[last]["timestamp_seconds"],
                          shot_frames=last - first + 1)
        return record

    def search_stream(self, data: bytes, shots: bool = False) -> Iterator[dict]:
        # Yield decode, embedding, search, and final-result events for one query.
        started = time.perf_counter()
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        decoded = time.perf_counter()
        yield {"type": "stage", "stage": "decoded", "elapsed_ms": (decoded - started) * 1000}

        embed_cache: dict[int, np.ndarray] = {}
        align_cache: dict[int, tuple] = {}

        if FAST_CASCADE:
            # Keep all 8 physical cores free during ONNX Runtime embedding.
            gray = np.asarray(image.convert("L"))
            orb_cache: dict[int, tuple] = {}
            orb_q: align.Features | None = None
            query: align.Features | None = None
            embed_s = search_s = align_s = 0.0
            confirmed_fast = False
            cascade_mode = "full"
            fast_sets: list[list[Image.Image]] | None = None
            fast_readings: list[np.ndarray] | None = None

            # Pass 0: ultra-fast 1-view whole-image check (~6 ms embed + ~0.11 ms global FAISS).
            # Uses the tiny 134 MB LZ4 global-only index when available (falls back to
            # tile index otherwise); catches ~60-65% of queries without touching the 14.6 GB index.
            if PASS0_ENABLED and ORB_FAST and not shots:
                t_e0 = time.perf_counter()
                p0_readings = self.embed_sets([[image]], embed_cache)
                embed_s += time.perf_counter() - t_e0

                t_s0 = time.perf_counter()
                used_global = self.search_index.get("global_index") is not None
                if used_global:
                    found0 = tile_search.search_global(self.search_index, p0_readings[0][0],
                                                       candidates=24, top=10, nprobe=32)
                else:
                    found0 = tile_search.search(self.search_index, p0_readings, candidates=64,
                                                top=10, nprobe=FAST_NPROBE,
                                                neighbour_top=0, max_rescore=48)
                search_s += time.perf_counter() - t_s0

                t_a0 = time.perf_counter()
                if found0:
                    orb_q = align.orb_features(gray)
                    orb_top = min(ALIGN_FAST, len(found0))
                    orb_aligns = self._locate_batch(orb_q, [idx for idx, _ in found0[:orb_top]], orb_cache, orb=True)
                    if any(a[0] >= ORB_STRONG_POINTS for a in orb_aligns):
                        order = align.rerank(found0[:len(orb_aligns)], orb_aligns)
                        order += range(len(orb_aligns), len(found0))
                        ranked = self.refine(
                            orb_q,
                            [(*found0[i], orb_aligns[i] if i < len(orb_aligns) else None) for i in order],
                            p0_readings,
                            cache=orb_cache,
                            orb=True,
                            expand_backrefs=used_global,
                        )
                        ranked = ranked[:RESULTS]
                        confirmed_fast = True
                        cascade_mode = "pass0-global" if used_global else "pass0-orb"
                align_s += time.perf_counter() - t_a0

            # Pass 1: 5-view fast pass (reuses `image` embedding from Pass 0).
            if not confirmed_fast:
                t_e1 = time.perf_counter()
                fast_sets = tile_search.fast_query_sets(image)
                fast_readings = self.embed_sets(fast_sets, embed_cache)
                embed_s += time.perf_counter() - t_e1
                yield {
                    "type": "stage",
                    "stage": "embedded",
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "embedding_ms": embed_s * 1000,
                    "model": self.backbone_label,
                }

                t_s1 = time.perf_counter()
                if shots:
                    found = tile_search.search(self.search_index, fast_readings, candidates=FAST_CANDIDATES,
                                               top=SHOT_FRAMES, nprobe=FAST_NPROBE,
                                               neighbour_top=FAST_NEIGHBOUR_TOP, max_rescore=FAST_MAX_RESCORE)
                    found = tile_search.by_shot(self.search_index, found)[:ALIGN_CANDIDATES]
                else:
                    found = tile_search.search(self.search_index, fast_readings, candidates=FAST_CANDIDATES,
                                               top=ALIGN_CANDIDATES, nprobe=FAST_NPROBE,
                                               neighbour_top=FAST_NEIGHBOUR_TOP, max_rescore=FAST_MAX_RESCORE)
                search_s += time.perf_counter() - t_s1

                t_a1 = time.perf_counter()
                if ORB_FAST and found:
                    if orb_q is None:
                        orb_q = align.orb_features(gray)
                    orb_top = min(ALIGN_FAST, len(found))
                    orb_aligns = self._locate_batch(orb_q, [idx for idx, _ in found[:orb_top]], orb_cache, orb=True)
                    if any(a[0] >= ORB_STRONG_POINTS for a in orb_aligns):
                        order = align.rerank(found[:len(orb_aligns)], orb_aligns)
                        order += range(len(orb_aligns), len(found))
                        ranked = self.refine(
                            orb_q,
                            [(*found[i], orb_aligns[i] if i < len(orb_aligns) else None) for i in order],
                            fast_readings,
                            cache=orb_cache,
                            orb=True,
                            expand_backrefs=bool(self.search_index.get("tile_lz4")),
                        )
                        if shots:
                            ranked = tile_search.by_shot(self.search_index, ranked)
                        ranked = ranked[:RESULTS]
                        confirmed_fast = True
                        cascade_mode = "fast-orb"

                if not confirmed_fast:
                    query = align.features(gray)
                    alignments = self.align_candidates(query, found, cache=align_cache, stop_at_first=True)
                    confirmed_fast = any(a[0] >= FAST_STRONG_POINTS for a in alignments)
                    if confirmed_fast:
                        order = align.rerank(found[:len(alignments)], alignments)
                        order += range(len(alignments), len(found))
                        ranked = self.refine(
                            query,
                            [(*found[i], alignments[i] if i < len(alignments) else None) for i in order],
                            fast_readings,
                            cache=align_cache,
                            expand_backrefs=bool(self.search_index.get("tile_lz4")),
                        )
                        if shots:
                            ranked = tile_search.by_shot(self.search_index, ranked)
                        ranked = ranked[:RESULTS]
                        cascade_mode = "fast-sift"
                align_s += time.perf_counter() - t_a1
            else:
                yield {
                    "type": "stage",
                    "stage": "embedded",
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "embedding_ms": embed_s * 1000,
                    "model": self.backbone_label,
                }

            if not confirmed_fast:
                # Pass 2: full readings + full FAISS + top-40 SIFT + scene search,
                # reusing embeddings and SIFT alignments already computed in Pass 0/1.
                t_e2 = time.perf_counter()
                extra_sets: list[list[Image.Image]] = []
                trimmed = fast_sets[1][0] if len(fast_sets) > 1 else image
                for r in ([image] if trimmed is image else [image, trimmed]):
                    if parts := tile_search.strips(r):
                        extra_sets.append([r, *parts])
                if tile_search.COLOUR_READING:
                    balanced = tile_search.levels(image)
                    extra_sets.append([balanced, *tile_search.pieces(balanced)])
                extra_sets.append([image, *tile_search.grid(image)])
                readings = fast_readings + self.embed_sets(extra_sets, embed_cache)
                embed_s += time.perf_counter() - t_e2

                t_s2 = time.perf_counter()
                if shots:
                    found = tile_search.search(self.search_index, readings, top=SHOT_FRAMES)
                    found = tile_search.by_shot(self.search_index, found)[:ALIGN_CANDIDATES]
                else:
                    found = tile_search.search(self.search_index, readings, top=ALIGN_CANDIDATES)
                search_s += time.perf_counter() - t_s2

                t_a2 = time.perf_counter()
                if query is None:
                    query = align.features(gray)
                alignments = self.align_candidates(query, found, cache=align_cache)
                order = align.rerank(found[:len(alignments)], alignments)
                order += range(len(alignments), len(found))
                ranked = self.refine(
                    query,
                    [(*found[i], alignments[i] if i < len(alignments) else None) for i in order],
                    readings,
                    cache=align_cache,
                    expand_backrefs=bool(self.search_index.get("tile_lz4")),
                )
                if shots:
                    ranked = tile_search.by_shot(self.search_index, ranked)
                if self.scene is not None:
                    ranked = self.with_scenes(image, ranked)
                ranked = ranked[:RESULTS]
                align_s += time.perf_counter() - t_a2

            finished = time.perf_counter()
            yield {
                "type": "progress",
                "stage": "searching",
                "processed": self.vectors,
                "total": self.vectors,
                "percent": 100.0,
                "retrieval_ms": search_s * 1000,
                "frames_per_second": len(self.records) / max(search_s, 1e-6),
            }
            results = [
                self.public_result(*entry[:3], image.size, shots=shots,
                                   scene=len(entry) > 3,
                                   movie_confident=len(entry) > 4 and bool(entry[4]))
                for entry in ranked
            ]
            top = results[0] if results else None
            movie_conf = bool(top and top.get("movie_confident"))
            yield {
                "type": "result",
                "result": top,
                "results": results,
                "movie_confident": movie_conf,
                "weak": not top or (not top.get("confirmed") and not movie_conf and top["score"] < WEAK_SCORE),
                "timings": {
                    "decode_ms": (decoded - started) * 1000,
                    "embedding_ms": embed_s * 1000,
                    "comparison_ms": search_s * 1000,
                    "alignment_ms": align_s * 1000,
                    "server_total_ms": (finished - started) * 1000,
                    "cascade": cascade_mode,
                },
            }
            return

        readings = self.embed_query(image)
        embedded = time.perf_counter()
        yield {
            "type": "stage",
            "stage": "embedded",
            "elapsed_ms": (embedded - started) * 1000,
            "embedding_ms": (embedded - decoded) * 1000,
            "model": self.backbone_label,
        }

        ranked, searched = self.rank(image, readings, shots)
        finished = time.perf_counter()
        yield {
            "type": "progress",
            "stage": "searching",
            "processed": self.vectors,
            "total": self.vectors,
            "percent": 100.0,
            "retrieval_ms": (searched - embedded) * 1000,
            "frames_per_second": len(self.records) / (searched - embedded),
        }
        results = [
            self.public_result(*entry[:3], image.size, shots=shots,
                               scene=len(entry) > 3,
                               movie_confident=len(entry) > 4 and bool(entry[4]))
            for entry in ranked
        ]
        top = results[0] if results else None
        movie_conf = bool(top and top.get("movie_confident"))
        yield {
            "type": "result",
            "result": top,
            "results": results,
            "movie_confident": movie_conf,
            # Confirmed by alignment, confident movie match, or a high similarity score.
            "weak": not top or (not top.get("confirmed") and not movie_conf and top["score"] < WEAK_SCORE),
            "timings": {
                "decode_ms": (decoded - started) * 1000,
                "embedding_ms": (embedded - decoded) * 1000,
                "comparison_ms": (searched - embedded) * 1000,
                "alignment_ms": (finished - searched) * 1000,
                "server_total_ms": (finished - started) * 1000,
            },
        }

    def embed_sets(self, sets: list[list[Image.Image]], cache: dict[int, np.ndarray] | None = None) -> list[np.ndarray]:
        views = [view for reading in sets for view in reading]
        unique: dict[int, Image.Image] = {}
        for view in views:
            vid = id(view)
            if (cache is None or vid not in cache) and vid not in unique:
                unique[vid] = view
        if unique:
            if self.ort_session is not None:
                size = self.model.image_size
                arr = np.empty((len(unique), 3, size, size), dtype=np.float32)
                for i, view in enumerate(unique.values()):
                    a = np.asarray(view)
                    interp = cv2.INTER_AREA if (a.shape[0] > size or a.shape[1] > size) else cv2.INTER_LINEAR
                    arr[i] = cv2.resize(a, (size, size), interpolation=interp).transpose(2, 0, 1)
                arr *= (1.0 / 255.0)
                arr -= _NORM_MEAN
                arr /= _NORM_STD
                if len(arr) > 8:
                    raw_np = np.concatenate([
                        self.ort_session.run(None, {self.ort_input_name: arr[i:i + 8]})[0]
                        for i in range(0, len(arr), 8)
                    ], axis=0)
                else:
                    raw_np = self.ort_session.run(None, {self.ort_input_name: arr})[0]
                embedded = normalize_rows(raw_np)
            else:
                tensor = torch.stack([self.transform(view) for view in unique.values()])
                tensor = tensor.to(self.device, memory_format=torch.channels_last)
                with torch.inference_mode():
                    # On CPU, large view batches (e.g. 19 views -> 43 MiB conv1 output)
                    # spill L3 cache and trigger tens of thousands of mmap page faults.
                    # Micro-batching by 8 keeps intermediate activations L3-resident.
                    if self.device.type == "cpu" and len(tensor) > 8:
                        raw = torch.cat([self.model(tensor[i:i + 8]) for i in range(0, len(tensor), 8)], dim=0)
                    elif self.device.type == "cuda":
                        with torch.autocast("cuda", dtype=torch.float16):
                            raw = self.model(tensor)
                    else:
                        raw = self.model(tensor)
                    embedded = normalize_rows(raw.float().cpu().numpy())
            if cache is None:
                cache = {}
            for key, vec in zip(unique, embedded):
                cache[key] = vec
        queries = np.stack([cache[id(view)] for view in views])
        bounds = np.cumsum([0, *map(len, sets)])
        return [queries[start:end] for start, end in zip(bounds, bounds[1:])]

    def embed_query(self, image: Image.Image) -> list[np.ndarray]:
        # The whole query plus four overlapping pieces (a crop that covers only
        # part of a frame still matches that frame's tiles piece by piece), and
        # where they apply the query with letterbox bars trimmed and a sliver as
        # frame-shaped strips, then with auto levels and with a 3x3 grid of
        # pieces; each is one reading, embedded in one batch.
        return self.embed_sets(tile_search.query_sets(image))

    def rank(self, image: Image.Image, readings: list[np.ndarray], shots: bool = False,
             query: align.Features | None = None) -> tuple[list[tuple], float]:
        # The results, best first, as (frame, score, alignment or None), and
        # when the FAISS search (before alignment) finished.
        if shots:
            found = tile_search.search(self.search_index, readings, top=SHOT_FRAMES)
            found = tile_search.by_shot(self.search_index, found)[:ALIGN_CANDIDATES]
        else:
            found = tile_search.search(self.search_index, readings, top=ALIGN_CANDIDATES)
        searched = time.perf_counter()

        if query is None:
            query = align.features(np.asarray(image.convert("L")))
        alignments = self.align_candidates(query, found)
        order = align.rerank(found[:len(alignments)], alignments)
        order += range(len(alignments), len(found))
        ranked = self.refine(query, [(*found[i], alignments[i] if i < len(alignments) else None) for i in order],
                             readings)
        if shots:  # refine may bring in a neighbour from a shot already listed
            ranked = tile_search.by_shot(self.search_index, ranked)
        if self.scene is not None:
            ranked = self.with_scenes(image, ranked)
        return ranked[:RESULTS], searched

    def with_scenes(self, image: Image.Image, ranked: list[tuple]) -> list[tuple]:
        # Confirmed frame matches stay first (and skip running DINOv2 on CPU,
        # saving ~700 ms). When SIFT couldn't confirm a frame (e.g. production
        # stills or other angles), append DINOv2 scene matches—putting them
        # first only when the frame matcher itself has low confidence.
        confirmed = [e for e in ranked if e[2] and e[2][0] >= align.VERIFIED_POINTS]
        if confirmed:
            return ranked
        def scene_frame_path(film: str, frame_file: str) -> Path | None:
            src = self.film_source.get(film)
            if not src:
                return None
            p = SMALL_FRAMES / src / frame_file
            return p if p.exists() else None

        scenes = [
            s for s in self.scene.search(image, top=RESULTS + 5, frame_path_fn=scene_frame_path)
            if s[0] in self.film_source
        ]
        out, shown = [], set()

        def add_scene(film: str, score: float, frame_file: str, confident: bool = False) -> None:
            if canonical(film) in shown:
                return
            index = self.frame_index(f"{self.film_source[film]}/{Path(frame_file).stem}.jpg")
            if index is not None:
                out.append((index, score, None, "scene", confident))
                shown.add(canonical(film))

        top_scene_score = getattr(self.scene, "last_top_rank_score", scenes[0][1] if scenes else 0.0)
        scene_movie_conf = bool(getattr(self.scene, "last_movie_confident", False))
        strong = [
            e for e in ranked
            if e[1] >= 0.80
            or (e[1] >= WEAK_SCORE and e[2] and e[2][0] >= 6)
            or (e[1] >= WEAK_SCORE and top_scene_score < 0.55)
        ]
        for e in strong:
            out.append(e)
            shown.add(canonical(self.records[e[0]]["movie"]))
        for idx_s, s in enumerate(scenes):
            add_scene(*s, confident=(idx_s == 0 and not strong and scene_movie_conf))
        return out + [e for e in ranked if e not in strong and canonical(self.records[e[0]]["movie"]) not in shown]

    def locate(self, query: align.Features, index: int) -> tuple:
        # Where the upload sits in a frame: (agreeing points, matrix or None, frame size).
        path = self.frame_path(index)
        if path is None:
            return 0, None, (0, 0)
        frame = align.frame_features(path)
        return (*align.align(query, frame), frame.size)

    def locate_orb(self, query: align.Features, index: int) -> tuple:
        path = self.frame_path(index)
        if path is None:
            return 0, None, (0, 0)
        frame = align.orb_frame_features(path)
        return (*align.orb_align(query, frame), frame.size)

    def _locate_batch(self, query: align.Features, indices: list[int],
                      cache: dict[int, tuple] | None = None, orb: bool = False) -> list[tuple]:
        fn = self.locate_orb if orb else self.locate
        if cache is None:
            return list(align_pool.map(partial(fn, query), indices))
        missing = [idx for idx in indices if idx not in cache]
        if missing:
            for idx, res in zip(missing, align_pool.map(partial(fn, query), missing)):
                cache[idx] = res
        return [cache[idx] for idx in indices]

    def align_candidates(self, query: align.Features, found: list[tuple[int, float]],
                         first: int = ALIGN_FIRST, cache: dict[int, tuple] | None = None,
                         stop_at_first: bool = False) -> list[tuple]:
        # Tiered SIFT alignment: check the top ALIGN_FAST candidates first; if
        # any is a strong match (>= FAST_STRONG_POINTS), skip the rest. Otherwise
        # check up to `first`, and (unless stop_at_first) fall back to all `found`.
        fast = min(ALIGN_FAST, first, len(found))
        alignments = self._locate_batch(query, [index for index, _ in found[:fast]], cache)
        if any(a[0] >= FAST_STRONG_POINTS for a in alignments):
            return alignments
        if first > fast and len(found) > fast:
            alignments += self._locate_batch(query, [index for index, _ in found[fast:first]], cache)
        if not stop_at_first and not any(a[0] >= align.VERIFIED_POINTS for a in alignments):
            alignments += self._locate_batch(query, [index for index, _ in found[first:]], cache)
        return alignments

    def refine(self, query: align.Features, ranked: list[tuple], readings: list[np.ndarray],
               cache: dict[int, tuple] | None = None, orb: bool = False,
               expand_backrefs: bool = False) -> list[tuple]:
        # ranked: (frame, score, alignment or None), best first. A confirmed
        # first frame is the right shot, but at 2 fps its neighbours look
        # nearly the same: hill-climb from `first`, plus check any LZ4 global
        # back-references (shot-reverse-shot duplicates) when coming from Pass-0.
        if not ranked or not ranked[0][2] or ranked[0][2][0] < align.VERIFIED_POINTS:
            return ranked
        first = ranked[0][0]
        known = {entry[0]: entry for entry in ranked}
        near_set = set(int(f) for f in tile_search.neighbours(self.search_index, np.array([first])))
        extra_br = tile_search.global_backrefs(self.search_index, first) if expand_backrefs else []
        if extra_br:
            near_set.update(extra_br)

        def ensure(frames: list[int]) -> None:
            todo = [f for f in frames if f in near_set and (f not in known or known[f][2] is None)]
            if not todo:
                return
            new = [f for f in todo if f not in known]
            scores = {}
            if new:
                best_scores = tile_search.rescore(self.search_index, readings, np.array(new)).max(axis=0)
                scores = dict(zip(new, best_scores.tolist()))
            for f, alignment in zip(todo, self._locate_batch(query, todo, cache, orb=orb)):
                known[f] = (f, known[f][1] if f in known else scores[f], alignment)

        # Hill-climb from `first`: for high-confidence ORB hits (>= 200 pts)
        # check just +/-1 first (2 frames); otherwise check +/-1 and +/-2 in
        # one 4-frame parallel wave, then step outward only if an outer frame wins.
        best = first
        if orb and known[first][2][0] >= ORB_SMART_REFINE_POINTS:
            wave = [first - 1, first + 1]
            outer_lo, outer_hi = first - 1, first + 1
        else:
            wave = [first - 2, first - 1, first + 1, first + 2]
            outer_lo, outer_hi = first - 2, first + 2
        # Score ALL LZ4 backrefs (~0.3 ms contiguous INT8 read in the same movie)
        # so we pick the top-4 highest-cosine distant candidates even if the exact
        # frame sits 30-50 frames later in a long dialogue/reverse-shot cluster!
        distant_all = [f for f in extra_br if abs(f - first) > 2]
        distant_br: list[int] = []
        if distant_all:
            br_scores = tile_search.rescore(self.search_index, readings, np.array(distant_all)).max(axis=0)
            top_k = np.argsort(-br_scores)[:4]
            distant_br = [distant_all[int(i)] for i in top_k]
            for f, sc in zip(distant_all, br_scores.tolist()):
                if f not in known:
                    known[f] = (f, sc, None)
        ensure(wave + distant_br)
        checked = {first} | (set(wave + distant_br) & near_set)
        for f in wave + distant_br:
            if f in known and known[f][2][0] > known[best][2][0]:
                best = f
        step = -1 if best == outer_lo else (1 if best == outer_hi else 0)
        while step != 0:
            nxt = best + step
            if nxt not in near_set or nxt in checked:
                break
            ensure([nxt])
            checked.add(nxt)
            if known[nxt][2][0] > known[best][2][0]:
                best = nxt
            else:
                break
        # If a distant backref beat `first`, hill-climb +/-1, +/-2 around it too!
        if best in distant_br:
            br_near = [int(f) for f in tile_search.neighbours(self.search_index, np.array([best]), reach=2)]
            near_set.update(br_near)
            ensure(br_near)
            for f in br_near:
                if f in known and known[f][2][0] > known[best][2][0]:
                    best = f
        return [known[best]] + [entry for entry in ranked if entry[0] != best]

    def frame_index(self, name: str) -> int | None:
        # Row of "<collection>/<movie>/<frame>.jpg"; each span is sorted by filename.
        source, _, filename = name.rpartition("/")
        if source not in self.source_spans:
            return None
        start, count = self.source_spans[source]
        index = self.search_index["names"].find(start, count, filename)
        return index if index is not None and tile_search.frame_active(self.search_index, index) else None

    def frame_path(self, index: int) -> Path | None:
        # Resolve a safe local source path for an indexed frame row.
        if not 0 <= index < len(self.records):
            return None
        if not tile_search.frame_active(self.search_index, index):
            return None
        record = self.records[index]
        root, folder = self.source_dirs[record.get('source', record['movie'])]
        movie_dir = (root / folder).resolve()
        candidate = (movie_dir / record["filename"]).resolve()
        if movie_dir.parent != root or candidate.parent != movie_dir:
            return None
        if candidate.is_file():
            return candidate
        # Original pruned: its 640 px WebP copy in .local/data/frames/webp/.
        small = SMALL_FRAMES / record.get("source", record["movie"]) / (Path(record["filename"]).stem + ".webp")
        return small if small.is_file() else None


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
engine: TrainedSearchEngine


@app.after_request
def security_headers(response):
    # Add conservative headers to every response from the site.
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' blob: data:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    return response


def page(title: str, body: str, main_class: str = "") -> Response:
    # Wrap a server-rendered page in the shared header and stylesheet.
    return Response(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{html.escape(title)}</title><link rel="stylesheet" href="/static/site.css"></head>'
        f'<body><main class="page {main_class}"><header class="site-head"><p class="brand"><a href="/">Curtain Lab</a></p>'
        '<nav class="nav"><a href="/">Search</a><a href="/movies">Movies</a><a href="/gallery">Test images</a>'
        '<a href="/benchmarks">Benchmarks</a><a href="/training-history">Training history</a></nav></header>'
        f'<h1>{html.escape(title)}</h1>{body}</main></body></html>',
        mimetype="text/html",
    )


@app.get("/")
def home():
    # Serve the single-page search interface.
    return send_file(PROJECT_ROOT / "apps/templates/index.html")


@app.get("/api/health")
def health():
    # Return a lightweight readiness and index-size check.
    return jsonify(status="ready", movies=len(engine.movies), frames=engine.searchable_frames,
                   vectors=engine.vectors, model=f"Curtain {engine.backbone_label} · combined tiles")


@app.get("/api/movies")
def movies():
    # Return searchable movie metadata for the gallery UI.
    return jsonify(movies=[dict(id=m["id"], title=m["title"], year=m["year"],
                               training_status=m['training_status'], training_label=m['training_label'],
                               frames=m["frames"], gallery=url_for("gallery", movie=m["id"]))
                           for m in engine.movies])


@app.get("/movies")
def movies_page():
    # Render a browsable list of all searchable movies.
    sorted_movies = sorted(engine.movies, key=lambda m: (m["title"].casefold(), m["year"] or 0))
    status_options = '<option value="all">All statuses</option>' + "".join(
        f'<option value="{html.escape(status, quote=True)}">{html.escape(label)}</option>'
        for status, label in LABELS.items()
        if any(m["training_status"] == status for m in sorted_movies)
    )
    rows = []
    for m in sorted_movies:
        year = str(m["year"]) if m["year"] is not None else "—"
        year_val = str(m["year"] or 0)
        gallery_href = url_for("gallery", movie=m["id"])
        search_text = f"{m['title']} {m['year'] or ''} {m['training_label']}".casefold()
        rows.append(
            f'<tr data-title="{html.escape(m["title"].casefold(), quote=True)}" '
            f'data-year="{year_val}" data-frames="{m["frames"]}" '
            f'data-status="{html.escape(m["training_status"], quote=True)}" '
            f'data-search="{html.escape(search_text, quote=True)}">'
            f'<td><a href="{gallery_href}">{html.escape(m["title"])}</a></td>'
            f'<td>{html.escape(year)}</td>'
            f'<td>{m["frames"]:,}</td>'
            f'<td>{html.escape(m["training_label"])}</td>'
            f'</tr>'
        )
    controls = (
        '<div class="movies-controls">'
        '<input id="movie-filter" type="search" placeholder="Filter movies by title or year…" aria-label="Filter movies">'
        f'<select id="movie-status" aria-label="Filter by training status">{status_options}</select>'
        '<select id="movie-sort" aria-label="Sort movies">'
        '<option value="title-asc">Title (A–Z)</option>'
        '<option value="title-desc">Title (Z–A)</option>'
        '<option value="year-desc">Year (newest)</option>'
        '<option value="year-asc">Year (oldest)</option>'
        '<option value="frames-desc">Most frames</option>'
        '</select>'
        '</div>'
    )
    script = """
<script>
(() => {
  const filter = document.querySelector("#movie-filter");
  const status = document.querySelector("#movie-status");
  const sort = document.querySelector("#movie-sort");
  const tbody = document.querySelector("#movies-tbody");
  const count = document.querySelector("#movies-count");
  const empty = document.querySelector("#movies-empty");
  const rows = [...tbody.querySelectorAll("tr")];
  const total = rows.length;
  function update() {
    const q = filter.value.trim().toLowerCase();
    const st = status.value;
    const mode = sort.value;
    const visible = rows.filter(r => {
      const okStatus = st === "all" || r.dataset.status === st;
      const okQuery = !q || r.dataset.search.includes(q);
      r.hidden = !(okStatus && okQuery);
      return !r.hidden;
    });
    visible.sort((a, b) => {
      if (mode === "title-asc") return a.dataset.title.localeCompare(b.dataset.title);
      if (mode === "title-desc") return b.dataset.title.localeCompare(a.dataset.title);
      if (mode === "year-desc") return (Number(b.dataset.year) - Number(a.dataset.year)) || a.dataset.title.localeCompare(b.dataset.title);
      if (mode === "year-asc") return (Number(a.dataset.year) - Number(b.dataset.year)) || a.dataset.title.localeCompare(b.dataset.title);
      if (mode === "frames-desc") return (Number(b.dataset.frames) - Number(a.dataset.frames)) || a.dataset.title.localeCompare(b.dataset.title);
      return 0;
    });
    for (const r of visible) tbody.append(r);
    count.textContent = visible.length === total
      ? `${total.toLocaleString()} searchable movies`
      : `Showing ${visible.length.toLocaleString()} of ${total.toLocaleString()} searchable movies`;
    empty.hidden = visible.length > 0;
  }
  filter.addEventListener("input", update);
  status.addEventListener("change", update);
  sort.addEventListener("change", update);
})();
</script>
"""
    return page(
        f"Movies ({len(sorted_movies)})",
        f'<p class="muted"><span id="movies-count">{len(sorted_movies):,} searchable movies</span> · '
        f'{engine.searchable_frames:,} indexed frames. Click any movie to view sample frames, '
        'or see <a href="/training-history">training history</a> for split details.</p>'
        f'{controls}'
        '<table class="movies-table"><thead><tr><th>Title</th><th>Year</th><th>Frames</th><th>Status</th></tr></thead>'
        f'<tbody id="movies-tbody">{"".join(rows)}</tbody></table>'
        '<p id="movies-empty" class="muted" hidden>No movies match that filter.</p>'
        + script,
    )


@app.get('/training-history')
def movie_catalog():
    # Render the training/validation/unseen movie catalog as HTML.
    sections = []
    for status, label in LABELS.items():
        rows = sorted((m for m in engine.catalog if m['training_status'] == status), key=lambda m:m['title'].casefold())
        items = []
        for m in rows:
            title = html.escape(f"{m['title']} ({m['year']})")
            if m['active']:
                title = f'<a href="{url_for("gallery", movie=m["id"])}">{title}</a> — searchable now'
            else:
                title += ' — indexed separately; not searchable on this site yet'
            items.append(f'<li>{title}</li>')
        sections.append(f'<h2>{html.escape(label)} ({len(rows)})</h2><ul>{"".join(items)}</ul>')
    return page('Movie training history',
        f'<p>Labels refer to the active combined tile model.</p><p class="muted">{html.escape(EXPLANATION)}</p>'
        '<p class="muted">Unseen does not mean unindexed: indexing does not train the model. '
        'Only movies marked searchable now can return matches on this site.</p>'
        + ''.join(sections))


@app.post("/api/search-stream")
def search_stream():
    # Accept an image upload and stream newline-delimited search progress.
    data = request.get_data()
    if not data:
        return jsonify(error="Choose, drop, or paste an image first."), 400
    shots = request.args.get("shots") == "1"

    @stream_with_context
    def generate():
        # Keep the Flask request context while forwarding engine events.
        # Serialize heavy searches so PyTorch/FAISS threads don't contend,
        # while static pages and frame thumbnails serve concurrently.
        try:
            with search_lock:
                for event in engine.search_stream(data, shots):
                    yield json.dumps(event, separators=(",", ":")) + "\n"
        except Image.DecompressionBombError:
            # Pillow refuses images over 2 x MAX_IMAGE_PIXELS (~179 MP) to protect memory.
            yield json.dumps({"type": "error", "error": "That image has too many pixels to search "
                              f"(the limit is about {2 * Image.MAX_IMAGE_PIXELS // 1_000_000} megapixels). "
                              "Please upload a smaller copy or a screenshot."}) + "\n"
        except (UnidentifiedImageError, OSError, ValueError):
            yield json.dumps({"type": "error", "error": "That file is not a readable image."}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


THUMBNAIL_WIDTHS = {320, 640}


@lru_cache(maxsize=4096)
def image_size(path: Path) -> tuple[int, int]:
    # Pixel size from the file header, without decoding the image.
    with Image.open(path) as image:
        return image.size


MISSING_FRAME = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 720"><rect width="1280" height="720" fill="#d9d9d9"/>'
    '<text x="640" y="370" font-family="sans-serif" font-size="44" fill="#555" text-anchor="middle">'
    'Frame image not stored on this server</text></svg>'
)


@lru_cache(maxsize=512)
def thumbnail(path: Path, width: int) -> bytes:
    # Downscaled JPEG of a frame for result cards; recent ones stay in memory.
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > width:
            image = image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


@app.get("/frame/<int:index>")
def frame_image(index: int):
    # Serve one validated source frame by its internal index row; ?w=320|640
    # returns a smaller copy.
    if not 0 <= index < len(engine.records) or not tile_search.frame_active(engine.search_index, index):
        return jsonify(error="Frame not found."), 404
    path = engine.frame_path(index)
    if path is None:
        if not 0 <= index < len(engine.records):
            return jsonify(error="Frame not found."), 404
        # Indexed, but neither the original nor its WebP copy is on disk.
        return Response(MISSING_FRAME, mimetype="image/svg+xml")
    width = request.args.get("w", type=int)
    if width is None:
        return send_file(path, conditional=True, max_age=0)
    if width not in THUMBNAIL_WIDTHS:
        return jsonify(error="Unsupported width."), 400
    return Response(thumbnail(path, width), mimetype="image/jpeg")


@app.get("/gallery")
def gallery():
    # Render sample frames with movie and provenance filters.
    selected = request.args.get("movie")
    group = request.args.get("group", "all")
    groups = {"all": "All movies", "training": "Training movies", "validation": "Validation movies",
              "unseen": "Unseen by training/validation"}
    if group not in groups:
        return jsonify(error="Unknown image group."), 400
    if selected and (selected not in engine.movie_lookup or not engine.movie_lookup[selected]['active']):
        return jsonify(error="Movie not found."), 404
    movie_list = [engine.movie_lookup[selected]] if selected else engine.movies
    if group != "all":
        movie_list = [movie for movie in movie_list if movie['training_status'] == group]
    options = ''.join(f'<option value="{key}"{" selected" if key == group else ""}>{label}</option>'
                      for key, label in groups.items())
    filters = ('<form action="/gallery" method="get"><label for="image-group">Show images from: </label>'
               f'<select id="image-group" name="group">{options}</select> '
               '<button type="submit">Apply</button></form>'
               '<p class="muted small">Groups refer to the movie’s training history, not whether each individual frame was used.</p>')
    indices = []
    for movie in movie_list:
        count = min(16 if selected else 2, movie["frames"])
        for position in np.linspace(0, movie['frames'] - 1, count + 2, dtype=int)[1:-1]:
            spans = movie.get('spans')
            if spans is None:
                spans = [(movie['start'], movie['frames'])]
            for start, length in spans:
                if position < length:
                    indices.append(start + position)
                    break
                position -= length
    def _fmt_clock(seconds: object) -> str:
        if not isinstance(seconds, (int, float)) or math.isnan(seconds):
            return ""
        value = round(seconds)
        return f"{value // 3600:02d}:{(value % 3600) // 60:02d}:{value % 60:02d}"

    figure_parts = []
    for index in indices:
        idx = int(index)
        rec = engine.records[idx]
        movie = engine.movie_lookup[rec["movie"]]
        title_text = movie["title"]
        year_text = str(movie["year"]) if movie["year"] is not None else ""
        status_text = movie["training_label"]
        time_text = _fmt_clock(rec["timestamp_seconds"])
        full_url = url_for("frame_image", index=idx)
        thumb_url = url_for("frame_image", index=idx, w=320)
        movie_url = url_for("gallery", movie=movie["id"])
        figure_parts.append(
            f'<figure tabindex="0" role="button" '
            f'data-full="{html.escape(full_url, quote=True)}" '
            f'data-title="{html.escape(title_text, quote=True)}" '
            f'data-year="{html.escape(year_text, quote=True)}" '
            f'data-status="{html.escape(status_text, quote=True)}" '
            f'data-frame="{rec["frame_number"]}" '
            f'data-file="{html.escape(rec["filename"], quote=True)}" '
            f'data-time="{html.escape(time_text, quote=True)}" '
            f'data-movie-url="{html.escape(movie_url, quote=True)}">'
            f'<img src="{thumb_url}" loading="lazy" width="320" '
            f'alt="{html.escape(title_text, quote=True)} frame {rec["frame_number"]}">'
            f'<figcaption>{html.escape(title_text)} '
            f'[{html.escape(status_text)}] '
            f'— {html.escape(rec["filename"])}</figcaption></figure>'
        )
    figures = "".join(figure_parts)
    is_single_movie = "true" if selected else "false"
    viewer_script = f"""
<script>
(() => {{
  const grid = document.querySelector("#gallery-grid");
  const preview = document.querySelector("#gallery-preview");
  const previewImg = document.querySelector("#gallery-preview-img");
  const previewCaption = document.querySelector("#gallery-preview-caption");
  const prevBtn = document.querySelector("#gallery-prev");
  const nextBtn = document.querySelector("#gallery-next");
  const openFull = document.querySelector("#gallery-open-full");
  const moreMovie = document.querySelector("#gallery-more-movie");
  const singleMovie = {is_single_movie};
  const cards = [...grid.querySelectorAll("figure")];
  if (!cards.length) return;
  let current = -1;

  function select(idx, scrollCard = false) {{
    if (idx < 0 || idx >= cards.length) return;
    if (current >= 0) cards[current].removeAttribute("aria-current");
    current = idx;
    const card = cards[idx];
    card.setAttribute("aria-current", "true");
    if (scrollCard) card.scrollIntoView({{ block: "nearest" }});
    const d = card.dataset;
    previewImg.src = d.full;
    previewImg.alt = `${{d.title}} frame ${{d.frame}}`;
    const parts = [
      d.year ? `${{d.title}} (${{d.year}})` : d.title,
      d.status,
      d.time || null,
      `frame ${{d.frame}}`,
      d.file,
      `${{idx + 1}} / ${{cards.length}}`,
    ].filter(Boolean);
    previewCaption.textContent = parts.join(" · ");
    openFull.href = d.full;
    if (!singleMovie) {{
      moreMovie.href = d.movieUrl;
      moreMovie.textContent = `More from ${{d.title}}`;
      moreMovie.hidden = false;
    }}
    prevBtn.disabled = idx === 0;
    nextBtn.disabled = idx === cards.length - 1;
    preview.hidden = false;
  }}

  cards.forEach((card, idx) => {{
    card.addEventListener("click", () => select(idx));
    card.addEventListener("keydown", event => {{
      if (event.key === "Enter" || event.key === " ") {{
        event.preventDefault();
        select(idx);
      }}
    }});
  }});
  prevBtn.addEventListener("click", () => select(current - 1, true));
  nextBtn.addEventListener("click", () => select(current + 1, true));
  document.addEventListener("keydown", event => {{
    const tag = document.activeElement && document.activeElement.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (event.key === "ArrowLeft" && current > 0) {{
      event.preventDefault();
      select(current - 1, true);
    }} else if (event.key === "ArrowRight" && current < cards.length - 1) {{
      event.preventDefault();
      select(current + 1, true);
    }}
  }});

  select(0);
}})();
</script>
"""
    preview_pane = (
        '<aside class="gallery-preview" id="gallery-preview" hidden>'
        '<div class="gallery-stage"><img id="gallery-preview-img" alt="Selected frame"></div>'
        '<p id="gallery-preview-caption"></p>'
        '<div class="gallery-preview-actions">'
        '<button type="button" id="gallery-prev">← Previous</button>'
        '<button type="button" id="gallery-next">Next →</button>'
        '<a id="gallery-open-full" href="#" target="_blank" rel="noopener">Open full size ↗</a>'
        '<a id="gallery-more-movie" href="#" hidden>More from this movie</a>'
        '</div>'
        '</aside>'
    )
    body_grid = (
        '<p>No images in this group.</p>'
        if not indices
        else f'<div class="gallery-layout"><div class="gallery-grid" id="gallery-grid">{figures}</div>{preview_pane}</div>{viewer_script}'
    )
    return page(
        "Test gallery",
        f'<p class="muted">{html.escape(EXPLANATION)}</p>'
        "<p>Examples from the indexed movies. Click any image to preview it on the right, or save/copy it to test on the search page.</p>"
        f'{filters}<p class="muted small">{len(movie_list)} movies · {len(indices)} sample images</p>'
        + body_grid,
        "gallery",
    )


def _load_benchmark_runs() -> list[tuple[Path, dict, Path]]:
    # Return valid validation-suite runs sorted oldest -> newest: (json_path, report, suite_dir).
    bench_root = BENCHMARK_ROOT.resolve()
    valid: list[tuple[Path, dict, Path]] = []
    for path in sorted(BENCHMARK_RESULTS.glob("*.json")):
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(report, dict):
            continue
        suite_str = report.get("suite")
        systems = report.get("systems")
        if not isinstance(suite_str, str) or not isinstance(systems, dict) or not systems:
            continue
        if not all(isinstance(s, dict) and isinstance(s.get("rows"), list) and s["rows"] and "label" in s
                   for s in systems.values()):
            continue
        suite_dir = Path(suite_str).resolve()
        if suite_dir.parent != bench_root or not (suite_dir / "manifest.json").is_file():
            continue
        valid.append((path, report, suite_dir))
    return valid


@app.get("/benchmarks")
def benchmarks():
    # Render a validation-suite run: totals per query type, then every query
    # image beside each system's top match.
    runs = _load_benchmark_runs()
    if not runs:
        return page("Benchmarks", "<p>No benchmark runs yet.</p>")
    selected_run = request.args.get("run")
    chosen = next((item for item in runs if item[0].stem == selected_run), None) if selected_run else None
    if chosen is None:
        # Prefer the latest validation-v1 run; fall back to the latest valid run.
        chosen = next((item for item in reversed(runs) if item[2] == BENCHMARK_SUITE.resolve()), runs[-1])
    run_path, report, suite_dir = chosen
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    targets = {q["image"]: q["target"] for q in manifest["queries"]}
    systems = report["systems"]
    keys = list(systems)
    rows_by_image = {k: {r["image"]: r for r in systems[k]["rows"]} for k in keys}
    types = list(dict.fromkeys(row["type"] for row in systems[keys[0]]["rows"]))
    marks = [("exact", "✓ exact frame"), ("moment", "≈ same moment (±1 s)"),
             ("movie", "~ right movie only"), (None, "✗ wrong movie")]

    def verdict(row: dict) -> str:
        return next(label for key, label in marks if key is None or row.get(key))

    def frame_figure(name: str, caption: str, query: Path | None = None, matrix: list[float] | None = None) -> str:
        index = engine.frame_index(name)
        parts = name.split("/")
        movie = (parts[1] if len(parts) > 1 else name).replace("_", " ")
        frame = Path(name).stem.rsplit("_", 1)[-1].lstrip("0") or "0"
        if index is None:
            return f"<figure><p>(frame not in the index)</p><figcaption>{html.escape(caption)}</figcaption></figure>"
        box = ""
        frame_file = engine.frame_path(index)
        if matrix and query is not None and query.is_file() and frame_file is not None:
            # Outline where the query sits: its corners mapped into frame pixels.
            fw, fh = image_size(frame_file)
            qw, qh = image_size(query)
            a, b, c, d, e, f = matrix
            points = " ".join(f"{a * x + c * y + e:.1f},{b * x + d * y + f:.1f}"
                              for x, y in ((0, 0), (qw, 0), (qw, qh), (0, qh)))
            box = (f'<svg viewBox="0 0 {fw} {fh}" preserveAspectRatio="none" aria-hidden="true" '
                   'style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none">'
                   f'<polygon points="{points}" fill="none" stroke="#2fbf71" stroke-width="{3 * fw / 200:.1f}"/></svg>')
        image = (f'<a href="{url_for("frame_image", index=index)}" target="_blank" rel="noopener" style="position:relative;display:block;line-height:0">'
                 f'<img src="{url_for("frame_image", index=index, w=320)}" width="200" loading="lazy" '
                 f'alt="{html.escape(movie, quote=True)} frame {frame}">{box}</a>')
        return f"<figure>{image}<figcaption>{html.escape(caption)}<br>{html.escape(movie)} · frame {frame}</figcaption></figure>"

    def cell(rows: list[dict], metric: str) -> str:
        return f"{sum(bool(r.get(metric)) for r in rows)}/{len(rows)}"

    header = "".join(f"<th>{html.escape(systems[k]['label'])}</th>" for k in keys)
    summary = []
    for kind in types + ["all"]:
        cells = "".join(
            f"<td>{cell([r for r in systems[k]['rows'] if kind in ('all', r['type'])], 'exact')} exact · "
            f"{cell([r for r in systems[k]['rows'] if kind in ('all', r['type'])], 'movie')} movie</td>"
            for k in keys)
        name = "all" if kind == "all" else f'<a href="#{html.escape(kind, quote=True)}">{html.escape(kind)}</a>'
        summary.append(f"<tr><th>{name}</th>{cells}</tr>")
    timing = " · ".join(f"{html.escape(systems[k]['label'])}: {systems[k]['median_ms']:.0f} ms" for k in keys)

    run_options = "".join(
        f'<option value="{html.escape(p.stem, quote=True)}"{" selected" if p == run_path else ""}>'
        f'{html.escape(p.stem)} · {html.escape(sd.name)} ({rep.get("queries", len(next(iter(rep["systems"].values()))["rows"]))} queries)</option>'
        for p, rep, sd in reversed(runs)
    )
    run_selector = (
        '<form action="/benchmarks" method="get" style="margin-bottom:14px">'
        '<label for="benchmark-run">Benchmark run: </label>'
        f'<select id="benchmark-run" name="run">{run_options}</select> '
        '<button type="submit">Show</button></form>'
    )

    sections = []
    for kind in types:
        items = []
        for n, row in enumerate(r for r in systems[keys[0]]["rows"] if r["type"] == kind):
            image = row["image"]
            query_url = url_for("benchmark_suite_query", suite=suite_dir.name, kind=kind, name=Path(image).name)
            figures = [f'<figure><img src="{query_url}" width="200" loading="lazy" alt="{html.escape(kind, quote=True)} query {n + 1}">'
                       f'<figcaption>query · {html.escape(kind)} #{n + 1}</figcaption></figure>']
            if image in targets:
                figures.append(frame_figure(targets[image], "correct frame"))
            for k in keys:
                result = rows_by_image[k].get(image)
                if result and result.get("found"):
                    label = f"{systems[k]['label']}: {verdict(result)}"
                    if result.get("points"):
                        label += f" · {result['points']} matching points"
                    figures.append(frame_figure(result["found"][0], label, suite_dir / image,
                                                result.get("matrix")))
            items.append(f'<div class="grid">{"".join(figures)}</div><hr>')
        sections.append(f'<h2 id="{html.escape(kind, quote=True)}">{html.escape(kind)}</h2>{"".join(items)}')

    movies = ", ".join(m.replace("_", " ") for m in manifest["movies"])
    return page(
        "Benchmarks",
        run_selector
        + f'<p>{report["queries"]} test images in {len(types)} types ({html.escape(suite_dir.name)}), made only from validation movies '
        f'that no model trained on: {html.escape(movies)}. Each row shows the query, the correct frame, '
        'and every system’s top match.</p>'
        f'<p class="muted small">Run {html.escape(run_path.stem)} · median search time: {timing}</p>'
        f'<table><tr><th>query type</th>{header}</tr>{"".join(summary)}</table>'
        '<p class="muted small" style="margin-top:12px">✓ exact frame · ≈ same moment (within 1 second) · ~ right movie, wrong moment · ✗ wrong movie. '
        'The green box shows where feature matching placed the query in the site’s top match.</p>'
        + "".join(sections),
    )


def _serve_benchmark_query(suite_dir: Path, kind: str, name: str):
    bench_root = BENCHMARK_ROOT.resolve()
    resolved_suite = suite_dir.resolve()
    if resolved_suite.parent != bench_root:
        return jsonify(error="Query image not found."), 404
    path = (resolved_suite / kind / name).resolve()
    if path.parent.parent != resolved_suite or path.suffix.lower() not in BENCHMARK_IMAGE_SUFFIXES or not path.is_file():
        return jsonify(error="Query image not found."), 404
    return send_file(path, conditional=True, max_age=0)


@app.get("/benchmarks/query/<kind>/<name>")
def benchmark_query(kind: str, name: str):
    # Serve one benchmark query image from the default validation suite folder.
    return _serve_benchmark_query(BENCHMARK_SUITE, kind, name)


@app.get("/benchmarks/query/<suite>/<kind>/<name>")
def benchmark_suite_query(suite: str, kind: str, name: str):
    # Serve one benchmark query image from a validated benchmark suite folder.
    return _serve_benchmark_query(BENCHMARK_ROOT / suite, kind, name)


@app.errorhandler(413)
def too_large(_error):
    # Explain upload-size failures in the same JSON format as other errors.
    return jsonify(error="The image is larger than the 20 MB upload limit."), 413


def parse_args() -> argparse.Namespace:
    # Parse the host and port for the local web process.
    parser = argparse.ArgumentParser(description="Serve the trained Curtain image search site.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8781)
    return parser.parse_args()


def main() -> None:
    # Load the fixed active artifacts and start the Flask server.
    global engine
    args = parse_args()
    engine = TrainedSearchEngine(DEFAULT_CHECKPOINT)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
