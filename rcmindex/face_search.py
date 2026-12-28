"""Face search: identify which films share the actor(s) in a web still.

curtain_ml/face_modal.py extracts clustered ArcFace (buffalo_l: det_10g +
w600k_r50) face prototypes from every ~32nd frame of every film into
<path>/faces.npz (~34k prototypes across 967 films, ~37 MB FP16).

At query time (only on unconfirmed fallback queries, running in parallel with
DINOv2), FaceSearch detects up to 4 clear faces in the upload and scores every
film by summing max(0, sim - FACE_THRESH) across detected faces (~4 ms scan).
Fused with scene-v2-base-lora on all 655 held-out web stills (2026-12-28):
- web-search-v2 misses #1: 131 -> 165 / 180 (72.8% -> 91.7%, +34 gained, 0 lost)
- online-v1 scene-only #1: 427 -> 437 / 475 (89.9% -> 92.0%, +10 gained, 0 lost)
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FACE_THRESH = float(os.environ.get("CURTAIN_FACE_THRESH", 0.32))
FACE_WEIGHT = float(os.environ.get("CURTAIN_FACE_WEIGHT", 0.60))
FACE_DET_SIZE = int(os.environ.get("CURTAIN_FACE_DET_SIZE", 480))
FACE_MAX_FACES = 4


class FaceSearch:
    def __init__(self, index_path: Path):
        from insightface.app import FaceAnalysis

        data = np.load(Path(index_path), allow_pickle=True)
        raw_vecs = np.ascontiguousarray(data["vectors"].astype(np.float32))
        film_names = [str(x) for x in data["film_names"]]
        film_idx = data["film_idx"].astype(np.int32)
        frame_names = [str(x) for x in data["frame_names"]]

        # Sort prototypes by film_idx so np.maximum.reduceat computes per-film max in ~4 ms
        order = np.argsort(film_idx, kind="stable")
        self._vectors = np.ascontiguousarray(raw_vecs[order], dtype=np.float32)
        self._film_idx = film_idx[order]
        self._frame_names = [frame_names[int(i)] for i in order]
        self.films = film_names
        uniq_f, starts = np.unique(self._film_idx, return_index=True)
        self._uniq_films = uniq_f
        self._starts = starts
        self._ends = np.append(starts[1:], len(self._film_idx))

        self.app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=-1, det_size=(FACE_DET_SIZE, FACE_DET_SIZE), det_thresh=0.55)

    def detect_embeddings(self, image: Image.Image) -> list[np.ndarray]:
        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        faces = self.app.get(bgr)
        valid = []
        for f in faces:
            x1, y1, x2, y2 = f.bbox
            sz = min(x2 - x1, y2 - y1)
            sc = float(f.det_score)
            if sc >= 0.55 and sz >= 28:
                area = max(1.0, (x2 - x1) * (y2 - y1))
                valid.append((area * sc, f.normed_embedding.astype(np.float32)))
        valid.sort(key=lambda x: -x[0])
        return [emb for _, emb in valid[:FACE_MAX_FACES]]

    def search(self, image: Image.Image) -> dict[str, tuple[float, float, str]]:
        """Return {film_name: (weighted_face_bonus, max_face_cos_sim, best_frame_file)}."""
        embs = self.detect_embeddings(image)
        if not embs:
            return {}
        n_films = len(self.films)
        bonus = np.zeros(n_films, dtype=np.float32)
        best_sim = np.full(n_films, -1.0, dtype=np.float32)
        best_frame_idx = np.full(n_films, -1, dtype=np.int32)

        for emb in embs:
            sims = self._vectors @ emb
            f_max = np.maximum.reduceat(sims, self._starts)
            pos = np.maximum(0.0, f_max - FACE_THRESH)
            bonus[self._uniq_films] += FACE_WEIGHT * pos
            # Track the best-matching prototype frame for any film that got a positive match
            hit_positions = np.flatnonzero(pos > 0)
            for p in hit_positions:
                fid = int(self._uniq_films[p])
                val = float(f_max[p])
                if val > best_sim[fid]:
                    best_sim[fid] = val
                    a, b = int(self._starts[p]), int(self._ends[p])
                    best_frame_idx[fid] = a + int(np.argmax(sims[a:b]))

        out: dict[str, tuple[float, float, str]] = {}
        for fid in np.flatnonzero(bonus > 0):
            f_i = int(best_frame_idx[fid])
            fn = self._frame_names[f_i] if f_i >= 0 else ""
            out[self.films[int(fid)]] = (float(bonus[fid]), float(best_sim[fid]), fn)
        return out
