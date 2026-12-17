"""Locate a query image inside a candidate frame (SIFT + RANSAC).

The result is a similarity transform (move, scale, rotate) mapping query
pixels to frame pixels, and the number of matched points that agree with
it. Many agreeing points (dozens to hundreds) mean the query really comes
from that frame; a wrong frame typically gets under ten.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np

WORK_SIDE = 640           # SIFT matching resolution (full accuracy for hard crops)
ORB_WORK_SIDE = 480       # ORB first-pass resolution (~1.8x fewer pixels, faster decode+ORB)
RATIO = 0.75              # Lowe's ratio test (SIFT)
ORB_RATIO = 0.78          # Lowe's ratio test (ORB binary Hamming)
ORB_FEATURES = 1000       # fast first-pass binary keypoints; SIFT handles hard crops
MIN_POINTS = 8            # fewer agreeing points: no box
VERIFIED_POINTS = 15      # at least this many: treat the match as confirmed


@dataclass
class Features:
    keypoints: np.ndarray  # [n, 2] in original-image pixels
    descriptors: np.ndarray | None
    size: tuple[int, int]  # (width, height) of the original image


def features(image: np.ndarray) -> Features:
    """SIFT features of a BGR or gray image, keypoints in its own pixels."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, WORK_SIDE / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    keypoints, descriptors = cv2.SIFT_create(nfeatures=2000).detectAndCompute(gray, None)
    points = np.float32([k.pt for k in keypoints]).reshape(-1, 2) / scale
    return Features(points, descriptors, (w, h))


# SIFT on a frame is ~50 ms (most of an alignment); ~0.3 MB each, so the
# cache holds about 300 MB. Frames of the same shot come up again and again.
@lru_cache(maxsize=1024)
def frame_features(path: Path) -> Features:
    return features(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))


def orb_features(image: np.ndarray) -> Features:
    """Fast binary ORB features (~3 ms/frame) for first-pass frame verification."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = min(1.0, ORB_WORK_SIDE / max(h, w))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    keypoints, descriptors = cv2.ORB_create(nfeatures=ORB_FEATURES, fastThreshold=12).detectAndCompute(gray, None)
    points = (
        np.float32([k.pt for k in keypoints]).reshape(-1, 2) / scale
        if keypoints else np.empty((0, 2), dtype=np.float32)
    )
    return Features(points, descriptors, (w, h))


# ORB descriptors are 32 bytes each (~32 KB/frame vs ~300 KB for SIFT).
@lru_cache(maxsize=8192)
def orb_frame_features(path: Path) -> Features:
    return orb_features(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))


def _align_descriptors(query: Features, frame: Features, norm: int, ratio: float) -> tuple[int, list[float] | None]:
    if query.descriptors is None or frame.descriptors is None or len(query.keypoints) < 4 or len(frame.keypoints) < 4:
        return 0, None
    pairs = cv2.BFMatcher(norm).knnMatch(query.descriptors, frame.descriptors, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < MIN_POINTS:
        return len(good), None
    src = query.keypoints[[m.queryIdx for m in good]]
    dst = frame.keypoints[[m.trainIdx for m in good]]
    tolerance = 4.0 * max(frame.size) / WORK_SIDE  # ~4 px at matching resolution
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=tolerance)
    points = int(mask.sum()) if mask is not None else 0
    if matrix is None or points < MIN_POINTS:
        return 0, None
    a, c, e = float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])
    b, d, f = float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])
    # Reject degenerate RANSAC transforms: OpenCV's estimateAffinePartial2D can
    # collapse the entire query to a single point (scale ~ 0) or an upside-down
    # / off-frame box and still report dozens of bogus "inliers".
    scale = math.hypot(a, b)
    rot_deg = abs(math.degrees(math.atan2(b, a)))
    qw, qh = query.size
    fw, fh = frame.size
    size_ratio = scale * max(qw, qh) / max(fw, fh, 1)
    if not (0.08 <= size_ratio <= 4.0) or rot_deg > 25.0:
        return 0, None
    # Verify mapped query box meaningfully overlaps the frame.
    xs = [a * x + c * y + e for x, y in ((0, 0), (qw, 0), (qw, qh), (0, qh))]
    ys = [b * x + d * y + f for x, y in ((0, 0), (qw, 0), (qw, qh), (0, qh))]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    box_area = (x1 - x0) * (y1 - y0)
    ix = max(0.0, min(fw, x1) - max(0.0, x0))
    iy = max(0.0, min(fh, y1) - max(0.0, y0))
    if box_area <= 1.0 or (ix * iy) / box_area < 0.25:
        return 0, None
    # Require inliers to span a real region (not all piled on one corner/dot).
    inlier_dst = dst[mask.ravel().astype(bool)]
    span = np.ptp(inlier_dst, axis=0)
    if float(max(span[0], span[1])) < 0.04 * max(fw, fh):
        return 0, None
    return points, [a, b, c, d, e, f]


def align(query: Features, frame: Features) -> tuple[int, list[float] | None]:
    """(agreeing points, CSS-style matrix [a, b, c, d, e, f] or None).

    The matrix maps query pixels to frame pixels: x' = a x + c y + e,
    y' = b x + d y + f, which is exactly CSS transform: matrix(a, b, c, d, e, f).
    """
    return _align_descriptors(query, frame, cv2.NORM_L2, RATIO)


def orb_align(query: Features, frame: Features) -> tuple[int, list[float] | None]:
    """Fast Hamming-distance ORB alignment returning the same (points, matrix) format."""
    return _align_descriptors(query, frame, cv2.NORM_HAMMING, ORB_RATIO)


def rerank(candidates: list, alignments: list[tuple]) -> list[int]:
    """Order of candidates: confirmed matches (VERIFIED_POINTS or more) first,
    most agreeing points first; the rest keep their search order. Each
    alignment starts with its agreeing-point count."""
    confirmed = sorted((i for i, a in enumerate(alignments) if a[0] >= VERIFIED_POINTS),
                       key=lambda i: -alignments[i][0])
    return confirmed + [i for i in range(len(candidates)) if i not in confirmed]
