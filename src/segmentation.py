"""Stain normalisation, colour deconvolution, RBC segmentation.

Implemented from scratch with NumPy only (no OpenCV / scikit-image).
"""
from __future__ import annotations
import numpy as np

# Optical-density stain vectors (rows: eosin-like pink, haematoxylin-like purple)
STAIN_MATRIX = np.array([[0.18, 0.85, 0.50],
                         [0.65, 0.70, 0.29]], dtype=float)
STAIN_MATRIX /= np.linalg.norm(STAIN_MATRIX, axis=1, keepdims=True)


def stain_normalise(image, target=238.0):
    """White-balance by the 97th percentile of each channel."""
    img = np.asarray(image, dtype=float)
    ref = np.percentile(img.reshape(-1, 3), 97, axis=0)
    ref = np.maximum(ref, 1.0)
    return np.clip(img / ref * target, 0, 255)


def colour_deconvolution(image):
    """Return (eosin, haematoxylin) concentration maps via OD projection."""
    img = np.clip(np.asarray(image, dtype=float), 1, 255)
    od = -np.log(img / 255.0)                       # H x W x 3
    pinv = np.linalg.pinv(STAIN_MATRIX)             # 3 x 2
    conc = od @ pinv                                # H x W x 2
    return np.maximum(conc[..., 0], 0), np.maximum(conc[..., 1], 0)


def connected_components(mask):
    """4-connected component labelling via union-find. Returns (labels, n)."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(h):
        row = mask[y]
        for x in range(w):
            if not row[x]:
                continue
            neigh = []
            if x > 0 and labels[y, x - 1]:
                neigh.append(labels[y, x - 1])
            if y > 0 and labels[y - 1, x]:
                neigh.append(labels[y - 1, x])
            if not neigh:
                labels[y, x] = nxt
                parent.append(nxt)
                nxt += 1
            else:
                m = min(neigh)
                labels[y, x] = m
                for nb in neigh:
                    union(m, nb)
    roots = {}
    out = np.zeros_like(labels)
    for y in range(h):
        for x in range(w):
            if labels[y, x]:
                r = find(labels[y, x])
                if r not in roots:
                    roots[r] = len(roots) + 1
                out[y, x] = roots[r]
    return out, len(roots)


def rbc_mask(normalised):
    """Pink/red-dominant pixels: RBC cytoplasm, excluding purple parasites."""
    r, g, b = normalised[..., 0], normalised[..., 1], normalised[..., 2]
    return (r > 120) & (r - b > 18) & (r - g > 22)


def segment_cells(image):
    """Segment RBCs. Returns list of dicts with centroid, radius, bbox, area."""
    norm = stain_normalise(image)
    mask = rbc_mask(norm)
    labels, n = connected_components(mask)
    cells = []
    for lab in range(1, n + 1):
        ys, xs = np.where(labels == lab)
        area = len(xs)
        if area < 130 or area > 1100:
            continue
        w = xs.max() - xs.min() + 1
        h = ys.max() - ys.min() + 1
        if max(w, h) > 34 or min(w, h) < 13:
            continue
        aspect = max(w, h) / max(min(w, h), 1)
        if aspect > 1.55:
            continue
        # centroid of the bounding box is stabler than mask centroid when a
        # large parasite eats a hole in the pink mask
        cx = (xs.min() + xs.max()) / 2.0
        cy = (ys.min() + ys.max()) / 2.0
        radius = max(w, h) / 2.0
        cells.append({"cx": float(cx), "cy": float(cy), "radius": float(radius),
                      "area": int(area), "bbox": (int(xs.min()), int(ys.min()),
                                                  int(xs.max()), int(ys.max()))})
    cells.sort(key=lambda c: (c["cy"], c["cx"]))
    return cells, norm


def match_cells(detected, truth, max_dist_factor=0.9):
    """Greedy nearest-centroid matching. Returns list of (det_idx, truth_idx)."""
    pairs = []
    used = set()
    cand = []
    for i, d in enumerate(detected):
        for j, t in enumerate(truth):
            dist = np.hypot(d["cx"] - t.cx, d["cy"] - t.cy)
            if dist <= max_dist_factor * t.radius:
                cand.append((dist, i, j))
    for dist, i, j in sorted(cand):
        if i in [p[0] for p in pairs] or j in used:
            continue
        pairs.append((i, j)); used.add(j)
    return pairs
