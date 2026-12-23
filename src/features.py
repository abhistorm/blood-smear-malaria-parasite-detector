"""Per-cell hand-crafted features from a segmented RBC crop (NumPy only)."""
from __future__ import annotations
import numpy as np
from .segmentation import colour_deconvolution, connected_components

FEATURE_NAMES = [
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
    "purple_frac", "blue_frac", "dark_frac", "pink_frac",
    "eosin_mean", "haem_mean", "haem_max", "haem_std",
    "chromatin_dots", "dot_area_frac", "largest_dot_frac",
    "purple_inner", "purple_mid", "purple_outer",
    "purple_offset", "purple_elongation", "blue_elongation",
    "central_pallor", "gradient_mean", "radius", "mask_fill",
    "dark_inner_frac", "blue_inner_frac", "hue_spread",
]


def _elongation(mask, yy, xx):
    if mask.sum() < 8:
        return 1.0
    pts = np.stack([xx[mask] - xx[mask].mean(), yy[mask] - yy[mask].mean()], axis=1)
    cov = np.cov(pts.T) + np.eye(2) * 1e-6
    evals = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(evals[1], 1e-9) / max(evals[0], 1e-9)))


def cell_features(normalised, cell):
    """Extract the fixed-length feature vector for one segmented cell."""
    h_img, w_img = normalised.shape[:2]
    cx, cy, r = cell["cx"], cell["cy"], cell["radius"]
    x0, x1 = max(int(cx - r - 2), 0), min(int(cx + r + 3), w_img)
    y0, y1 = max(int(cy - r - 2), 0), min(int(cy + r + 3), h_img)
    crop = normalised[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    inside = dist <= r
    if inside.sum() < 20:
        inside = np.ones(dist.shape, dtype=bool)
    px = crop[inside]
    red, green, blue_c = crop[..., 0], crop[..., 1], crop[..., 2]

    purple = inside & (blue_c > red - 25) & (blue_c > green + 8) & (red < 185)
    blue_m = inside & (blue_c > red + 12) & (blue_c > green + 10)
    dark = inside & (red < 120) & (blue_c > green)
    pink = inside & (red - blue_c > 18) & (red - green > 22)

    eosin, haem = colour_deconvolution(crop)
    # chromatin dots: connected components of the dark-purple mask
    dot_labels, n_dots = connected_components(dark)
    dot_areas = []
    for lab in range(1, n_dots + 1):
        a = int((dot_labels == lab).sum())
        if a >= 3:
            dot_areas.append(a)
    n_area = float(inside.sum())

    def frac(mask):
        return float(mask.sum() / n_area)

    def radial(mask, lo, hi):
        band = inside & (dist >= lo * r) & (dist < hi * r)
        return float((mask & band).sum() / max(band.sum(), 1))

    if purple.sum() >= 5:
        offset = float(np.hypot(xx[purple].mean() - cx, yy[purple].mean() - cy) / r)
    else:
        offset = 0.0
    centre = inside & (dist <= 0.4 * r)
    ring = inside & (dist >= 0.7 * r)
    pallor = float(crop[centre].mean() - crop[ring].mean()) if centre.sum() and ring.sum() else 0.0
    grad = np.abs(np.diff(crop.mean(axis=2), axis=1))
    hue_spread = float(np.std(px.max(axis=1) - px.min(axis=1)))

    feats = [
        px[:, 0].mean() / 255, px[:, 1].mean() / 255, px[:, 2].mean() / 255,
        px[:, 0].std() / 255, px[:, 1].std() / 255, px[:, 2].std() / 255,
        frac(purple), frac(blue_m), frac(dark), frac(pink),
        float(eosin[inside].mean()), float(haem[inside].mean()),
        float(haem[inside].max()), float(haem[inside].std()),
        float(len(dot_areas)), float(sum(dot_areas) / n_area),
        float(max(dot_areas) / n_area) if dot_areas else 0.0,
        radial(purple, 0.0, 0.4), radial(purple, 0.4, 0.75), radial(purple, 0.75, 1.01),
        offset, _elongation(purple, yy, xx), _elongation(blue_m, yy, xx),
        pallor / 255.0, float(grad.mean() / 255.0) if grad.size else 0.0,
        r / 15.0, cell["area"] / (np.pi * r * r),
        radial(dark, 0.0, 0.65), radial(blue_m, 0.0, 0.65), hue_spread / 255.0,
    ]
    return np.array(feats, dtype=float)


def purple_threshold_baseline(features):
    """Naive rule a human might write: purple fraction + dot counting.

    Uses only the purple_frac / chromatin_dots / elongation columns so the
    comparison isolates 'threshold heuristics' vs the learned MLP.
    """
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    preds = []
    for f in features:
        purple = f[idx["purple_frac"]]; dots = f[idx["chromatin_dots"]]
        elong = f[idx["purple_elongation"]]; blue = f[idx["blue_frac"]]
        if purple < 0.10 and dots < 2:
            preds.append(0)
        elif dots >= 4:
            preds.append(3)
        elif elong > 1.7 and purple > 0.18:
            preds.append(4)
        elif blue > 0.14:
            preds.append(2)
        else:
            preds.append(1)
    return np.array(preds)
