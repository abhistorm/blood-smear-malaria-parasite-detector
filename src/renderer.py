"""Procedural synthetic thin blood-smear renderer.

All imagery is synthetic and generated from geometric primitives.  It is a
methods-development fixture, not clinical data and not a medical device.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

STAGES = ["uninfected", "ring", "trophozoite", "schizont", "gametocyte"]


@dataclass
class Cell:
    cx: float; cy: float; radius: float; label: int
    patient_id: int; slide_id: int


@dataclass
class Slide:
    image: np.ndarray
    cells: list
    patient_id: int
    slide_id: int
    stain: np.ndarray
    parasitaemia: float = field(default=0.0)


def _disc(shape, cx, cy, r):
    mask = np.zeros(shape[:2], dtype=bool)
    x0, x1 = max(int(cx - r - 1), 0), min(int(cx + r + 2), shape[1])
    y0, y1 = max(int(cy - r - 1), 0), min(int(cy + r + 2), shape[0])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask[y0:y1, x0:x1] = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return mask


def _paint(img, mask, colour):
    img[mask] = colour


def _blur(img):
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return sum(p[i:i + img.shape[0], j:j + img.shape[1]] for i in range(3) for j in range(3)) / 9.0


def patient_stain(rng, shift=0.0):
    """Per-patient stain multipliers; `shift` pushes outside training range."""
    base = np.array([1.0, 1.0, 1.0]) + rng.normal(0, 0.055, 3)
    if shift:
        base = base * np.array([1.0 - 0.16 * shift, 1.0 - 0.05 * shift, 1.0 + 0.20 * shift])
    return np.clip(base, 0.62, 1.38)


def render_slide(rng, patient_id, slide_id, size=160, n_rbc=26,
                 prevalence=None, stain=None, stain_shift=0.0):
    if stain is None:
        stain = patient_stain(rng, stain_shift)
    if prevalence is None:
        prevalence = float(rng.uniform(0.08, 0.55))
    bg = np.clip(np.array([242.0, 232.0, 228.0]) * stain, 0, 255)
    img = np.ones((size, size, 3)) * bg
    # gentle background gradient (uneven illumination)
    grad = np.linspace(-7, 7, size)[None, :, None] + np.linspace(-4, 4, size)[:, None, None]
    img = img + grad

    placed = []  # (cx, cy, r)
    cells = []

    def free(cx, cy, r, gap=2.0):
        if cx - r < 2 or cy - r < 2 or cx + r > size - 2 or cy + r > size - 2:
            return False
        return all((cx - x) ** 2 + (cy - y) ** 2 >= (r + rr + gap) ** 2 for x, y, rr in placed)

    # --- white blood cells (distractors, not labelled RBCs) ---
    for _ in range(int(rng.integers(1, 3))):
        for _try in range(60):
            r = float(rng.uniform(15, 19)); cx, cy = rng.uniform(r + 2, size - r - 2, 2)
            if free(cx, cy, r, 3):
                placed.append((cx, cy, r))
                _paint(img, _disc(img.shape, cx, cy, r),
                       np.clip(np.array([205., 198., 222.]) * stain, 0, 255))
                for _lobe in range(int(rng.integers(3, 6))):
                    a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0, r * 0.45)
                    _paint(img, _disc(img.shape, cx + d * np.cos(a), cy + d * np.sin(a),
                                      rng.uniform(4.5, 7.0)),
                           np.clip(np.array([92., 62., 138.]) * stain, 0, 255))
                break

    # --- red blood cells ---
    attempts = 0
    while len(cells) < n_rbc and attempts < 4000:
        attempts += 1
        r = float(rng.uniform(10.5, 13.5)); cx, cy = rng.uniform(r + 2, size - r - 2, 2)
        if not free(cx, cy, r):
            continue
        placed.append((cx, cy, r))
        infected = rng.random() < prevalence
        label = int(rng.integers(1, 5)) if infected else 0
        jitter = rng.normal(0, 7, 3)
        rbc = np.clip((np.array([216., 138., 142.]) + jitter) * stain, 0, 255)
        _paint(img, _disc(img.shape, cx, cy, r), rbc)
        # central pallor
        _paint(img, _disc(img.shape, cx, cy, r * rng.uniform(0.34, 0.46)),
               np.clip((np.array([232., 178., 176.]) + jitter) * stain, 0, 255))
        # rim shading
        yy, xx = np.mgrid[0:size, 0:size]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        rim = (dist <= r) & (dist >= r - 1.6)
        img[rim] = np.clip(img[rim] * 0.86, 0, 255)

        strength = float(rng.uniform(0.45, 1.0)) if label else 1.0
        blue = np.clip((np.array([96., 116., 196.]) * strength + rbc * (1 - strength)) * stain, 0, 255)
        deep = np.clip((np.array([70., 44., 128.]) * min(1.0, strength + 0.25)
                        + rbc * max(0.0, 0.75 - strength)) * stain, 0, 255)
        if label == 1:  # ring: thin cytoplasm ring + one chromatin dot
            ox, oy = rng.normal(0, r * 0.18, 2); rr = r * rng.uniform(0.26, 0.50)
            ring = (np.abs(np.sqrt((xx - cx - ox) ** 2 + (yy - cy - oy) ** 2) - rr) <= 1.5)
            _paint(img, ring, blue)
            a = rng.uniform(0, 2 * np.pi)
            _paint(img, _disc(img.shape, cx + ox + rr * np.cos(a), cy + oy + rr * np.sin(a), 2.2), deep)
        elif label == 2:  # trophozoite: irregular amoeboid blue mass, 1-2 dots
            ox, oy = rng.normal(0, r * 0.15, 2)
            for _k in range(6):
                a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0, r * 0.34)
                _paint(img, _disc(img.shape, cx + ox + d * np.cos(a), cy + oy + d * np.sin(a),
                                  rng.uniform(2.6, 4.6)), blue)
            for _k in range(int(rng.integers(1, 3))):
                _paint(img, _disc(img.shape, cx + ox + rng.normal(0, 2.5), cy + oy + rng.normal(0, 2.5), 2.3), deep)
        elif label == 3:  # schizont: many merozoite chromatin dots
            ox, oy = rng.normal(0, r * 0.12, 2)
            _paint(img, _disc(img.shape, cx + ox, cy + oy, r * 0.58),
                   np.clip(np.array([168., 166., 208.]) * stain, 0, 255))
            n_dots = int(rng.integers(7, 12))
            for k in range(n_dots):
                a = 2 * np.pi * k / n_dots + rng.normal(0, 0.18)
                d = r * rng.uniform(0.30, 0.48)
                _paint(img, _disc(img.shape, cx + ox + d * np.cos(a), cy + oy + d * np.sin(a), 2.0), deep)
            _paint(img, _disc(img.shape, cx + ox, cy + oy, 2.0), deep)
        elif label == 4:  # gametocyte: elongated crescent, central chromatin
            theta = rng.uniform(0, np.pi)
            u = (xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)
            v = -(xx - cx) * np.sin(theta) + (yy - cy) * np.cos(theta)
            crescent = (u / (r * 0.82)) ** 2 + (v / (r * 0.40)) ** 2 <= 1.0
            _paint(img, crescent, np.clip(np.array([104., 92., 182.]) * stain, 0, 255))
            _paint(img, _disc(img.shape, cx, cy, 2.8), deep)
        if label == 0 and rng.random() < 0.16:
            # stain precipitate / Howell-Jolly-like specks: hard negatives
            for _k in range(int(rng.integers(1, 4))):
                a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0, r * 0.55)
                _paint(img, _disc(img.shape, cx + d * np.cos(a), cy + d * np.sin(a),
                                  rng.uniform(1.4, 2.6)),
                       np.clip(np.array([118., 88., 160.]) * stain, 0, 255))
        cells.append(Cell(float(cx), float(cy), float(r), label, patient_id, slide_id))

    # --- platelets: small purple specks (hard-negative debris) ---
    for _ in range(int(rng.integers(14, 30))):
        cx, cy = rng.uniform(2, size - 2, 2)
        _paint(img, _disc(img.shape, cx, cy, rng.uniform(1.2, 2.4)),
               np.clip(np.array([128., 92., 168.]) * stain, 0, 255))

    img = _blur(img)
    img = img + rng.normal(0, 3.2, img.shape)
    img = np.clip(img, 0, 255)
    para = float(np.mean([c.label > 0 for c in cells])) if cells else 0.0
    return Slide(img, cells, patient_id, slide_id, stain, para)


def make_dataset(seed, patient_ids, slides_per_patient, stain_shift=0.0):
    """Patient-disjoint by construction: caller supplies disjoint id lists."""
    rng = np.random.default_rng(seed)
    slides = []
    sid = 0
    for pid in patient_ids:
        stain = patient_stain(rng, stain_shift)
        prevalence = float(rng.uniform(0.10, 0.50))
        for _ in range(slides_per_patient):
            slides.append(render_slide(rng, pid, sid, prevalence=prevalence, stain=stain))
            sid += 1
    return slides
