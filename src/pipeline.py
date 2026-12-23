"""End-to-end pipeline: render -> segment -> featurise -> classify -> score."""
from __future__ import annotations
import numpy as np
from .renderer import make_dataset, STAGES
from .segmentation import segment_cells, match_cells
from .features import cell_features, purple_threshold_baseline, FEATURE_NAMES
from .model import MLP
from .metrics import summarise, parasitaemia_mae


def extract(slides):
    """Segment every slide, match to ground truth, featurise matched cells.

    Returns X, y, slide_index (per cell), detection stats, per-slide truth.
    Unmatched detections / missed cells are counted, not silently dropped
    from the detection report.
    """
    X, y, slide_idx = [], [], []
    detected_total = truth_total = matched_total = 0
    for si, slide in enumerate(slides):
        detected, norm = segment_cells(slide.image)
        pairs = match_cells(detected, slide.cells)
        detected_total += len(detected); truth_total += len(slide.cells)
        matched_total += len(pairs)
        for di, ti in pairs:
            X.append(cell_features(norm, detected[di]))
            y.append(slide.cells[ti].label)
            slide_idx.append(si)
    stats = {
        "truth_cells": truth_total, "detected_cells": detected_total,
        "matched_cells": matched_total,
        "detection_recall": matched_total / truth_total if truth_total else 0.0,
        "detection_precision": matched_total / detected_total if detected_total else 0.0,
    }
    return np.array(X), np.array(y), np.array(slide_idx), stats


def slide_parasitaemia(slides, slide_idx, y_pred_matched):
    """Predicted parasitaemia per slide from matched-cell predictions."""
    true_fracs, pred_fracs = [], []
    for si, slide in enumerate(slides):
        mask = slide_idx == si
        if mask.sum() == 0:
            continue
        true_fracs.append(slide.parasitaemia)
        pred_fracs.append(float(np.mean(y_pred_matched[mask] > 0)))
    return true_fracs, pred_fracs


def run(seed=7):
    train_patients = list(range(0, 14))
    test_patients = list(range(100, 108))       # patient-disjoint
    shift_patients = list(range(200, 208))      # unseen patients + stain shift
    train_slides = make_dataset(seed, train_patients, slides_per_patient=6)
    test_slides = make_dataset(seed + 1, test_patients, slides_per_patient=6)
    shift_slides = make_dataset(seed + 2, shift_patients, slides_per_patient=6,
                                stain_shift=1.0)

    Xtr, ytr, _, det_tr = extract(train_slides)
    Xte, yte, idx_te, det_te = extract(test_slides)
    Xsh, ysh, idx_sh, det_sh = extract(shift_slides)

    model = MLP(Xtr.shape[1], hidden=(64, 32), n_classes=5, seed=3)
    model.fit(Xtr, ytr, epochs=260)

    pred_te = model.predict(Xte)
    pred_sh = model.predict(Xsh)
    base_te = purple_threshold_baseline(Xte)
    base_sh = purple_threshold_baseline(Xsh)

    true_p, pred_p = slide_parasitaemia(test_slides, idx_te, pred_te)
    _, base_p = slide_parasitaemia(test_slides, idx_te, base_te)
    true_ps, pred_ps = slide_parasitaemia(shift_slides, idx_sh, pred_sh)

    results = {
        "data": "synthetic procedural thin blood-smear renderer (no clinical data)",
        "split": "patient/slide-disjoint: train patients 0-13, test patients 100-107, stain-shift patients 200-207",
        "n_train_slides": len(train_slides), "n_test_slides": len(test_slides),
        "n_shift_slides": len(shift_slides),
        "n_train_cells": int(len(ytr)),
        "feature_count": len(FEATURE_NAMES), "features": FEATURE_NAMES,
        "model_parameters": model.n_parameters(),
        "train_loss_first": float(model.history[0]), "train_loss_last": float(model.history[-1]),
        "detection_train": det_tr, "detection_test": det_te, "detection_shift": det_sh,
        "mlp_test": summarise(yte, pred_te, STAGES),
        "baseline_test": summarise(yte, base_te, STAGES),
        "mlp_stain_shift": summarise(ysh, pred_sh, STAGES),
        "baseline_stain_shift": summarise(ysh, base_sh, STAGES),
        "parasitaemia_mae_pp_mlp": parasitaemia_mae(true_p, pred_p),
        "parasitaemia_mae_pp_baseline": parasitaemia_mae(true_p, base_p),
        "parasitaemia_mae_pp_mlp_stain_shift": parasitaemia_mae(true_ps, pred_ps),
        "parasitaemia_true_test": [float(x) for x in true_p],
        "parasitaemia_pred_test": [float(x) for x in pred_p],
    }
    artefacts = {"model": model, "test_slides": test_slides, "Xte": Xte, "yte": yte,
                 "pred_te": pred_te, "idx_te": idx_te}
    return results, artefacts
