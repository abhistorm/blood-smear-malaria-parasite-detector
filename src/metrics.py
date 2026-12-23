"""Classification and parasitaemia metrics (NumPy only)."""
from __future__ import annotations
import numpy as np


def confusion_matrix(y_true, y_pred, n_classes=5):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class_sensitivity(cm):
    denom = cm.sum(axis=1)
    return [float(cm[i, i] / denom[i]) if denom[i] else 0.0 for i in range(len(cm))]


def macro_f1(cm):
    f1s = []
    for i in range(len(cm)):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s)), [float(x) for x in f1s]


def binary_infected_metrics(y_true, y_pred):
    t = np.asarray(y_true) > 0; p = np.asarray(y_pred) > 0
    tp = int((t & p).sum()); fp = int((~t & p).sum())
    fn = int((t & ~p).sum()); tn = int((~t & ~p).sum())
    return {
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def parasitaemia_mae(true_fracs, pred_fracs):
    """Mean absolute error in percentage points."""
    return float(np.mean(np.abs(np.array(true_fracs) - np.array(pred_fracs))) * 100.0)


def summarise(y_true, y_pred, stage_names):
    cm = confusion_matrix(y_true, y_pred, len(stage_names))
    mf1, f1s = macro_f1(cm)
    sens = per_class_sensitivity(cm)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": mf1,
        "per_stage_f1": {stage_names[i]: f1s[i] for i in range(len(stage_names))},
        "per_stage_sensitivity": {stage_names[i]: sens[i] for i in range(len(stage_names))},
        "infected_vs_uninfected": binary_infected_metrics(y_true, y_pred),
        "confusion_matrix": cm.tolist(),
        "n_cells": int(len(y_true)),
    }
