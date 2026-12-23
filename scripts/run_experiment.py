#!/usr/bin/env python3
"""Run the full experiment, write results/results.json and docs/images/*.png."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from src.pipeline import run
from src.renderer import STAGES
from src.segmentation import segment_cells, match_cells
from src.features import cell_features

ROOT = os.path.join(os.path.dirname(__file__), "..")
COLOURS = ["#3a9ad9", "#e67e22", "#c0392b", "#7d3c98", "#117a65"]


def sample_smears(artefacts, path):
    slides = artefacts["test_slides"][:4]
    model = artefacts["model"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, slide in zip(axes.ravel(), slides):
        ax.imshow(np.clip(slide.image, 0, 255).astype(np.uint8))
        detected, norm = segment_cells(slide.image)
        pairs = dict(match_cells(detected, slide.cells))
        for di, cell in enumerate(detected):
            if di not in pairs:
                continue
            pred = int(model.predict(cell_features(norm, cell)[None, :])[0])
            truth = slide.cells[pairs[di]].label
            ax.add_patch(Circle((cell["cx"], cell["cy"]), cell["radius"], fill=False,
                                edgecolor=COLOURS[pred], linewidth=2.2 if pred else 1.0,
                                linestyle="-" if pred == truth else "--"))
            if pred:
                ax.text(cell["cx"] - cell["radius"], cell["cy"] - cell["radius"] - 1,
                        STAGES[pred][:4], fontsize=7, color=COLOURS[pred], weight="bold")
        ax.set_title(f"patient {slide.patient_id} slide {slide.slide_id}  "
                     f"true parasitaemia {slide.parasitaemia:.0%}")
        ax.axis("off")
    handles = [plt.Line2D([], [], color=COLOURS[i], lw=2, label=STAGES[i]) for i in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=5, title="predicted stage (dashed = wrong)")
    fig.suptitle("Synthetic thin blood smears with per-cell stage predictions", fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97]); fig.savefig(path, dpi=130); plt.close(fig)


def confusion(results, path):
    cm = np.array(results["mlp_test"]["confusion_matrix"], dtype=float)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.55 else "black", fontsize=10)
    ax.set_xticks(range(5), STAGES, rotation=25, ha="left")
    ax.set_yticks(range(5), STAGES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (synthetic ground truth)")
    ax.set_title(f"Held-out confusion matrix  acc={results['mlp_test']['accuracy']:.3f}  "
                 f"macro-F1={results['mlp_test']['macro_f1']:.3f}")
    fig.colorbar(im, ax=ax, label="row fraction"); fig.tight_layout()
    fig.savefig(path, dpi=130); plt.close(fig)


def parasitaemia(results, path):
    true = np.array(results["parasitaemia_true_test"]) * 100
    pred = np.array(results["parasitaemia_pred_test"]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].scatter(true, pred, s=55, color="#7d3c98", edgecolor="white", zorder=3)
    lim = [0, max(true.max(), pred.max()) * 1.12]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlim(lim); axes[0].set_ylim(lim)
    axes[0].set_xlabel("true parasitaemia (%)"); axes[0].set_ylabel("predicted (%)")
    axes[0].set_title(f"Per-slide parasitaemia  MAE={results['parasitaemia_mae_pp_mlp']:.2f} pp "
                      f"(baseline {results['parasitaemia_mae_pp_baseline']:.2f} pp)")
    axes[0].grid(alpha=0.3)
    labels = ["MLP\ntest", "baseline\ntest", "MLP\nstain shift", "baseline\nstain shift"]
    f1 = [results["mlp_test"]["macro_f1"], results["baseline_test"]["macro_f1"],
          results["mlp_stain_shift"]["macro_f1"], results["baseline_stain_shift"]["macro_f1"]]
    acc = [results["mlp_test"]["accuracy"], results["baseline_test"]["accuracy"],
           results["mlp_stain_shift"]["accuracy"], results["baseline_stain_shift"]["accuracy"]]
    x = np.arange(4)
    axes[1].bar(x - 0.19, acc, 0.38, label="accuracy", color="#3a9ad9")
    axes[1].bar(x + 0.19, f1, 0.38, label="macro-F1", color="#e67e22")
    for xi, v in zip(x - 0.19, acc): axes[1].text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    for xi, v in zip(x + 0.19, f1): axes[1].text(xi, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
    axes[1].set_xticks(x, labels); axes[1].set_ylim(0, 1.12); axes[1].legend(); axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_title("Robustness under unseen stain shift")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    results, artefacts = run()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "docs", "images"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    sample_smears(artefacts, os.path.join(ROOT, "docs", "images", "sample_smears.png"))
    confusion(results, os.path.join(ROOT, "docs", "images", "confusion_matrix.png"))
    parasitaemia(results, os.path.join(ROOT, "docs", "images", "parasitaemia_and_robustness.png"))
    m, b = results["mlp_test"], results["baseline_test"]
    print(f"MLP      acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} "
          f"parasitaemia MAE={results['parasitaemia_mae_pp_mlp']:.2f}pp")
    print(f"Baseline acc={b['accuracy']:.4f} macro-F1={b['macro_f1']:.4f} "
          f"parasitaemia MAE={results['parasitaemia_mae_pp_baseline']:.2f}pp")
    print(f"Stain shift MLP acc={results['mlp_stain_shift']['accuracy']:.4f} "
          f"macro-F1={results['mlp_stain_shift']['macro_f1']:.4f}")
    print("Wrote results/results.json and 3 images in docs/images/")


if __name__ == "__main__":
    main()
