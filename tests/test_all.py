import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.renderer import render_slide, make_dataset, patient_stain, STAGES
from src.segmentation import (stain_normalise, colour_deconvolution,
                              connected_components, rbc_mask, segment_cells, match_cells)
from src.features import cell_features, purple_threshold_baseline, FEATURE_NAMES
from src.model import MLP, softmax
from src.metrics import (confusion_matrix, accuracy, macro_f1,
                         per_class_sensitivity, binary_infected_metrics,
                         parasitaemia_mae, summarise)
from src.pipeline import extract, slide_parasitaemia


def slide(seed=0, prevalence=0.4):
    return render_slide(np.random.default_rng(seed), 1, 0, prevalence=prevalence)


class TestRenderer(unittest.TestCase):
    def test_image_shape_and_range(self):
        s = slide(); self.assertEqual(s.image.shape, (160, 160, 3))
        self.assertGreaterEqual(s.image.min(), 0); self.assertLessEqual(s.image.max(), 255)
    def test_cells_present(self): self.assertGreater(len(slide().cells), 15)
    def test_labels_valid(self):
        self.assertTrue(all(0 <= c.label < 5 for c in slide().cells))
    def test_zero_prevalence_all_uninfected(self):
        self.assertTrue(all(c.label == 0 for c in slide(prevalence=0.0).cells))
    def test_full_prevalence_all_infected(self):
        self.assertTrue(all(c.label > 0 for c in slide(prevalence=1.0).cells))
    def test_parasitaemia_matches_labels(self):
        s = slide(); self.assertAlmostEqual(s.parasitaemia,
                                            np.mean([c.label > 0 for c in s.cells]))
    def test_deterministic_seed(self):
        a, b = slide(5), slide(5); self.assertTrue(np.allclose(a.image, b.image))
    def test_different_seeds_differ(self):
        self.assertFalse(np.allclose(slide(5).image, slide(6).image))
    def test_cells_inside_image(self):
        for c in slide().cells:
            self.assertTrue(0 < c.cx < 160 and 0 < c.cy < 160)
    def test_stain_shift_changes_multipliers(self):
        rng = np.random.default_rng(0)
        shifted = patient_stain(rng, shift=1.0)
        self.assertGreater(shifted[2], shifted[0])
    def test_dataset_patient_ids(self):
        ds = make_dataset(0, [10, 11], slides_per_patient=2)
        self.assertEqual(len(ds), 4)
        self.assertEqual({s.patient_id for s in ds}, {10, 11})
    def test_stage_names(self): self.assertEqual(len(STAGES), 5)


class TestSegmentation(unittest.TestCase):
    def test_normalise_shape(self):
        self.assertEqual(stain_normalise(slide().image).shape, (160, 160, 3))
    def test_normalise_brightens_dark_image(self):
        dark = np.ones((20, 20, 3)) * 60
        self.assertGreater(stain_normalise(dark).mean(), 200)
    def test_deconvolution_shapes_nonnegative(self):
        e, h = colour_deconvolution(slide().image)
        self.assertEqual(e.shape, (160, 160)); self.assertTrue((e >= 0).all() and (h >= 0).all())
    def test_connected_components_two_blobs(self):
        m = np.zeros((10, 10), bool); m[1:3, 1:3] = True; m[7:9, 7:9] = True
        _, n = connected_components(m); self.assertEqual(n, 2)
    def test_connected_components_empty(self):
        _, n = connected_components(np.zeros((5, 5), bool)); self.assertEqual(n, 0)
    def test_connected_components_diagonal_not_connected(self):
        m = np.zeros((3, 3), bool); m[0, 0] = True; m[1, 1] = True
        _, n = connected_components(m); self.assertEqual(n, 2)
    def test_rbc_mask_pink_pixel(self):
        img = np.array([[[220., 140., 145.]]]); self.assertTrue(rbc_mask(img)[0, 0])
    def test_rbc_mask_purple_pixel_rejected(self):
        img = np.array([[[80., 50., 140.]]]); self.assertFalse(rbc_mask(img)[0, 0])
    def test_segment_finds_most_cells(self):
        s = slide(); detected, _ = segment_cells(s.image)
        self.assertGreater(len(detected), 0.7 * len(s.cells))
    def test_match_cells_pairs_unique(self):
        s = slide(); detected, _ = segment_cells(s.image)
        pairs = match_cells(detected, s.cells)
        self.assertEqual(len({p[1] for p in pairs}), len(pairs))
        self.assertGreater(len(pairs), 10)


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.s = slide(); self.detected, self.norm = segment_cells(self.s.image)
    def test_feature_length(self):
        f = cell_features(self.norm, self.detected[0])
        self.assertEqual(len(f), len(FEATURE_NAMES))
    def test_features_finite(self):
        for d in self.detected:
            self.assertTrue(np.isfinite(cell_features(self.norm, d)).all())
    def test_baseline_output_labels_valid(self):
        X = np.array([cell_features(self.norm, d) for d in self.detected])
        preds = purple_threshold_baseline(X)
        self.assertTrue(set(preds.tolist()) <= set(range(5)))
    def test_infected_cells_more_purple(self):
        pairs = match_cells(self.detected, self.s.cells)
        idx = FEATURE_NAMES.index("purple_frac")
        inf = [cell_features(self.norm, self.detected[i])[idx] for i, j in pairs if self.s.cells[j].label > 0]
        un = [cell_features(self.norm, self.detected[i])[idx] for i, j in pairs if self.s.cells[j].label == 0]
        if inf and un:
            self.assertGreater(np.mean(inf), np.mean(un))


class TestModel(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        p = softmax(np.random.default_rng(0).normal(size=(7, 5)))
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0))
    def test_softmax_stable_large_logits(self):
        p = softmax(np.array([[1000., 0., 0., 0., 0.]]))
        self.assertTrue(np.isfinite(p).all()); self.assertAlmostEqual(p[0, 0], 1.0, places=6)
    def test_mlp_learns_blobs(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(c, 0.4, (60, 4)) for c in (-3, 0, 3)])
        y = np.repeat([0, 1, 2], 60)
        # pad to 5 classes by relabelling is unnecessary: use 3-class MLP
        m = MLP(4, hidden=(16,), n_classes=3, seed=0).fit(X, y, epochs=120)
        self.assertGreater(accuracy(y, m.predict(X)), 0.9)
    def test_mlp_loss_decreases(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(100, 6)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
        m = MLP(6, hidden=(16,), n_classes=2, seed=0).fit(X, y, epochs=60)
        self.assertLess(m.history[-1], m.history[0])
    def test_predict_proba_shape(self):
        m = MLP(30, n_classes=5)
        self.assertEqual(m.predict_proba(np.zeros((3, 30))).shape, (3, 5))
    def test_parameter_count_positive(self):
        self.assertGreater(MLP(30).n_parameters(), 1000)


class TestMetrics(unittest.TestCase):
    def test_confusion_matrix_counts(self):
        cm = confusion_matrix([0, 1, 1], [0, 1, 0], 2)
        self.assertEqual(cm.tolist(), [[1, 0], [1, 1]])
    def test_accuracy_perfect(self): self.assertEqual(accuracy([1, 2], [1, 2]), 1.0)
    def test_macro_f1_perfect(self):
        f1, _ = macro_f1(confusion_matrix([0, 1, 2], [0, 1, 2], 3))
        self.assertAlmostEqual(f1, 1.0)
    def test_sensitivity(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], 2)
        self.assertEqual(per_class_sensitivity(cm), [0.5, 1.0])
    def test_binary_metrics(self):
        m = binary_infected_metrics([0, 1, 2, 0], [0, 1, 0, 3])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 1))
    def test_parasitaemia_mae(self):
        self.assertAlmostEqual(parasitaemia_mae([0.2, 0.4], [0.25, 0.35]), 5.0)
    def test_summarise_keys(self):
        s = summarise([0, 1], [0, 1], ["a", "b"])
        self.assertIn("macro_f1", s); self.assertEqual(s["n_cells"], 2)


class TestPipeline(unittest.TestCase):
    def test_extract_small_dataset(self):
        ds = make_dataset(3, [1, 2], slides_per_patient=2)
        X, y, idx, stats = extract(ds)
        self.assertEqual(X.shape[1], len(FEATURE_NAMES))
        self.assertEqual(len(X), len(y)); self.assertGreater(stats["detection_recall"], 0.5)
    def test_slide_parasitaemia(self):
        ds = make_dataset(3, [1], slides_per_patient=2)
        X, y, idx, _ = extract(ds)
        true_f, pred_f = slide_parasitaemia(ds, idx, y)
        self.assertEqual(len(true_f), 2)
        self.assertTrue(all(0 <= v <= 1 for v in pred_f))


if __name__ == "__main__":
    unittest.main()
