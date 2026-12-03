"""Pruebas sintéticas de la etapa 05; no son resultados del estudio."""
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage05_tests", ROOT / "scripts/05_threshold.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def fixture(n=100):
    rng = np.random.RandomState(42)
    frame = pd.DataFrame({c: rng.uniform(0, 10, n) for c in S.B.STAGE01.NUMERIC})
    for col in S.B.STAGE01.CATEGORICAL:
        frame[col] = pd.Series(rng.choice(["a", "b", "c"], n), dtype="string")
    frame["contact_cellular"] = np.arange(n) % 2
    frame.insert(0, "source_row_id", np.arange(n))
    frame["Subscribed"] = np.array([0] * 80 + [1] * 20)
    return frame


def metrics_frame(scenarios, set_name="cv"):
    rows = []
    folds = range(1, 6) if set_name == "cv" else [0]
    repeats = range(1, 6) if set_name == "cv" else [0]
    for scenario in scenarios:
        for model in S.B.MODELS:
            for variant in S.B.VARIANTS:
                for repeat in repeats:
                    for fold in folds:
                        rows.append({"modelo": model, "escenario": scenario, "variante": variant,
                            "repeat": repeat, "fold": fold, "set": set_name,
                            **{metric: .1 for metric in S.B.METRICS}, "threshold": .5})
    return pd.DataFrame(rows, columns=S.B.METRIC_COLUMNS)


class ThresholdTests(unittest.TestCase):
    def test_known_optimal_threshold(self):
        selected = S.select_threshold([0, 0, 1, 1], [.1, .4, .35, .8])
        self.assertEqual(selected["threshold"], .35)
        self.assertAlmostEqual(selected["selection_f1"], .8)

    def test_exact_tie_prefers_recall_then_smallest_threshold(self):
        fake = (np.array([.5, .5, 1.]), np.array([1., 1., 0.]), np.array([.2, .3]))
        with patch("sklearn.metrics.precision_recall_curve", return_value=fake):
            selected = S.select_threshold([0, 1], [.2, .3])
        self.assertEqual(selected["threshold"], .2)
        self.assertEqual(selected["f1_ties"], 2)

    def test_threshold_changes_labels_not_ranking_or_brier_metrics(self):
        y, p = np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])
        first, a = S.calculate_metrics(y, p, .5)
        second, b = S.calculate_metrics(y, p, .35)
        self.assertEqual([first[k] for k in ("auc_pr", "auc_roc", "brier")],
                         [second[k] for k in ("auc_pr", "auc_roc", "brier")])
        self.assertFalse(np.array_equal(a, b))

    def test_nested_threshold_uses_each_outer_fit_row_once_as_inner_validation(self):
        frame = fixture()
        selected = S.nested_threshold(frame, "class_weights", "LR", "con_duration")
        self.assertEqual(selected["inner_oof_rows"], len(frame))
        self.assertTrue(0 <= selected["threshold"] <= 1)

    def test_treatment_models_keep_expected_configuration(self):
        frame = fixture()
        y = frame.Subscribed.to_numpy()
        weighted, features, _, weights = S.build_treatment_pipeline("class_weights", "XGB", "sin_duration", y)
        smote, smote_features, _, nothing = S.build_treatment_pipeline("smote", "XGB", "sin_duration", y)
        self.assertEqual(features, smote_features)
        self.assertEqual(weighted.named_steps["model"].get_params()["scale_pos_weight"], 4.)
        self.assertIsNone(smote.named_steps["model"].get_params()["scale_pos_weight"])
        self.assertEqual(smote.named_steps["smote"].random_state, 42)
        self.assertIsNone(nothing)
        self.assertEqual(weights["ratio"], 4.)

    def test_saved_smote_inference_copy_has_identical_probabilities(self):
        frame = fixture()
        pipeline, features, _ = S.fit_and_verify("smote", "LR", "con_duration", frame, frame)
        compact = S.inference_copy(pipeline, "smote", frame, features)
        self.assertNotIn("smote", compact.named_steps)
        np.testing.assert_array_equal(S.predict_probability("smote", pipeline, frame, features),
                                      compact.predict_proba(frame[features])[:, 1])
        self.assertGreater(len(S.serialize_model(compact)), 0)

    def test_parent_oof_must_match_outer_validation_order(self):
        frame = fixture(100)
        from sklearn.model_selection import RepeatedStratifiedKFold
        splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
        folds, chunks = [], []
        for i, (fit, valid) in enumerate(splitter.split(frame, frame.Subscribed)):
            entry = {"repeat": i // 5 + 1, "fold": i % 5 + 1,
                     "train_positions": fit.tolist(), "validation_positions": valid.tolist()}
            folds.append(entry)
            block = frame.iloc[valid]
            for model in S.B.MODELS:
                for variant in S.B.VARIANTS:
                    chunks.append(pd.DataFrame({"modelo": model, "escenario": "class_weights", "variante": variant,
                        "repeat": entry["repeat"], "fold": entry["fold"], "source_row_id": block.source_row_id,
                        "y_true": block.Subscribed, "probability": .2, "prediction": 0, "threshold": .5}))
        oof = pd.concat(chunks, ignore_index=True)
        S.validate_parent_oof(oof, frame, {"folds": folds}, "class_weights")
        oof.loc[0, "source_row_id"] = -1
        with self.assertRaisesRegex(S.ProtocolError, "desalineado"):
            S.validate_parent_oof(oof, frame, {"folds": folds}, "class_weights")

    def test_append_requires_exactly_600_cv_and_24_test(self):
        previous = S.B.STAGE01.frame_bytes(metrics_frame(["baseline", "class_weights", "smote"]))
        threshold = S.B.STAGE01.frame_bytes(metrics_frame(["cw_threshold", "smote_threshold", "baseline_threshold"]))
        test = S.B.STAGE01.frame_bytes(metrics_frame(S.ALL_SCENARIOS, "test"))
        combined = S.append_all(previous, threshold, test)
        self.assertTrue(combined.startswith(previous))
        restored = pd.read_csv(io.BytesIO(combined))
        self.assertEqual((restored["set"] == "cv").sum(), 600)
        self.assertEqual((restored["set"] == "test").sum(), 24)

    def test_baseline_threshold_is_a_nested_threshold_scenario(self):
        self.assertEqual(S.THRESHOLD_SCENARIOS["baseline"], "baseline_threshold")
        self.assertIn("baseline_threshold", S.ALL_SCENARIOS)
        self.assertIn("baseline", S.TREATMENTS)
        pipeline, features, numeric, weights = S.build_treatment_pipeline("baseline", "LR", S.B.VARIANTS[0], None)
        self.assertIsNone(weights)

    def test_holdout_is_blocked_before_final_phase(self):
        guard = S.HoldoutGuard()
        try:
            with self.assertRaisesRegex(S.ProtocolError, "bloqueado"):
                Path(tempfile.gettempdir(), "stage05", "test.csv").read_bytes()
            self.assertEqual(guard.attempts, ["test.csv"])
        finally:
            guard.active = False

    def test_load_test_opens_file_exactly_once_and_checks_separation(self):
        frame = fixture(100)
        train, test = frame.iloc[:80].copy(), frame.iloc[80:].copy()
        # Ambas clases deben existir en el test sintético.
        test.loc[test.index[:10], "Subscribed"] = 0
        test.loc[test.index[10:], "Subscribed"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir(); (root / "results").mkdir()
            content = S.B.STAGE01.frame_bytes(test)
            (root / "data/test.csv").write_bytes(content)
            manifest = {"output_sha256": {"data/test.csv": S.B.digest(content)}}
            (root / "results/run_manifest_01.json").write_bytes(S.B.json_bytes(manifest))
            guard = S.HoldoutGuard()
            try:
                observed, digest = S.load_test_once(root, train, guard)
                self.assertEqual(len(observed), len(test))
                self.assertEqual(digest, S.B.digest(content))
                self.assertEqual(guard.test_open_count, 1)
            finally:
                guard.active = False

    def test_publication_refuses_changed_accumulated_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root / "results").mkdir()
            path = root / "results/metrics_raw.csv"; path.write_bytes(b"changed\n")
            with self.assertRaisesRegex(S.ProtocolError, "no se sobrescribe"):
                S.publish(root, {}, b"new\n", {}, b"expected\n")
            self.assertEqual(path.read_bytes(), b"changed\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
