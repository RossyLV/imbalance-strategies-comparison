"""Datos sinteticos exclusivamente para probar codigo, no resultados del estudio."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage04_tests", ROOT / "scripts/04_smote.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def fixture():
    rng = np.random.RandomState(42)
    frame = pd.DataFrame({c: rng.uniform(0, 10, 60) for c in S.B.STAGE01.NUMERIC})
    for col in S.B.STAGE01.CATEGORICAL:
        frame[col] = pd.Series(rng.choice(["a", "b", "c"], 60), dtype="string")
    frame["contact_cellular"] = np.arange(60) % 2
    return frame, np.array([0] * 48 + [1] * 12)


def fitted(model="LR", variant="con_duration"):
    frame, y = fixture()
    pipeline, features, numeric = S.build_pipeline(model, variant)
    with threadpool_limits(limits=1):
        pipeline.fit(frame[features], y)
    return pipeline, frame[features], y, numeric


def synthetic_metrics(scenario):
    rows = [{"modelo": m, "escenario": scenario, "variante": v, "repeat": r, "fold": f, "set": "cv",
             **{name: 0.0 for name in S.B.METRICS}, "threshold": .5}
            for m in S.B.MODELS for v in S.B.VARIANTS for r in range(1, 6) for f in range(1, 6)]
    return pd.DataFrame(rows, columns=S.B.METRIC_COLUMNS)


class SmoteTests(unittest.TestCase):
    def test_weekend_indices_and_ablation(self):
        for variant in S.B.VARIANTS:
            pipeline, features, numeric = S.build_pipeline("LR", variant)
            self.assertEqual(pipeline.named_steps["smote"].categorical_features, [0, 1, 2, 3, 4, 5, 6 + len(numeric)])
            self.assertNotIn("Subscribed", features)
            self.assertNotIn("source_row_id", features)
            self.assertEqual("duration" in features, variant == "con_duration")

    def test_model_parameters_match_baseline(self):
        for model in S.B.MODELS:
            for variant in S.B.VARIANTS:
                current, features, numeric = S.build_pipeline(model, variant)
                base, base_features, base_numeric = S.B.build_pipeline(model, variant)
                self.assertEqual(S.B.json_safe(current.named_steps["model"].get_params()),
                                 S.B.json_safe(base.named_steps["model"].get_params()))
                self.assertEqual((features, numeric), (base_features, base_numeric))
                for key, value in S.SAMPLER_PARAMS.items():
                    self.assertEqual(current.named_steps["smote"].get_params()[key], value)

    def test_instrumentation_matches_official_smotenc(self):
        frame, y = fixture()
        pipeline, features, _ = S.build_pipeline("LR", "con_duration")
        encoded = pipeline.named_steps["ordinal"].fit_transform(frame[features])
        audited = pipeline.named_steps["smote"]
        official = SMOTENC(**audited.get_params())
        with threadpool_limits(limits=1):
            ax, ay = audited.fit_resample(encoded, y)
            bx, by = official.fit_resample(encoded, y)
        np.testing.assert_array_equal(ax, bx)
        np.testing.assert_array_equal(ay, by)

    def test_original_rows_and_binary_weekend_preserved(self):
        for variant in S.B.VARIANTS:
            pipeline, frame, y, numeric = fitted(variant=variant)
            S.verify_fitted_pipeline(pipeline, frame, y, numeric, "LR")
            sampler = pipeline.named_steps["smote"]
            np.testing.assert_array_equal(np.bincount(sampler.audit_output_y_), [48, 48])
            np.testing.assert_array_equal(sampler.audit_input_X_, sampler.audit_output_X_[:60])
            self.assertTrue(set(sampler.audit_output_X_[:, -1]).issubset({0., 1.}))

    def test_validation_never_resampled_or_used_for_scaling(self):
        pipeline, frame, y, numeric = fitted()
        valid = frame.iloc[:7].copy()
        valid.loc[:, numeric] = valid[numeric] + 100000
        valid["Month"] = "solo_validacion"
        scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
        means = scaler.mean_.copy()
        with patch.object(pipeline.named_steps["smote"], "fit_resample", side_effect=AssertionError("Validacion remuestreada")):
            probability = S.predict_without_resampling(pipeline, valid)
        self.assertEqual(len(probability), 7)
        np.testing.assert_array_equal(means, scaler.mean_)
        self.assertNotIn("solo_validacion", pipeline.named_steps["ordinal"].named_transformers_["categorical"].categories_[0])
        S.verify_fitted_pipeline(pipeline, frame, y, numeric, "LR")

    def test_leaky_scaler_rejected(self):
        pipeline, frame, y, numeric = fitted()
        matrix = pipeline.named_steps["smote"].audit_output_X_[:, 6:6+len(numeric)]
        pipeline.named_steps["preprocess"].named_transformers_["numeric"].fit(np.vstack([matrix, frame[numeric] + 100]))
        with self.assertRaisesRegex(S.ProtocolError, "escalador recibio filas"):
            S.verify_fitted_pipeline(pipeline, frame, y, numeric, "LR")

    def test_weekend_missing_from_categorical_indices_rejected(self):
        pipeline, frame, y, numeric = fitted()
        pipeline.named_steps["smote"].categorical_features_ = np.array([0, 1, 2, 3, 4, 5])
        with self.assertRaisesRegex(S.ProtocolError, "contact_cellular debe incluirse"):
            S.verify_fitted_pipeline(pipeline, frame, y, numeric, "LR")

    def test_fractional_weekend_rejected(self):
        pipeline, frame, y, numeric = fitted()
        pipeline.named_steps["smote"].audit_output_X_[-1, -1] = .25
        with self.assertRaisesRegex(S.ProtocolError, "contact_cellular dejo de ser binaria"):
            S.verify_fitted_pipeline(pipeline, frame, y, numeric, "LR")

    def test_wrong_training_targets_rejected(self):
        pipeline, frame, y, numeric = fitted()
        wrong = y.copy()
        wrong[0] = 1
        with self.assertRaisesRegex(S.ProtocolError, "filas ajenas"):
            S.verify_fitted_pipeline(pipeline, frame, wrong, numeric, "LR")

    def test_reproducible_samples_and_predictions_for_both_models(self):
        for model in S.B.MODELS:
            first, frame, y, numeric = fitted(model=model)
            second, _, _, _ = fitted(model=model)
            S.verify_fitted_pipeline(first, frame, y, numeric, model)
            S.verify_fitted_pipeline(second, frame, y, numeric, model)
            np.testing.assert_array_equal(first.named_steps["smote"].audit_output_X_, second.named_steps["smote"].audit_output_X_)
            np.testing.assert_array_equal(S.predict_without_resampling(first, frame), S.predict_without_resampling(second, frame))

    def test_append_preserves_previous_bytes_and_rejects_duplicate_keys(self):
        previous = S.C.append_metrics(S.B.STAGE01.frame_bytes(synthetic_metrics("baseline")),
                                      S.B.STAGE01.frame_bytes(synthetic_metrics("class_weights")))
        current = synthetic_metrics("smote")
        combined = S.append_metrics(previous, S.B.STAGE01.frame_bytes(current))
        self.assertTrue(combined.startswith(previous))
        self.assertEqual(combined.count(b"modelo,escenario"), 1)
        current.iloc[1] = current.iloc[0]
        with self.assertRaisesRegex(S.ProtocolError, "duplicadas"):
            S.append_metrics(previous, S.B.STAGE01.frame_bytes(current))

    def test_oof_membership_and_order_verified(self):
        frame, y = fixture()
        frame["source_row_id"], frame["Subscribed"] = np.arange(len(frame)), y
        cv = {"folds": [{"repeat": i // 5 + 1, "fold": i % 5 + 1, "train_positions": fit.tolist(), "validation_positions": valid.tolist()}
                        for i, (fit, valid) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(frame, y))]}
        chunks = []
        for model in S.B.MODELS:
            for variant in S.B.VARIANTS:
                for entry in cv["folds"]:
                    valid = frame.iloc[entry["validation_positions"]]
                    chunks.append(pd.DataFrame({"modelo": model, "variante": variant, "escenario": "smote",
                        "repeat": entry["repeat"], "fold": entry["fold"], "source_row_id": valid.source_row_id,
                        "y_true": valid.Subscribed, "probability": .1, "prediction": 0, "threshold": .5}))
        oof = pd.concat(chunks, ignore_index=True)
        S.validate_oof(oof, frame, cv)
        oof.loc[0, "source_row_id"] = -123
        with self.assertRaisesRegex(S.ProtocolError, "filas de validacion"):
            S.validate_oof(oof, frame, cv)

    def test_holdout_and_raw_csv_blocked(self):
        guard = S.HoldoutGuard()
        try:
            for name in ("test.csv", "bank_additional_full.csv"):
                with self.assertRaisesRegex(S.ProtocolError, "Acceso prohibido"):
                    Path(tempfile.gettempdir(), "stage04_forbidden", name).read_bytes()
            self.assertEqual(guard.attempts, ["test.csv", "bank_additional_full.csv"])
        finally:
            guard.active = False

    def test_publication_does_not_overwrite_changed_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "results").mkdir()
            path = root / "results/metrics_raw.csv"
            path.write_bytes(b"changed\n")
            with self.assertRaisesRegex(S.ProtocolError, "no se sobrescribe"):
                S.publish(root, {}, b"new\n", {}, b"expected\n")
            self.assertEqual(path.read_bytes(), b"changed\n")
            self.assertFalse((root / "results/run_manifest_04.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
