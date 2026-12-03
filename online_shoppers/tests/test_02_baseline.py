"""Pruebas de protocolo con datos sinteticos; no son resultados del estudio."""
import copy
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage02", ROOT / "scripts/02_baseline.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


def fixture():
    frame = pd.DataFrame({column: np.arange(10, dtype=float) + i
                          for i, column in enumerate(stage.STAGE01.NUMERIC)})
    for column in stage.STAGE01.CATEGORICAL:
        frame[column] = pd.Series(["a", "b"] * 5, dtype="string")
    frame["Weekend"] = [0, 1] * 5
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
    return frame, labels


class BaselineTests(unittest.TestCase):
    def test_validation_cannot_change_scaler_or_encoder(self):
        frame, y = fixture()
        pipeline, features, numeric = stage.build_pipeline("LR", "con_PageValues")
        valid = frame.iloc[:2].copy()
        valid.loc[:, numeric] = valid[numeric] + 100000
        valid["Month"] = "categoria_solo_validacion"
        with threadpool_limits(limits=1):
            pipeline.fit(frame[features], y)
            means = pipeline.named_steps["preprocess"].named_transformers_["numeric"].mean_.copy()
            pipeline.predict_proba(valid[features])
            stage.verify_fitted_pipeline(pipeline, frame[features], valid[features], numeric, "LR")
        np.testing.assert_array_equal(means, pipeline.named_steps["preprocess"].named_transformers_["numeric"].mean_)
        self.assertNotIn("categoria_solo_validacion", pipeline.named_steps["ordinal"].named_transformers_["categorical"].categories_[0])

    def test_leaky_scaler_is_detected(self):
        frame, y = fixture()
        pipeline, features, numeric = stage.build_pipeline("LR", "con_PageValues")
        with threadpool_limits(limits=1):
            pipeline.fit(frame[features], y)
        scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
        scaler.fit(pd.concat([frame[numeric], frame[numeric] + 100]))
        with self.assertRaisesRegex(stage.ProtocolError, "escalador recibio filas"):
            stage.verify_fitted_pipeline(pipeline, frame[features], frame[features], numeric, "LR")

    def test_holdout_guard_blocks_raw_and_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            test_path = Path(temporary) / "test.csv"
            raw_path = Path(temporary) / "online_shoppers_intention.csv"
            test_path.write_text("x\n1\n")
            raw_path.write_text("x\n1\n")
            guard = stage.HoldoutGuard()
            try:
                with self.assertRaisesRegex(stage.ProtocolError, "Acceso prohibido"):
                    test_path.read_bytes()
                with self.assertRaisesRegex(stage.ProtocolError, "Acceso prohibido"):
                    pd.read_csv(raw_path)
                self.assertEqual(len(guard.attempts), 2)
            finally:
                guard.active = False

    def test_changed_training_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train.csv").write_bytes(b"x\n2\n")
            with self.assertRaisesRegex(stage.ProtocolError, "Se modifico"):
                stage.checked_bytes(root, "train.csv", {"train.csv": stage.digest(b"x\n1\n")})

    def test_fold_overlap_is_rejected(self):
        frame, y = fixture()
        frame["Revenue"] = y
        frame["source_row_id"] = np.arange(len(frame))
        splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
        folds = [{"repeat": i // 5 + 1, "fold": i % 5 + 1,
                  "train_positions": a.tolist(), "validation_positions": b.tolist()}
                 for i, (a, b) in enumerate(splitter.split(frame, y))]
        cv = {"seed": 42, "n_splits": 5, "n_repeats": 5, "folds": folds}
        stage.validate_cv(cv, frame, set())
        tampered = copy.deepcopy(cv)
        tampered["folds"][0]["train_positions"].append(tampered["folds"][0]["validation_positions"][0])
        with self.assertRaisesRegex(stage.ProtocolError, "comparten indices"):
            stage.validate_cv(tampered, frame, set())

    def test_models_keep_protocol_parameters_and_exclude_metadata(self):
        for name in stage.MODELS:
            for variant in stage.VARIANTS:
                pipeline, features, _ = stage.build_pipeline(name, variant)
                self.assertNotIn("Revenue", features)
                self.assertNotIn("source_row_id", features)
                self.assertEqual("PageValues" in features, variant == "con_PageValues")
                params = pipeline.named_steps["model"].get_params()
                expected = stage.LR_PARAMS if name == "LR" else stage.XGB_PARAMS
                for key, value in expected.items():
                    self.assertEqual(params[key], value)
                if name == "LR":
                    self.assertIsNone(params["class_weight"])
                else:
                    self.assertIsNone(params["scale_pos_weight"])

    def test_predictions_are_reproducible_with_fixed_seed(self):
        frame, y = fixture()
        with threadpool_limits(limits=1):
            for name in stage.MODELS:
                first, features, _ = stage.build_pipeline(name, "con_PageValues")
                second, _, _ = stage.build_pipeline(name, "con_PageValues")
                first.fit(frame[features], y)
                second.fit(frame[features], y)
                np.testing.assert_array_equal(first.predict_proba(frame[features]), second.predict_proba(frame[features]))

    def test_absence_of_predicted_positives_is_handled(self):
        scores, labels = stage.calculate_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.2, 0.3, 0.4]))
        self.assertEqual(scores["precision"], 0.0)
        self.assertEqual(scores["f1"], 0.0)
        self.assertEqual(scores["recall"], 0.0)
        self.assertTrue(np.isfinite(list(scores.values())).all())
        self.assertTrue((labels == 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
