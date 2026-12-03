"""Pruebas del codigo con datos sinteticos; no son resultados del estudio."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage03_tests", ROOT / "scripts/03_class_weights.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def synthetic_metrics(scenario):
    rows = []
    for model in S.B.MODELS:
        for variant in S.B.VARIANTS:
            for repeat in range(1, 6):
                for fold in range(1, 6):
                    rows.append({"modelo": model, "escenario": scenario, "variante": variant,
                                 "repeat": repeat, "fold": fold, "set": "cv",
                                 **{m: 0.0 for m in S.B.METRICS}, "threshold": 0.5})
    return pd.DataFrame(rows, columns=S.B.METRIC_COLUMNS)


class Stage03Tests(unittest.TestCase):
    def test_lr_weights_balance_total_weight_per_class(self):
        weights = S.weights_from_fold([0] * 8 + [1] * 2)
        self.assertEqual(weights["ratio"], 4.0)
        self.assertEqual(weights["lr_negative"] * 8, 5.0)
        self.assertEqual(weights["lr_positive"] * 2, 5.0)

    def test_xgb_ratio_is_recomputed_for_each_training_fold(self):
        first, _, _, _ = S.build_weighted_pipeline("XGB", "con_PageValues", [0, 0, 0, 1])
        second, _, _, _ = S.build_weighted_pipeline("XGB", "con_PageValues", [0, 1, 1, 1])
        self.assertEqual(first.named_steps["model"].get_params()["scale_pos_weight"], 3.0)
        self.assertEqual(second.named_steps["model"].get_params()["scale_pos_weight"], 1 / 3)

    def test_invalid_targets_are_rejected(self):
        for target in ([], [0, 0], [1, 1], [0, 1, 2], [[0, 1]]):
            with self.subTest(target=target), self.assertRaises(S.ProtocolError):
                S.weights_from_fold(target)

    def test_only_weight_parameter_changes_from_baseline(self):
        for model in S.B.MODELS:
            for variant in S.B.VARIANTS:
                base, base_features, base_numeric = S.B.build_pipeline(model, variant)
                weighted, features, numeric, weights = S.build_weighted_pipeline(model, variant, [0, 0, 0, 1])
                old = S.B.json_safe(base.named_steps["model"].get_params())
                new = S.B.json_safe(weighted.named_steps["model"].get_params())
                changed = {key for key in old if old[key] != new[key]}
                self.assertEqual(changed, {"class_weight" if model == "LR" else "scale_pos_weight"})
                self.assertEqual(features, base_features)
                self.assertEqual(numeric, base_numeric)
                self.assertNotIn("source_row_id", features)
                self.assertNotIn("Revenue", features)
                self.assertEqual("PageValues" in features, variant == "con_PageValues")
                S.validate_weights(weighted, model, [0, 0, 0, 1], weights)

    def test_wrong_weight_is_detected(self):
        model, _, _, weights = S.build_weighted_pipeline("XGB", "sin_PageValues", [0, 0, 0, 1])
        model.set_params(model__scale_pos_weight=1)
        with self.assertRaisesRegex(S.ProtocolError, "Peso incorrecto"):
            S.validate_weights(model, "XGB", [0, 0, 0, 1], weights)

    def test_fold_identity_includes_row_order(self):
        previous = {"fit_ids_sha256": S.B.digest(S.B.json_bytes([3, 7, 9])),
                    "validation_ids_sha256": S.B.digest(S.B.json_bytes([4, 8]))}
        S.verify_fold(previous, [3, 7, 9], [4, 8])
        with self.assertRaises(S.ProtocolError):
            S.verify_fold(previous, [7, 3, 9], [4, 8])

    def test_append_preserves_baseline_bytes_and_rejects_duplicate_keys(self):
        base = S.B.STAGE01.frame_bytes(synthetic_metrics("baseline"))
        weighted = synthetic_metrics("class_weights")
        combined = S.append_metrics(base, S.B.STAGE01.frame_bytes(weighted))
        self.assertTrue(combined.startswith(base))
        self.assertEqual(combined.count(b"modelo,escenario"), 1)
        weighted.iloc[1] = weighted.iloc[0]
        with self.assertRaisesRegex(S.ProtocolError, "duplicadas"):
            S.append_metrics(base, S.B.STAGE01.frame_bytes(weighted))

    def test_publish_refuses_to_overwrite_changed_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "results").mkdir()
            target = root / "results/metrics_raw.csv"
            target.write_bytes(b"original changed\n")
            with self.assertRaisesRegex(S.ProtocolError, "no se sobrescribe"):
                S.publish(root, {}, b"new\n", {}, b"original\n")
            self.assertEqual(target.read_bytes(), b"original changed\n")
            self.assertFalse((root / "results/run_manifest_03.json").exists())

    def test_holdout_and_original_csv_cannot_be_opened(self):
        guard = S.HoldoutGuard()
        try:
            for name in ("test.csv", "online_shoppers_intention.csv"):
                with self.assertRaisesRegex(S.ProtocolError, "Acceso prohibido"):
                    Path(tempfile.gettempdir(), "stage03_forbidden", name).read_bytes()
            self.assertEqual(guard.attempts, ["test.csv", "online_shoppers_intention.csv"])
        finally:
            guard.active = False


if __name__ == "__main__":
    unittest.main()
