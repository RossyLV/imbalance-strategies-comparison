import importlib.util
import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stage06_tested", ROOT / "scripts/06_shap.py")
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


class Stage06Tests(unittest.TestCase):
    def test_aggregation_conserves_signed_shap(self):
        values = np.array([[1., -2., 3., 4.], [-1., 5., 2., -3.]])
        result = S.aggregate_shap(values, ["A", "A", "B", "C"], ["A", "B", "C"])
        np.testing.assert_allclose(result, [[-1., 3., 4.], [4., 2., -3.]])
        np.testing.assert_allclose(result.sum(axis=1), values.sum(axis=1))

    def test_cv_selection_does_not_use_test(self):
        _, _, _, selection = S.verify_stage05(ROOT)
        self.assertEqual(set(selection.escenario), set(S.SCENARIOS))
        self.assertTrue(selection["count"].eq(25).all())
        self.assertEqual(int(selection.selected.sum()), 1)
        metrics = pd.read_csv(ROOT / "results/metrics_raw.csv")
        cv = metrics[(metrics.set == "cv") & (metrics.modelo == "XGB")
                     & (metrics.variante == "con_PageValues") & metrics.escenario.isin(S.SCENARIOS)]
        self.assertEqual(selection.loc[selection.selected, "escenario"].iloc[0],
                         cv.groupby("escenario").auc_pr.mean().idxmax())

    def test_artifacts_and_frozen_inputs(self):
        manifest = json.loads((ROOT / "results/run_manifest_06.json").read_bytes())
        self.assertEqual(manifest["status"], "PASS")
        self.assertEqual(manifest["models_explained"], 12)
        self.assertFalse(manifest["test_labels_used"])
        self.assertEqual(manifest["test_open_count"], 1)
        self.assertEqual(manifest["original_csv_attempts"], [])
        self.assertEqual(S.B.digest((ROOT / "results/metrics_raw.csv").read_bytes()),
                         manifest["metrics_raw_preserved_sha256"])
        self.assertEqual(S.B.digest((ROOT / "results/predictions/test_predictions.csv").read_bytes()),
                         manifest["frozen_predictions_preserved_sha256"])
        for relative, expected in manifest["output_sha256"].items():
            self.assertEqual(S.B.digest((ROOT / relative).read_bytes()), expected)

    def test_output_shapes_and_no_revenue_test(self):
        grouped = pd.read_csv(ROOT / "results/shap/shap_grouped_values.csv")
        importance = pd.read_csv(ROOT / "results/tables/shap_importance.csv")
        correlations = pd.read_csv(ROOT / "results/tables/shap_rank_correlations.csv")
        background = pd.read_csv(ROOT / "results/shap/background_train_ids.csv")
        self.assertEqual(len(grouped), 12 * 2441)
        self.assertEqual(len(importance), 198)
        self.assertEqual(len(correlations), 12)
        self.assertEqual(len(background), S.BACKGROUND_ROWS)
        self.assertNotIn("Revenue", grouped.columns)
        self.assertEqual(grouped.groupby(["modelo", "escenario", "variante"]).size().nunique(), 1)
        self.assertEqual(grouped.groupby(["modelo", "escenario", "variante"]).size().iloc[0], 2441)
        self.assertTrue(np.isfinite(grouped.drop(columns=["modelo", "escenario", "variante"])
                                    .dropna(axis=1).to_numpy(dtype=float)).all())

    def test_png_are_300_dpi(self):
        from PIL import Image
        for name in ("F3_shap_LR.png", "F4_shap_XGB.png", "F5_PageValues_dependence.png"):
            with Image.open(ROOT / "results/figures" / name) as image:
                self.assertAlmostEqual(image.info["dpi"][0], 300, delta=1)
                self.assertAlmostEqual(image.info["dpi"][1], 300, delta=1)


if __name__ == "__main__":
    unittest.main()
