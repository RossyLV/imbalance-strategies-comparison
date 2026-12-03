import importlib.util, json, unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("stage07_tested",ROOT/"scripts/07_stats.py")
S=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(S)

class Stage07Tests(unittest.TestCase):
    def test_holm_known_example(self):
        actual=S.holm_adjust([.01,.04,.03,.002])
        np.testing.assert_allclose(actual,[.03,.06,.06,.008],rtol=0,atol=1e-15)

    def test_manifest_and_frozen_inputs(self):
        m=json.loads((ROOT/"results/run_manifest_07.json").read_bytes())
        self.assertEqual(m["status"],"PASS"); self.assertEqual(m["test_csv_open_count"],0)
        self.assertEqual(m["models_loaded"],0); self.assertEqual(m["blocked_attempts"],[])
        self.assertEqual(m["bootstrap_rejected_single_class_draws"],0)
        self.assertEqual(S.B.digest((ROOT/"results/metrics_raw.csv").read_bytes()),m["input_sha256"]["results/metrics_raw.csv"])
        self.assertEqual(S.B.digest((ROOT/"results/predictions/test_predictions.csv").read_bytes()),m["input_sha256"]["results/predictions/test_predictions.csv"])
        for rel,digest in m["output_sha256"].items():
            self.assertEqual(S.B.digest((ROOT/rel).read_bytes()),digest)

    def test_shapes_and_bootstrap_pairing(self):
        m=json.loads((ROOT/"results/run_manifest_07.json").read_bytes())
        self.assertEqual(m["raw_rows"],{"bootstrap":144000,"mcnemar":164720,"nadeau_bengio":500,"total":309220})
        raw=pd.read_csv(ROOT/"results/stats_raw.csv",low_memory=False)
        b=raw[raw.analisis=="bootstrap"]
        self.assertEqual(len(b),144000)
        counts=b.groupby(["modelo","escenario","variante","metrica"]).replicate.nunique()
        self.assertTrue(counts.eq(2000).all()); self.assertEqual(len(counts),72)
        # Las diferencias baseline deben ser exactamente cero por usar la misma remuestra.
        self.assertTrue(b[b.escenario=="baseline"].difference_vs_baseline.eq(0).all())

    def test_T4_threshold_auc_duplicates_parent(self):
        t4=pd.read_csv(ROOT/"results/tables/T4_bootstrap_ci.csv")
        self.assertEqual(len(t4),72)
        for model in S.MODELS:
          for variant in S.VARIANTS:
            for metric in ("auc_pr","auc_roc"):
              part=t4[(t4.modelo==model)&(t4.variante==variant)&(t4.metrica==metric)].set_index("escenario")
              self.assertEqual(part.loc["cw_threshold","estimacion_test"],part.loc["class_weights","estimacion_test"])
              self.assertEqual(part.loc["smote_threshold","estimacion_test"],part.loc["smote","estimacion_test"])
              self.assertEqual(part.loc["baseline_threshold","estimacion_test"],part.loc["baseline","estimacion_test"])

    def test_T5_and_T6_formulas(self):
        t5=pd.read_csv(ROOT/"results/tables/T5_mcnemar.csv")
        t6=pd.read_csv(ROOT/"results/tables/T6_nadeau_bengio.csv")
        self.assertEqual((len(t5),len(t6)),(20,20))
        for frame in (t5,t6):
            self.assertTrue(frame.p_holm.ge(frame.p_raw-1e-15).all())
            self.assertTrue(frame.p_holm.between(0,1).all())
            self.assertTrue(frame.holm_family_size.eq(5).all())
        np.testing.assert_allclose(t6.corrected_standard_error,
            np.sqrt(S.CORRECTION*t6.sample_std_difference**2),rtol=1e-14,atol=1e-15)
        self.assertTrue(t6.degrees_of_freedom.eq(24).all())
        np.testing.assert_allclose(t6.correction_factor,S.CORRECTION,rtol=0,atol=1e-15)

    def test_F6_is_300_dpi(self):
        from PIL import Image
        with Image.open(ROOT/"results/figures/F6_auc_pr_ci.png") as image:
            self.assertAlmostEqual(image.info["dpi"][0],300,delta=1)
            self.assertAlmostEqual(image.info["dpi"][1],300,delta=1)

if __name__=="__main__": unittest.main()
