import importlib.util,json,unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("stage08_tested",ROOT/"scripts/08_tables.py")
S=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(S)

class Stage08Tests(unittest.TestCase):
    def test_manifest_outputs_and_no_access(self):
        m=json.loads((ROOT/"results/run_manifest_08.json").read_bytes())
        self.assertEqual(m["status"],"PASS"); self.assertTrue(m["protocol_complete"])
        self.assertEqual(m["raw_data_open_count"],0); self.assertEqual(m["models_loaded"],0)
        self.assertEqual(m["predictions_open_count"],0); self.assertEqual(m["blocked_attempts"],[])
        self.assertEqual(S.B.digest((ROOT/"results/metrics_raw.csv").read_bytes()),m["input_metrics_sha256"])
        for rel,digest in m["output_sha256"].items():
            self.assertEqual(S.B.digest((ROOT/rel).read_bytes()),digest)

    def test_table_shapes_and_factors(self):
        t2=pd.read_csv(ROOT/"results/tables/T2_LR_metrics.csv")
        t3=pd.read_csv(ROOT/"results/tables/T3_XGB_metrics.csv")
        t8=pd.read_csv(ROOT/"results/tables/T8_PageValues_ablation.csv")
        self.assertEqual((len(t2),len(t3),len(t8)),(12,12,84))
        for table,model in ((t2,"LR"),(t3,"XGB")):
            self.assertEqual(set(table.modelo),{model}); self.assertEqual(set(table.escenario),set(S.SCENARIOS))
            self.assertEqual(set(table.variante),set(S.VARIANTS)); self.assertTrue(table.n_cv_folds.eq(25).all())
        self.assertEqual(set(t8.metrica),set(S.METRICS)); self.assertEqual(int(t8.primary_metric.sum()),12)

    def test_T2_T3_reproduce_metrics_raw(self):
        metrics=pd.read_csv(ROOT/"results/metrics_raw.csv")
        for model,filename in (("LR","T2_LR_metrics.csv"),("XGB","T3_XGB_metrics.csv")):
            table=pd.read_csv(ROOT/"results/tables"/filename).set_index(["escenario","variante"])
            for scenario in S.SCENARIOS:
              for variant in S.VARIANTS:
                cv=metrics[(metrics.modelo==model)&(metrics.escenario==scenario)&(metrics.variante==variant)&(metrics.set=="cv")]
                test=metrics[(metrics.modelo==model)&(metrics.escenario==scenario)&(metrics.variante==variant)&(metrics.set=="test")].iloc[0]
                for metric in S.METRICS:
                    self.assertAlmostEqual(table.loc[(scenario,variant),f"{metric}_cv_mean"],cv[metric].mean(),places=14)
                    self.assertAlmostEqual(table.loc[(scenario,variant),f"{metric}_test"],test[metric],places=14)

    def test_T8_differences_are_exact(self):
        t8=pd.read_csv(ROOT/"results/tables/T8_PageValues_ablation.csv")
        np.testing.assert_allclose(t8.difference_con_minus_sin_cv_mean,
            t8.con_PageValues_cv_mean-t8.sin_PageValues_cv_mean,rtol=0,atol=5e-16)
        np.testing.assert_allclose(t8.difference_con_minus_sin_test,
            t8.con_PageValues_test-t8.sin_PageValues_test,rtol=0,atol=5e-16)
        self.assertTrue(t8.inference.eq("descriptive_only_no_new_hypothesis_test").all())

    def test_all_protocol_deliverables_exist(self):
        tables=[ROOT/"verificacion_ejecutada/T1_dataset.csv",
          ROOT/"results/tables/T2_LR_metrics.csv",ROOT/"results/tables/T3_XGB_metrics.csv",
          ROOT/"results/tables/T4_bootstrap_ci.csv",ROOT/"results/tables/T5_mcnemar.csv",
          ROOT/"results/tables/T6_nadeau_bengio.csv",ROOT/"results/tables/T7_thresholds_final.csv",
          ROOT/"results/tables/T8_PageValues_ablation.csv"]
        figures=[ROOT/f"results/figures/{name}" for name in ("F1_threshold_LR.png","F2_threshold_XGB.png",
          "F3_shap_LR.png","F4_shap_XGB.png","F5_PageValues_dependence.png","F6_auc_pr_ci.png")]
        self.assertTrue(all(path.is_file() and path.stat().st_size>0 for path in tables+figures))

    def test_article_summary_contains_cautions(self):
        text=(ROOT/"results/RESULTADOS_PARA_ARTICULO.md").read_text(encoding="utf-8")
        for phrase in ("no debe interpretarse como causal","sin validaci","no implica relevancia","PageValues"):
            self.assertIn(phrase,text)

if __name__=="__main__": unittest.main()


