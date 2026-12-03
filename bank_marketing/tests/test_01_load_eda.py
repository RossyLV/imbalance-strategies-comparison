"""Pruebas de integridad. Los errores se introducen solo en copias temporales."""
import contextlib
import importlib.util
import io
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage01", ROOT / "scripts/01_load_eda.py")
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class Stage01Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ROOT / "data/bank_additional_full.csv").read_bytes()
        cls.valid = stage.load_and_validate(cls.raw)

    def test_incorrect_original_count_is_rejected(self):
        altered = self.valid.iloc[:-1].to_csv(index=False).encode()
        with self.assertRaisesRegex(stage.ProtocolError, "12330 filas"):
            stage.load_and_validate(altered)

    def test_incorrect_class_distribution_is_rejected(self):
        altered = self.valid.copy()
        altered.loc[0, "Subscribed"] = 1 - altered.loc[0, "Subscribed"]
        with self.assertRaisesRegex(stage.ProtocolError, "Distribucion original"):
            stage.load_and_validate(altered.to_csv(index=False).encode())

    def test_missing_value_is_rejected(self):
        altered = self.valid.copy()
        altered.loc[0, "Month"] = None
        with self.assertRaisesRegex(stage.ProtocolError, "nulos"):
            stage.load_and_validate(altered.to_csv(index=False).encode())

    def test_extra_predictor_is_rejected(self):
        altered = self.valid.assign(accidental_target_copy=self.valid["Subscribed"])
        with self.assertRaisesRegex(stage.ProtocolError, "esquema"):
            stage.load_and_validate(altered.to_csv(index=False).encode())

    def test_overlapping_ids_are_rejected(self):
        clean = self.valid.iloc[:4].copy()
        clean.insert(0, stage.ID_COLUMN, range(4))
        with self.assertRaisesRegex(stage.ProtocolError, "indices originales compartidos"):
            stage.check_partition(clean, clean.iloc[:3], clean.iloc[2:])

    def test_equal_predictors_with_different_labels_are_rejected(self):
        import pandas as pd
        train = self.valid.iloc[[0]].copy()
        test = train.copy()
        test["Subscribed"] = 1 - test["Subscribed"]
        train.insert(0, stage.ID_COLUMN, [0])
        test.insert(0, stage.ID_COLUMN, [1])
        clean = pd.concat([train, test], ignore_index=True)
        with self.assertRaisesRegex(stage.ProtocolError, "predictores identicos"):
            stage.check_partition(clean, train, test)

    def test_incorrect_binary_encoding_is_rejected(self):
        altered = self.valid.copy()
        altered.loc[0, "contact_cellular"] = 2
        with self.assertRaisesRegex(stage.ProtocolError, "Codificacion no permitida"):
            stage.load_and_validate(altered.to_csv(index=False).encode())

    def test_end_to_end_reproducibility_and_no_overwrite(self):
        versions = stage.check_environment()
        with tempfile.TemporaryDirectory() as temporary:
            roots = [Path(temporary) / name for name in ["run_a", "run_b"]]
            for root in roots:
                (root / "data").mkdir(parents=True)
                shutil.copyfile(ROOT / "data/bank_additional_full.csv", root / "data/bank_additional_full.csv")
                with contextlib.redirect_stdout(io.StringIO()):
                    audit = stage.execute(root, versions)
                self.assertEqual(audit["status"], "PASS")
                self.assertTrue(all(audit["checks"].values()))
            for path in roots[0].rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (roots[1] / path.relative_to(roots[0])).read_bytes())
            train_path = roots[0] / "data/train.csv"
            timestamp = train_path.stat().st_mtime_ns
            with contextlib.redirect_stdout(io.StringIO()):
                stage.execute(roots[0], versions)
            self.assertEqual(timestamp, train_path.stat().st_mtime_ns)
            train_path.write_bytes(train_path.read_bytes() + b"\n")
            with self.assertRaisesRegex(stage.ProtocolError, "difiere"):
                stage.execute(roots[0], versions)


if __name__ == "__main__":
    unittest.main(verbosity=2)
