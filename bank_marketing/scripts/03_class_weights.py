"""Paso 03: LR y XGBoost con pesos calculados solo con el train de cada fold."""
from __future__ import annotations
import argparse
import importlib.util
import io
import json
import os
import platform
import random
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage02", ROOT / "scripts/02_baseline.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
require, ProtocolError = B.require, B.ProtocolError
KEYS = ["modelo", "variante", "repeat", "fold"]
SCENARIO = "class_weights"
OUTPUTS = ["results/class_weights_metrics.csv", "results/oof/class_weights_predictions.csv",
           "results/class_weights_fold_audit.csv", "results/tables/class_weights_cv_summary.csv",
           "results/tables/baseline_vs_class_weights.csv", "results/run_manifest_03.json"]


class HoldoutGuard(B.HoldoutGuard):
    def _audit(self, event, args):
        if self.active and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.path.basename(os.fsdecode(args[0])).lower()
            if name in {"test.csv", "bank_additional_full.csv"}:
                self.attempts.append(name)
                raise ProtocolError(f"Acceso prohibido en etapa 03: {name}.")


def weights_from_fold(y_fit):
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight
    y = np.asarray(y_fit)
    require(y.ndim == 1 and set(y.tolist()) == {0, 1}, "El entrenamiento debe contener ambas clases 0 y 1.")
    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    weights = {"negative_count": neg, "positive_count": pos, "ratio": neg / pos,
               "lr_negative": len(y) / (2 * neg), "lr_positive": len(y) / (2 * pos)}
    actual = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y)
    require(np.allclose(actual, [weights["lr_negative"], weights["lr_positive"]], rtol=0, atol=1e-14),
            "No coincide la formula de pesos de clase.")
    return weights


def build_weighted_pipeline(model, variant, y_fit):
    pipeline, features, numeric = B.build_pipeline(model, variant)
    weights = weights_from_fold(y_fit)
    if model == "LR":
        pipeline.set_params(model__class_weight="balanced")
    else:
        pipeline.set_params(model__scale_pos_weight=weights["ratio"])
    return pipeline, features, numeric, weights


def validate_weights(pipeline, model, y_fit, weights):
    require(weights == weights_from_fold(y_fit), "Los pesos no corresponden al entrenamiento del fold.")
    params = pipeline.named_steps["model"].get_params()
    expected = B.LR_PARAMS if model == "LR" else B.XGB_PARAMS
    require(all(params[k] == v for k, v in expected.items()), "Se altero un hiperparametro del brief.")
    if model == "LR":
        require(params["class_weight"] == "balanced", "LR debe usar class_weight='balanced'.")
    else:
        require(params["scale_pos_weight"] == weights["ratio"], "Peso incorrecto en XGBoost.")


def validate_metrics(frame, scenario):
    import numpy as np
    require(list(frame.columns) == B.METRIC_COLUMNS and len(frame) == 100, "Esquema o cantidad de metricas incorrectos.")
    require(set(frame.escenario) == {scenario} and set(frame["set"]) == {"cv"}, "Escenario o conjunto incorrectos.")
    require(frame.threshold.eq(0.5).all(), "El umbral debe seguir en 0.5.")
    require(not frame.duplicated([*KEYS, "escenario", "set"]).any(), "Claves duplicadas en metricas.")
    expected = {(m, v, r, f) for m in B.MODELS for v in B.VARIANTS for r in range(1, 6) for f in range(1, 6)}
    require(set(frame[KEYS].itertuples(index=False, name=None)) == expected, "Faltan combinaciones o folds.")
    require(np.isfinite(frame[list(B.METRICS)].to_numpy()).all(), "Metricas no finitas.")


def append_metrics(baseline_bytes, weighted_bytes):
    import pandas as pd
    baseline = pd.read_csv(io.BytesIO(baseline_bytes), float_precision="round_trip")
    weighted = pd.read_csv(io.BytesIO(weighted_bytes), float_precision="round_trip")
    validate_metrics(baseline, "baseline")
    validate_metrics(weighted, SCENARIO)
    require(baseline_bytes.endswith(b"\n"), "Formato de baseline modificado.")
    base_header = baseline_bytes.split(b"\n", 1)[0]
    weight_header, tail = weighted_bytes.split(b"\n", 1)
    require(base_header == weight_header, "Cabeceras incompatibles.")
    combined = baseline_bytes + tail
    restored = pd.read_csv(io.BytesIO(combined), float_precision="round_trip")
    require(len(restored) == 200 and set(restored["set"]) == {"cv"}, "Se esperaban 200 filas CV.")
    pd.testing.assert_frame_equal(restored.iloc[:100].reset_index(drop=True), baseline, check_exact=True)
    pd.testing.assert_frame_equal(restored.iloc[100:].reset_index(drop=True), weighted, check_exact=True)
    return combined


def validate_oof(oof, train):
    import numpy as np
    require(len(oof) == len(train) * 20 and set(oof.escenario) == {SCENARIO}, "OOF incompleto o de otro escenario.")
    require(oof.threshold.eq(0.5).all(), "Umbral OOF incorrecto.")
    require(np.isfinite(oof.probability).all() and oof.probability.between(0, 1).all(), "Probabilidades invalidas.")
    require(np.array_equal(oof.prediction, (oof.probability.to_numpy() >= 0.5).astype(int)), "Etiquetas predichas desalineadas.")
    expected = train.set_index("source_row_id").Subscribed.sort_index()
    groups = set()
    for key, group in oof.groupby(["modelo", "variante", "repeat"]):
        groups.add(key)
        require(len(group) == len(train) and not group.source_row_id.duplicated().any(), "OOF repite u omite filas.")
        actual = group.set_index("source_row_id").y_true.sort_index()
        require(actual.index.equals(expected.index) and np.array_equal(actual, expected), "OOF y target desalineados.")
    require(groups == {(m, v, r) for m in B.MODELS for v in B.VARIANTS for r in range(1, 6)}, "Grupos OOF incorrectos.")


def load_previous(root, versions):
    import pandas as pd
    train, cv, _, hash01 = B.load_training(root, versions)
    require((root / "results/run_manifest_02.json").is_file(), "Primero completa la etapa 02.")
    raw = (root / "results/run_manifest_02.json").read_bytes()
    manifest = json.loads(raw)
    require(manifest["stage"] == "02_baseline" and manifest["status"] == "PASS", "Etapa 02 incompleta.")
    signature = {"stage01_manifest_sha256": hash01,
                 "script_sha256": B.digest((ROOT / "scripts/02_baseline.py").read_bytes()),
                 "requirements_02_sha256": B.digest((ROOT / "requirements_02.txt").read_bytes()),
                 "packages": versions, "python": platform.python_version(),
                 "platform": platform.system(), "machine": platform.machine()}
    require(manifest["run_signature"] == signature, "El entorno, los datos o el codigo cambiaron desde 02.")
    require(manifest["n_metric_rows_cv"] == 100 and manifest["n_metric_rows_test"] == 0,
            "Conteo inesperado en el manifiesto 02.")
    require(manifest["test_access_attempts"] == [], "02 registra accesos prohibidos.")
    for name, expected in manifest["output_sha256"].items():
        if name != "results/metrics_raw.csv":
            require(B.digest((root / name).read_bytes()) == expected, f"Salida de 02 modificada: {name}.")
    baseline_bytes = (root / "results/baseline_metrics.csv").read_bytes()
    baseline = pd.read_csv(io.BytesIO(baseline_bytes), float_precision="round_trip")
    validate_metrics(baseline, "baseline")
    audit = pd.read_csv(root / "results/baseline_fold_audit.csv")
    require(len(audit) == 100 and not audit.duplicated(KEYS).any(), "Auditoria baseline incorrecta.")
    return train, cv, baseline, baseline_bytes, audit.set_index(KEYS), B.digest(raw)


def verify_fold(previous, fit_ids, valid_ids):
    fit_hash, valid_hash = B.digest(B.json_bytes(fit_ids)), B.digest(B.json_bytes(valid_ids))
    require(fit_hash == previous["fit_ids_sha256"] and valid_hash == previous["validation_ids_sha256"],
            "Las filas o el orden del fold difieren del baseline.")
    return fit_hash, valid_hash


def show_summary(root):
    import pandas as pd
    summary = pd.read_csv(root / "results/tables/class_weights_cv_summary.csv")
    print("\nPESOS DE CLASE: media +/- DE muestral de 25 folds.")
    for row in summary.to_dict(orient="records"):
        print(f"{row['modelo']} | {row['variante']} | " + " | ".join(
            f"{name}={row[name+'_mean']:.6f} +/- {row[name+'_std']:.6f}" for name in B.METRICS))
    print("\nETAPA 03 COMPLETADA. metrics_raw.csv: 200 filas CV y 0 filas test.")
    print("Baseline conservado; test no utilizado. Confirma la salida antes de continuar con 04_smote.")


def publish(root, files, combined, manifest, previous):
    require((root / "results/metrics_raw.csv").read_bytes() == previous, "metrics_raw cambio; no se sobrescribe.")
    require(not any((root / name).exists() for name in OUTPUTS), "Hay salidas de 03; no se sobrescriben.")
    with tempfile.TemporaryDirectory(prefix=".stage03_", dir=root / "results") as temporary:
        staging = Path(temporary)
        for name, content in files.items():
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (staging / "metrics_raw.csv").write_bytes(combined)
        (staging / "run_manifest_03.json").write_bytes(B.json_bytes(manifest))
        require((root / "results/metrics_raw.csv").read_bytes() == previous, "Cambio concurrente de metricas.")
        for name in files:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write((staging / name).read_bytes())
        os.replace(staging / "metrics_raw.csv", root / "results/metrics_raw.csv")
        with (root / "results/run_manifest_03.json").open("xb") as handle:
            handle.write((staging / "run_manifest_03.json").read_bytes())


def execute(root, versions, guard):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    train, cv, baseline, original, baseline_audit, prior_hash = load_previous(root, versions)
    signature = {"stage02_manifest_sha256": prior_hash, "script_sha256": B.digest(Path(__file__).read_bytes()),
                 "packages": versions, "python": platform.python_version(),
                 "platform": platform.system(), "machine": platform.machine()}
    if any((root / name).exists() for name in OUTPUTS):
        path = root / "results/run_manifest_03.json"
        require(path.is_file(), "Hay salidas parciales de 03. Solicita revision sin borrar archivos.")
        saved = json.loads(path.read_bytes())
        require(saved["status"] == "PASS" and saved["run_signature"] == signature, "Cambio el entorno o el codigo de 03.")
        for name, expected in saved["output_sha256"].items():
            require(B.digest((root / name).read_bytes()) == expected, f"Salida modificada: {name}.")
        print("Salidas de 03 verificadas; no se vuelve a entrenar.")
        show_summary(root)
        return
    require((root / "results/metrics_raw.csv").read_bytes() == original, "metrics_raw no contiene solo el baseline de 02.")
    random.seed(42)
    np.random.seed(42)
    metric_rows, prediction_frames, audit_rows = [], [], []
    with threadpool_limits(limits=1):
        for model in B.MODELS:
            for variant in B.VARIANTS:
                print(f"Iniciando pesos de clase: {model} / {variant}...", flush=True)
                for entry in cv["folds"]:
                    fit, valid = train.iloc[entry["train_positions"]], train.iloc[entry["validation_positions"]]
                    y_fit, y_valid = fit.Subscribed.to_numpy(dtype=int), valid.Subscribed.to_numpy(dtype=int)
                    key = (model, variant, entry["repeat"], entry["fold"])
                    require(not set(fit.source_row_id).intersection(valid.source_row_id), "Indices compartidos en el fold.")
                    fit_hash, valid_hash = verify_fold(baseline_audit.loc[key], fit.source_row_id.tolist(), valid.source_row_id.tolist())
                    pipeline, features, numeric, weights = build_weighted_pipeline(model, variant, y_fit)
                    pipeline.fit(fit[features], y_fit)
                    B.verify_fitted_pipeline(pipeline, fit[features], valid[features], numeric, model)
                    validate_weights(pipeline, model, y_fit, weights)
                    require(np.array_equal(pipeline.classes_, [0, 1]), "Orden de clases inesperado.")
                    probability = pipeline.predict_proba(valid[features])[:, 1].astype(float)
                    require(len(probability) == len(valid) and np.isfinite(probability).all()
                            and ((probability >= 0) & (probability <= 1)).all(), "Probabilidades invalidas.")
                    scores, prediction = B.calculate_metrics(y_valid, probability)
                    identity = {"modelo": model, "escenario": SCENARIO, "variante": variant,
                                "repeat": entry["repeat"], "fold": entry["fold"]}
                    metric_rows.append({**identity, "set": "cv", **scores, "threshold": 0.5})
                    prediction_frames.append(pd.DataFrame({**identity, "source_row_id": valid.source_row_id.to_numpy(),
                                                           "y_true": y_valid, "probability": probability,
                                                           "prediction": prediction, "threshold": 0.5}))
                    audit_rows.append({**identity, "seed": 42, "fit_rows": len(fit), "validation_rows": len(valid),
                                       "fit_negatives": weights["negative_count"], "fit_positives": weights["positive_count"],
                                       "fit_class_ratio": weights["ratio"],
                                       "weight_mode": "balanced" if model == "LR" else "scale_pos_weight",
                                       "negative_weight": weights["lr_negative"] if model == "LR" else 1.0,
                                       "positive_weight": weights["lr_positive"] if model == "LR" else weights["ratio"],
                                       "fit_ids_sha256": fit_hash, "validation_ids_sha256": valid_hash,
                                       "fold_matches_baseline": True, "weights_from_fit_only": True,
                                       "preprocessing_verified": True, "resampling_applied": False})
                    if entry["fold"] == 5:
                        print(f"  Repeticion {entry['repeat']}/5 completada.", flush=True)
                    del pipeline
    metrics = pd.DataFrame(metric_rows, columns=B.METRIC_COLUMNS)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    validate_metrics(metrics, SCENARIO)
    validate_oof(predictions, train)
    require(not guard.attempts, "Se intento acceder al test o al CSV original.")
    weighted_bytes = B.STAGE01.frame_bytes(metrics)
    combined = append_metrics(original, weighted_bytes)
    oof_bytes = B.STAGE01.frame_bytes(predictions)
    restored = pd.read_csv(io.BytesIO(oof_bytes), float_precision="round_trip")
    validate_oof(restored, train)
    np.testing.assert_array_equal(restored.probability, predictions.probability)
    files = {"results/class_weights_metrics.csv": weighted_bytes,
             "results/oof/class_weights_predictions.csv": oof_bytes,
             "results/class_weights_fold_audit.csv": B.STAGE01.frame_bytes(pd.DataFrame(audit_rows)),
             "results/tables/class_weights_cv_summary.csv": B.STAGE01.frame_bytes(B.summarize(metrics)),
             "results/tables/baseline_vs_class_weights.csv": B.STAGE01.frame_bytes(B.summarize(pd.concat([baseline, metrics], ignore_index=True)))}
    manifest = {"stage": "03_class_weights", "status": "PASS", "run_signature": signature,
                "seeds_executed": {"python_random": 42, "numpy": 42, "LR": 42, "XGB": 42},
                "n_new_metric_rows_cv": 100, "n_total_metric_rows_cv": 200, "n_metric_rows_test": 0,
                "n_oof_rows": len(predictions), "threshold": 0.5, "summary_std_ddof": 1, "zero_division": 0,
                "baseline_bytes_preserved": True, "baseline_metrics_sha256": B.digest(original),
                "test_access_attempts": guard.attempts, "holdout_guard_active": True,
                "parameters_from_brief": {"LR": {**B.LR_PARAMS, "class_weight": "balanced"},
                                          "XGB": {**B.XGB_PARAMS, "scale_pos_weight": "negativos_fit/positivos_fit"}},
                "weight_formulas": {"LR": "n_fit/(2*n_clase_fit)", "XGB": "negativos_fit/positivos_fit"},
                "execution_settings": {"threadpool_limit": 1, "xgb_n_jobs": 1, "xgb_device": "cpu"},
                "output_sha256": {**{name: B.digest(value) for name, value in files.items()}, "results/metrics_raw.csv": B.digest(combined)},
                "next_stage": "04_smote, tras confirmacion del usuario."}
    publish(root, files, combined, manifest, original)
    show_summary(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args = parser.parse_args()
    guard = HoldoutGuard()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            execute(args.project_root.resolve(), B.check_environment(), guard)
    except (ProtocolError, ValueError, OSError, AssertionError, KeyError, Warning) as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
