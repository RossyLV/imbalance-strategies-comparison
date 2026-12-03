"""Etapa 04: SMOTENC dentro del train de cada fold; contact_cellular categorica, salida 0/1."""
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
import numpy as np
from imblearn.over_sampling import SMOTENC

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage03_for_smote", ROOT / "scripts/03_class_weights.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
B = C.B
require, ProtocolError = B.require, B.ProtocolError
SCENARIO, KEYS = "smote", ["modelo", "variante", "repeat", "fold"]
# Valores predeterminados de SMOTENC 0.12.4 explicitados; no se realiza tuning.
SAMPLER_PARAMS = {"sampling_strategy": "auto", "k_neighbors": 5, "random_state": 42}
WEEKEND_DECISION = {"date": "2026-11-09", "approved_by": "usuario", "message": "si confirmo",
                    "treatment": "categorical_during_SMOTENC; binary_0_1_to_model"}
OUTPUTS = ("results/smote_metrics.csv", "results/oof/smote_predictions.csv", "results/smote_fold_audit.csv",
           "results/tables/smote_cv_summary.csv", "results/tables/baseline_class_weights_smote.csv",
           "results/run_manifest_04.json")


class HoldoutGuard(B.HoldoutGuard):
    def _audit(self, event, args):
        if self.active and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.path.basename(os.fsdecode(args[0])).lower()
            if name in {"test.csv", "bank_additional_full.csv"}:
                self.attempts.append(name)
                raise ProtocolError(f"Acceso prohibido en etapa 04: {name}.")


def array_digest(values, dtype="<f8"):
    array = np.ascontiguousarray(values, dtype=dtype)
    return B.digest(B.json_bytes({"shape": list(array.shape), "dtype": dtype}) + array.tobytes())


class AuditedSMOTENC(SMOTENC):
    """Instrumenta el estimador oficial; no modifica su algoritmo ni sus parametros.

    Retiene entradas/salidas del fold en memoria para verificaciones. No tiene
    transform: imblearn omite el remuestreador cuando se hace predict_proba.
    """
    def fit_resample(self, X, y):
        self.fit_resample_calls_ = getattr(self, "fit_resample_calls_", 0) + 1
        require(self.fit_resample_calls_ == 1, "Se reutilizo el remuestreador entre ajustes.")
        self.audit_input_X_, self.audit_input_y_ = np.array(X, dtype=float, copy=True), np.array(y, copy=True)
        require(self.audit_input_y_.ndim == 1 and set(self.audit_input_y_) == {0, 1}, "Se requieren ambas clases 0/1.")
        counts = np.bincount(self.audit_input_y_.astype(int), minlength=2)
        require(counts[0] > counts[1] > 5, "Compradores deben ser minoritarios y suficientes para k_neighbors=5.")
        result_X, result_y = super().fit_resample(X, y)
        self.audit_output_X_, self.audit_output_y_ = np.array(result_X, dtype=float, copy=True), np.array(result_y, copy=True)
        n = len(y)
        require(np.isfinite(self.audit_output_X_).all(), "SMOTENC produjo valores no finitos.")
        require(np.array_equal(self.audit_input_X_, self.audit_output_X_[:n])
                and np.array_equal(self.audit_input_y_, self.audit_output_y_[:n]), "Se alteraron filas originales.")
        require(np.array_equal(np.bincount(self.audit_output_y_.astype(int), minlength=2), [counts[0], counts[0]]),
                "Balance distinto al esperado.")
        require((self.audit_output_y_[n:] == 1).all(), "Se sintetizaron filas de otra clase.")
        for index in self.categorical_features_:
            require(set(self.audit_output_X_[:, index]).issubset(set(self.audit_input_X_[:, index])),
                    "Categoria sintetica ajena al train del fold.")
        return result_X, result_y


def build_pipeline(model, variant):
    pipeline, features, numeric = B.build_pipeline(model, variant)
    categorical_indices = [*range(len(B.STAGE01.CATEGORICAL)), len(B.STAGE01.CATEGORICAL) + len(numeric)]
    pipeline.steps.insert(1, ("smote", AuditedSMOTENC(categorical_features=categorical_indices, **SAMPLER_PARAMS)))
    return pipeline, features, numeric


def verify_fitted_pipeline(pipeline, x_fit, y_fit, numeric, model):
    from imblearn.pipeline import Pipeline
    require(isinstance(pipeline, Pipeline) and [k for k, _ in pipeline.steps] == ["ordinal", "smote", "preprocess", "model"],
            "Tipo u orden del pipeline incorrecto.")
    require("Subscribed" not in x_fit and "source_row_id" not in x_fit, "Target o ID usado como predictor.")
    ordinal, sampler, preprocess = (pipeline.named_steps[k] for k in ("ordinal", "smote", "preprocess"))
    require(isinstance(sampler, AuditedSMOTENC) and sampler.fit_resample_calls_ == 1, "Numero de remuestreos incorrecto.")
    require(all(sampler.get_params()[k] == v for k, v in SAMPLER_PARAMS.items()), "Parametros SMOTENC modificados.")
    n_cat = len(B.STAGE01.CATEGORICAL)
    num_indices, weekend = list(range(n_cat, n_cat + len(numeric))), n_cat + len(numeric)
    require(list(sampler.categorical_features_) == [*range(n_cat), weekend], "Indices incorrectos; contact_cellular debe incluirse.")
    require(list(sampler.continuous_features_) == num_indices, "Indices numericos incorrectos.")
    encoded = ordinal.transform(x_fit)
    require(encoded.shape == (len(x_fit), len(x_fit.columns)), "Desalineacion de columnas.")
    require(np.array_equal(encoded[:, num_indices], x_fit[numeric].to_numpy(dtype=float))
            and np.array_equal(encoded[:, weekend], x_fit.contact_cellular), "Columnas transformadas fuera de orden.")
    require(np.array_equal(encoded, sampler.audit_input_X_) and np.array_equal(y_fit, sampler.audit_input_y_),
            "SMOTENC recibio filas ajenas al train del fold.")
    for col, cats in zip(B.STAGE01.CATEGORICAL, ordinal.named_transformers_["categorical"].categories_):
        require(set(cats) == set(x_fit[col]), "OrdinalEncoder utilizo categorias ajenas al train.")
    resampled = sampler.audit_output_X_
    require(set(resampled[:, weekend]).issubset({0., 1.}), "contact_cellular dejo de ser binaria.")
    require(sampler.nn_k_.n_samples_fit_ == int((np.asarray(y_fit) == 1).sum()), "Vecinos ajustados con filas ajenas.")
    for index, cats in enumerate(preprocess.named_transformers_["onehot"].categories_):
        require(set(cats) == set(resampled[:, index]), "OneHotEncoder no corresponde al train remuestreado.")
    if model == "LR":
        scaler = preprocess.named_transformers_["numeric"]
        require(int(scaler.n_samples_seen_) == len(resampled), "El escalador recibio filas ajenas al train remuestreado.")
        require(np.allclose(scaler.mean_, resampled[:, num_indices].mean(axis=0), rtol=1e-12, atol=1e-12)
                and np.allclose(scaler.var_, resampled[:, num_indices].var(axis=0), rtol=1e-12, atol=1e-12),
                "El escalador no coincide con el train remuestreado.")
    else:
        require(preprocess.transformers[1][1] == "passthrough", "XGBoost no debe escalar numericas.")
    for matrix in (encoded, resampled):
        transformed = preprocess.transform(matrix)
        require(len(transformed) == len(matrix) and np.isfinite(transformed).all(), "Transformacion invalida.")
        require(np.array_equal(transformed[:, -1], matrix[:, weekend]), "contact_cellular no llega como 0/1 al modelo.")
    params = pipeline.named_steps["model"].get_params()
    require(all(params[k] == v for k, v in (B.LR_PARAMS if model == "LR" else B.XGB_PARAMS).items()),
            "Hiperparametro del brief modificado.")
    require(params["class_weight"] is None if model == "LR" else params["scale_pos_weight"] is None,
            "El escenario smote no combina pesos de clase.")


def predict_without_resampling(pipeline, x_valid):
    sampler = pipeline.named_steps["smote"]
    def snapshot():
        return (sampler.fit_resample_calls_, array_digest(sampler.audit_input_X_),
                array_digest(sampler.audit_output_X_), array_digest(sampler.audit_output_y_, "<i8"))
    before = snapshot()
    transformed = pipeline.named_steps["preprocess"].transform(pipeline.named_steps["ordinal"].transform(x_valid))
    require(len(transformed) == len(x_valid) and np.isfinite(transformed).all(), "Validacion alterada.")
    require(np.array_equal(transformed[:, -1], x_valid.contact_cellular), "contact_cellular de validacion alterada.")
    require(np.array_equal(pipeline.classes_, [0, 1]), "Orden de clases incorrecto.")
    probability = pipeline.predict_proba(x_valid)[:, 1].astype(float)
    require(snapshot() == before, "Se remuestreo o modifico el train al predecir validacion.")
    require(len(probability) == len(x_valid) and np.isfinite(probability).all()
            and ((probability >= 0) & (probability <= 1)).all(), "Probabilidades invalidas.")
    return probability


def validate_oof(oof, train, cv):
    require(len(oof) == 20 * len(train) and set(oof.escenario) == {SCENARIO}, "OOF incompleto.")
    require(oof.threshold.eq(.5).all() and np.isfinite(oof.probability).all() and oof.probability.between(0, 1).all(),
            "Probabilidades o umbrales OOF invalidos.")
    require(np.array_equal(oof.prediction, (oof.probability >= .5).astype(int)), "Predicciones OOF desalineadas.")
    lookup, seen = {(e["repeat"], e["fold"]): e for e in cv["folds"]}, set()
    for key, group in oof.groupby(KEYS, sort=False):
        require(key[-2:] in lookup, "Fold OOF desconocido.")
        valid = train.iloc[lookup[key[-2:]]["validation_positions"]]
        require(np.array_equal(group.source_row_id, valid.source_row_id) and np.array_equal(group.y_true, valid.Subscribed),
                "OOF no coincide con las filas de validacion.")
        seen.add(key)
    require(seen == {(m, v, r, f) for m in B.MODELS for v in B.VARIANTS for r in range(1, 6) for f in range(1, 6)},
            "Faltan combinaciones OOF.")


def append_metrics(previous_bytes, smote_bytes):
    import pandas as pd
    previous = pd.read_csv(io.BytesIO(previous_bytes), float_precision="round_trip")
    current = pd.read_csv(io.BytesIO(smote_bytes), float_precision="round_trip")
    require(len(previous) == 200, "Se esperaban 200 filas previas.")
    C.validate_metrics(previous.iloc[:100], "baseline")
    C.validate_metrics(previous.iloc[100:], "class_weights")
    C.validate_metrics(current, SCENARIO)
    header, tail = smote_bytes.split(b"\n", 1)
    require(previous_bytes.endswith(b"\n") and previous_bytes.split(b"\n", 1)[0] == header, "CSV incompatibles.")
    combined = previous_bytes + tail
    restored = pd.read_csv(io.BytesIO(combined), float_precision="round_trip")
    require(len(restored) == 300 and set(restored["set"]) == {"cv"}, "Se requieren 300 filas CV y 0 test.")
    require(not restored.duplicated([*KEYS, "escenario", "set"]).any(), "Metricas duplicadas.")
    pd.testing.assert_frame_equal(restored.iloc[:200], previous, check_exact=True)
    pd.testing.assert_frame_equal(restored.iloc[200:].reset_index(drop=True), current, check_exact=True)
    return combined


def load_previous(root, versions):
    import pandas as pd
    train, cv, _, baseline_bytes, baseline_audit, hash02 = C.load_previous(root, versions)
    path = root / "results/run_manifest_03.json"
    require(path.is_file(), "Primero completa 03_class_weights.py.")
    raw = path.read_bytes()
    saved = json.loads(raw)
    signature = {"stage02_manifest_sha256": hash02, "script_sha256": B.digest((ROOT / "scripts/03_class_weights.py").read_bytes()),
                 "packages": versions, "python": platform.python_version(), "platform": platform.system(), "machine": platform.machine()}
    require(saved["stage"] == "03_class_weights" and saved["status"] == "PASS", "Etapa 03 incompleta.")
    require(saved["run_signature"] == signature, "Cambio el entorno, los datos o el codigo desde 03.")
    require(saved["n_total_metric_rows_cv"] == 200 and saved["n_metric_rows_test"] == 0 and saved["test_access_attempts"] == [],
            "Conteos o accesos inesperados en 03.")
    for name, digest in saved["output_sha256"].items():
        if name != "results/metrics_raw.csv":
            require(B.digest((root / name).read_bytes()) == digest, f"Salida de 03 modificada: {name}.")
    previous = C.append_metrics(baseline_bytes, (root / "results/class_weights_metrics.csv").read_bytes())
    require(B.digest(previous) == saved["output_sha256"]["results/metrics_raw.csv"], "Acumulado de 03 incorrecto.")
    cw_audit = pd.read_csv(root / "results/class_weights_fold_audit.csv").set_index(KEYS)
    return train, cv, previous, baseline_audit, cw_audit, B.digest(raw)


def publish(root, files, combined, manifest, previous):
    require((root / "results/metrics_raw.csv").read_bytes() == previous, "metrics_raw cambio; no se sobrescribe.")
    require(not any((root / name).exists() for name in OUTPUTS), "Hay salidas de 04; no se sobrescriben.")
    with tempfile.TemporaryDirectory(prefix=".stage04_", dir=root / "results") as temporary:
        staging = Path(temporary)
        for name, content in files.items():
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (staging / "metrics_raw.csv").write_bytes(combined)
        (staging / "run_manifest_04.json").write_bytes(B.json_bytes(manifest))
        require((root / "results/metrics_raw.csv").read_bytes() == previous, "Cambio concurrente de metricas.")
        for name in files:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write((staging / name).read_bytes())
        os.replace(staging / "metrics_raw.csv", root / "results/metrics_raw.csv")
        with (root / "results/run_manifest_04.json").open("xb") as handle:
            handle.write((staging / "run_manifest_04.json").read_bytes())


def show_summary(root):
    import pandas as pd
    summary = pd.read_csv(root / "results/tables/smote_cv_summary.csv")
    print("\nSMOTENC: media +/- DE muestral de 25 folds.")
    for row in summary.to_dict(orient="records"):
        print(f"{row['modelo']} | {row['variante']} | " + " | ".join(
            f"{name}={row[name+'_mean']:.6f} +/- {row[name+'_std']:.6f}" for name in B.METRICS))
    print("\nETAPA 04 COMPLETADA. metrics_raw.csv: 300 filas CV y 0 filas test.")
    print("contact_cellular 0/1 verificada; test no utilizado. Confirma la salida antes de preparar 05_threshold.")


def execute(root, versions, guard):
    import pandas as pd
    from threadpoolctl import threadpool_limits
    train, cv, previous, baseline_audit, cw_audit, hash03 = load_previous(root, versions)
    signature = {"stage03_manifest_sha256": hash03, "script_sha256": B.digest(Path(__file__).read_bytes()),
                 "packages": versions, "python": platform.python_version(), "platform": platform.system(),
                 "machine": platform.machine(), "weekend_decision": WEEKEND_DECISION}
    if any((root / name).exists() for name in OUTPUTS):
        path = root / "results/run_manifest_04.json"
        require(path.is_file(), "Hay salidas parciales de 04. Solicita revision sin borrar archivos.")
        saved = json.loads(path.read_bytes())
        require(saved["stage"] == "04_smote" and saved["status"] == "PASS" and saved["run_signature"] == signature,
                "Cambio el entorno o el codigo de 04.")
        for name, digest in saved["output_sha256"].items():
            require(B.digest((root / name).read_bytes()) == digest, f"Salida modificada: {name}.")
        print("Salidas de 04 verificadas; no se vuelve a entrenar.")
        show_summary(root)
        return
    require((root / "results/metrics_raw.csv").read_bytes() == previous, "metrics_raw no coincide con la etapa 03.")
    random.seed(42)
    np.random.seed(42)
    rows, predictions, audits, parameters = [], [], [], {}
    with threadpool_limits(limits=1):
        for model in B.MODELS:
            for variant in B.VARIANTS:
                print(f"Iniciando SMOTENC: {model} / {variant}...", flush=True)
                for entry in cv["folds"]:
                    fit, valid = train.iloc[entry["train_positions"]], train.iloc[entry["validation_positions"]]
                    require(not set(fit.source_row_id).intersection(valid.source_row_id), "Solapamiento en el fold.")
                    y_fit, y_valid = fit.Subscribed.to_numpy(dtype=int), valid.Subscribed.to_numpy(dtype=int)
                    key = (model, variant, entry["repeat"], entry["fold"])
                    fh, vh = C.verify_fold(baseline_audit.loc[key], fit.source_row_id.tolist(), valid.source_row_id.tolist())
                    C.verify_fold(cw_audit.loc[key], fit.source_row_id.tolist(), valid.source_row_id.tolist())
                    pipeline, features, numeric = build_pipeline(model, variant)
                    pipeline.fit(fit[features], y_fit)
                    verify_fitted_pipeline(pipeline, fit[features], y_fit, numeric, model)
                    probability = predict_without_resampling(pipeline, valid[features])
                    scores, labels = B.calculate_metrics(y_valid, probability)
                    identity = {"modelo": model, "escenario": SCENARIO, "variante": variant,
                                "repeat": entry["repeat"], "fold": entry["fold"]}
                    rows.append({**identity, "set": "cv", **scores, "threshold": .5})
                    predictions.append(pd.DataFrame({**identity, "source_row_id": valid.source_row_id.to_numpy(),
                        "y_true": y_valid, "probability": probability, "prediction": labels, "threshold": .5}))
                    sampler = pipeline.named_steps["smote"]
                    counts = np.bincount(sampler.audit_output_y_.astype(int), minlength=2)
                    audits.append({**identity, "seed": 42, "fit_rows": len(fit), "validation_rows": len(valid),
                        "fit_negatives": int((y_fit == 0).sum()), "fit_positives": int((y_fit == 1).sum()),
                        "resampled_rows": len(sampler.audit_output_y_), "synthetic_rows": len(sampler.audit_output_y_) - len(fit),
                        "resampled_negatives": int(counts[0]), "resampled_positives": int(counts[1]),
                        "k_neighbors": 5, "sampling_strategy": "auto", "fit_resample_calls": sampler.fit_resample_calls_,
                        "categorical_indices": json.dumps(sampler.categorical_features_.tolist()),
                        "weekend_index": len(B.STAGE01.CATEGORICAL) + len(numeric),
                        "weekend_binary_verified": True, "validation_not_resampled": True,
                        "preprocessing_train_only_verified": True, "original_rows_preserved": True, "fold_matches_previous": True,
                        "fit_ids_sha256": fh, "validation_ids_sha256": vh,
                        "encoded_fit_sha256": array_digest(sampler.audit_input_X_),
                        "resampled_features_sha256": array_digest(sampler.audit_output_X_),
                        "resampled_target_sha256": array_digest(sampler.audit_output_y_, "<i8")})
                    parameters[model] = B.json_safe(pipeline.named_steps["model"].get_params())
                    if entry["fold"] == 5:
                        print(f"  Repeticion {entry['repeat']}/5 completada.", flush=True)
                    del pipeline, sampler
    metrics, oof, audit = pd.DataFrame(rows, columns=B.METRIC_COLUMNS), pd.concat(predictions, ignore_index=True), pd.DataFrame(audits)
    C.validate_metrics(metrics, SCENARIO)
    validate_oof(oof, train, cv)
    for _, group in audit.groupby(["variante", "repeat", "fold"]):
        require(len(group) == 2 and group.resampled_features_sha256.nunique() == 1 and group.resampled_target_sha256.nunique() == 1,
                "El remuestreo difiere entre LR y XGB.")
    require(not guard.attempts, "Se intento abrir test o el CSV original.")
    metric_bytes, oof_bytes = B.STAGE01.frame_bytes(metrics), B.STAGE01.frame_bytes(oof)
    combined = append_metrics(previous, metric_bytes)
    restored = pd.read_csv(io.BytesIO(oof_bytes), float_precision="round_trip")
    validate_oof(restored, train, cv)
    np.testing.assert_array_equal(restored.probability, oof.probability)
    all_metrics = pd.read_csv(io.BytesIO(combined), float_precision="round_trip")
    files = {"results/smote_metrics.csv": metric_bytes, "results/oof/smote_predictions.csv": oof_bytes,
        "results/smote_fold_audit.csv": B.STAGE01.frame_bytes(audit),
        "results/tables/smote_cv_summary.csv": B.STAGE01.frame_bytes(B.summarize(metrics)),
        "results/tables/baseline_class_weights_smote.csv": B.STAGE01.frame_bytes(B.summarize(all_metrics))}
    manifest = {"stage": "04_smote", "status": "PASS", "run_signature": signature,
        "seeds_executed": {"python_random": 42, "numpy": 42, "LR": 42, "XGB": 42, "SMOTENC": 42},
        "n_new_metric_rows_cv": 100, "n_total_metric_rows_cv": 300, "n_metric_rows_test": 0, "n_oof_rows": len(oof),
        "threshold": .5, "summary_std_ddof": 1, "zero_division": 0, "previous_metrics_bytes_preserved": True,
        "previous_metrics_sha256": B.digest(previous), "test_access_attempts": guard.attempts, "holdout_guard_active": True,
        "parameters_from_brief": {"LR": B.LR_PARAMS, "XGB": B.XGB_PARAMS}, "effective_estimator_parameters": parameters,
        "sampler_parameters": SAMPLER_PARAMS, "sampler_defaults_explicated": ["sampling_strategy=auto", "k_neighbors=5"],
        "weekend_decision": WEEKEND_DECISION, "resampling_equal_between_models_verified": True,
        "pipeline_order": ["OrdinalEncoder", "SMOTENC", "OneHotEncoder_and_StandardScaler_LR_only", "model"],
        "execution_settings": {"threadpool_limit": 1, "xgb_n_jobs": 1, "xgb_device": "cpu"},
        "output_sha256": {**{name: B.digest(content) for name, content in files.items()}, "results/metrics_raw.csv": B.digest(combined)},
        "next_stage": "05_threshold tras confirmar salida y resolver decisiones de umbral pendientes."}
    publish(root, files, combined, manifest, previous)
    show_summary(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args, guard = parser.parse_args(), HoldoutGuard()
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
