"""Etapa 05: umbrales anidados, modelos finales y unica evaluacion de test."""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import pickle
import random
import sys
import tempfile
import warnings
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("stage04_for_threshold", ROOT / "scripts/04_smote.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
C, B = D.C, D.B
require, ProtocolError = B.require, B.ProtocolError
SEED, INNER_SPLITS = 42, 5
TREATMENTS = ("class_weights", "smote", "baseline")
THRESHOLD_SCENARIOS = {"class_weights": "cw_threshold", "smote": "smote_threshold",
                       "baseline": "baseline_threshold"}
ALL_SCENARIOS = ("baseline", "class_weights", "smote", "cw_threshold", "smote_threshold", "baseline_threshold")
PROVENANCE = ("baseline_threshold (solo umbral) no figuraba en el protocolo escrito inicial (BRIEF_v2, 5 escenarios); se agrego despues de observar los resultados y se ejecuta con el mismo protocolo anidado que cw_threshold y smote_threshold.")
KEYS = ["modelo", "variante", "repeat", "fold"]
DECISION = {"approved_by": "usuario", "date": "2026-11-10", "message": "ok dame el paso 5",
            "inner_cv": "StratifiedKFold(5,shuffle=True,random_state=42)",
            "tie_break": "max_f1_then_max_recall_then_min_threshold",
            "final_threshold": "median_of_5_repeat_thresholds", "test_evaluation": "once_after_selection"}
EXTRA_VERSIONS = {"matplotlib": "3.9.2", "contourpy": "1.3.0", "cycler": "0.12.1",
                  "fonttools": "4.54.1", "kiwisolver": "1.4.7", "packaging": "24.1",
                  "pillow": "11.0.0", "pyparsing": "3.2.0"}
BASE_OUTPUTS = ("results/threshold_cv_metrics.csv", "results/test_metrics.csv",
    "results/predictions/test_predictions.csv", "results/threshold_nested_audit.csv",
    "results/tables/T7_thresholds_by_repeat.csv", "results/tables/T7_thresholds_final.csv",
    "results/figures/F1_threshold_LR.png", "results/figures/F2_threshold_XGB.png",
    "results/run_manifest_05.json")
MODEL_PATHS = tuple(f"results/models/final/{scenario}_{model}_{variant}.joblib"
    for scenario in ("baseline", "class_weights", "smote") for model in B.MODELS for variant in B.VARIANTS)
OUTPUTS = (*BASE_OUTPUTS, *MODEL_PATHS)


class HoldoutGuard(B.HoldoutGuard):
    """Bloquea test hasta la fase final y cuenta su unica apertura."""
    def __init__(self):
        self.allow_test = False
        self.test_open_count = 0
        self.original_attempts = []
        super().__init__()

    def _audit(self, event, args):
        if not self.active or event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        name = os.path.basename(os.fsdecode(args[0])).lower()
        if name == "bank_additional_full.csv":
            self.original_attempts.append(name)
            raise ProtocolError("Acceso prohibido al CSV original en etapa 05.")
        if name == "test.csv":
            if not self.allow_test:
                self.attempts.append(name)
                raise ProtocolError("Test bloqueado antes de cerrar umbrales y modelos finales.")
            self.test_open_count += 1
            require(self.test_open_count == 1, "test.csv se intento abrir mas de una vez.")


def check_environment():
    base = B.check_environment()
    full = dict(base)
    for name, expected in EXTRA_VERSIONS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ProtocolError(f"Falta {name}. Ejecuta pip install -r requirements_05.txt.") from exc
        require(actual == expected, f"Version incorrecta de {name}: {actual}; se requiere {expected}.")
        full[name] = actual
    return base, full


def select_threshold(y_true, probability):
    """Maximiza F1; desempata por recall y después por menor umbral."""
    from sklearn.metrics import precision_recall_curve
    y, probability = np.asarray(y_true, dtype=int), np.asarray(probability, dtype=float)
    require(y.ndim == probability.ndim == 1 and len(y) == len(probability) and set(y) == {0, 1},
            "Etiquetas o probabilidades invalidas para elegir umbral.")
    require(np.isfinite(probability).all() and ((0 <= probability) & (probability <= 1)).all(), "Probabilidades invalidas.")
    precision, recall, thresholds = precision_recall_curve(y, probability, drop_intermediate=False)
    require(len(thresholds) > 0 and len(precision) == len(thresholds) + 1, "Curva precision-recall vacia.")
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    max_f1 = f1.max()
    candidates = np.flatnonzero(f1 == max_f1)
    max_recall = recall[:-1][candidates].max()
    candidates = candidates[recall[:-1][candidates] == max_recall]
    chosen = candidates[np.argmin(thresholds[candidates])]
    return {"threshold": float(thresholds[chosen]), "selection_f1": float(f1[chosen]),
            "selection_precision": float(precision[chosen]), "selection_recall": float(recall[chosen]),
            "candidate_thresholds": int(len(thresholds)), "f1_ties": int((f1 == max_f1).sum()),
            "tie_rule": DECISION["tie_break"]}


def calculate_metrics(y_true, probability, threshold):
    from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score,
        recall_score, matthews_corrcoef, brier_score_loss)
    prediction = (np.asarray(probability) >= threshold).astype(int)
    scores = {"auc_pr": float(average_precision_score(y_true, probability)),
        "auc_roc": float(roc_auc_score(y_true, probability)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "brier": float(brier_score_loss(y_true, probability))}
    require(np.isfinite(list(scores.values())).all(), "Metrica no finita.")
    return scores, prediction


def build_treatment_pipeline(treatment, model, variant, y_fit):
    if treatment == "class_weights":
        pipeline, features, numeric, weights = C.build_weighted_pipeline(model, variant, y_fit)
        return pipeline, features, numeric, weights
    if treatment == "baseline":
        pipeline, features, numeric = B.build_pipeline(model, variant)
        return pipeline, features, numeric, None
    require(treatment == "smote", "Tratamiento de umbral desconocido.")
    pipeline, features, numeric = D.build_pipeline(model, variant)
    return pipeline, features, numeric, None


def fit_and_verify(treatment, model, variant, fit, valid):
    y_fit = fit.Subscribed.to_numpy(dtype=int)
    pipeline, features, numeric, weights = build_treatment_pipeline(treatment, model, variant, y_fit)
    pipeline.fit(fit[features], y_fit)
    if treatment == "class_weights":
        B.verify_fitted_pipeline(pipeline, fit[features], valid[features], numeric, model)
        C.validate_weights(pipeline, model, y_fit, weights)
    elif treatment == "baseline":
        B.verify_fitted_pipeline(pipeline, fit[features], valid[features], numeric, model)
    else:
        D.verify_fitted_pipeline(pipeline, fit[features], y_fit, numeric, model)
    return pipeline, features, numeric


def predict_probability(treatment, pipeline, frame, features):
    probability = (D.predict_without_resampling(pipeline, frame[features]) if treatment == "smote"
                   else pipeline.predict_proba(frame[features])[:, 1].astype(float))
    require(len(probability) == len(frame) and np.isfinite(probability).all()
            and ((0 <= probability) & (probability <= 1)).all(), "Probabilidades invalidas.")
    return probability


def nested_threshold(outer_fit, treatment, model, variant):
    from sklearn.model_selection import StratifiedKFold
    y = outer_fit.Subscribed.to_numpy(dtype=int)
    splitter = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED)
    probability, coverage, fold_records = np.empty(len(outer_fit), dtype=float), np.zeros(len(outer_fit), dtype=int), []
    for inner_fold, (fit_pos, valid_pos) in enumerate(splitter.split(outer_fit, y), 1):
        fit, valid = outer_fit.iloc[fit_pos], outer_fit.iloc[valid_pos]
        require(not set(fit.source_row_id).intersection(valid.source_row_id), "Fuga en CV interna.")
        pipeline, features, _ = fit_and_verify(treatment, model, variant, fit, valid)
        probability[valid_pos] = predict_probability(treatment, pipeline, valid, features)
        coverage[valid_pos] += 1
        fold_records.append({"inner_fold": inner_fold,
            "fit_ids_sha256": B.digest(B.json_bytes(fit.source_row_id.tolist())),
            "validation_ids_sha256": B.digest(B.json_bytes(valid.source_row_id.tolist())),
            "fit_rows": len(fit), "validation_rows": len(valid)})
        del pipeline
    require((coverage == 1).all(), "OOF interno no cubre exactamente una vez cada fila.")
    selected = select_threshold(y, probability)
    selected.update({"inner_oof_rows": len(y), "inner_oof_probability_sha256": D.array_digest(probability),
                     "inner_oof_target_sha256": D.array_digest(y, "<i8"),
                     "inner_folds_sha256": B.digest(B.json_bytes(fold_records))})
    return selected


def validate_parent_oof(frame, train, cv, scenario):
    require(len(frame) == len(train) * 20 and set(frame.escenario) == {scenario}, "OOF previo incompleto.")
    lookup = {(e["repeat"], e["fold"]): e for e in cv["folds"]}
    for key, group in frame.groupby(KEYS, sort=False):
        valid = train.iloc[lookup[key[-2:]]["validation_positions"]]
        require(np.array_equal(group.source_row_id, valid.source_row_id)
                and np.array_equal(group.y_true, valid.Subscribed), "OOF previo desalineado.")


def load_previous(root, base_versions):
    import pandas as pd
    train, cv, stage03_bytes, baseline_audit, cw_audit, hash03 = D.load_previous(root, base_versions)
    path = root / "results/run_manifest_04.json"
    require(path.is_file(), "Primero completa 04_smote.py.")
    raw, saved = path.read_bytes(), json.loads(path.read_bytes())
    signature = {"stage03_manifest_sha256": hash03,
        "script_sha256": B.digest((ROOT / "scripts/04_smote.py").read_bytes()), "packages": base_versions,
        "python": platform.python_version(), "platform": platform.system(), "machine": platform.machine(),
        "weekend_decision": D.WEEKEND_DECISION}
    require(saved["stage"] == "04_smote" and saved["status"] == "PASS" and saved["run_signature"] == signature,
            "Etapa 04, codigo o entorno no coinciden.")
    require(saved["n_total_metric_rows_cv"] == 300 and saved["n_metric_rows_test"] == 0
            and saved["test_access_attempts"] == [], "Conteos o accesos inesperados en 04.")
    for name, digest in saved["output_sha256"].items():
        if name != "results/metrics_raw.csv":
            require(B.digest((root / name).read_bytes()) == digest, f"Salida de 04 modificada: {name}.")
    previous = D.append_metrics(stage03_bytes, (root / "results/smote_metrics.csv").read_bytes())
    require(B.digest(previous) == saved["output_sha256"]["results/metrics_raw.csv"], "Acumulado 04 incorrecto.")
    parent_oof = {"class_weights": pd.read_csv(root / "results/oof/class_weights_predictions.csv", float_precision="round_trip"),
                  "smote": pd.read_csv(root / "results/oof/smote_predictions.csv", float_precision="round_trip"),
                  "baseline": pd.read_csv(root / "results/oof/baseline_predictions.csv", float_precision="round_trip")}
    for scenario, frame in parent_oof.items():
        validate_parent_oof(frame, train, cv, scenario)
    return train, cv, previous, parent_oof, B.digest(raw)


def load_test_once(root, train, guard):
    import pandas as pd
    manifest = json.loads((root / "results/run_manifest_01.json").read_bytes())
    guard.allow_test = True
    try:
        content = B.checked_bytes(root, "data/test.csv", manifest["output_sha256"])
    finally:
        guard.allow_test = False
    require(guard.test_open_count == 1 and guard.attempts == [] and guard.original_attempts == [], "Acceso a holdout incorrecto.")
    test = pd.read_csv(io.BytesIO(content), dtype={c: "string" for c in B.STAGE01.CATEGORICAL}, float_precision="round_trip")
    require(list(test.columns) == list(train.columns) and not test.isna().any().any(), "Esquema o nulos inesperados en test.")
    require(set(test.Subscribed) == {0, 1} and set(test.contact_cellular).issubset({0, 1}), "Clases o contact_cellular invalidas en test.")
    require(not test.source_row_id.duplicated().any() and not set(test.source_row_id).intersection(train.source_row_id), "Fuga de IDs train/test.")
    require(not test[B.STAGE01.COLUMNS].duplicated().any(), "Duplicados internos en test.")
    require(not pd.concat([train[B.STAGE01.COLUMNS], test[B.STAGE01.COLUMNS]]).duplicated(keep=False).any(),
            "Filas duplicadas entre train y test.")
    return test, B.digest(content)


def make_figures(parent_oof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    outputs = {}
    for model, figure_name in (("LR", "F1_threshold_LR.png"), ("XGB", "F2_threshold_XGB.png")):
        fig, axes = plt.subplots(len(TREATMENTS), 2, figsize=(12, 4.5 * len(TREATMENTS)), sharex=True, sharey=True)
        for row, treatment in enumerate(TREATMENTS):
            for col, variant in enumerate(B.VARIANTS):
                group = parent_oof[treatment]
                group = group[(group.modelo == model) & (group.variante == variant)]
                precision, recall, thresholds = precision_recall_curve(group.y_true, group.probability, drop_intermediate=False)
                denominator = precision[:-1] + recall[:-1]
                f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                               out=np.zeros_like(denominator), where=denominator != 0)
                ax = axes[row, col]
                ax.plot(thresholds, f1, label="F1", linewidth=1.4)
                ax.plot(thresholds, recall[:-1], label="Recall", linewidth=1.2)
                ax.plot(thresholds, precision[:-1], label="Precision", linewidth=1.2)
                ax.set_title(f"{treatment} | {variant}", fontsize=9)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.25)
                if row == len(TREATMENTS) - 1: ax.set_xlabel("Umbral")
                if col == 0: ax.set_ylabel("Metrica")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3)
        fig.suptitle(f"{model}: F1, recall y precision vs umbral (OOF de train)")
        fig.tight_layout(rect=(0, .05, 1, .96))
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=300, metadata={"Software": "matplotlib 3.9.2"})
        plt.close(fig)
        outputs[f"results/figures/{figure_name}"] = buffer.getvalue()
    return outputs


def append_all(previous, threshold_cv_bytes, test_bytes):
    import pandas as pd
    header = previous.split(b"\n", 1)[0]
    for content in (threshold_cv_bytes, test_bytes):
        require(content.split(b"\n", 1)[0] == header, "Cabeceras de metricas incompatibles.")
    combined = previous + threshold_cv_bytes.split(b"\n", 1)[1] + test_bytes.split(b"\n", 1)[1]
    frame = pd.read_csv(io.BytesIO(combined), float_precision="round_trip")
    require(len(frame) == 624 and (frame["set"] == "cv").sum() == 600 and (frame["set"] == "test").sum() == 24,
            "metrics_raw debe contener 600 CV y 24 test.")
    require(frame[frame["set"] == "cv"].groupby("escenario").size().eq(100).all(), "Conteos CV incorrectos.")
    require(frame[frame["set"] == "test"].groupby("escenario").size().eq(4).all(), "Conteos test incorrectos.")
    require(not frame.duplicated(["modelo", "escenario", "variante", "repeat", "fold", "set"]).any(), "Metricas duplicadas.")
    require(combined.startswith(previous), "Se alteraron bytes de las metricas previas.")
    return combined


def inference_copy(pipeline, scenario, train, features):
    """Retira SMOTENC ya ajustado: los samplers se omiten durante inferencia."""
    if scenario != "smote":
        return pipeline
    from imblearn.pipeline import Pipeline
    compact = Pipeline([(name, pipeline.named_steps[name]) for name in ("ordinal", "preprocess", "model")])
    original = D.predict_without_resampling(pipeline, train[features])
    restored = compact.predict_proba(train[features])[:, 1].astype(float)
    np.testing.assert_array_equal(original, restored)
    return compact


def serialize_model(pipeline):
    import joblib
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=3)
    return buffer.getvalue()


def publish(root, files, combined, manifest, previous):
    require((root / "results/metrics_raw.csv").read_bytes() == previous, "metrics_raw cambio; no se sobrescribe.")
    require(not any((root / p).exists() for p in OUTPUTS), "Hay salidas de 05; no se sobrescriben.")
    with tempfile.TemporaryDirectory(prefix=".stage05_", dir=root / "results") as temporary:
        staging = Path(temporary)
        for name, content in files.items():
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(content)
        (staging / "results/metrics_raw.csv").parent.mkdir(parents=True, exist_ok=True)
        (staging / "results/metrics_raw.csv").write_bytes(combined)
        (staging / "results/run_manifest_05.json").write_bytes(B.json_bytes(manifest))
        require((root / "results/metrics_raw.csv").read_bytes() == previous, "Cambio concurrente de metricas.")
        for name in files:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle: handle.write((staging / name).read_bytes())
        os.replace(staging / "results/metrics_raw.csv", root / "results/metrics_raw.csv")
        with (root / "results/run_manifest_05.json").open("xb") as handle:
            handle.write((staging / "results/run_manifest_05.json").read_bytes())


def show_summary(root):
    import pandas as pd
    final = pd.read_csv(root / "results/tables/T7_thresholds_final.csv")
    print("\nUMBRALES FINALES: mediana de cinco umbrales por repeticion.")
    for row in final.to_dict(orient="records"):
        print(f"{row['modelo']} | {row['escenario']} | {row['variante']} | threshold={row['threshold_final']:.6f}")
    print("\nETAPA 05 COMPLETADA. metrics_raw.csv: 600 filas CV y 24 filas test.")
    print("Test evaluado una sola vez; predicciones congeladas. Confirma esta salida antes de 06_shap.")


def execute(root, base_versions, full_versions, guard):
    import pandas as pd
    from threadpoolctl import threadpool_limits
    train, cv, previous, parent_oof, hash04 = load_previous(root, base_versions)
    signature = {"stage04_manifest_sha256": hash04, "script_sha256": B.digest(Path(__file__).read_bytes()),
        "requirements_05_sha256": B.digest((ROOT / "requirements_05.txt").read_bytes()), "packages": full_versions,
        "python": platform.python_version(), "platform": platform.system(), "machine": platform.machine(), "decision": DECISION}
    if any((root / p).exists() for p in OUTPUTS):
        path = root / "results/run_manifest_05.json"
        require(path.is_file(), "Hay salidas parciales de 05. Solicita revision sin borrar archivos.")
        saved = json.loads(path.read_bytes())
        require(saved["stage"] == "05_threshold" and saved["status"] == "PASS" and saved["run_signature"] == signature,
                "Cambio el codigo o entorno de 05.")
        for name, digest in saved["output_sha256"].items():
            require(B.digest((root / name).read_bytes()) == digest, f"Salida modificada: {name}.")
        print("Salidas de 05 verificadas; test no se vuelve a abrir ni evaluar.")
        show_summary(root); return
    require((root / "results/metrics_raw.csv").read_bytes() == previous, "Acumulado no coincide con 04.")
    random.seed(SEED); np.random.seed(SEED)
    cv_rows, nested_audit = [], []
    lookup = {(e["repeat"], e["fold"]): e for e in cv["folds"]}
    with threadpool_limits(limits=1):
        for treatment in TREATMENTS:
            scenario = THRESHOLD_SCENARIOS[treatment]
            for model in B.MODELS:
                for variant in B.VARIANTS:
                    print(f"Umbral anidado: {scenario} / {model} / {variant}...", flush=True)
                    parent = parent_oof[treatment]
                    for entry in cv["folds"]:
                        fit = train.iloc[entry["train_positions"]]
                        selected = nested_threshold(fit, treatment, model, variant)
                        key = (model, variant, entry["repeat"], entry["fold"])
                        group = parent[(parent.modelo == model) & (parent.variante == variant)
                                       & (parent["repeat"] == entry["repeat"]) & (parent.fold == entry["fold"])]
                        valid = train.iloc[entry["validation_positions"]]
                        require(np.array_equal(group.source_row_id, valid.source_row_id)
                                and np.array_equal(group.y_true, valid.Subscribed), "Validacion externa desalineada.")
                        scores, _ = calculate_metrics(group.y_true, group.probability, selected["threshold"])
                        cv_rows.append({"modelo": model, "escenario": scenario, "variante": variant,
                            "repeat": entry["repeat"], "fold": entry["fold"], "set": "cv", **scores,
                            "threshold": selected["threshold"]})
                        nested_audit.append({"modelo": model, "escenario": scenario, "variante": variant,
                            "repeat": entry["repeat"], "fold": entry["fold"], "outer_fit_rows": len(fit),
                            "outer_validation_rows": len(valid), "outer_fit_ids_sha256": B.digest(B.json_bytes(fit.source_row_id.tolist())),
                            "outer_validation_ids_sha256": B.digest(B.json_bytes(valid.source_row_id.tolist())),
                            "inner_seed": 42, "inner_splits": 5, "outer_validation_used_for_threshold": False, **selected})
                    print("  25 folds externos completados.", flush=True)
    threshold_cv = pd.DataFrame(cv_rows, columns=B.METRIC_COLUMNS)
    require(len(threshold_cv) == 300 and set(threshold_cv.escenario) == set(THRESHOLD_SCENARIOS.values()), "CV de umbral incompleta.")
    require(not threshold_cv.duplicated([*KEYS, "escenario", "set"]).any(), "CV de umbral duplicada.")

    repeat_rows = []
    for treatment in TREATMENTS:
        scenario, parent = THRESHOLD_SCENARIOS[treatment], parent_oof[treatment]
        for model in B.MODELS:
            for variant in B.VARIANTS:
                for repeat in range(1, 6):
                    group = parent[(parent.modelo == model) & (parent.variante == variant) & (parent["repeat"] == repeat)]
                    require(len(group) == len(train) and not group.source_row_id.duplicated().any(), "OOF por repeticion incompleta.")
                    selected = select_threshold(group.y_true, group.probability)
                    repeat_rows.append({"modelo": model, "escenario": scenario, "variante": variant, "repeat": repeat, **selected})
    by_repeat = pd.DataFrame(repeat_rows)
    final_rows = []
    for key, group in by_repeat.groupby(["modelo", "escenario", "variante"], sort=False):
        require(len(group) == 5, "Se requieren cinco umbrales por combinacion.")
        final_rows.append({"modelo": key[0], "escenario": key[1], "variante": key[2],
            "threshold_final": float(group.threshold.median()), "n_repeats": 5,
            "threshold_mean": float(group.threshold.mean()), "threshold_std": float(group.threshold.std(ddof=1)),
            "threshold_min": float(group.threshold.min()), "threshold_max": float(group.threshold.max())})
    final_thresholds = pd.DataFrame(final_rows)
    threshold_lookup = final_thresholds.set_index(["modelo", "escenario", "variante"]).threshold_final.to_dict()

    # Se ajustan todos los modelos finales antes de permitir la unica lectura del test.
    final_models, model_bytes = {}, {}
    with threadpool_limits(limits=1):
        for scenario in ("baseline", "class_weights", "smote"):
            for model in B.MODELS:
                for variant in B.VARIANTS:
                    if scenario == "baseline":
                        pipeline, features, numeric = B.build_pipeline(model, variant)
                        pipeline.fit(train[features], train.Subscribed.to_numpy(dtype=int))
                        B.verify_fitted_pipeline(pipeline, train[features], train[features], numeric, model)
                    else:
                        pipeline, features, _ = fit_and_verify(scenario, model, variant, train, train)
                    key = (scenario, model, variant)
                    final_models[key] = (pipeline, features)
                    path = f"results/models/final/{scenario}_{model}_{variant}.joblib"
                    model_bytes[path] = serialize_model(inference_copy(pipeline, scenario, train, features))
                    print(f"Modelo final ajustado: {scenario} / {model} / {variant}", flush=True)

    test, test_sha256 = load_test_once(root, train, guard)
    probability_map = {}
    with threadpool_limits(limits=1):
        for (scenario, model, variant), (pipeline, features) in final_models.items():
            probability_map[(scenario, model, variant)] = predict_probability(scenario, pipeline, test, features)
    require(guard.test_open_count == 1 and not guard.attempts and not guard.original_attempts, "Test no fue usado exactamente una vez.")

    test_rows, prediction_frames = [], []
    probability_source = {"baseline": "baseline", "class_weights": "class_weights", "smote": "smote",
                          "cw_threshold": "class_weights", "smote_threshold": "smote", "baseline_threshold": "baseline"}
    for scenario in ALL_SCENARIOS:
        for model in B.MODELS:
            for variant in B.VARIANTS:
                source = probability_source[scenario]
                probability = probability_map[(source, model, variant)]
                threshold = (.5 if scenario in ("baseline", "class_weights", "smote")
                             else threshold_lookup[(model, scenario, variant)])
                scores, labels = calculate_metrics(test.Subscribed, probability, threshold)
                identity = {"modelo": model, "escenario": scenario, "variante": variant}
                test_rows.append({**identity, "repeat": 0, "fold": 0, "set": "test", **scores, "threshold": threshold})
                prediction_frames.append(pd.DataFrame({**identity, "source_row_id": test.source_row_id,
                    "y_true": test.Subscribed, "probability": probability, "prediction": labels, "threshold": threshold,
                    "probability_source": source}))
    test_metrics = pd.DataFrame(test_rows, columns=B.METRIC_COLUMNS)
    test_predictions = pd.concat(prediction_frames, ignore_index=True)
    require(len(test_metrics) == 24 and len(test_predictions) == 24 * len(test), "Salidas test incompletas.")
    require(test_metrics.groupby("escenario").size().eq(4).all(), "Combinaciones test incompletas.")
    for adjusted, parent in (("cw_threshold", "class_weights"), ("smote_threshold", "smote"),
                         ("baseline_threshold", "baseline")):
        left = test_metrics[test_metrics.escenario == adjusted].sort_values(["modelo", "variante"])
        right = test_metrics[test_metrics.escenario == parent].sort_values(["modelo", "variante"])
        np.testing.assert_array_equal(left[["auc_pr", "auc_roc", "brier"]], right[["auc_pr", "auc_roc", "brier"]])

    cv_bytes, test_bytes = B.STAGE01.frame_bytes(threshold_cv), B.STAGE01.frame_bytes(test_metrics)
    combined = append_all(previous, cv_bytes, test_bytes)
    files = {"results/threshold_cv_metrics.csv": cv_bytes, "results/test_metrics.csv": test_bytes,
        "results/predictions/test_predictions.csv": B.STAGE01.frame_bytes(test_predictions),
        "results/threshold_nested_audit.csv": B.STAGE01.frame_bytes(pd.DataFrame(nested_audit)),
        "results/tables/T7_thresholds_by_repeat.csv": B.STAGE01.frame_bytes(by_repeat),
        "results/tables/T7_thresholds_final.csv": B.STAGE01.frame_bytes(final_thresholds),
        **make_figures(parent_oof), **model_bytes}
    manifest = {"stage": "05_threshold", "status": "PASS", "run_signature": signature,
        "decision": DECISION, "baseline_threshold_provenance": PROVENANCE, "seeds_executed": {"python_random": 42, "numpy": 42, "inner_cv": 42,
            "LR": 42, "XGB": 42, "SMOTENC": 42},
        "metric_rows": {"cv_new": 300, "cv_total": 600, "test_new": 24, "test_total": 24},
        "test_rows": len(test), "test_sha256": test_sha256, "test_file_open_count": guard.test_open_count,
        "test_access_before_final": guard.attempts, "original_csv_attempts": guard.original_attempts,
        "models_fitted_before_test_open": True, "test_predictions_frozen": True,
        "previous_metrics_bytes_preserved": True, "previous_metrics_sha256": B.digest(previous),
        "threshold_independent_metrics_equal_parent_verified": True, "summary_std_ddof": 1, "zero_division": 0,
        "figure_dpi": 300, "output_sha256": {**{name: B.digest(content) for name, content in files.items()},
                                               "results/metrics_raw.csv": B.digest(combined)},
        "next_stage": "06_shap tras confirmacion; no modifica seleccion, umbrales ni metricas."}
    publish(root, files, combined, manifest, previous)
    show_summary(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    args, guard = parser.parse_args(), HoldoutGuard()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            base, full = check_environment()
            execute(args.project_root.resolve(), base, full, guard)
    except (ProtocolError, ValueError, OSError, AssertionError, KeyError, Warning, pickle.PicklingError) as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
