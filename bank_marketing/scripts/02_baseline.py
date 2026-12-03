"""CV del baseline de LR y XGBoost; con y sin duration. Nunca abre test.

Conserva los hiperparametros del brief v2. Solo se fija un hilo de CPU como
configuracion de ejecucion. No hay tuning, pesos, remuestreo ni ajuste de umbral.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
import platform
import random
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC01 = importlib.util.spec_from_file_location("stage01", ROOT / "scripts/01_load_eda.py")
STAGE01 = importlib.util.module_from_spec(SPEC01)
SPEC01.loader.exec_module(STAGE01)
ProtocolError = STAGE01.ProtocolError
require = STAGE01.require
SEED = 42
THRESHOLD = 0.5
MODELS = ("LR", "XGB")
VARIANTS = ("con_duration", "sin_duration")
METRICS = ("auc_pr", "auc_roc", "f1", "precision", "recall", "mcc", "brier")
METRIC_COLUMNS = ["modelo", "escenario", "variante", "repeat", "fold", "set", *METRICS, "threshold"]
LR_PARAMS = {"max_iter": 1000, "solver": "lbfgs", "random_state": SEED}
XGB_PARAMS = {
    "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
    "subsample": 0.9, "colsample_bytree": 0.9, "random_state": SEED,
    "eval_metric": "aucpr",
}
RESULT_PATHS = (
    "results/metrics_raw.csv", "results/baseline_metrics.csv",
    "results/oof/baseline_predictions.csv", "results/baseline_fold_audit.csv",
    "results/tables/baseline_cv_summary.csv", "results/run_manifest_02.json",
)


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def json_bytes(value) -> bytes:
    return (json.dumps(json_safe(value), ensure_ascii=False, indent=2,
                       sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


class HoldoutGuard:
    """Bloquea cualquier apertura del test o CSV original desde este proceso.

    El hook audita open(), Path.open(), pandas y os.open(), no solo read_csv.
    Solo se leen train y los metadatos de particion de 01.
    """
    def __init__(self):
        self.active = True
        self.attempts = []
        sys.addaudithook(self._audit)

    def _audit(self, event, args):
        if not self.active or event != "open" or not args:
            return
        path = args[0]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return
        name = os.path.basename(os.fsdecode(path)).lower()
        if name in {"test.csv", "bank_additional_full.csv"}:
            self.attempts.append(name)
            raise ProtocolError(f"Acceso prohibido en etapa 02: {name}.")


def check_environment() -> dict[str, str]:
    versions = STAGE01.check_environment()
    extra = {"imbalanced-learn": "0.12.4", "xgboost": "2.1.4"}
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        extra["nvidia-nccl-cu12"] = "2.23.4"
    for name, expected in extra.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ProtocolError(f"Falta {name}. Instala requirements_02.txt antes de continuar.") from exc
        require(actual == expected, f"Version incorrecta de {name}: {actual}; se requiere {expected}.")
        versions[name] = actual
    return versions


def checked_bytes(root: Path, relative: str, hashes: dict) -> bytes:
    require(relative in hashes, f"Falta la huella de {relative} en el manifiesto 01.")
    content = (root / relative).read_bytes()
    require(digest(content) == hashes[relative], f"Se modifico {relative} despues de 01. No se continua.")
    return content


def load_training(root: Path, versions: dict):
    import numpy as np
    import pandas as pd

    manifest_path = root / "results/run_manifest_01.json"
    require(manifest_path.is_file(), "No existe el manifiesto 01. Completa primero 01_load_eda.py.")
    manifest_bytes = manifest_path.read_bytes()
    previous = json.loads(manifest_bytes)
    require(previous["stage"] == "01_load_eda", "El manifiesto previo no corresponde a etapa 01.")
    require(previous["script_sha256"] == digest((ROOT / "scripts/01_load_eda.py").read_bytes()),
            "El script 01 difiere del utilizado para crear las particiones.")
    require(previous["requirements_sha256"] == digest((ROOT / "requirements.txt").read_bytes()),
            "Se modificaron las dependencias de 01. Usa requirements_02.txt sin reemplazar requirements.txt.")
    require(previous["python"] == platform.python_version(),
            "La version exacta de Python cambio desde 01. Se necesita revisar el entorno.")
    for name, version in previous["packages"].items():
        require(versions.get(name) == version, f"La version de {name} cambio desde 01.")

    hashes = previous["output_sha256"]
    audit = json.loads(checked_bytes(root, "results/data_audit.json", hashes))
    require(audit["status"] == "PASS" and all(audit["checks"].values()),
            "La auditoria de 01 no confirma todos los controles.")
    train = pd.read_csv(io.BytesIO(checked_bytes(root, "data/train.csv", hashes)),
                        dtype={name: "string" for name in STAGE01.CATEGORICAL},
                        float_precision="round_trip")
    split = pd.read_csv(io.BytesIO(checked_bytes(root, "data/split_manifest.csv", hashes)))
    cv = json.loads(checked_bytes(root, "data/cv_splits.json", hashes))
    require(list(train.columns) == [STAGE01.ID_COLUMN, *STAGE01.COLUMNS], "Esquema inesperado en train.")
    require(not train.isna().any().any(), "Train contiene nulos.")
    require(set(train.Subscribed) == {0, 1}, "Train no tiene las dos clases esperadas.")
    require(set(train.contact_cellular).issubset({0, 1}), "contact_cellular debe ser binaria.")
    require(np.isfinite(train[STAGE01.NUMERIC].to_numpy(dtype=float)).all(), "Train tiene valores no finitos.")
    require(not train[STAGE01.ID_COLUMN].duplicated().any(), "Identificadores repetidos en train.")
    require(not train[STAGE01.COLUMNS].duplicated().any(), "Hay duplicados en train.")
    expected_ids = split.loc[split["set"] == "train"].sort_values("position")[STAGE01.ID_COLUMN].to_numpy()
    require(np.array_equal(expected_ids, train[STAGE01.ID_COLUMN].to_numpy()), "Cambio el orden de train.")
    # Solo se consultan identificadores del manifiesto, nunca las observaciones del test.
    test_ids = set(split.loc[split["set"] == "test", STAGE01.ID_COLUMN])
    require(not set(expected_ids).intersection(test_ids), "Hay indices de test en train.")
    validate_cv(cv, train, test_ids)
    return train, cv, previous, digest(manifest_bytes)


def validate_cv(cv, train, test_ids: set) -> None:
    import numpy as np

    require((cv["seed"], cv["n_splits"], cv["n_repeats"]) == (42, 5, 5), "CV distinta del protocolo.")
    require(len(cv["folds"]) == 25, "Se requieren 25 folds.")
    pairs, coverage = set(), np.zeros((5, len(train)), dtype=int)
    all_positions = set(range(len(train)))
    for entry in cv["folds"]:
        repeat, fold = entry["repeat"], entry["fold"]
        require(1 <= repeat <= 5 and 1 <= fold <= 5, "Identificador de fold invalido.")
        require((repeat, fold) not in pairs, "Fold repetido.")
        pairs.add((repeat, fold))
        fit, valid = entry["train_positions"], entry["validation_positions"]
        require(all(type(i) is int for i in fit + valid), "Los indices deben ser enteros.")
        require(len(fit) == len(set(fit)) and len(valid) == len(set(valid)), "Indices duplicados en un fold.")
        require(not set(fit).intersection(valid), "Entrenamiento y validacion comparten indices.")
        require(set(fit).union(valid) == all_positions, "Un fold tiene posiciones fuera de train o incompletas.")
        require(not set(train.iloc[fit + valid][STAGE01.ID_COLUMN]).intersection(test_ids),
                "Hay indices del test en un fold.")
        require(set(train.iloc[fit].Subscribed) == {0, 1} and set(train.iloc[valid].Subscribed) == {0, 1},
                "Un fold no contiene ambas clases.")
        coverage[repeat - 1, valid] += 1
    require(bool((coverage == 1).all()), "La cobertura de validacion no es una vez por repeat.")


def build_pipeline(model_name: str, variant: str):
    import numpy as np
    from imblearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    from xgboost import XGBClassifier

    require(model_name in MODELS and variant in VARIANTS, "Combinacion no prevista.")
    numeric = [c for c in STAGE01.NUMERIC if variant == "con_duration" or c != "duration"]
    categorical = list(STAGE01.CATEGORICAL)
    features = [*numeric, *categorical, "contact_cellular"]
    ordinal = ColumnTransformer([
        ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                       dtype=np.float64), categorical),
        ("numeric", "passthrough", numeric),
        ("binary", "passthrough", ["contact_cellular"]),
    ], remainder="drop", sparse_threshold=0)
    categorical_indices = list(range(len(categorical)))
    numeric_indices = list(range(len(categorical), len(categorical) + len(numeric)))
    binary_index = len(categorical) + len(numeric)
    preprocessing = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_indices),
        ("numeric", StandardScaler() if model_name == "LR" else "passthrough", numeric_indices),
        ("binary", "passthrough", [binary_index]),
    ], remainder="drop", sparse_threshold=0)
    estimator = (LogisticRegression(**LR_PARAMS) if model_name == "LR"
                 else XGBClassifier(**XGB_PARAMS, n_jobs=1, device="cpu"))
    return Pipeline([("ordinal", ordinal), ("preprocess", preprocessing), ("model", estimator)]), features, numeric


def verify_fitted_pipeline(pipeline, x_fit, x_valid, numeric: list, model_name: str) -> None:
    import numpy as np
    from imblearn.pipeline import Pipeline

    require(isinstance(pipeline, Pipeline), "Se requiere imblearn.pipeline.Pipeline.")
    require(not any(hasattr(step, "fit_resample") for _, step in pipeline.steps),
            "Baseline no debe aplicar remuestreo.")
    require(STAGE01.ID_COLUMN not in x_fit and STAGE01.TARGET not in x_fit, "Identificador o target usado como predictor.")
    encoder = pipeline.named_steps["ordinal"].named_transformers_["categorical"]
    for column, categories in zip(STAGE01.CATEGORICAL, encoder.categories_):
        require(set(categories) == set(x_fit[column]), f"Categorias de {column} no corresponden solo a entrenamiento.")
    if model_name == "LR":
        scaler = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
        require(int(scaler.n_samples_seen_) == len(x_fit), "El escalador recibio filas ajenas al entrenamiento.")
        require(np.allclose(scaler.mean_, x_fit[numeric].to_numpy(dtype=float).mean(axis=0),
                            rtol=1e-12, atol=1e-12), "El escalador no coincide con el train del fold.")
    for frame in [x_fit, x_valid]:
        encoded = pipeline.named_steps["ordinal"].transform(frame)
        require(encoded.shape == (len(frame), len(x_fit.columns)), "Indices de columnas mal alineados.")
        transformed = pipeline.named_steps["preprocess"].transform(encoded)
        require(transformed.shape[0] == len(frame), "La transformacion cambio el numero de filas.")
        require(np.isfinite(transformed).all(), "El preprocesamiento produjo valores no finitos.")


def calculate_metrics(y_true, probabilities):
    import numpy as np
    from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                                 precision_score, recall_score, matthews_corrcoef, brier_score_loss)
    predictions = (np.asarray(probabilities) >= THRESHOLD).astype(int)
    return {
        "auc_pr": float(average_precision_score(y_true, probabilities)),
        "auc_roc": float(roc_auc_score(y_true, probabilities)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "brier": float(brier_score_loss(y_true, probabilities)),
    }, predictions


def validate_results(metrics, oof, train) -> None:
    import numpy as np

    require(len(metrics) == 100, "Etapa 02 requiere 2 modelos x 2 variantes x 25 = 100 filas de CV.")
    require(list(metrics.columns) == METRIC_COLUMNS, "Columnas incorrectas en metrics_raw.")
    require(set(metrics["set"]) == {"cv"} and set(metrics.escenario) == {"baseline"}, "Etapa 02 solo permite baseline CV.")
    require(metrics.threshold.eq(0.5).all(), "El umbral baseline debe ser 0.5.")
    require(not metrics.duplicated(["modelo", "escenario", "variante", "repeat", "fold", "set"]).any(),
            "Claves de metricas duplicadas.")
    require(np.isfinite(metrics[list(METRICS)].to_numpy()).all(), "Hay metricas no finitas.")
    require(len(oof) == len(train) * 2 * 2 * 5, "Cantidad inesperada de predicciones OOF.")
    expected = train.set_index(STAGE01.ID_COLUMN)[STAGE01.TARGET].sort_index()
    groups = list(oof.groupby(["modelo", "variante", "repeat"]))
    require(len(groups) == 20, "Cantidad incorrecta de grupos OOF.")
    for _, group in groups:
        require(len(group) == len(train) and not group.source_row_id.duplicated().any(),
                "OOF no cubre cada observacion una vez por repeat.")
        observed = group.set_index(STAGE01.ID_COLUMN).y_true.sort_index()
        require(observed.index.equals(expected.index) and np.array_equal(observed, expected),
                "Desalineacion de identificadores y etiquetas OOF.")
    require(np.isfinite(oof.probability).all() and oof.probability.between(0, 1).all(), "Probabilidades invalidas.")


def summarize(metrics):
    rows = []
    for (model, scenario, variant), group in metrics.groupby(["modelo", "escenario", "variante"], sort=False):
        require(len(group) == 25, "Cada resumen debe contener 25 folds.")
        row = {"modelo": model, "escenario": scenario, "variante": variant, "n_folds": len(group)}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1))
        rows.append(row)
    import pandas as pd
    return pd.DataFrame(rows)


def show_summary(root: Path) -> None:
    import pandas as pd
    table = pd.read_csv(root / "results/tables/baseline_cv_summary.csv")
    print("\nRESUMEN CV BASELINE: media +/- desviacion estandar muestral de 25 folds.")
    for row in table.to_dict(orient="records"):
        print(f"{row['modelo']} | {row['variante']} | " + " | ".join(
            f"{metric}={row[metric + '_mean']:.6f} +/- {row[metric + '_std']:.6f}" for metric in METRICS))
    print("\nETAPA 02 COMPLETADA. metrics_raw.csv: 100 filas CV y 0 filas test.")
    print("Test no utilizado. Confirma esta salida antes de continuar con 03_class_weights.")


def execute(root: Path, guard: HoldoutGuard, versions: dict):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    train, cv, previous, previous_digest = load_training(root, versions)
    stage_manifest = root / "results/run_manifest_02.json"
    run_signature = {
        "stage01_manifest_sha256": previous_digest,
        "script_sha256": digest(Path(__file__).read_bytes()),
        "requirements_02_sha256": digest((ROOT / "requirements_02.txt").read_bytes()),
        "packages": versions, "python": platform.python_version(),
        "platform": platform.system(), "machine": platform.machine(),
    }
    if any((root / name).exists() for name in RESULT_PATHS):
        require(stage_manifest.is_file(), "Hay salidas parciales de 02; no se sobrescriben. Solicita revision.")
        saved = json.loads(stage_manifest.read_bytes())
        require(saved["run_signature"] == run_signature, "Cambio el entorno, los datos o el codigo desde 02.")
        for name, expected_hash in saved["output_sha256"].items():
            require(digest((root / name).read_bytes()) == expected_hash,
                    f"Salida existente modificada: {name}. No se sobrescribe.")
        print("La etapa 02 ya existe y se ha verificado; no se vuelve a entrenar.")
        show_summary(root)
        return saved

    random.seed(SEED)
    np.random.seed(SEED)
    metric_rows, prediction_frames, audit_rows, parameters = [], [], [], {}
    with threadpool_limits(limits=1):
        for model_name in MODELS:
            for variant in VARIANTS:
                print(f"Iniciando {model_name} / {variant}...", flush=True)
                for entry in cv["folds"]:
                    fit = train.iloc[entry["train_positions"]]
                    valid = train.iloc[entry["validation_positions"]]
                    pipeline, features, numeric = build_pipeline(model_name, variant)
                    x_fit, y_fit = fit[features], fit.Subscribed.to_numpy(dtype=int)
                    x_valid, y_valid = valid[features], valid.Subscribed.to_numpy(dtype=int)
                    require(not set(fit.source_row_id).intersection(valid.source_row_id), "Fuga de indices en el fold.")
                    pipeline.fit(x_fit, y_fit)
                    verify_fitted_pipeline(pipeline, x_fit, x_valid, numeric, model_name)
                    require(np.array_equal(pipeline.classes_, [0, 1]), "Orden de clases inesperado.")
                    probabilities = pipeline.predict_proba(x_valid)[:, 1].astype(float)
                    require(len(probabilities) == len(valid), "Se altero el numero de filas de validacion.")
                    require(np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all(),
                            "Probabilidades invalidas en un fold.")
                    scores, predictions = calculate_metrics(y_valid, probabilities)
                    metric_rows.append({"modelo": model_name, "escenario": "baseline", "variante": variant,
                                        "repeat": entry["repeat"], "fold": entry["fold"], "set": "cv",
                                        **scores, "threshold": THRESHOLD})
                    prediction_frames.append(pd.DataFrame({
                        "modelo": model_name, "escenario": "baseline", "variante": variant,
                        "repeat": entry["repeat"], "fold": entry["fold"],
                        "source_row_id": valid.source_row_id.to_numpy(), "y_true": y_valid,
                        "probability": probabilities, "prediction": predictions, "threshold": THRESHOLD,
                    }))
                    audit_rows.append({
                        "modelo": model_name, "variante": variant, "repeat": entry["repeat"], "fold": entry["fold"],
                        "seed": SEED, "fit_rows": len(fit), "validation_rows": len(valid),
                        "fit_positives": int(y_fit.sum()), "validation_positives": int(y_valid.sum()),
                        "fit_ids_sha256": digest(json_bytes(fit.source_row_id.tolist())),
                        "validation_ids_sha256": digest(json_bytes(valid.source_row_id.tolist())),
                        "disjoint_indices": True, "fold_preprocessing_verified": True, "resampling_applied": False,
                    })
                    if model_name not in parameters:
                        parameters[model_name] = json_safe(pipeline.named_steps["model"].get_params(deep=False))
                    if entry["fold"] == 5:
                        print(f"  Repeticion {entry['repeat']}/5 completada.", flush=True)
                    del pipeline
    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    oof = pd.concat(prediction_frames, ignore_index=True)
    validate_results(metrics, oof, train)
    require(not guard.attempts, "Se intento acceder al test o al CSV original.")
    summary = summarize(metrics)
    outputs = {
        "results/metrics_raw.csv": STAGE01.frame_bytes(metrics),
        "results/baseline_metrics.csv": STAGE01.frame_bytes(metrics),
        "results/oof/baseline_predictions.csv": STAGE01.frame_bytes(oof),
        "results/baseline_fold_audit.csv": STAGE01.frame_bytes(pd.DataFrame(audit_rows)),
        "results/tables/baseline_cv_summary.csv": STAGE01.frame_bytes(summary),
    }
    # Verificar el conteo y la lectura de los CSV antes de publicarlos.
    persisted_metrics = pd.read_csv(io.BytesIO(outputs["results/metrics_raw.csv"]), float_precision="round_trip")
    persisted_oof = pd.read_csv(io.BytesIO(outputs["results/oof/baseline_predictions.csv"]), float_precision="round_trip")
    validate_results(persisted_metrics, persisted_oof, train)
    np.testing.assert_array_equal(persisted_oof.probability, oof.probability)
    manifest = {
        "stage": "02_baseline", "status": "PASS", "run_signature": run_signature,
        "seeds_executed": {"python_random": SEED, "numpy": SEED, "LR": SEED, "XGB": SEED},
        "folds": "Reutilizados de 01, sin regenerar particiones.",
        "n_metric_rows_cv": len(metrics), "n_metric_rows_test": 0, "n_oof_rows": len(oof),
        "test_access_attempts": guard.attempts, "holdout_guard_active": True,
        "threshold": THRESHOLD, "zero_division": 0, "summary_std_ddof": 1,
        "parameters_from_brief": {"LR": LR_PARAMS, "XGB": XGB_PARAMS},
        "execution_settings": {"threadpool_limit": 1, "xgb_n_jobs": 1, "xgb_device": "cpu"},
        "effective_estimator_parameters": parameters,
        "source_dataset_sha256_from_stage01": previous["source_sha256"],
        "output_sha256": {name: digest(content) for name, content in outputs.items()},
        "next_stage": "03_class_weights; esperar confirmacion del usuario.",
    }
    outputs["results/run_manifest_02.json"] = json_bytes(manifest)
    for name, content in outputs.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(content)
    show_summary(root)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT,
                        help="Carpeta de datos y resultados. Por defecto: la carpeta del proyecto.")
    args = parser.parse_args()
    guard = HoldoutGuard()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            versions = check_environment()
            execute(args.project_root.resolve(), guard, versions)
    except (ProtocolError, ValueError, OSError, AssertionError, KeyError, Warning) as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
