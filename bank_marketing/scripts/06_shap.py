"""Etapa 06: explicación SHAP de los 12 modelos finales, sin reajuste ni fuga.

SHAP no es un tercer modelo. Se explican LR y XGBoost en los tres escenarios
que cambian el modelo (baseline, class_weights y smote), con y sin duration.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("stage05_for_shap", ROOT / "scripts/05_threshold.py")
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)
B = E.B
require, ProtocolError = B.require, B.ProtocolError

SEED = 42
BACKGROUND_ROWS = 200
SCENARIOS = ("baseline", "class_weights", "smote")
MODELS = ("LR", "XGB")
VARIANTS = ("con_duration", "sin_duration")
DECISION = {
    "approved_by": "usuario", "date": "2026-11-11",
    "message": "si, lo necesario para presentar un buen proyecto de tesis",
    "models": list(MODELS), "scenarios": list(SCENARIOS),
    "background": "200_stratified_train_rows_seed_42",
    "test_role": "explanation_only_without_Subscribed",
    "aggregation": "sum_signed_onehot_shap_per_observation_then_mean_absolute",
    "best_xgb": "max_cv_mean_auc_pr_then_min_sample_std_then_fixed_scenario_order",
}
EXTRA_VERSIONS = {
    "shap": "0.46.0", "numba": "0.60.0", "llvmlite": "0.43.0",
    "slicer": "0.0.8", "cloudpickle": "3.1.0", "tqdm": "4.66.5",
}
OUTPUTS = (
    "results/shap/shap_grouped_values.csv",
    "results/shap/shap_expected_values.csv",
    "results/shap/shap_feature_mapping.csv",
    "results/shap/background_train_ids.csv",
    "results/tables/shap_importance.csv",
    "results/tables/shap_rank_correlations.csv",
    "results/tables/shap_best_xgb_scenario.csv",
    "results/figures/F3_shap_LR.png",
    "results/figures/F4_shap_XGB.png",
    "results/figures/F5_duration_dependence.png",
)


class ExplanationDataGuard:
    """Impide el CSV original y permite una sola apertura física de test."""
    def __init__(self):
        self.test_open_count = 0
        self.original_attempts = []
        self.active = True
        sys.addaudithook(self._audit)

    def _audit(self, event, args):
        if not self.active or event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        name = os.path.basename(os.fsdecode(args[0])).lower()
        if name == "bank_additional_full.csv":
            self.original_attempts.append(name)
            raise ProtocolError("La etapa 06 no puede abrir el CSV original.")
        if name == "test.csv":
            self.test_open_count += 1
            require(self.test_open_count == 1, "test.csv solo puede abrirse una vez en la etapa 06.")


def check_environment():
    versions = E.check_environment()[1]
    for name, expected in EXTRA_VERSIONS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ProtocolError(f"Falta {name}. Instala requirements_06.txt.") from exc
        require(actual == expected, f"Versión incorrecta de {name}: {actual}; se requiere {expected}.")
        versions[name] = actual
    return versions


def verify_stage05(root):
    import pandas as pd
    manifest_path = root / "results/run_manifest_05.json"
    require(manifest_path.is_file(), "Primero completa correctamente el paso 05.")
    raw = manifest_path.read_bytes()
    saved = json.loads(raw)
    require(saved.get("stage") == "05_threshold" and saved.get("status") == "PASS", "El paso 05 no está aprobado.")
    require(saved.get("metric_rows") == {"cv_new": 300, "cv_total": 600, "test_new": 24, "test_total": 24},
            "Los conteos finales del paso 05 no coinciden.")
    for relative, expected in saved["output_sha256"].items():
        path = root / relative
        require(path.is_file() and B.digest(path.read_bytes()) == expected, f"Salida del paso 05 modificada: {relative}.")
    metrics_bytes = (root / "results/metrics_raw.csv").read_bytes()
    metrics = pd.read_csv(io.BytesIO(metrics_bytes), float_precision="round_trip")
    require(len(metrics) == 624 and (metrics.set == "cv").sum() == 600 and (metrics.set == "test").sum() == 24,
            "metrics_raw.csv no contiene 600 filas CV y 24 test.")
    # La elección para F5 se cierra con CV antes de abrir test.
    eligible = metrics[(metrics.set == "cv") & (metrics.modelo == "XGB")
                       & (metrics.variante == "con_duration") & metrics.escenario.isin(SCENARIOS)]
    summary = (eligible.groupby("escenario", sort=False).auc_pr.agg(["mean", "std", "count"]).reset_index())
    require(set(summary.escenario) == set(SCENARIOS) and summary["count"].eq(25).all(), "CV insuficiente para elegir F5.")
    order = {name: i for i, name in enumerate(SCENARIOS)}
    summary["scenario_order"] = summary.escenario.map(order)
    summary = summary.sort_values(["mean", "std", "scenario_order"], ascending=[False, True, True], kind="stable")
    summary["selected"] = False
    summary.loc[summary.index[0], "selected"] = True
    return saved, raw, metrics_bytes, summary.reset_index(drop=True)


def load_train_and_background(root):
    import pandas as pd
    from sklearn.model_selection import StratifiedShuffleSplit
    manifest01 = json.loads((root / "results/run_manifest_01.json").read_bytes())
    train_bytes = B.checked_bytes(root, "data/train.csv", manifest01["output_sha256"])
    train = pd.read_csv(io.BytesIO(train_bytes), dtype={c: "string" for c in B.STAGE01.CATEGORICAL},
                        float_precision="round_trip")
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=BACKGROUND_ROWS, random_state=SEED)
    positions, _ = next(splitter.split(train, train.Subscribed.to_numpy(dtype=int)))
    background = train.iloc[positions].copy()
    require(len(background) == BACKGROUND_ROWS and set(background.Subscribed) == {0, 1}, "Fondo SHAP inválido.")
    return train, background, positions


def load_test_features_once(root, guard):
    import pandas as pd
    manifest01 = json.loads((root / "results/run_manifest_01.json").read_bytes())
    content = B.checked_bytes(root, "data/test.csv", manifest01["output_sha256"])
    predictor_columns = [*B.STAGE01.NUMERIC, *B.STAGE01.CATEGORICAL, "contact_cellular", "source_row_id"]
    # Subscribed se excluye durante el parseo: SHAP no recibe ni consulta la etiqueta test.
    test = pd.read_csv(io.BytesIO(content), usecols=predictor_columns,
                       dtype={c: "string" for c in B.STAGE01.CATEGORICAL}, float_precision="round_trip")
    require("Subscribed" not in test and len(test) == 8236 and not test.isna().any().any(), "Features test inválidas.")
    require(not test.source_row_id.duplicated().any() and guard.test_open_count == 1, "Apertura o IDs test inválidos.")
    return test, B.digest(content)


def original_groups(pipeline, numeric):
    ordinal = pipeline.named_steps["ordinal"]
    preprocess = pipeline.named_steps["preprocess"]
    onehot = preprocess.named_transformers_["onehot"]
    original, transformed = [], []
    for column, encoded_categories, source_categories in zip(
            B.STAGE01.CATEGORICAL, onehot.categories_, ordinal.named_transformers_["categorical"].categories_):
        for code in encoded_categories:
            index = int(round(float(code)))
            label = str(source_categories[index]) if 0 <= index < len(source_categories) else f"unknown_{code}"
            original.append(column)
            transformed.append(f"{column}={label}")
    for column in numeric:
        original.append(column); transformed.append(column)
    original.append("contact_cellular"); transformed.append("contact_cellular")
    require(len(original) == pipeline.named_steps["model"].n_features_in_, "Mapeo de features desalineado.")
    return original, transformed


def transform(pipeline, frame, features):
    matrix = pipeline.named_steps["preprocess"].transform(pipeline.named_steps["ordinal"].transform(frame[features]))
    matrix = np.asarray(matrix, dtype=float)
    require(matrix.shape[0] == len(frame) and np.isfinite(matrix).all(), "Transformación SHAP inválida.")
    return matrix


def aggregate_shap(values, groups, columns):
    result = np.column_stack([values[:, [i for i, group in enumerate(groups) if group == column]].sum(axis=1)
                              for column in columns])
    require(result.shape == (len(values), len(columns)) and np.isfinite(result).all(), "Agregación SHAP inválida.")
    return result


def explain_model(pipeline, model, background_matrix, test_matrix):
    import shap
    estimator = pipeline.named_steps["model"]
    if model == "LR":
        masker = shap.maskers.Independent(background_matrix, max_samples=BACKGROUND_ROWS)
        explanation = shap.LinearExplainer(estimator, masker)(test_matrix)
    else:
        explanation = shap.TreeExplainer(estimator, data=background_matrix,
                                         feature_perturbation="interventional", model_output="raw")(test_matrix,
                                                                                                       check_additivity=False)
    values = np.asarray(explanation.values, dtype=float)
    require(values.shape == test_matrix.shape and np.isfinite(values).all(), "SHAP devolvió dimensiones o valores inválidos.")
    base = np.asarray(explanation.base_values, dtype=float)
    expected = float(base.reshape(-1)[0])
    require(np.allclose(base, expected, rtol=0, atol=1e-12), "Expected value SHAP no es constante.")
    return values, expected


def figures(importance, grouped, best_scenario):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outputs = {}
    colors = {"baseline": "#4C78A8", "class_weights": "#F58518", "smote": "#54A24B"}
    for model, filename, number in (("LR", "F3_shap_LR.png", "F3"), ("XGB", "F4_shap_XGB.png", "F4")):
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        for row, variant in enumerate(VARIANTS):
            for col, scenario in enumerate(SCENARIOS):
                data = importance[(importance.modelo == model) & (importance.variante == variant)
                                  & (importance.escenario == scenario)].nsmallest(10, "rank").sort_values("mean_abs_shap")
                ax = axes[row, col]
                ax.barh(data.variable, data.mean_abs_shap, color=colors[scenario])
                ax.set_title(f"{scenario} | {variant}", fontsize=9)
                ax.set_xlabel("media |SHAP agrupado|")
                ax.grid(axis="x", alpha=.25)
        fig.suptitle(f"{number}. {model}: top 10 variables SHAP por escenario")
        fig.tight_layout(rect=(0, 0, 1, .97))
        buffer = io.BytesIO(); fig.savefig(buffer, format="png", dpi=300, metadata={"Software": "matplotlib 3.9.2"})
        plt.close(fig); outputs[f"results/figures/{filename}"] = buffer.getvalue()
    page = grouped[(grouped.modelo == "XGB") & (grouped.escenario == best_scenario)
                   & (grouped.variante == "con_duration")]
    require(len(page) == 8236 and "duration" in page, "Datos insuficientes para F5.")
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(page.raw_duration, page.duration, c=page.probability, s=13, alpha=.55, cmap="viridis")
    ax.axhline(0, color="black", linewidth=.8); ax.grid(alpha=.2)
    ax.set_xlabel("duration (valor original)"); ax.set_ylabel("SHAP agrupado de duration (raw score)")
    ax.set_title(f"F5. Dependencia de duration | XGB | {best_scenario}")
    fig.colorbar(scatter, ax=ax, label="Probabilidad predicha congelada")
    fig.tight_layout(); buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=300, metadata={"Software": "matplotlib 3.9.2"})
    plt.close(fig); outputs["results/figures/F5_duration_dependence.png"] = buffer.getvalue()
    return outputs


def dataframe_bytes(frame):
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")


def compute(root, stage05, stage05_raw, metrics_bytes, selection, versions, guard):
    import joblib
    import pandas as pd
    from scipy.stats import spearmanr

    train, background, positions = load_train_and_background(root)
    # Se leen probabilidades congeladas, nunca y_true ni prediction.
    prediction_bytes = (root / "results/predictions/test_predictions.csv").read_bytes()
    frozen = pd.read_csv(io.BytesIO(prediction_bytes),
                         usecols=["modelo", "escenario", "variante", "source_row_id", "probability"],
                         float_precision="round_trip")
    best_scenario = str(selection.loc[selection.selected, "escenario"].iloc[0])
    # La selección anterior quedó cerrada exclusivamente con CV; recién ahora se abre test.
    test, test_hash = load_test_features_once(root, guard)
    grouped_frames, importance_rows, expected_rows, mapping_rows = [], [], [], []

    for scenario in SCENARIOS:
        for model in MODELS:
            for variant in VARIANTS:
                print(f"Calculando SHAP: {scenario} / {model} / {variant}...")
                model_rel = f"results/models/final/{scenario}_{model}_{variant}.joblib"
                pipeline = joblib.load(root / model_rel)
                features = [c for c in B.STAGE01.NUMERIC if variant == "con_duration" or c != "duration"]
                features += [*B.STAGE01.CATEGORICAL, "contact_cellular"]
                numeric = [c for c in B.STAGE01.NUMERIC if c in features]
                bg_matrix = transform(pipeline, background, features)
                test_matrix = transform(pipeline, test, features)
                probability = pipeline.predict_proba(test[features])[:, 1].astype(float)
                reference = frozen[(frozen.modelo == model) & (frozen.escenario == scenario)
                                   & (frozen.variante == variant)].sort_values("source_row_id")
                order = np.argsort(test.source_row_id.to_numpy())
                require(np.array_equal(reference.source_row_id.to_numpy(), test.source_row_id.to_numpy()[order])
                        and np.allclose(reference.probability.to_numpy(), probability[order], rtol=0, atol=1e-12),
                        "El modelo no reproduce las probabilidades congeladas del paso 05.")
                values, expected = explain_model(pipeline, model, bg_matrix, test_matrix)
                groups, transformed = original_groups(pipeline, numeric)
                original_columns = [*B.STAGE01.CATEGORICAL, *numeric, "contact_cellular"]
                grouped_values = aggregate_shap(values, groups, original_columns)
                require(np.allclose(grouped_values.sum(axis=1), values.sum(axis=1), rtol=0, atol=1e-12),
                        "La agrupación one-hot no conserva la suma SHAP.")
                raw_score = (pipeline.named_steps["model"].decision_function(test_matrix) if model == "LR" else
                             pipeline.named_steps["model"].predict(test_matrix, output_margin=True))
                tolerance = 1e-10 if model == "LR" else 1e-5
                require(np.allclose(expected + grouped_values.sum(axis=1), raw_score, rtol=0, atol=tolerance),
                        "Los valores SHAP no reconstruyen la salida raw del modelo.")
                frame = pd.DataFrame(grouped_values, columns=original_columns)
                frame.insert(0, "source_row_id", test.source_row_id.to_numpy())
                frame.insert(0, "variante", variant); frame.insert(0, "escenario", scenario); frame.insert(0, "modelo", model)
                frame["probability"] = probability
                if variant == "con_duration": frame["raw_duration"] = test.duration.to_numpy(dtype=float)
                else: frame["raw_duration"] = np.nan
                grouped_frames.append(frame)
                mean_abs = np.abs(grouped_values).mean(axis=0)
                rank = pd.Series(-mean_abs).rank(method="average").to_numpy()
                for column, score, position in zip(original_columns, mean_abs, rank):
                    importance_rows.append({"modelo": model, "escenario": scenario, "variante": variant,
                                            "variable": column, "mean_abs_shap": float(score), "rank": float(position),
                                            "n_test_explained": len(test)})
                expected_rows.append({"modelo": model, "escenario": scenario, "variante": variant,
                                      "expected_value_raw": expected, "n_background": len(background),
                                      "n_test_explained": len(test)})
                for index, (name, group) in enumerate(zip(transformed, groups)):
                    mapping_rows.append({"modelo": model, "escenario": scenario, "variante": variant,
                                         "transformed_index": index, "transformed_feature": name,
                                         "original_variable": group})

    grouped = pd.concat(grouped_frames, ignore_index=True)
    importance = pd.DataFrame(importance_rows).sort_values(["modelo", "variante", "escenario", "rank", "variable"])
    correlations = []
    for model in MODELS:
        for variant in VARIANTS:
            pieces = {s: importance[(importance.modelo == model) & (importance.variante == variant)
                                     & (importance.escenario == s)].set_index("variable").sort_index()["rank"]
                      for s in SCENARIOS}
            for left, right in (("baseline", "class_weights"), ("baseline", "smote"), ("class_weights", "smote")):
                require(pieces[left].index.equals(pieces[right].index), "Rankings con variables distintas.")
                rho, pvalue = spearmanr(pieces[left].to_numpy(), pieces[right].to_numpy())
                correlations.append({"modelo": model, "variante": variant, "escenario_a": left, "escenario_b": right,
                                     "spearman_rho": float(rho), "p_value_descriptive": float(pvalue),
                                     "n_variables": len(pieces[left]), "inferential_use": False})
    correlations = pd.DataFrame(correlations)
    background_ids = pd.DataFrame({"background_order": np.arange(1, len(background) + 1),
                                   "train_position_zero_based": positions,
                                   "source_row_id": background.source_row_id.to_numpy(),
                                   "Subscribed_train_only": background.Subscribed.to_numpy(dtype=int)})
    selection_out = selection.rename(columns={"mean": "cv_auc_pr_mean", "std": "cv_auc_pr_sample_std",
                                               "count": "cv_fold_count"})
    files = {
        "results/shap/shap_grouped_values.csv": dataframe_bytes(grouped),
        "results/shap/shap_expected_values.csv": dataframe_bytes(pd.DataFrame(expected_rows)),
        "results/shap/shap_feature_mapping.csv": dataframe_bytes(pd.DataFrame(mapping_rows)),
        "results/shap/background_train_ids.csv": dataframe_bytes(background_ids),
        "results/tables/shap_importance.csv": dataframe_bytes(importance),
        "results/tables/shap_rank_correlations.csv": dataframe_bytes(correlations),
        "results/tables/shap_best_xgb_scenario.csv": dataframe_bytes(selection_out),
    }
    files.update(figures(importance, grouped, best_scenario))
    require((root / "results/metrics_raw.csv").read_bytes() == metrics_bytes, "SHAP modificó metrics_raw.csv.")
    require((root / "results/predictions/test_predictions.csv").read_bytes() == prediction_bytes,
            "SHAP modificó predicciones congeladas.")
    manifest = {
        "stage": "06_shap", "status": "PASS", "decision": DECISION,
        "run_signature": {"stage05_manifest_sha256": B.digest(stage05_raw),
                          "script_sha256": B.digest(Path(__file__).read_bytes()),
                          "requirements_sha256": B.digest((root / "requirements_06.txt").read_bytes()),
                          "packages": versions, "python": platform.python_version(),
                          "platform": platform.system(), "machine": platform.machine()},
        "models_explained": 12, "n_test_rows_explained_per_model": len(test),
        "test_labels_used": False, "test_open_count": guard.test_open_count,
        "original_csv_attempts": guard.original_attempts, "test_sha256": test_hash,
        "metrics_raw_preserved_sha256": B.digest(metrics_bytes),
        "frozen_predictions_preserved_sha256": B.digest(prediction_bytes),
        "best_xgb_scenario_for_F5": best_scenario,
        "output_sha256": {name: B.digest(content) for name, content in files.items()},
        "next_stage": "07_stats tras resolver decisiones estadísticas pendientes",
    }
    return files, manifest


def publish(root, files, manifest):
    targets = [*OUTPUTS, "results/run_manifest_06.json"]
    require(not any((root / name).exists() for name in targets), "Ya existen salidas del paso 06; no se sobrescriben.")
    with tempfile.TemporaryDirectory(prefix=".stage06_", dir=root / "results") as temporary:
        staging = Path(temporary)
        for relative, content in files.items():
            target = staging / relative; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(content)
        manifest_bytes = B.json_bytes(manifest)
        for relative, content in [*files.items(), ("results/run_manifest_06.json", manifest_bytes)]:
            target = root / relative; target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle: handle.write(content)


def verify_existing(root, stage05_raw, versions):
    path = root / "results/run_manifest_06.json"
    if not path.exists(): return False
    saved = json.loads(path.read_bytes())
    signature = saved.get("run_signature", {})
    require(saved.get("status") == "PASS" and signature.get("stage05_manifest_sha256") == B.digest(stage05_raw),
            "La salida 06 existente no corresponde al paso 05 actual.")
    require(signature.get("script_sha256") == B.digest(Path(__file__).read_bytes())
            and signature.get("requirements_sha256") == B.digest((root / "requirements_06.txt").read_bytes()),
            "Código o dependencias cambiaron desde la ejecución 06.")
    require(signature.get("packages") == versions, "El entorno cambió desde la ejecución 06.")
    for relative, expected in saved["output_sha256"].items():
        require(B.digest((root / relative).read_bytes()) == expected, f"Salida 06 modificada: {relative}.")
    print("ETAPA 06 YA ESTABA COMPLETADA Y SUS HUELLAS FUERON VERIFICADAS.")
    return True


def main():
    versions = check_environment()
    guard = ExplanationDataGuard()
    stage05, stage05_raw, metrics_bytes, selection = verify_stage05(ROOT)
    if verify_existing(ROOT, stage05_raw, versions): return 0
    files, manifest = compute(ROOT, stage05, stage05_raw, metrics_bytes, selection, versions, guard)
    publish(ROOT, files, manifest)
    print(f"\nETAPA 06 COMPLETADA. 12 combinaciones explicadas con {manifest['n_test_rows_explained_per_model']} filas cada una.")
    print(f"F5 usa XGB/{manifest['best_xgb_scenario_for_F5']}, elegido únicamente con AUC-PR de CV.")
    print("Subscribed de test no fue utilizado; modelos, métricas, predicciones y umbrales permanecen congelados.")
    print("Confirma esta salida antes de preparar 07_stats.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
