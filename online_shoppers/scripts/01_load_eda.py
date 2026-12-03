"""Etapa 01 del brief v2: validar, deduplicar y congelar las particiones.

No entrena modelos ni busca relaciones entre predictores y Revenue.
El acceso a test en esta etapa se limita a crearlo y validar la particion.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import random
import sys
import warnings
from pathlib import Path

SEED = 42
TEST_SIZE = 0.20
N_SPLITS = 5
N_REPEATS = 5
TARGET = "Revenue"
ID_COLUMN = "source_row_id"
ROOT = Path(__file__).resolve().parents[1]
NUMERIC = [
    "Administrative", "Administrative_Duration", "Informational",
    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
]
CODED_CATEGORICAL = ["OperatingSystems", "Browser", "Region", "TrafficType"]
CATEGORICAL = ["Month", "VisitorType", *CODED_CATEGORICAL]
COLUMNS = [
    *NUMERIC, "Month", *CODED_CATEGORICAL, "VisitorType", "Weekend", TARGET,
]
FEATURES = [name for name in COLUMNS if name != TARGET]
EXPECTED_COUNTS = {0: 10422, 1: 1908}


class ProtocolError(RuntimeError):
    """Una comprobacion fallida obliga a detener la etapa."""


def require(condition: bool, message: str) -> None:
    # Un chequeo explicito sigue activo aunque Python se ejecute con -O.
    if not condition:
        raise ProtocolError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def check_environment() -> dict[str, str]:
    require(sys.version_info[:2] == (3, 12),
            "Esta entrega se ha fijado para Python 3.12.x. Usa py -3.12 para crear el entorno.")
    versions = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ProtocolError(f"Falta {name}. Instala requirements.txt en el entorno del proyecto.") from exc
        require(actual == expected,
                f"Version distinta: {name}={actual}; se requiere {expected}. No se continua.")
        versions[name] = actual
    return versions


def load_and_validate(raw_bytes: bytes):
    import numpy as np
    import pandas as pd

    data = pd.read_csv(io.BytesIO(raw_bytes), dtype="string", encoding="utf-8-sig")
    require(list(data.columns) == COLUMNS,
            "El esquema o el orden de las 18 columnas no coincide con el CSV original.")
    require(len(data) == 12330, f"Se esperaban 12330 filas originales; se encontraron {len(data)}.")
    require(not data.isna().any().any(), "El archivo tiene valores nulos. No se imputa ni se continua.")
    require(not data.apply(lambda col: col.str.strip().eq("")).any().any(),
            "El archivo tiene celdas vacias o solo espacios.")

    for column in NUMERIC:
        data[column] = pd.to_numeric(data[column], errors="raise")
        require(bool(np.isfinite(data[column].to_numpy(dtype=float)).all()),
                f"Hay valores no finitos en {column}.")

    for column in CODED_CATEGORICAL:
        values = pd.to_numeric(data[column], errors="raise")
        require(bool(np.isfinite(values.to_numpy(dtype=float)).all()),
                f"Hay valores no finitos en {column}.")
        require(bool(values.eq(values.round()).all()), f"Hay codigos fraccionarios en {column}.")
        # Son etiquetas nominales, nunca cantidades para el modelo.
        data[column] = values.astype("int64").astype("string")

    for column in ["Weekend", TARGET]:
        values = data[column].str.strip().str.lower()
        require(bool(values.isin(["true", "false", "0", "1"]).all()),
                f"Codificacion no permitida en {column}: se admite True/False o 1/0.")
        data[column] = values.map({"true": 1, "false": 0, "1": 1, "0": 0}).astype("int8")

    require(data[TARGET].value_counts().to_dict() == EXPECTED_COUNTS,
            f"Distribucion original inesperada: {data[TARGET].value_counts().to_dict()}. "
            f"Se esperaba {EXPECTED_COUNTS}. No se continua.")
    return data


def row_tuples(frame, columns: list[str]) -> set[tuple]:
    return set(frame[columns].itertuples(index=False, name=None))


def check_partition(clean, train, test) -> dict[str, bool]:
    train_ids = set(train[ID_COLUMN])
    test_ids = set(test[ID_COLUMN])
    require(not train_ids.intersection(test_ids), "Hay indices originales compartidos entre train y test.")
    require(train_ids.union(test_ids) == set(clean[ID_COLUMN]), "Se perdieron o agregaron filas al dividir.")
    require(len(train) + len(test) == len(clean), "El total de filas de la particion no coincide.")
    require(not train[ID_COLUMN].duplicated().any() and not test[ID_COLUMN].duplicated().any(),
            "Hay identificadores repetidos dentro de una particion.")
    require(not row_tuples(train, COLUMNS).intersection(row_tuples(test, COLUMNS)),
            "Hay filas duplicadas entre train y test.")
    # Comprobar tambien X sin la etiqueta, para detectar identicos predictores
    # con etiquetas distintas. No se borran estos casos silenciosamente.
    require(not row_tuples(train, FEATURES).intersection(row_tuples(test, FEATURES)),
            "Hay predictores identicos entre train y test, aunque Revenue pueda diferir. "
            "Se necesita una decision de protocolo; no se continua.")
    require(set(train[TARGET]) == {0, 1} and set(test[TARGET]) == {0, 1},
            "Una de las particiones no contiene las dos clases.")
    for label in [0, 1]:
        expected = int(clean[TARGET].eq(label).sum()) * TEST_SIZE
        observed = int(test[TARGET].eq(label).sum())
        require(abs(observed - expected) <= 1, "La proporcion de clases no respeta el split estratificado.")
    return {
        "indices_disjuntos": True,
        "filas_completas_disjuntas": True,
        "predictores_disjuntos": True,
        "cobertura_completa": True,
        "estratificacion_verificada": True,
    }


def build_cv(train, test):
    import numpy as np
    from sklearn.model_selection import RepeatedStratifiedKFold

    splitter = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = []
    coverage = np.zeros((N_REPEATS, len(train)), dtype=int)
    all_positions = set(range(len(train)))
    test_ids = set(test[ID_COLUMN])
    train_ids = train[ID_COLUMN].to_numpy()
    for index, (fit_indices, valid_indices) in enumerate(splitter.split(train[FEATURES], train[TARGET])):
        repeat, fold = divmod(index, N_SPLITS)
        fit_set, valid_set = set(fit_indices), set(valid_indices)
        require(not fit_set.intersection(valid_set), "Un fold comparte indices de entrenamiento y validacion.")
        require(fit_set.union(valid_set) == all_positions, "Un fold no cubre todo el train.")
        require(not set(train_ids[fit_indices]).intersection(test_ids), "Un fold contiene indices del test.")
        require(not set(train_ids[valid_indices]).intersection(test_ids), "La validacion contiene indices del test.")
        require(not row_tuples(train.iloc[fit_indices], FEATURES).intersection(
            row_tuples(train.iloc[valid_indices], FEATURES)), "Predictores duplicados entre entrenamiento y validacion.")
        require(set(train.iloc[fit_indices][TARGET]) == {0, 1}
                and set(train.iloc[valid_indices][TARGET]) == {0, 1}, "Un fold no contiene ambas clases.")
        coverage[repeat, valid_indices] += 1
        folds.append({
            "repeat": repeat + 1, "fold": fold + 1,
            "train_positions": fit_indices.tolist(), "validation_positions": valid_indices.tolist(),
        })
    require(len(folds) == N_SPLITS * N_REPEATS, "La cantidad de folds es incorrecta.")
    require(bool((coverage == 1).all()), "Cada fila debe validarse una vez por repeticion.")
    return {
        "seed": SEED, "n_splits": N_SPLITS, "n_repeats": N_REPEATS,
        "indexing": "Posiciones desde cero en data/train.csv; no son source_row_id.",
        "folds": folds,
    }


def frame_bytes(frame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode("utf-8")


def verify_roundtrip(frame, content: bytes) -> None:
    import pandas as pd

    restored = pd.read_csv(io.BytesIO(content), dtype={name: "string" for name in CATEGORICAL},
                           float_precision="round_trip")
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), restored,
                                  check_dtype=False, check_exact=True)


def make_summary(original, clean, train, test, removed: int):
    import pandas as pd

    rows = []
    for name, frame in [("original", original), ("deduplicado", clean), ("train", train), ("test", test)]:
        positives = int(frame[TARGET].sum())
        rows.append({
            "conjunto": name, "filas": len(frame), "columnas_originales": len(COLUMNS),
            "negativos": len(frame) - positives, "positivos": positives,
            "porcentaje_positivos": 100 * positives / len(frame),
            "celdas_nulas": int(frame[COLUMNS].isna().sum().sum()),
            "duplicados_exactos_presentes": int(frame[COLUMNS].duplicated().sum()),
            "duplicados_eliminados_en_esta_etapa": removed if name == "deduplicado" else 0,
        })
    return pd.DataFrame(rows)


def execute(project_root: Path, versions: dict[str, str]) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    source = project_root / "data/online_shoppers_intention.csv"
    require(source.is_file(), f"No se encuentra el CSV original: {source}")
    random.seed(SEED)
    np.random.seed(SEED)
    raw_bytes = source.read_bytes()
    original = load_and_validate(raw_bytes)
    duplicate_mask = original.duplicated(keep="first")
    removed = int(duplicate_mask.sum())
    clean = original.loc[~duplicate_mask].copy()
    clean.insert(0, ID_COLUMN, clean.index.to_numpy())
    clean = clean.reset_index(drop=True)
    require(not clean[COLUMNS].duplicated().any(), "Persisten duplicados despues de deduplicar.")

    train, test = train_test_split(clean, test_size=TEST_SIZE, stratify=clean[TARGET], random_state=SEED)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    checks = check_partition(clean, train, test)
    cv = build_cv(train, test)
    checks["cv_cobertura_y_separacion_verificadas"] = True

    train_bytes, test_bytes = frame_bytes(train), frame_bytes(test)
    verify_roundtrip(train, train_bytes)
    verify_roundtrip(test, test_bytes)
    checks["csv_preserva_valores_numericamente"] = True

    split_rows = []
    for label, frame in [("train", train), ("test", test)]:
        for position, record in enumerate(frame.itertuples(index=False, name=None)):
            split_rows.append({"source_row_id": int(record[0]), "set": label, "position": position})
    split_index = pd.DataFrame(split_rows).sort_values(ID_COLUMN)
    summary = make_summary(original, clean, train, test, removed)
    audit = {
        "status": "PASS", "checks": checks, "seed": SEED,
        "deduplication": "Duplicados de las 18 columnas originales; conservar primera aparicion.",
        "source_row_id": "Indice original desde cero, sin contar cabecera. NO es predictor.",
        "summary": summary.to_dict(orient="records"),
        "test_policy": "Solo creado y verificado en 01. No cargar en 02-04 ni al seleccionar umbrales.",
        "models_trained": False,
    }
    outputs = {
        "data/train.csv": train_bytes,
        "data/test.csv": test_bytes,
        "data/split_manifest.csv": frame_bytes(split_index),
        "data/cv_splits.json": json_bytes(cv),
        "results/tables/T1_dataset.csv": frame_bytes(summary),
        "results/data_audit.json": json_bytes(audit),
    }
    manifest = {
        "stage": "01_load_eda", "protocol": "Brief v2.0; solo etapa de preparacion",
        "source_sha256": sha256(raw_bytes),
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "requirements_sha256": sha256((ROOT / "requirements.txt").read_bytes()),
        "python": platform.python_version(), "platform": platform.system(),
        "machine": platform.machine(), "packages": versions,
        "seeds_executed": {"python_random": SEED, "numpy": SEED, "holdout": SEED, "cv": SEED},
        "split": {"test_size": TEST_SIZE, "stratify": TARGET, "n_splits": N_SPLITS, "n_repeats": N_REPEATS},
        "features": {"numeric": NUMERIC, "categorical_nominal": CATEGORICAL, "binary": ["Weekend"]},
        "excluded_from_predictors": [ID_COLUMN, TARGET],
        "output_sha256": {name: sha256(content) for name, content in outputs.items()},
        "next_stage": "02_baseline, solo tras confirmacion del usuario",
    }
    outputs["results/run_manifest_01.json"] = json_bytes(manifest)

    # No hay resultados persistidos antes de que TODOS los controles pasen.
    # Las reejecuciones identicas validan los bytes sin alterar la particion.
    existing = [name for name in outputs if (project_root / name).exists()]
    if existing:
        require(len(existing) == len(outputs),
                "Hay salidas parciales de una ejecucion anterior. No se sobrescriben; solicita revision.")
        for name, expected in outputs.items():
            require((project_root / name).read_bytes() == expected,
                    f"La salida existente {name} difiere. No se sobrescribe ni se vuelve a particionar.")
        print("Salidas existentes verificadas: no se ha sobrescrito ningun archivo.")
    else:
        for name, content in outputs.items():
            target = project_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(content)

    # El resumen mostrado procede del CSV efectivamente guardado.
    saved_summary = pd.read_csv(project_root / "results/tables/T1_dataset.csv")
    print(saved_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nCONTROLES SUPERADOS. Semilla: {SEED}. Folds guardados: {len(cv['folds'])}.")
    print("No se ha entrenado ningun modelo ni evaluado rendimiento en test.")
    print("Detenerse aqui y confirmar la etapa 01 antes de continuar con 02_baseline.")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT,
                        help="Carpeta de datos/salidas; por defecto, la carpeta de este proyecto.")
    args = parser.parse_args()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            versions = check_environment()
            execute(args.project_root.resolve(), versions)
    except (ProtocolError, ValueError, OSError, AssertionError, Warning) as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
