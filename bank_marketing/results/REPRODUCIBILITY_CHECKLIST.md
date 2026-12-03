# Lista final de reproducibilidad

- [x] Dataset auditado y duplicados eliminados antes de particionar.
- [x] Holdout estratificado separado antes del entrenamiento.
- [x] Validación cruzada 5×5 con semilla 42.
- [x] Preprocesamiento, pesos y SMOTENC aplicados dentro de cada fold.
- [x] Umbrales elegidos sin consultar test.
- [x] Test evaluado una sola vez en el paso 05.
- [x] SHAP calculado sin usar Subscribed de test.
- [x] Bootstrap pareado, McNemar exacto, Holm y Nadeau-Bengio ejecutados.
- [x] 600 filas CV y 24 filas test conservadas en metrics_raw.csv.
- [x] T1–T8 y F1–F6 generadas.
- [x] Dependencias fijadas y manifiestos con SHA-256.

## Manifiestos verificados

- `01_load_eda`: COMPLETED
- `02_baseline`: PASS
- `03_class_weights`: PASS
- `04_smote`: PASS
- `05_threshold`: PASS
- `06_shap`: PASS
- `07_stats`: PASS

La lista confirma la ejecución técnica. Antes de enviar el artículo todavía corresponde revisar redacción, referencias, normas de la revista y política de uso de IA.
