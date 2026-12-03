# Aclaraciones pendientes antes de las etapas correspondientes

La etapa 01 usa las reglas inequívocas del brief: deduplicación previa,
holdout estratificado 80/20 y CV 5x5, todos con semilla 42. No modifica
hiperparámetros, escenarios ni métricas. Esta lista no constituye aprobación
de las propuestas: se debe confirmar antes de implementarlas.

1–4. **Umbrales y evaluación final: RESUELTOS.** Se aprobó validación interna
   5-fold con semilla 42 dentro de cada fold externo, cinco folds por repeat,
   desempate por mayor recall y menor umbral, mediana de cinco umbrales y una
   evaluación final de las 20 combinaciones. Véase
   `DECISION_APROBADA_PASO_05.md`.
5. **Weekend en SMOTENC: RESUELTO.** El usuario confirmó el 09/11/2026 tratar
   Weekend como categoría durante el remuestreo, conservando una variable
   binaria 0/1 para el modelo. Véase `DECISION_APROBADA_PASO_04.md`.
6. **Estadística: RESUELTO.** Bootstrap pareado ordinario de 2,000
   repeticiones, IC percentil 95 %, McNemar exacto, Holm por modelo y variante,
   y Nadeau-Bengio con factor `1/25 + 1/4` y 24 grados de libertad. Véase
   `DECISION_APROBADA_PASO_07.md`.
7. **SHAP: RESUELTO.** Se aprobó seleccionar el escenario XGBoost mediante
   AUC-PR de CV antes de abrir test, usar 200 filas estratificadas de train
   como fondo/masker, explicar ambas variantes y sumar SHAP one-hot por
   variable original antes del ranking. Véase `DECISION_APROBADA_PASO_06.md`.

Estas decisiones no impiden preparar y comprobar el dataset en 01.
Los controles anti-fuga de los pipelines, OOF, umbrales y 520 filas finales
corresponden a etapas futuras: no se presentan como ya verificados.
