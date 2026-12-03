# Resultados para la redacción del artículo

> Documento generado automáticamente a partir de los archivos finales verificados.
> Las frases son descriptivas; deben integrarse al artículo con la discusión y referencias correspondientes.

## Diseño analizado

Se compararon dos algoritmos (regresión logística y XGBoost), seis escenarios de tratamiento del desbalance (el sexto, solo umbral, se agregó después de observar los resultados) y dos variantes (con y sin PageValues). La validación cruzada empleó 25 pares y el holdout se evaluó una sola vez.

## Métrica primaria: AUC-PR

- **LR, con_PageValues:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `class_weights` (0.647 ± 0.026); en test obtuvo AUC-PR=0.663 y F1=0.620.
- **LR, sin_PageValues:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.327 ± 0.022); en test obtuvo AUC-PR=0.333 y F1=0.073.
- **XGB, con_PageValues:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.750 ± 0.021); en test obtuvo AUC-PR=0.758 y F1=0.678.
- **XGB, sin_PageValues:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.376 ± 0.020); en test obtuvo AUC-PR=0.375 y F1=0.187.

Los escenarios de ajuste de umbral conservan el mismo AUC-PR y AUC-ROC que su modelo padre, porque estas métricas no dependen del umbral. Sus posibles diferencias se observan en F1, precisión, recall y MCC.

## Ablación de PageValues

- En el baseline de **LR**, AUC-PR de test fue 0.655 con PageValues y 0.333 sin PageValues (diferencia descriptiva con−sin=0.322).
- En el baseline de **XGB**, AUC-PR de test fue 0.758 con PageValues y 0.375 sin PageValues (diferencia descriptiva con−sin=0.383).

Esta diferencia no debe interpretarse como causal. PageValues puede contener información muy cercana al resultado, por lo que ambas variantes deben reportarse y discutirse.

## Incertidumbre y pruebas

- T4 contiene IC bootstrap pareados del 95 % para 72 estimaciones (AUC-PR, AUC-ROC y F1).
- McNemar con Holm produjo 17 comparaciones significativas de 20 para errores binarios.
- Nadeau-Bengio con Holm produjo 10 comparaciones significativas de 20 para diferencias de AUC-PR en CV.
- La significancia estadística no implica relevancia práctica; se deben interpretar también el tamaño y la dirección de las diferencias y sus intervalos.

## Limitaciones que deben declararse

- Datasets de un solo contexto cada uno y sin validación externa.
- Holdout relativamente pequeño y clase positiva minoritaria.
- Posible fuga conceptual asociada a PageValues, abordada mediante ablación.
- Pesos y SMOTENC pueden afectar la calibración; Brier se interpreta separadamente del ranking.
- Los resultados no deben generalizarse automáticamente a otros contextos o periodos.

## Archivos que respaldan estas afirmaciones

- T2 y T3: métricas completas de LR y XGBoost.
- T4: intervalos bootstrap y diferencias contra baseline.
- T5: McNemar exacto con Holm.
- T6: Nadeau-Bengio con Holm.
- T8: ablación descriptiva con y sin PageValues.
- F1–F6: figuras del protocolo.
