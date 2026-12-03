# Resultados para la redacción del artículo

> Documento generado automáticamente a partir de los archivos finales verificados.
> Las frases son descriptivas; deben integrarse al artículo con la discusión y referencias correspondientes.

## Diseño analizado

Se compararon dos algoritmos (regresión logística y XGBoost), seis escenarios de tratamiento del desbalance (el sexto, solo umbral, se agregó después de observar los resultados) y dos variantes (con y sin duration). La validación cruzada empleó 25 pares y el holdout se evaluó una sola vez.

## Métrica primaria: AUC-PR

- **LR, con_duration:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.598 ± 0.016); en test obtuvo AUC-PR=0.601 y F1=0.511.
- **LR, sin_duration:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.451 ± 0.015); en test obtuvo AUC-PR=0.454 y F1=0.320.
- **XGB, con_duration:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.670 ± 0.014); en test obtuvo AUC-PR=0.667 y F1=0.608.
- **XGB, sin_duration:** el mayor AUC-PR medio de CV entre los escenarios que cambian el modelo fue `baseline` (0.467 ± 0.017); en test obtuvo AUC-PR=0.480 y F1=0.350.

Los escenarios de ajuste de umbral conservan el mismo AUC-PR y AUC-ROC que su modelo padre, porque estas métricas no dependen del umbral. Sus posibles diferencias se observan en F1, precisión, recall y MCC.

## Ablación de duration

- En el baseline de **LR**, AUC-PR de test fue 0.601 con duration y 0.454 sin duration (diferencia descriptiva con−sin=0.147).
- En el baseline de **XGB**, AUC-PR de test fue 0.667 con duration y 0.480 sin duration (diferencia descriptiva con−sin=0.187).

Esta diferencia no debe interpretarse como causal. duration puede contener información muy cercana al resultado, por lo que ambas variantes deben reportarse y discutirse.

## Incertidumbre y pruebas

- T4 contiene IC bootstrap pareados del 95 % para 72 estimaciones (AUC-PR, AUC-ROC y F1).
- McNemar con Holm produjo 20 comparaciones significativas de 20 para errores binarios.
- Nadeau-Bengio con Holm produjo 14 comparaciones significativas de 20 para diferencias de AUC-PR en CV.
- La significancia estadística no implica relevancia práctica; se deben interpretar también el tamaño y la dirección de las diferencias y sus intervalos.

## Limitaciones que deben declararse

- Datasets de un solo contexto cada uno y sin validación externa.
- Holdout relativamente pequeño y clase positiva minoritaria.
- Posible fuga conceptual asociada a duration, abordada mediante ablación.
- Pesos y SMOTENC pueden afectar la calibración; Brier se interpreta separadamente del ranking.
- Los resultados no deben generalizarse automáticamente a otros contextos o periodos.

## Archivos que respaldan estas afirmaciones

- T2 y T3: métricas completas de LR y XGBoost.
- T4: intervalos bootstrap y diferencias contra baseline.
- T5: McNemar exacto con Holm.
- T6: Nadeau-Bengio con Holm.
- T8: ablación descriptiva con y sin duration.
- F1–F6: figuras del protocolo.
