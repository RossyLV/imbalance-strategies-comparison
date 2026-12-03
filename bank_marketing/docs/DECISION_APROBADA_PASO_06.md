# Decisión aprobada para la etapa 06 (SHAP)

Confirmada por el usuario el 11/11/2026 para completar un proyecto de tesis
correcto y presentable.

- Se explican únicamente los dos modelos del protocolo: LR y XGBoost.
- Se analizan `baseline`, `class_weights` y `smote`, con y sin `PageValues`.
  Los escenarios con umbral no se repiten porque el umbral no cambia el modelo.
- Se reutilizan los 12 modelos finales congelados en la etapa 05; no se
  reentrena ni se ajusta nada con test.
- SHAP se calcula sobre todas las filas de test sin utilizar `Revenue`.
- El fondo/masker contiene 200 filas estratificadas tomadas exclusivamente de
  train con semilla 42.
- LR usa `LinearExplainer` con masker independiente y XGBoost usa
  `TreeExplainer` interventional en escala raw.
- Los SHAP de dummies one-hot se suman por observación para reconstruir cada
  variable original; después se calcula la importancia media absoluta.
- Los rankings completos se comparan por Spearman.
- El escenario del dependence plot de `PageValues` se elige únicamente por la
  media de AUC-PR en los 25 folds CV. Empate: menor DE y luego orden fijo
  baseline, class_weights, smote.
- La etapa no modifica métricas, predicciones, modelos ni umbrales previos.
