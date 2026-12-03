# Decisiones confirmadas para la etapa 05

Confirmación del usuario: 10/11/2026, después de recibir las cinco decisiones
recomendadas respondió «ok dame el paso 5».

1. Para estimar sin optimismo las métricas CV dependientes del umbral, cada
   fold externo usa un `StratifiedKFold` interno de 5 folds, barajado y con
   semilla 42, exclusivamente sobre el entrenamiento externo. El umbral
   interno se evalúa sobre la validación externa nunca usada para elegirlo.
2. La frase ambigua «25 pares de un mismo repeat» se interpreta como los cinco
   folds que realmente componen cada una de las cinco repeticiones del 5x5.
3. El umbral maximiza F1. Si hay empate exacto, se elige primero mayor recall
   y después el menor umbral. `precision_recall_curve` se usa sin eliminar
   puntos intermedios.
4. Se obtiene un umbral global por repetición a partir de sus cinco bloques
   OOF. El umbral final es la mediana de los cinco umbrales por repetición.
5. Tras cerrar umbrales únicamente con train, se ajustan los modelos finales
   con todo train. `test.csv` se abre una sola vez en la etapa 05 para evaluar
   las 20 combinaciones. Sus probabilidades y etiquetas predichas se congelan
   para bootstrap y McNemar posteriores. SHAP será análisis explicativo
   posterior y no cambiará modelos, umbrales ni métricas.

Los escenarios de umbral son `cw_threshold` y `smote_threshold`. Comparten las
probabilidades de los modelos con `class_weights` y `smote`, respectivamente;
solo cambia la regla que transforma probabilidad en etiqueta. Por ello AUC-PR,
AUC-ROC y Brier deben ser idénticos entre cada par en los mismos datos.

La etapa produce 200 filas CV nuevas (2 modelos × 2 escenarios × 2 variantes
× 25 folds) y abre test para agregar las 20 filas finales de los cinco
escenarios. El acumulado esperado pasa de 300 CV/0 test a 500 CV/20 test.
