# Decisión aprobada para la etapa 07

Confirmada por el usuario el 11/11/2026:

- bootstrap ordinario pareado de las filas de test, 2,000 repeticiones y semilla 42;
- los mismos índices para todas las combinaciones en cada repetición;
- rechazo determinista de una remuestra de una sola clase, si ocurriera;
- IC percentil bilateral del 95 % para AUC-PR, AUC-ROC, F1 y sus diferencias;
- McNemar exacto bilateral contra baseline;
- Holm en familias de cuatro comparaciones, separadas por modelo y variante;
- t corregida de Nadeau-Bengio para AUC-PR de los 25 pares CV, factor
  `1/25 + 1/4`, 24 grados de libertad e IC bilateral del 95 %;
- F6 muestra AUC-PR de test con IC bootstrap;
- no se abren los CSV de train/test, no se cargan modelos y no se cambia nada previo.
