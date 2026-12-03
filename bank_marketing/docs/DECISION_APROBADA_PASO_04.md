# Decisión confirmada para la etapa 04

Fecha: 09/11/2026. Respuesta explícita del usuario: «si confirmo».

Se preguntó si Weekend debía marcarse como categórica durante SMOTENC y
mantenerse binaria 0/1 para los modelos. El usuario confirmó esa propuesta.
Esta confirmación resuelve únicamente el punto 5 de DECISIONES_PENDIENTES.md.

El remuestreador recibe como categóricas las seis variables nominales del
brief y la posición de Weekend. OneHotEncoder sigue aplicándose a las seis
nominales; Weekend continúa como una sola columna 0/1. Los índices se calculan
por variante para contemplar la exclusión de PageValues.

El escenario `smote` conserva los hiperparámetros de los modelos del baseline,
sin pesos de clase y con umbral 0.5. SMOTENC usa semilla 42 y los valores
predeterminados de imbalanced-learn 0.12.4, explicitados para reproducibilidad:
`sampling_strategy='auto'`, `k_neighbors=5`, `categorical_encoder=None`.
En este problema binario, `auto` aumenta compradores hasta igualar el número
de no compradores del entrenamiento del fold. No se exploran otros valores.

Se respeta el orden del brief: OrdinalEncoder → SMOTENC → OneHotEncoder y
StandardScaler (este último solo para numéricas de LR) → modelo. SMOTENC
calcula distancias antes del escalado numérico. Las variables de mayor escala
pueden tener más influencia en los vecinos; se conserva el orden prescrito.
También pueden aparecer fracciones en variables de conteo numéricas, conforme
a la interpolación de SMOTENC; no se redondean ni se añaden restricciones nuevas.

Validación y test no se remuestrean. Test permanece reservado. Las decisiones
sobre umbrales, estadística y SHAP siguen pendientes y no se implementan aquí.
