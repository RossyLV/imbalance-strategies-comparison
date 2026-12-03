# Escenario baseline_threshold ("solo umbral"): procedencia y protocolo

**Estado:** agregado DESPUES de observar los resultados de los 5 escenarios originales.

El protocolo escrito inicial (docs/BRIEF_v2_original.txt) define 5 escenarios: baseline, class_weights, smote,
cw_threshold y smote_threshold. En ese plan el umbral solo se ajusta junto con pesos de clase o con SMOTE-NC.

Al revisar los resultados se vio que comparar una correccion contra un baseline evaluado con umbral 0.5 mezcla dos
efectos (el de la correccion y el de mover el umbral). Por eso se agrego `baseline_threshold`: el modelo sin
correccion con el umbral ajustado.

**Protocolo:** identico al de cw_threshold y smote_threshold (etapa 05): umbral que maximiza F1 (desempate: mayor
recall, despues menor umbral), elegido en cada pliegue externo con una CV interna de 5 pliegues (semilla 42) solo con el
entrenamiento externo; umbral final = mediana de los cinco umbrales por repeticion calculados con las predicciones
fuera de pliegue del baseline; evaluacion en test una sola vez.

**Efecto en el diseno:** 2 modelos x 6 escenarios x 2 variantes = 24 combinaciones; 600 filas de CV y 24 de test en
metrics_raw.csv; las familias de Holm pasan de 4 a 5 comparaciones por modelo y variante.

El articulo debe declarar que este escenario se agrego despues de observar los resultados.
