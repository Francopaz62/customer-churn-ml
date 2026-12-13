# Monitoreo de Data Drift

`drift_report.py` compara la distribución de las variables de entrada del
dataset histórico (referencia, el mismo con el que se entrenó el modelo)
contra un lote "de producción" y genera un reporte HTML con
[Evidently](https://github.com/evidentlyai/evidently).

Como todavía no hay tráfico real, el lote de producción es **simulado**:
1000 clientes muestreados del histórico (semilla 42) a los que se les aplican
corrimientos plausibles:

| Cambio simulado | Escenario de negocio |
| --- | --- |
| 30 % de los contratos de uno o dos años pasan a mes a mes | campaña de captación con contratos flexibles |
| `tenure` multiplicado por un factor entre 0,4 y 0,8 | entra una camada de clientes nuevos |
| `MonthlyCharges` multiplicado por un factor entre 1,10 y 1,20 | aumento de precios |
| `TotalCharges` recalculado como `tenure × MonthlyCharges` | coherencia con los cambios anteriores |

## Cómo ejecutarlo

```bash
dvc pull                                    # descarga data/raw/customer_churn_historical.csv
python -m pip install -r requirements-monitoring.txt
python monitoring/drift_report.py
```

Evidently está en `requirements-monitoring.txt` y no en `requirements.txt`,
para no agrandar la imagen de la API. El reporte queda en
`monitoring/reports/drift_report.html` (se abre con cualquier navegador).

Evidently usa, para la referencia de más de 1000 filas, la distancia de
Wasserstein normalizada en las variables numéricas y la distancia de
Jensen-Shannon en las categóricas, con umbral 0,1 en ambos casos: hay drift si
la distancia es mayor o igual a 0,1.

## Resultado de la corrida

Salida de `python monitoring/drift_report.py`:

```
Variables con drift: 3 de 19
  - tenure: Wasserstein distance (normed) = 0.739 (umbral 0.1)
  - MonthlyCharges: Wasserstein distance (normed) = 0.412 (umbral 0.1)
  - TotalCharges: Wasserstein distance (normed) = 0.398 (umbral 0.1)
```

| Variable | Referencia (media / mediana) | Producción simulada (media / mediana) | Distancia | ¿Drift? |
| --- | --- | --- | --- | --- |
| `tenure` | 35,2 / 35,0 meses | 21,2 / 20,0 meses | 0,739 | Sí |
| `MonthlyCharges` | 68,2 / 73,9 | 78,5 / 84,5 | 0,412 | Sí |
| `TotalCharges` | 2312,1 / 2013,2 | 1686,5 / 1434,9 | 0,398 | Sí |
| `Contract` | 54,1 % mes a mes | 66,7 % mes a mes | 0,092 | No (debajo del umbral) |
| Resto de las categóricas | — | — | ≤ 0,02 | No |

## Interpretación

**Qué cambió.** Los clientes del lote son más nuevos (la proporción con 12
meses o menos pasa de 14,7 % a 28,9 %), pagan más por mes y, por tener menos
antigüedad, acumulan menos `TotalCharges`. Además, el 3,8 % del lote tiene un
`MonthlyCharges` mayor que el máximo visto en entrenamiento (114,41): para esos
clientes el modelo está extrapolando.

**El caso de `Contract`.** La proporción de contratos mes a mes sube 12,6
puntos, pero la distancia (0,092) queda apenas debajo del umbral y Evidently
no lo marca como drift. Es justamente la variable con mayor diferencia de
churn en el histórico (38,7 % en mes a mes contra 15,0 % en un año y 9,0 % en
dos años), así que un cambio de este tamaño importa para el negocio aunque no
supere el umbral por defecto. Conviene seguirla con un umbral más estricto
(por ejemplo 0,05) o mirar directamente la proporción por categoría.

**Impacto posible en el modelo.** En el histórico, las tres variables que se
movieron están asociadas con el churn: la tasa es 39,8 % con `tenure` ≤ 12
contra 16,8 % con más de 48 meses, y 42,0 % en el cuartil más alto de
`MonthlyCharges` contra 8,5 % en el más bajo. Por eso es esperable que:

- aumente la proporción de predicciones `CHURN` y de riesgo `HIGH`. Eso puede
  ser correcto (la población realmente es más riesgosa) o un error del modelo,
  y sin etiquetas no se puede distinguir;
- cambie la calibración de las probabilidades, y con ella la cantidad de
  clientes que caen en cada umbral de riesgo (0,30 y 0,60), lo que afecta la
  carga del equipo de retención;
- empeore la confiabilidad en los clientes con cargos fuera del rango de
  entrenamiento.

**Acción propuesta.** El drift en los datos de entrada **no implica por sí
solo reentrenar**: es una alarma para investigar.

1. Confirmar que el cambio es real y no un problema de datos (cambio de
   unidades, error en el ETL, otra fuente para `MonthlyCharges`).
2. Hablar con negocio: ¿hubo un aumento de precios o una campaña de
   captación? Si el cambio es esperado y permanente, la referencia quedó
   desactualizada.
3. Seguir la distribución de las predicciones (proporción de `HIGH`) en los
   logs de la API.
4. Cuando haya etiquetas (si el cliente efectivamente se fue, uno o dos meses
   después), medir recall, precisión y PR-AUC sobre los datos nuevos y
   compararlos con los de validación.
5. Reentrenar solo si la performance con datos etiquetados cae de forma
   relevante, sobre todo el recall, porque el costo principal es no detectar
   a un cliente que abandona. El nuevo modelo se registra como una nueva
   versión en MLflow y se despliega cambiando `MODEL_VERSION`.

## Limitaciones

- El lote es simulado: el reporte muestra el procedimiento, no el estado real
  de producción.
- La API no guarda las solicitudes (por diseño no se registra el cuerpo), así
  que para monitorear datos reales habría que persistir las entradas de forma
  anonimizada o exportarlas desde el sistema de origen.
- Solo se mide data drift de las variables de entrada; el concept drift
  (cambio en la relación entre variables y churn) requiere etiquetas.
