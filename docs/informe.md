# Informe del miniproyecto 2

Llene cada sección reemplazando los marcadores `{{...}}`, sin quitar las
secciones. Las cifras salen de lo que imprime `python miniproyecto.py` y las
figuras son las que ese guion deja en `figuras/`. Las fórmulas van en LaTeX
(`$...$` o `$$...$$`).

## 1. La serie y el modelo a superar

Se analizó el índice mensual de ventas reales de prendas de vestir y textiles, total nacional, de la Encuesta Mensual de Comercio del DANE, con base 2019 = 100. La serie comprende 92 observaciones entre enero de 2019 y agosto de 2026. Se mantuvo la preparación del miniproyecto 1: no se imputaron valores porque no había faltantes y se conservaron los picos estacionales y la caída de 2020.

![La serie](../figuras/serie.png)

El estacional ingenuo fue el modelo con menor error global del miniproyecto 1. Para un horizonte de doce meses, repite el valor del mismo mes del año anterior:

$$
\hat y_{T+h\mid T}=y_{T+h-12},
\qquad h=1,\ldots,12.
$$

Aquí, $T$ representa el último mes observado y $h$ el horizonte del pronóstico.

Como referencia clásica ajustada se conservó el modelo $\mathrm{SARIMA}(0,1,0)(1,1,1)_{12}$ seleccionado en el primer proyecto. Su ecuación es:

$$
(1-\Phi B^{12})(1-B)(1-B^{12})y_t = (1+\Theta B^{12})\varepsilon_t.
$$

$B$ es el operador de rezago, $\Phi$ el coeficiente autorregresivo estacional, $\Theta$ el coeficiente de media móvil estacional y $\varepsilon_t$ la innovación. El modelo incorpora una diferencia regular y una estacional de periodo 12, sin tendencia determinista ni variables exógenas. Se mantuvieron los órdenes y la preparación anteriores, y sus parámetros se volvieron a estimar con el entrenamiento disponible en cada origen.

| Modelo de referencia | RMSE | MAE | MAPE (%) |
|---|---:|---:|---:|
| Estacional ingenuo | 6.26 | 5.54 | 4.87 |
| SARIMA(0,1,0)(1,1,1,12) | 8.54 | 7.30 | 7.29 |

Las métricas coinciden, a dos decimales, con las del miniproyecto 1. RMSE y MAE se expresan en puntos del índice; MAPE, en porcentaje. El estacional ingenuo se mantiene como ganador global y el SARIMA como referencia paramétrica.

Se utilizó el mismo backtest de `comun.py`, sin modificarlo: se reservaron los últimos 24 meses como intervalo de evaluación y se generaron pronósticos de 12 meses desde 13 orígenes, con entrenamiento expansivo. Cada métrica se calcula por origen y luego se promedia. El primer origen es agosto de 2024 y el último, agosto de 2025.

Como limitación heredada, la selección de la estructura SARIMA en el primer proyecto se realizó sobre la serie completa. Aunque sus parámetros se ajustan únicamente con el entrenamiento de cada origen, esta selección previa hace que su evaluación conserve un carácter exploratorio.

## 2. La tabla supervisada

Se construyó una tabla supervisada con una fila por mes y 14 variables predictoras: doce rezagos del objetivo, el mes calendario y una media móvil de tres meses.

Se eligió `OBJETIVO = "dif12"`, de modo que los modelos aprenden la diferencia entre el índice de ventas de un mes y el del mismo mes del año anterior:

$$
z_t=y_t-y_{t-12}.
$$

Esta diferencia se expresa en puntos del índice, no en porcentaje. Se eligió para que los modelos aprendieran las desviaciones respecto al patrón anual, cuya utilidad ya mostraba el buen desempeño del estacional ingenuo. Esta elección no implica que se haya demostrado estacionariedad.

Las variables predictoras son:

| Columnas | Definición | Cantidad |
|---|---|---:|
| `rezago_1` a `rezago_12` | Valores del objetivo de los doce meses anteriores | 12 |
| `mes` | Número del mes calendario que se pronostica, de 1 a 12 | 1 |
| `media_3` | Promedio del objetivo de los tres meses anteriores | 1 |

Para los rezagos se utiliza:

$$
x_{t,k}=z_{t-k},
\qquad k=1,\ldots,12.
$$

La variable de fecha es:

$$
m_t=\operatorname{mes}(t).
$$

La media móvil se calcula como:

$$
\operatorname{media}_{3,t}
=
\frac{z_{t-1}+z_{t-2}+z_{t-3}}{3}.
$$

En el código, los rezagos se construyen con `z.shift(k)` y la media móvil con `z.shift(1).rolling(window=3).mean()`. Desplazar la serie antes de calcular la ventana evita incluir el objetivo del propio mes que se predice. El mes calendario puede utilizarse porque se conoce de antemano.

La función `filas_completas` conserva las filas cuyo objetivo y predictores están definidos. Con la serie completa quedan 68 filas y 14 columnas predictoras. Los primeros 24 meses no generan filas completas: doce se necesitan para calcular la diferencia interanual y otros doce para disponer de todos sus rezagos. Esta pérdida inicial se debe a las transformaciones, no a datos faltantes en la fuente.

### Comprobación de ausencia de fuga en los predictores

La función `comprobar_sin_fuga` recorre los meses de la serie. Para cada mes, modifica su valor en una copia, vuelve a calcular el objetivo y reconstruye la tabla supervisada. Después comprueba que la fila de predictores correspondiente a ese mismo mes permanezca idéntica a la original.

El objetivo del mes sí puede cambiar, pero sus predictores no deben hacerlo: los rezagos y la media móvil utilizan únicamente meses anteriores, mientras que el mes calendario se conoce de antemano. Si la comparación detecta alguna diferencia en los predictores, se lanza `AssertionError`.

La ejecución superó la comprobación e imprimió:

> Prueba sin fuga superada: cada fila usa solo meses anteriores.

Esta prueba verifica que los predictores de una fila no dependan del valor del mes que se intenta predecir. La separación temporal de los escaladores, los hiperparámetros y las épocas se controla adicionalmente en sus respectivas funciones.

### Pronóstico recursivo a doce meses

La función `recursivo` parte del historial disponible en el origen y pronostica los doce meses siguientes uno a uno. Para cada mes, agrega su fecha al historial con un valor todavía desconocido (`NaN`), construye la última fila de predictores y utiliza el modelo ajustado para estimar el cambio interanual.

Como el objetivo es `dif12`, la función `a_nivel` reconstruye el índice de ventas sumando el cambio estimado al valor del mismo mes del año anterior:

$$
\hat y_{T+h\mid T}
=
y_{T+h-12}
+
\hat z_{T+h\mid T},
\qquad h=1,\ldots,12.
$$

El pronóstico obtenido se incorpora al historial para construir los predictores del mes siguiente. Así, a partir del segundo paso, algunos rezagos contienen cambios estimados en pasos anteriores. No se utilizan las ventas reales posteriores al origen y los errores pueden propagarse durante la recursión.

Para este horizonte de doce meses, los valores que sirven como base anual permanecen dentro del historial observado al origen. Si el modelo predijera cambio interanual cero durante los doce pasos, la reconstrucción reproduciría los últimos doce valores observados y sería equivalente al estacional ingenuo.

### Ajuste de los escaladores dentro de cada origen

La función `con_tabla` construye las filas supervisadas usando únicamente el entrenamiento del origen, crea un modelo nuevo, lo ajusta y llama a `recursivo`. El modelo permanece fijo durante los doce pasos del pronóstico y vuelve a ajustarse al avanzar al siguiente origen del backtest.

En KNN y SVR, `StandardScaler` forma parte del pipeline. Por tanto, sus medias y desviaciones se estiman únicamente con el entrenamiento de cada origen. Durante la búsqueda de hiperparámetros, el pipeline también ajusta el escalador por separado dentro del entrenamiento de cada partición temporal. Random Forest y XGBoost no utilizan escalado en esta implementación.

En las redes, la clase `Red` calcula la media y la desviación del objetivo usando únicamente los datos recibidos para entrenamiento. El MLP estandariza sus columnas de entrada mediante `StandardScaler`; la LSTM y la Conv1D escalan los rezagos con la media y la desviación del objetivo de entrenamiento. Las tres redes escalan también la salida y revierten esa transformación al predecir, antes de reconstruir el nivel.

Los datos de validación y los meses futuros del horizonte no participan en el ajuste de estos escaladores.

## 3. Aprendizaje automático

Los hiperparámetros de los cuatro modelos se seleccionaron mediante `GridSearchCV`, con las siguientes rejillas:

| Modelo | Hiperparámetro | Valores explorados |
|---|---|---|
| KNN | `n_neighbors` | 3, 5, 7 |
| SVR | `C` | 0.1, 1, 10 |
| SVR | `epsilon` | 0.1, 1 |
| Random Forest | `max_depth` | 3, None |
| Random Forest | `min_samples_leaf` | 1, 3 |
| XGBoost | `max_depth` | 2, 3 |
| XGBoost | `learning_rate` | 0.03, 0.1 |

Se mantuvieron 100 árboles en Random Forest y 200 en XGBoost, ambos con semilla 2026. KNN y SVR incluyeron `StandardScaler` dentro de un pipeline.

La selección utilizó exclusivamente `serie.iloc[:-N_PRUEBA]`, con `N_PRUEBA = 24`: los 68 meses comprendidos entre enero de 2019 y agosto de 2024. Después de construir el objetivo y los predictores quedaron 44 filas completas.

Se aplicó `TimeSeriesSplit(n_splits=3)`, que mantiene el orden cronológico y amplía progresivamente el entrenamiento:

| Partición | Filas de entrenamiento | Filas de validación |
|---|---:|---:|
| 1 | 11 | 11 |
| 2 | 22 | 11 |
| 3 | 33 | 11 |

Cada bloque de validación es posterior a su entrenamiento. Se eligió la combinación con menor RMSE medio de validación, utilizando `scoring="neg_root_mean_squared_error"` y cambiando el signo de la puntuación al imprimirla.

| Modelo | Hiperparámetros elegidos | RMSE de validación |
|---|---|---:|
| KNN | `n_neighbors=3` | 14.45 |
| SVR | `C=10`, `epsilon=1` | 24.72 |
| Random Forest | `max_depth=3`, `min_samples_leaf=3` | 13.97 |
| XGBoost | `max_depth=3`, `learning_rate=0.1` | 12.08 |

Ninguno de los 24 meses del backtest, de septiembre de 2024 a agosto de 2026, participó en esta selección. Las configuraciones elegidas se mantuvieron fijas durante el backtest, mientras cada modelo se volvió a ajustar con el entrenamiento disponible en cada origen.

Estos RMSE de validación corresponden a predicciones del objetivo `dif12` con rezagos observados. No equivalen al RMSE final del pronóstico recursivo a doce meses, que se evalúa después de reconstruir el nivel del índice.

![Importancia de las variables](../figuras/importancia.png)

En Random Forest, la variable de mayor importancia fue `rezago_1`, seguida de `media_3` y `rezago_12`. En XGBoost también predominó `rezago_1`, seguido de `rezago_12` y `rezago_3`. Estos rezagos corresponden al cambio interanual (`dif12`), no al nivel original del índice. Ambos modelos utilizaron principalmente información reciente y del mismo periodo del año anterior.

En el miniproyecto 1, la PACF de la serie con diferencia regular y estacional mostró picos en los rezagos 3, 9, 12, 24 y 36. Existe una coincidencia parcial: el rezago 12 destaca en ambos ensambles y el 3 también destaca en XGBoost. El rezago 9 tiene poca importancia y los rezagos 24 y 36 no forman parte de la tabla supervisada.

La comparación debe interpretarse considerando que la PACF se calculó sobre una serie con ambas diferencias, mientras que los ensambles utilizan rezagos de la diferencia interanual. Además, la PACF mide dependencia lineal parcial y las importancias describen el uso de las variables dentro de los árboles; no representan efectos causales.

Los cuatro modelos se evaluaron mediante el mismo backtest, con pronósticos recursivos a doce meses y métricas calculadas sobre el nivel del índice:

| Modelo | RMSE | MAE | MAPE (%) |
|---|---:|---:|---:|
| XGBoost | 9.17 | 8.23 | 7.81 |
| SVR | 9.32 | 8.59 | 8.08 |
| Random Forest | 11.32 | 10.60 | 10.51 |
| KNN | 15.15 | 14.13 | 13.57 |

XGBoost obtuvo el menor RMSE, MAE y MAPE entre los cuatro modelos de aprendizaje automático. Sin embargo, ninguno superó al SARIMA de referencia, cuyo RMSE fue 8.54, ni al estacional ingenuo, con RMSE de 6.26. Por tanto, las configuraciones evaluadas no mejoraron estas referencias en el backtest.

## 4. Aprendizaje profundo

Se implementaron tres redes en PyTorch: un MLP, una LSTM y una Conv1D. Las tres predicen el cambio interanual (`dif12`), que posteriormente se transforma al nivel del índice.

| Red | Arquitectura | Entrada | Parámetros |
|---|---|---|---:|
| MLP | Capa lineal de 14 entradas a 32 neuronas, ReLU y capa lineal de 32 a 1 | Las 14 columnas de la tabla supervisada | 513 |
| LSTM | Una capa LSTM con una variable de entrada y 16 unidades ocultas; capa lineal de 16 a 1 aplicada a la salida del último paso | Secuencia de 12 rezagos, del más antiguo al más reciente | 1233 |
| Conv1D | Convolución con 8 filtros y kernel de tamaño 3, ReLU, aplanado y capa lineal de 80 a 1 | Secuencia de 12 rezagos, del más antiguo al más reciente | 113 |

El MLP recibe los doce rezagos, el mes calendario y la media móvil como columnas. Se compararon tamaños de 8 y 32 neuronas ocultas mediante validación temporal; se conservó el de 32, como se explica con las curvas de pérdida.

La LSTM recibe un tensor de forma `(lote, 12, 1)`, ordenado desde `rezago_12` hasta `rezago_1`. Procesa los doce pasos y utiliza la salida del último paso para producir una predicción mediante la capa lineal.

Se eligió Conv1D como tercera red para explorar patrones locales entre cambios interanuales de meses consecutivos con una arquitectura pequeña. Sus filtros examinan grupos de tres meses. La entrada se transpone a `(lote, 1, 12)`; la convolución produce diez posiciones por filtro y, al aplanarlas, se obtienen 80 valores para la capa de salida.

Los parámetros reportados corresponden a los pesos y sesgos de cada red. Las redes secuenciales utilizan únicamente los doce rezagos; el mes y la media móvil se incluyen en el MLP.

![Curvas de pérdida](../figuras/perdida.png)

Las épocas y el tamaño del MLP se eligieron mediante validación temporal anterior al backtest. Se utilizaron los 68 meses de enero de 2019 a agosto de 2024, que generaron 44 filas supervisadas completas. Las primeras 32 filas se destinaron al entrenamiento y las últimas 12, correspondientes a septiembre de 2023 a agosto de 2024, a validación.

Se entrenó cada candidata hasta 300 épocas, con semilla 2026, optimizador Adam y tasa de aprendizaje de 0.01. Se seleccionó la época con menor pérdida de validación:

| Red candidata | Época elegida | MSE mínimo de validación |
|---|---:|---:|
| MLP de 8 neuronas ocultas | 23 | 0.1161 |
| MLP de 32 neuronas ocultas | 12 | 0.0968 |
| LSTM de 16 unidades ocultas | 38 | 0.0377 |
| Conv1D de 8 filtros | 18 | 0.2528 |

En las curvas, la pérdida de entrenamiento continúa disminuyendo mientras la de validación aumenta después de sus mínimos, lo que indica sobreajuste al prolongar el entrenamiento. En los MLP esto se observa después de las épocas 23 y 12, respectivamente, y en Conv1D después de la época 18. La LSTM presenta oscilaciones y su mínimo global se encuentra en la época 38; no se observa un aumento estrictamente continuo después de ese punto.

Se conservó el MLP de 32 neuronas porque obtuvo menor pérdida mínima de validación que el de 8. Para el backtest se fijaron 12 épocas para el MLP elegido, 38 para la LSTM y 18 para Conv1D. En cada origen se entrenó una red nueva durante ese número de épocas.

Las pérdidas de la figura son MSE del objetivo escalado, no RMSE del índice en su nivel original. Ningún mes del backtest participó en la elección del tamaño del MLP ni de las épocas.

Conv1D fue la red con menor RMSE en el backtest con la semilla predeterminada 2026: obtuvo 7.30, frente a 13.29 de la LSTM y 17.09 del MLP. Se repitió su backtest completo con cinco semillas, manteniendo la arquitectura de 8 filtros y las 18 épocas seleccionadas previamente.

| Semilla | RMSE |
|---|---:|
| 2026 | 7.30 |
| 1 | 7.14 |
| 7 | 10.01 |
| 42 | 3.98 |
| 11 | 10.11 |
| **Media** | **7.71** |
| **Desviación estándar muestral** | **2.52** |

Los resultados se guardaron en `resultados/semillas.csv`. El RMSE varió entre 3.98 y 10.11, mostrando sensibilidad a la inicialización aleatoria.

El SARIMA de referencia obtuvo RMSE de 8.54. La diferencia respecto al RMSE medio de Conv1D fue de 0.83 puntos del índice:

$$
8.54-7.71=0.83<2.52.
$$

Esta diferencia es menor que la desviación estándar entre semillas. Por tanto, aunque Conv1D presentó un error medio inferior al SARIMA, su ventaja no fue estable frente a la inicialización: dos de las cinco ejecuciones obtuvieron un RMSE mayor que el clásico. Esta comparación es descriptiva y no constituye una prueba de significancia estadística.

Se mantuvo la semilla predeterminada 2026 para la tabla principal y se informaron las cinco ejecuciones, sin seleccionar posteriormente la semilla de menor error en el backtest.

## 5. La tabla y la elección

La tabla presenta los resultados de `resultados/metricas.csv`, ordenados por RMSE. Las métricas corresponden al promedio entre los 13 orígenes del backtest; RMSE y MAE se expresan en puntos del índice y MAPE en porcentaje.

| Modelo | RMSE | MAE | MAPE (%) | Parámetros | Segundos |
|---|---:|---:|---:|---:|---:|
| Estacional ingenuo | 6.26 | 5.54 | 4.87 | 0 | 0.0 |
| Conv1D (8 filtros), 18 épocas | 7.30 | 6.14 | 5.88 | 113 | 0.8 |
| SARIMA(0,1,0)(1,1,1,12) | 8.54 | 7.30 | 7.29 | 3 | 3.7 |
| XGBoost | 9.17 | 8.23 | 7.81 | 2468 | 1.5 |
| SVR | 9.32 | 8.59 | 8.08 | 826 | 0.8 |
| Random Forest | 11.32 | 10.60 | 10.51 | 1234 | 3.7 |
| LSTM (16 ocultas), 38 épocas | 13.29 | 12.81 | 12.30 | 1233 | 1.3 |
| KNN | 15.15 | 14.13 | 13.57 | 784 | 0.8 |
| MLP (32 ocultas), 12 épocas | 17.09 | 15.02 | 14.27 | 513 | 0.8 |

La columna `Parámetros` sigue el criterio del código base: parámetros estimados en SARIMA, pesos y sesgos en las redes, valores de entrada almacenados en KNN, vectores de soporte y coeficientes en SVR, y nodos en los ensambles. El conteo corresponde al modelo ajustado en el último origen.

Los segundos corresponden al backtest de cada modelo en el entorno utilizado. El valor 0.0 del estacional ingenuo se debe al redondeo a una décima. La ejecución completa del guion, incluyendo selección, evaluación y figuras, tardó 26 segundos.

![Pronósticos desde el último origen](../figuras/pronosticos.png)

Los RMSE de la leyenda corresponden únicamente al último origen, con pronósticos de septiembre de 2025 a agosto de 2026. Por eso difieren de los valores de la tabla, que promedian los 13 orígenes del backtest.

El MLP y la LSTM no superaron al SARIMA de referencia: sus RMSE fueron 17.09 y 13.29, respectivamente, frente a 8.54 del clásico.

El grupo atribuye este resultado, como explicación plausible, a la limitada cantidad de datos frente a la capacidad de las redes. En los orígenes del backtest se dispuso de entre 44 y 56 filas supervisadas de entrenamiento, mientras que el MLP tiene 513 parámetros y la LSTM, 1233. Esta relación dificulta aprender patrones que se mantengan en meses futuros. Las curvas de pérdida también muestran señales de sobreajuste: la pérdida de entrenamiento disminuye, pero la de validación aumenta después de alcanzar sus mínimos, aunque en la LSTM el comportamiento presenta oscilaciones.

Conv1D sí superó al SARIMA con la semilla predeterminada: obtuvo un RMSE de 7.30 con 113 parámetros. Sin embargo, sus cinco ejecuciones produjeron RMSE entre 3.98 y 10.11. La mejora media frente al SARIMA fue de 0.83 puntos, inferior a la desviación estándar entre semillas de 2.52 puntos. Por ello, la ventaja observada depende de la inicialización y no fue consistente en las cinco ejecuciones.

Además, el estacional ingenuo obtuvo el menor RMSE de la tabla principal, con 6.26. Este resultado muestra que repetir el valor del mismo mes del año anterior constituye una referencia fuerte para esta serie y que una mayor complejidad no garantizó mejores pronósticos.

## 6. Conclusión

El grupo pondría en uso el estacional ingenuo como primera opción para esta serie. Obtuvo el menor error en la tabla principal: RMSE de 6.26, MAE de 5.54 y MAPE de 4.87 %. Su pronóstico es fácil de explicar: para cada mes se utiliza el valor observado en el mismo mes del año anterior.

Este modelo necesita al menos doce meses de historial para generar el pronóstico anual y no estima parámetros. En este trabajo se evaluó con entrenamientos de entre 68 y 80 meses. Su backtest registró 0.0 segundos al redondear a una décima, frente a los 3.7 segundos del SARIMA. Por tanto, la elección combina menor error observado, menor costo de cálculo y una explicación directa del pronóstico.

Conv1D fue la mejor red y superó al SARIMA con la semilla predeterminada, pero no al estacional ingenuo. Además, su variación entre semillas impide considerar estable su ventaja frente al SARIMA. Con los resultados disponibles, no se justifica asumir sus 113 parámetros y su mayor complejidad para sustituir al modelo elegido.

La principal limitación del estacional ingenuo es que supone que el patrón del año anterior seguirá siendo útil: no incorpora por sí mismo cambios nuevos de tendencia ni acontecimientos extraordinarios. Su elección se fundamenta en el backtest realizado y deberá revisarse al disponer de nuevas observaciones.