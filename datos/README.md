# Datos del proyecto

## Descripción de la serie

Se utiliza el índice mensual de ventas reales de prendas de vestir y
textiles, total nacional, publicado por el Departamento Administrativo
Nacional de Estadística (DANE) en la Encuesta Mensual de Comercio (EMC).

El índice tiene base 2019 = 100 y representa la evolución relativa de
las ventas a precios constantes. No representa cantidades de prendas
ni ingresos expresados en pesos.

| Campo | Valor |
|---|---|
| Archivo utilizado por el análisis | `prendas_vestir.csv` |
| Qué mide | Índice de ventas reales de prendas de vestir y textiles, total nacional, base 2019 = 100. |
| Fuente | DANE — Encuesta Mensual de Comercio (EMC), anexo de agosto de 2026. |
| Archivo original | `anex-EMC-ComercioMinorista-ago2026.xlsx` |
| Hoja del Excel | `2.2` |
| Columna del Excel | `4. Prendas de vestir y textiles` |
| Condiciones de uso | Términos y condiciones generales del DANE; se conserva la atribución de la fuente. |
| Frecuencia | Mensual; fechas al inicio de cada mes (`MS`). |
| Periodo | Enero de 2019 a agosto de 2026. |
| Número de observaciones | 92 |
| Columna de fecha | `fecha` |
| Columna que se pronostica | `indice_ventas` |
| Unidad | Puntos del índice. |
| Periodo estacional utilizado | 12 meses. |

## Fuente y condiciones de uso

- [DANE — EMC, información histórica](https://www.dane.gov.co/index.php/estadisticas-por-tema/comercio-interno/encuesta-mensual-de-comercio-emc/encuesta-mensual-de-comercio-emc-historicos).
- [Anexo EMC de agosto de 2026](https://www.dane.gov.co/files/operaciones/EMC/anex-EMC-ComercioMinorista-ago2026.xlsx).
- [Términos y condiciones del DANE](https://www.dane.gov.co/index.php/en/terrminos-y-condiciones-dane).

Se remite a las condiciones generales de uso del DANE, sin atribuir una
licencia Creative Commons específica al archivo.

**Atribución:** Fuente: Departamento Administrativo Nacional de
Estadística: www.dane.gov.co

## Preparación del CSV

El CSV se preparó en el miniproyecto 1 mediante `preparar_datos.py`,
siguiendo los pasos descritos a continuación. Para el miniproyecto 2
se conserva el mismo archivo, sin modificar sus valores.

1. Se leyó la hoja `2.2` del Excel original.
2. Se eliminaron espacios al inicio y al final de los encabezados.
3. Se seleccionaron las columnas de año, mes e índice de ventas.
4. Se completaron las etiquetas de año de las filas intermedias con el
   último año disponible.
5. Se convirtieron los nombres de los meses a números.
6. Se conservaron las filas correspondientes a meses y se construyeron
   sus fechas.
7. Se convirtió el índice de ventas a valores numéricos.
8. Se ordenaron las observaciones por fecha.
9. Se comprobó que no existieran fechas duplicadas, ventas faltantes
   ni meses ausentes.
10. Se exportó `prendas_vestir.csv`, con las columnas `fecha` e
    `indice_ventas`.

Completar las etiquetas de año no implica imputar valores de ventas.

## Calidad y tratamiento de los datos

La serie preparada contiene 92 observaciones mensuales consecutivas,
sin valores faltantes de ventas ni fechas duplicadas.

Se conservan todas las observaciones, incluidos los máximos estacionales
recurrentes y la caída excepcional de 2020. No se imputan, eliminan,
recortan ni sustituyen valores observados.

Se conserva la preparación del miniproyecto 1: comprobar la ausencia
de valores faltantes y devolver una copia de la serie original.

La decisión de tratamiento que se conserva del miniproyecto 1 es:

> Sin huecos: no se imputa. Se conservan todas las observaciones,
> incluidos los picos estacionales y la caída excepcional de 2020.

## Serie de ejemplo del repositorio base

`air_passengers.csv` corresponde al ejemplo del curso. La serie del
grupo para desarrollar el miniproyecto 2 es `prendas_vestir.csv`.

## Informe

El análisis y los resultados del miniproyecto 2 se documentarán en
[el informe del miniproyecto](../docs/informe.md).