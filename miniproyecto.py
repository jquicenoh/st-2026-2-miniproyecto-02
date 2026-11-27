"""Miniproyecto 2: aprendizaje automático y profundo contra el mejor modelo clásico.

Se corre de principio a fin con

    python miniproyecto.py

y deja las figuras en figuras/ y las tablas en resultados/. Las partes
marcadas con TODO las completa el grupo; mientras falten, el guion las
reporta como pendientes y sigue. El informe, docs/informe.md, cita las cifras
y las figuras que produce este guion.
"""
import time
import warnings
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit  # noqa: E402
from sklearn.neighbors import KNeighborsRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVR  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from torch import nn  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from comun import (RAIZ, backtest, cargar_serie, estacional_ingenuo,  # noqa: E402
                   fechas_siguientes, rmse)

# Después de importar statsmodels, que al cargarse fija sus propios avisos.
warnings.filterwarnings("ignore")
torch.set_num_threads(1)
FIGURAS = RAIZ / "figuras"
RESULTADOS = RAIZ / "resultados"
FIGURAS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)

SEMILLA = 2026
N_PRUEBA = 24          # los meses del backtest, los mismos de comun.backtest

# El último modelo que ajustó cada función modelo(entrenamiento, h). Sirve
# para contar sus parámetros después del backtest.
ULTIMO = {}

# ============================================================
# 1. La serie y el modelo a superar
# ============================================================
# TODO: los mismos datos del miniproyecto 1: copie la serie a datos/ con su
# ficha en datos/README.md y cambie estos cuatro datos. La serie de ejemplo
# solo sirve para probar que el guion corre.
ARCHIVO = "datos/prendas_vestir.csv"
FECHA = "fecha"
VALOR = "indice_ventas"
PERIODO = 12


def preparar(serie):
    """Conservar la serie original y verificar que no tenga valores faltantes."""
    if serie.isna().any():
        raise ValueError(
            "La serie contiene valores faltantes; revise la fuente."
        )
    return serie.copy()


def modelo_clasico(serie):
    """Retomar el SARIMA del miniproyecto 1 con la misma configuración."""

    def modelo(entrenamiento, h):
        ajuste = SARIMAX(
            entrenamiento,
            order=(0, 1, 0),
            seasonal_order=(1, 1, 1, 12),
            trend="n",
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit(disp=False, maxiter=500)

        if not ajuste.mle_retvals.get("converged", False):
            raise RuntimeError(
                "SARIMA no convergió en el entrenamiento "
                f"terminado en {entrenamiento.index[-1]:%Y-%m}."
            )

        pronosticos = np.asarray(
            ajuste.forecast(steps=h), dtype=float
        )

        if not np.isfinite(pronosticos).all():
            raise ValueError("SARIMA produjo pronósticos no finitos.")

        ULTIMO["modelo"] = ajuste
        return pronosticos

    return modelo

NOMBRE_CLASICO = "SARIMA(0,1,0)(1,1,1,12)"


def graficar_serie(serie):
    figura, eje = plt.subplots(figsize=(9, 3.4))
    eje.plot(serie.index, serie.to_numpy())
    eje.axvline(serie.index[-N_PRUEBA], color="gray", linestyle="--")
    eje.set_title(f"{VALOR}: serie mensual; a la derecha de la línea, los meses del backtest")
    eje.set_ylabel(VALOR)
    figura.tight_layout()
    figura.savefig(FIGURAS / "serie.png", dpi=120)
    plt.close(figura)


# ============================================================
# 2. La tabla supervisada
# ============================================================
# Lo que aprende cada modelo: "nivel" es la serie tal cual; "dif12" es la
# diferencia con el mismo mes del año anterior.
OBJETIVO = "dif12"  # Aprender el cambio respecto al mismo mes del año anterior.     # TODO: elija "nivel" o "dif12" y justifíquelo
REZAGOS = 12


def objetivo(y):
    return y.diff(PERIODO) if OBJETIVO == "dif12" else y


def a_nivel(y, z):
    """Del pronóstico del objetivo al nivel: y(t) = y(t-12) + z(t) si z es la diferencia."""
    return y.iloc[-PERIODO] + z if OBJETIVO == "dif12" else z


def tabla_supervisada(z):
    """Construir variables usando únicamente meses anteriores."""
    tabla = pd.DataFrame(index=z.index)

    for k in range(1, REZAGOS + 1):
        tabla[f"rezago_{k}"] = z.shift(k)

    tabla["mes"] = z.index.month
    tabla["media_3"] = z.shift(1).rolling(window=3).mean()

    return tabla


def comprobar_sin_fuga(serie):
    """Verificar que cambiar un mes no altere sus variables predictoras."""
    tabla_original = tabla_supervisada(objetivo(serie))

    for i in range(len(serie)):
        serie_alterada = serie.copy()
        serie_alterada.iloc[i] += 1000.0

        tabla_alterada = tabla_supervisada(
            objetivo(serie_alterada)
        )

        np.testing.assert_allclose(
            tabla_original.iloc[i].to_numpy(dtype=float),
            tabla_alterada.iloc[i].to_numpy(dtype=float),
            rtol=0,
            atol=0,
            equal_nan=True,
            err_msg=(
                "Fuga de información en el mes "
                f"{serie.index[i]:%Y-%m}"
            ),
        )

    print("Prueba sin fuga superada: cada fila usa solo meses anteriores.")


def filas_completas(y):
    z = objetivo(y)
    X = tabla_supervisada(z)
    completas = X.notna().all(axis=1) & z.notna()
    return X[completas], z[completas]


def recursivo(ajustado, y, h):
    """Pronosticar h meses incorporando cada predicción al historial."""
    historial = y.copy()
    pronosticos = []

    for fecha in fechas_siguientes(y, h):
        # Añadir el mes que se quiere pronosticar, todavía sin valor.
        extendida = pd.concat([
            historial,
            pd.Series([np.nan], index=[fecha]),
        ])

        # Construir sus variables a partir de los meses anteriores.
        X = tabla_supervisada(objetivo(extendida)).iloc[[-1]]

        # Predecir el objetivo y recuperar los puntos del índice.
        prediccion = float(
            np.asarray(ajustado.predict(X)).reshape(-1)[0]
        )
        valor = float(a_nivel(historial, prediccion))

        # Incorporar el pronóstico para calcular el siguiente mes.
        historial = extendida
        historial.loc[fecha] = valor
        pronosticos.append(valor)

    return np.asarray(pronosticos)


def con_tabla(fabrica):
    """Modelo para el backtest: arma la tabla con el entrenamiento del origen,
    ajusta un modelo nuevo y pronostica h meses en modo recursivo. El
    escalador vive dentro del modelo, así que se ajusta en cada origen."""
    def modelo(entrenamiento, h):
        X, z = filas_completas(entrenamiento)
        ajustado = fabrica()
        ajustado.fit(X, z)
        ULTIMO["modelo"] = ajustado
        return recursivo(ajustado, entrenamiento, h)
    return modelo


# ============================================================
# 3. Aprendizaje automático
# ============================================================
# Las cuatro fábricas devuelven un modelo nuevo sin entrenar; con_tabla
# ajusta uno por origen. KNN y SVR llevan el escalador dentro del pipeline.

def knn(n_neighbors=5):
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=n_neighbors))


def svr(C=1.0, epsilon=0.1):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=C, epsilon=epsilon))


def bosque(max_depth=None, min_samples_leaf=1):
    return RandomForestRegressor(n_estimators=100, max_depth=max_depth,
                                 min_samples_leaf=min_samples_leaf, random_state=SEMILLA)


def xgboost(max_depth=3, learning_rate=0.1):
    return XGBRegressor(n_estimators=200, max_depth=max_depth, learning_rate=learning_rate,
                        random_state=SEMILLA)


# Rejillas pequeñas para seleccionar con validación temporal.
REJILLAS = {
    "KNN": (
        knn,
        {"n_neighbors": [3, 5, 7]},
    ),
    "SVR": (
        svr,
        {
            "C": [0.1, 1.0, 10.0],
            "epsilon": [0.1, 1.0],
        },
    ),
    "Random Forest": (
        bosque,
        {
            "max_depth": [3, None],
            "min_samples_leaf": [1, 3],
        },
    ),
    "XGBoost": (
        xgboost,
        {
            "max_depth": [2, 3],
            "learning_rate": [0.03, 0.1],
        },
    ),
}


def sin_prefijo(parametros):
    return {nombre.split("__")[-1]: valor for nombre, valor in parametros.items()}


def ajustar_hiperparametros(serie):
    """Elegir hiperparámetros con validación temporal anterior al backtest."""
    anteriores = serie.iloc[:-N_PRUEBA]
    X, z = filas_completas(anteriores)
    validacion = TimeSeriesSplit(n_splits=3)
    elegidos = {}

    for nombre, (fabrica, rejilla) in REJILLAS.items():
        estimador = fabrica()

        # KNN y SVR incluyen un escalador dentro de un pipeline.
        if hasattr(estimador, "named_steps"):
            paso = estimador.steps[-1][0]
            rejilla_busqueda = {
                f"{paso}__{clave}": valores
                for clave, valores in rejilla.items()
            }
        else:
            rejilla_busqueda = rejilla

        busqueda = GridSearchCV(
            estimator=estimador,
            param_grid=rejilla_busqueda,
            scoring="neg_root_mean_squared_error",
            cv=validacion,
            n_jobs=1,
            error_score="raise",
        )
        busqueda.fit(X, z)

        elegidos[nombre] = sin_prefijo(busqueda.best_params_)

        print(
            f"{nombre}: {elegidos[nombre]} | "
            f"RMSE de validación: {-busqueda.best_score_:.2f}"
        )

    return elegidos


def graficar_importancia(serie, elegidos):
    """Graficar importancias usando datos anteriores al backtest."""
    anteriores = serie.iloc[:-N_PRUEBA]
    X, z = filas_completas(anteriores)

    figura, ejes = plt.subplots(
        1, 2, figsize=(12, 6), sharex=True
    )

    for eje, nombre in zip(
        ejes, ["Random Forest", "XGBoost"]
    ):
        fabrica = REJILLAS[nombre][0]
        modelo = fabrica(**elegidos[nombre])
        modelo.fit(X, z)

        importancias = pd.Series(
            modelo.feature_importances_,
            index=X.columns,
        ).sort_values()

        eje.barh(
            importancias.index,
            importancias.values,
            color="steelblue",
        )
        eje.set_title(nombre)
        eje.set_xlabel("Importancia relativa")
        eje.grid(axis="x", alpha=0.25)
        eje.set_axisbelow(True)

    figura.suptitle(
        "Importancia de variables para predecir el cambio interanual\n"
        "Ajuste con datos anteriores al backtest"
    )
    figura.tight_layout()
    figura.savefig(
        RAIZ / "figuras" / "importancia.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figura)

    print("Figura guardada en figuras/importancia.png")


# ============================================================
# 4. Aprendizaje profundo en PyTorch
# ============================================================
# Redes pequeñas y pocas épocas: el guion completo tiene que correr en CPU
# en pocos minutos.
EPOCAS_MAXIMAS = 300
TASA = 0.01
# En Colab con GPU la red y sus tensores van a cuda; sin GPU, a la CPU. Red se
# encarga de los dos: las clases de cada red no tienen que mover nada.
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


class Red:
    """Una red de PyTorch con fit y predict, para entrar a la tabla como un
    modelo de scikit-learn. Escala X y z con lo que ve en fit, que es el
    entrenamiento del origen, y devuelve el pronóstico en la escala original.
    Con secuencia=True la red recibe los rezagos en orden, con forma
    (lote, 12, 1), del más viejo al más reciente."""

    def __init__(self, construir, secuencia=False, epocas=EPOCAS_MAXIMAS, semilla=SEMILLA):
        self.construir = construir
        self.secuencia = secuencia
        self.epocas = epocas
        self.semilla = semilla

    def entradas(self, X):
        if self.secuencia:
            columnas = [f"rezago_{k}" for k in range(REZAGOS, 0, -1)]
            x = (X[columnas].to_numpy() - self.media) / self.desv
            return torch.tensor(x[:, :, None], dtype=torch.float32, device=DISPOSITIVO)
        return torch.tensor(self.escala_x.transform(X), dtype=torch.float32, device=DISPOSITIVO)

    def fit(self, X, z, X_val=None, z_val=None):
        torch.manual_seed(self.semilla)
        self.media, self.desv = z.mean(), z.std()
        self.escala_x = StandardScaler().fit(X)
        x = self.entradas(X)
        objetivo_t = torch.tensor(((z - self.media) / self.desv).to_numpy()[:, None],
                                  dtype=torch.float32, device=DISPOSITIVO)
        self.red = self.construir(x.shape[-1]).to(DISPOSITIVO)
        optimizador = torch.optim.Adam(self.red.parameters(), lr=TASA)
        perdida = nn.MSELoss()
        self.perdidas = []
        for _ in range(self.epocas):
            self.red.train()
            optimizador.zero_grad()
            error = perdida(self.red(x), objetivo_t)
            error.backward()
            optimizador.step()
            fila = [error.item()]
            if X_val is not None:
                fila.append(float(np.mean(((self.predict(X_val) - z_val) / self.desv) ** 2)))
            self.perdidas.append(fila)
        return self

    def predict(self, X):
        self.red.eval()
        with torch.no_grad():
            salida = self.red(self.entradas(X)).cpu().numpy()[:, 0]
        return salida * self.desv + self.media


class MLP(nn.Module):
    def __init__(self, entradas, ocultas=16):
        super().__init__()
        self.capas = nn.Sequential(nn.Linear(entradas, ocultas), nn.ReLU(),
                                   nn.Linear(ocultas, 1))

    def forward(self, x):
        return self.capas(x)


class LSTM(nn.Module):
    """Leer los 12 rezagos en orden y predecir el cambio interanual."""

    def __init__(self, ocultas=16):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=ocultas,
            num_layers=1,
            batch_first=True,
        )
        self.salida = nn.Linear(ocultas, 1)

    def forward(self, x):
        secuencia, _ = self.lstm(x)
        ultimo_estado = secuencia[:, -1, :]
        return self.salida(ultimo_estado)

class Conv1D(nn.Module):
    """Detectar patrones locales en los 12 cambios interanuales previos."""

    def __init__(self, canales=8):
        super().__init__()
        self.convolucion = nn.Conv1d(
            in_channels=1,
            out_channels=canales,
            kernel_size=3,
        )
        self.activacion = nn.ReLU()
        self.salida = nn.Linear(
            canales * (REZAGOS - 2), 1
        )

    def forward(self, x):
        # De (lote, meses, variables) a (lote, variables, meses).
        x = x.transpose(1, 2)
        x = self.activacion(self.convolucion(x))
        x = x.flatten(start_dim=1)
        return self.salida(x)


# Nombre, constructor y uso de entrada secuencial.
CANDIDATAS = {
    "MLP (8 ocultas)": (lambda n: MLP(n, 8), False),
    "MLP (32 ocultas)": (lambda n: MLP(n, 32), False),
    "LSTM (16 ocultas)": (lambda n: LSTM(16), True),
    "Conv1D (8 filtros)": (lambda n: Conv1D(8), True),
}


def validar_redes(serie):
    """Elegir tamaño del MLP y épocas sin utilizar el backtest."""
    anteriores = serie.iloc[:-N_PRUEBA]
    X, z = filas_completas(anteriores)

    # Los últimos 12 meses anteriores al backtest son la validación.
    X_ent, X_val = X.iloc[:-12], X.iloc[-12:]
    z_ent, z_val = z.iloc[:-12], z.iloc[-12:]

    print(
        f"Redes: {len(X_ent)} filas de entrenamiento "
        f"y {len(X_val)} de validación."
    )

    figura, ejes = plt.subplots(2, 2, figsize=(12, 8))
    resultados = {}

    for eje, (nombre, (construir, secuencia)) in zip(
        ejes.flat, CANDIDATAS.items()
    ):
        red = Red(
            construir,
            secuencia=secuencia,
            epocas=EPOCAS_MAXIMAS,
            semilla=SEMILLA,
        )
        red.fit(X_ent, z_ent, X_val, z_val)

        perdidas = np.asarray(red.perdidas)
        mejor_indice = int(np.argmin(perdidas[:, 1]))
        mejor_epoca = mejor_indice + 1
        mejor_perdida = float(perdidas[mejor_indice, 1])
        resultados[nombre] = (mejor_epoca, mejor_perdida)

        epocas = np.arange(1, len(perdidas) + 1)
        eje.plot(epocas, perdidas[:, 0], label="Entrenamiento")
        eje.plot(epocas, perdidas[:, 1], label="Validación")
        eje.axvline(
            mejor_epoca, color="gray", linestyle="--",
            label=f"Época elegida: {mejor_epoca}",
        )
        eje.set_title(nombre)
        eje.set_xlabel("Época")
        eje.set_ylabel("MSE del objetivo escalado")
        eje.legend(fontsize=8)
        eje.grid(alpha=0.25)

        print(
            f"{nombre}: época {mejor_epoca}, "
            f"pérdida mínima de validación {mejor_perdida:.4f}"
        )

    figura.suptitle("Validación temporal anterior al backtest")
    figura.tight_layout()
    figura.savefig(
        RAIZ / "figuras" / "perdida.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(figura)

    nombres_mlp = [
        nombre for nombre in resultados
        if nombre.startswith("MLP")
    ]
    mejor_mlp = min(
        nombres_mlp,
        key=lambda nombre: resultados[nombre][1],
    )

    elegidas = {
        nombre: epoca
        for nombre, (epoca, perdida) in resultados.items()
        if nombre == mejor_mlp or not nombre.startswith("MLP")
    }

    print(f"MLP elegido: {mejor_mlp}")
    print("Épocas para el backtest:", elegidas)
    return elegidas


def red(nombre, epocas, semilla=SEMILLA):
    """La fábrica de una red para con_tabla."""
    construir, secuencia = CANDIDATAS[nombre]
    return lambda: Red(construir, secuencia, epocas, semilla)


def repetir_con_semillas(serie, nombre, epocas):
    """Evaluar la misma red con cinco semillas en el backtest."""
    semillas = (SEMILLA, 1, 7, 42, 11)
    resultados = []

    for semilla in semillas:
        modelo = con_tabla(red(nombre, epocas, semilla))
        resultado = fila(nombre, serie, modelo)
        resultado["semilla"] = semilla
        resultados.append(resultado)

    tabla = pd.DataFrame(resultados)
    carpeta = RAIZ / "resultados"
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(carpeta / "semillas.csv", index=False)

    media = tabla["RMSE"].mean()
    desviacion = tabla["RMSE"].std()

    print(tabla.to_string(index=False))
    print(
        f"RMSE con cinco semillas: media {media:.2f}, "
        f"desviación estándar {desviacion:.2f}"
    )
    return tabla


# ============================================================
# 5. La tabla y la elección
# ============================================================

def contar_parametros(ajustado):
    """Cuántos números guarda el modelo ajustado. En los clásicos y las redes
    son los parámetros; en KNN, los valores que memoriza; en SVR, los vectores
    de soporte y sus coeficientes; en los árboles, los nodos."""
    if hasattr(ajustado, "params"):
        return len(ajustado.params)
    if isinstance(ajustado, Red):
        return sum(p.numel() for p in ajustado.red.parameters())
    final = ajustado.steps[-1][1] if hasattr(ajustado, "steps") else ajustado
    if isinstance(final, KNeighborsRegressor):
        return final.n_samples_fit_ * final.n_features_in_
    if isinstance(final, SVR):
        return final.support_vectors_.size + final.dual_coef_.size + 1
    if isinstance(final, RandomForestRegressor):
        return sum(arbol.tree_.node_count for arbol in final.estimators_)
    if isinstance(final, XGBRegressor):
        return len(final.get_booster().trees_to_dataframe())
    return 0


def fila(nombre, serie, modelo):
    ULTIMO.clear()
    inicio = time.perf_counter()
    _, promedio = backtest(serie, modelo)
    segundos = time.perf_counter() - inicio
    parametros = contar_parametros(ULTIMO["modelo"]) if "modelo" in ULTIMO else 0
    print(f"  {nombre}: RMSE {promedio['RMSE']:.2f} en {segundos:.1f} s")
    return {"modelo": nombre, "RMSE": round(promedio["RMSE"], 2),
            "MAE": round(promedio["MAE"], 2), "MAPE": round(promedio["MAPE"], 2),
            "parametros": parametros, "segundos": round(segundos, 1)}


def graficar_pronosticos(serie, modelos):
    """Pronóstico desde el último origen del backtest de cada modelo elegido."""
    entrenamiento, real = serie.iloc[:-12], serie.iloc[-12:]
    figura, eje = plt.subplots(figsize=(9, 3.6))
    eje.plot(serie.index[-36:], serie.iloc[-36:].to_numpy(), color="black", label="real")
    for nombre, modelo in modelos.items():
        pronostico = modelo(entrenamiento, 12)
        eje.plot(real.index, pronostico, marker="o", markersize=3,
                 label=f"{nombre} (RMSE {rmse(real, pronostico):.1f})")
    eje.set_ylabel(VALOR)
    eje.set_title("Pronóstico a 12 meses desde el último origen")
    eje.legend(fontsize=8)
    figura.tight_layout()
    figura.savefig(FIGURAS / "pronosticos.png", dpi=120)
    plt.close(figura)


def pendiente(parte, error):
    print(f"  pendiente: {parte} ({error})")


def main():
    inicio = time.perf_counter()
    cruda = cargar_serie(ARCHIVO, FECHA, VALOR)
    print(f"Serie: {len(cruda)} meses, de {cruda.index[0]:%Y-%m} a "
          f"{cruda.index[-1]:%Y-%m}, {cruda.isna().sum()} vacíos")
    serie = preparar(cruda)
    graficar_serie(serie)

    print("1. Línea base y modelo a superar")
    filas = [fila("estacional ingenuo", serie,
                  lambda t, h: estacional_ingenuo(t, h, PERIODO))]
    elegidos_para_figura = {}
    try:
        clasico = modelo_clasico(serie)
        filas.append(fila(NOMBRE_CLASICO, serie, clasico))
        elegidos_para_figura[NOMBRE_CLASICO] = clasico
    except NotImplementedError as error:
        pendiente("parte 1", error)

    print("2. Tabla supervisada")
    try:
        comprobar_sin_fuga(serie)
        tabla_lista = True
    except NotImplementedError as error:
        pendiente("parte 2", error)
        tabla_lista = False

    if tabla_lista:
        print("3. Aprendizaje automático")
        try:
            elegidos = ajustar_hiperparametros(serie)
            graficar_importancia(serie, elegidos)
            modelos_aa = {nombre: con_tabla(lambda f=fabrica, p=elegidos[nombre]: f(**p))
                          for nombre, (fabrica, _) in REJILLAS.items()}
            filas_aa = [fila(nombre, serie, modelo) for nombre, modelo in modelos_aa.items()]
            filas += filas_aa
            mejor_aa = min(filas_aa, key=lambda f: f["RMSE"])["modelo"]
            elegidos_para_figura[mejor_aa] = modelos_aa[mejor_aa]
        except NotImplementedError as error:
            pendiente("parte 3", error)

        print("4. Aprendizaje profundo")
        try:
            epocas = validar_redes(serie)
            filas_red = [fila(f"{nombre}, {e} épocas", serie, con_tabla(red(nombre, e)))
                         for nombre, e in epocas.items()]
            filas += filas_red
            mejor = min(zip(epocas, filas_red), key=lambda par: par[1]["RMSE"])[0]
            elegidos_para_figura[mejor] = con_tabla(red(mejor, epocas[mejor]))
            repetir_con_semillas(serie, mejor, epocas[mejor])
        except NotImplementedError as error:
            pendiente("parte 4", error)

    print("5. La tabla")
    tabla = pd.DataFrame(filas).sort_values("RMSE")
    tabla.to_csv(RESULTADOS / "metricas.csv", index=False)
    print(tabla.to_string(index=False))
    print("Mejor modelo por RMSE:", tabla.iloc[0]["modelo"])
    if len(elegidos_para_figura) > 1:
        graficar_pronosticos(serie, elegidos_para_figura)
    print(f"Tiempo total: {time.perf_counter() - inicio:.0f} s")


if __name__ == "__main__":
    main()
