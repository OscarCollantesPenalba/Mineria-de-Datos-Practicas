"""Búsqueda de hiperparámetros: a mano (Ej1) y con Hyperopt (Ej2)."""
import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

from src.modelo.ml.evaluacion import aic, silhouette, sse
from src.modelo.ml.pipelines import (crear_gmm, crear_kmeans, crear_pipeline_escalado,
                                     crear_pipeline_kmeans)
from src.modelo.ml.tracking import registrar_run


# Usado en: P3 Ej1, Ej2, Ej4
def entrenar_kmeans(datos, columnas, k, seed):
    """Entrena el pipeline con un k concreto y devuelve el modelo y sus predicciones."""
    modelo = crear_pipeline_kmeans(columnas, k, seed).fit(datos)
    return modelo, modelo.transform(datos)


# Usado en: P3 Ej1
def probar_valores_k(datos, columnas, valores_k, seed):
    """Entrena un KMeans por cada k y lo registra como una run de MLflow con su SSE y su silhouette.
    Devuelve la lista de SSE en el mismo orden que valores_k (para el método del codo)."""
    valores_sse = []
    for k in valores_k:
        modelo, predicciones = entrenar_kmeans(datos, columnas, k, seed)
        valor_sse = sse(modelo)
        registrar_run({"k": k, "seed": seed, "features": ",".join(columnas)},
                      {"sse": valor_sse, "silhouette": silhouette(predicciones)}, modelo)
        valores_sse.append(valor_sse)
    return valores_sse


# Usado en: P3 Ej2, Ej5
def crear_objetivo_kmeans(datos, columnas, seed):
    """Devuelve la función objetivo que Hyperopt llama en cada intento.
    Cada llamada entrena un KMeans con el k propuesto, lo registra como una run de MLflow
    y devuelve -silhouette: Hyperopt siempre MINIMIZA, así el mínimo de -silhouette
    es el máximo de silhouette."""
    def objetivo(params):
        k = int(params["k"])   # quniform devuelve el k como float (6.0)
        modelo, predicciones = entrenar_kmeans(datos, columnas, k, seed)
        valor = silhouette(predicciones)
        registrar_run({"k": k, "seed": seed, "features": ",".join(columnas)},
                      {"silhouette": valor}, modelo)
        return {"loss": -valor, "status": STATUS_OK}
    return objetivo


# Usado en: P3 Ej2, Ej5
def buscar_k_hyperopt(datos, columnas, k_min, k_max, max_evals, seed):
    """Búsqueda automática del mejor k con Hyperopt (TPE) y devuelve el k elegido."""
    # Espacio de búsqueda: k entero entre k_min y k_max (quniform con paso 1, ordinal).
    espacio = {"k": hp.quniform("k", k_min, k_max, 1)}
    mejor = fmin(fn=crear_objetivo_kmeans(datos, columnas, seed),
                 space=espacio,
                 algo=tpe.suggest,
                 max_evals=max_evals,
                 trials=Trials(),
                 rstate=np.random.default_rng(seed),   # semilla de Hyperopt: qué k se prueban
                 show_progressbar=False)               # sin barra de progreso: "muestra" solo lo pedido
    return int(mejor["k"])


# Usado en: P3 Ej9
def entrenar_escalado(datos, columnas, estimador):
    """Entrena el pipeline con escalado y devuelve el modelo y sus predicciones."""
    modelo = crear_pipeline_escalado(columnas, estimador).fit(datos)
    return modelo, modelo.transform(datos)


# Usado en: P3 Ej9
def probar_kmeans_escalado(datos, columnas, valores_k, seed):
    """KMeans con escalado para cada k; cada uno es una run de MLflow con su SSE.
    Devuelve la lista de SSE (mismo orden que valores_k) para el método del codo."""
    valores_sse = []
    for k in valores_k:
        modelo, _ = entrenar_escalado(datos, columnas, crear_kmeans(k, seed))
        valor = sse(modelo)
        registrar_run({"algoritmo": "KMeans", "k": k, "seed": seed, "features": ",".join(columnas),
                       "escalado": "StandardScaler"}, {"sse": valor}, modelo)
        valores_sse.append(valor)
    return valores_sse


# Usado en: P3 Ej9
def probar_gmm_escalado(datos, columnas, valores_k, seed):
    """Gaussian Mixture con escalado para cada k; cada uno es una run de MLflow con su AIC
    y su log-verosimilitud. Devuelve la lista de AIC (mismo orden que valores_k)."""
    valores_aic = []
    for k in valores_k:
        modelo, _ = entrenar_escalado(datos, columnas, crear_gmm(k, seed))
        valor = aic(modelo, len(columnas))
        registrar_run({"algoritmo": "GaussianMixture", "k": k, "seed": seed,
                       "features": ",".join(columnas), "escalado": "StandardScaler"},
                      {"aic": valor, "log_likelihood": modelo.stages[-1].summary.logLikelihood},
                      modelo)
        valores_aic.append(valor)
    return valores_aic
