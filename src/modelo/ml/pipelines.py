"""Construcción de pipelines de Spark MLlib (Transformers -> Estimator)."""
from pyspark.ml import Pipeline
from pyspark.ml.clustering import GaussianMixture, KMeans
from pyspark.ml.feature import StandardScaler, VectorAssembler


# Usado en: P3 Ej1, Ej2, Ej4, Ej5
def crear_pipeline_kmeans(columnas, k, seed):
    """Pipeline VectorAssembler (Transformer) -> KMeans (Estimator).
    - VectorAssembler junta las columnas en el vector "features" que necesita MLlib.
    - seed fija la inicialización aleatoria de los centroides: mismo k y mismos datos
      dan siempre los mismos clusters.
    No se añade StandardScaler: apertura y cierre están en la misma unidad (€) y escala."""
    assembler = VectorAssembler(inputCols=columnas, outputCol="features")
    kmeans = KMeans(featuresCol="features", k=k, seed=seed)
    return Pipeline(stages=[assembler, kmeans])


# Usado en: P3 Ej9
def crear_kmeans(k, seed):
    """KMeans con k clusters; seed fija la posición inicial de los centroides."""
    return KMeans(featuresCol="features", k=k, seed=seed)


# Usado en: P3 Ej9
def crear_gmm(k, seed):
    """Gaussian Mixture con k componentes; seed fija la inicialización aleatoria de
    medias, covarianzas y pesos (algoritmo EM)."""
    return GaussianMixture(featuresCol="features", k=k, seed=seed)


# Usado en: P3 Ej9
def crear_pipeline_escalado(columnas, estimador):
    """Pipeline VectorAssembler -> StandardScaler -> estimador (KMeans o Gaussian Mixture).
    StandardScaler deja cada variable con media 0 y desviación 1: Return, RangeOpen y
    VolumenRelativo tienen escalas muy distintas y, sin escalar, la de mayor rango
    decidiría sola las distancias."""
    assembler = VectorAssembler(inputCols=columnas, outputCol="features_sin_escalar")
    scaler = StandardScaler(inputCol="features_sin_escalar", outputCol="features",
                            withMean=True, withStd=True)
    return Pipeline(stages=[assembler, scaler, estimador])
