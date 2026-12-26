from src.modelo.comun import config
from src.modelo.comun.semillas import fijar_semillas
from src.modelo.ml.datos import (datos_empresa, leer_gold, sector_mes, sentimiento_mes_anterior,
                                 variables_derivadas, volumen_relativo)
from src.modelo.ml.feature_store import guardar_version, leer_version
from src.modelo.ml.correlacion import correlacion, matriz_correlacion
from src.modelo.ml.evaluacion import dias_con_distinto_cluster, k_codo, perfil_clusters, silhouette
from src.modelo.ml.pipelines import crear_gmm, crear_kmeans
from src.modelo.ml.tuning import (buscar_k_hyperopt, entrenar_escalado, entrenar_kmeans,
                                  probar_gmm_escalado, probar_kmeans_escalado, probar_valores_k)
from src.modelo.ml.tracking import mejores_runs, runs_ordenadas, usar_experimento
from src.controlador.base_controller import BaseController

class MLController(BaseController):
    """Práctica 3: MLOps (KMeans, Hyperopt, MLflow, feature store) y aprendizaje no supervisado
    sobre la gold exportada del data lake (data/export/gold, la misma que usa Power BI).
    Orquesta los ejercicios: llama a funciones del modelo y pasa los resultados a la vista.
    La lógica vive en src/modelo; aquí solo se encadenan llamadas y se muestran resultados."""

    # Ejercicios implementados, en orden de ejecución.
    EJERCICIOS = ["ej1", "ej2", "ej3", "ej4", "ej5", "ej6", "ej7", "ej8", "ej9"]

    def __init__(self, spark, view):
        super().__init__(spark, view)
        fijar_semillas(config.SEED)

#========================================================================================
#===================CLASE 1 - Sistema MLOps (KMeans, Hyperopt, MLflow) ==================
#========================================================================================

    def ej1(self):
        # Ej1
        # Herramienta IA usada: Claude
        self.view.titulo("Ej1")
        hecho = leer_gold(self.spark, config.EXPORT_GOLD_HECHO)
        bbva = datos_empresa(hecho, config.TICKER_BBVA, config.FEATURES_EJ1)
        # Un KMeans (una run) por cada k; se elige k con el método del codo del SSE
        usar_experimento(config.EXPERIMENTO_EJ1)
        valores_sse = probar_valores_k(bbva, config.FEATURES_EJ1, config.VALORES_K_EJ1, config.SEED)
        self.view.valor("Número de agrupaciones", k_codo(config.VALORES_K_EJ1, valores_sse))

    def ej2(self):
        # Ej2
        # Herramienta IA usada: Claude
        self.view.titulo("Ej2")
        hecho = leer_gold(self.spark, config.EXPORT_GOLD_HECHO)
        bbva = datos_empresa(hecho, config.TICKER_BBVA, config.FEATURES_EJ1)
        # Seeds: la del modelo, KMeans(seed), fija los centroides iniciales (mismo k -> mismos
        # clusters); la de Hyperopt, fmin(rstate), fija qué valores de k se prueban y en qué orden.
        usar_experimento(config.EXPERIMENTO_KMEANS_BBVA)
        k = buscar_k_hyperopt(bbva, config.FEATURES_EJ1, config.K_MIN_EJ2, config.K_MAX_EJ2,
                              config.MAX_EVALS_EJ2, config.SEED)
        self.view.valor("Número de agrupaciones seleccionado por Hyperopt", k)

    def ej3(self):
        # Ej3 (requiere el Ej2)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej3")
        runs = runs_ordenadas(config.EXPERIMENTO_KMEANS_BBVA, "silhouette")
        self.view.runs(runs, "silhouette")

    def ej4(self):
        # Ej4 (opcional)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej4")
        hecho = leer_gold(self.spark, config.EXPORT_GOLD_HECHO)
        bbva = datos_empresa(hecho, config.TICKER_BBVA, config.FEATURES_EJ1)
        guardar_version(self.spark, bbva, config.FEATURE_STORE, config.VERSION_FEATURES_EJ4)
        features_v1 = leer_version(self.spark, config.FEATURE_STORE, config.VERSION_FEATURES_EJ4)
        _, pred_original = entrenar_kmeans(bbva, config.FEATURES_EJ1, config.K_EJ4, config.SEED)
        _, pred_v1 = entrenar_kmeans(features_v1, config.FEATURES_EJ1, config.K_EJ4, config.SEED)
        self.view.valor("Silhouette con los datos originales", silhouette(pred_original))
        self.view.valor("Silhouette con las features versión 1", silhouette(pred_v1))
        self.view.valor("Días con distinto cluster", dias_con_distinto_cluster(pred_original, pred_v1))
        # Reproducibilidad: la versión 1 congela los datos exactos aunque la gold cambie y la seed
        # elimina el azar de KMeans; así el modelo se puede recrear y auditar (0 diferencias).

    def ej5(self):
        # Ej5 (opcional)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej5")
        # Misma búsqueda que el Ej2 con otras columnas de BBVA (variación y rango intradía)
        hecho = leer_gold(self.spark, config.EXPORT_GOLD_HECHO)
        bbva_variacion = datos_empresa(hecho, config.TICKER_BBVA, config.FEATURES_EJ5)
        usar_experimento(config.EXPERIMENTO_EJ5)
        buscar_k_hyperopt(bbva_variacion, config.FEATURES_EJ5, config.K_MIN_EJ2, config.K_MAX_EJ2,
                          config.MAX_EVALS_EJ2, config.SEED)
        self.view.mejores_runs(mejores_runs("silhouette"), "silhouette")
        self.view.mensaje("Comentario: cada experimento guarda las runs de un mismo algoritmo sobre "
                          "unos mismos datos, con su historial y su mejor run. Al separarlos se compara "
                          "el mismo KMeans sobre Open/Close y sobre variación/rango sin mezclar métricas, "
                          "y se ve que con otros datos cambian el k elegido y la calidad de la agrupación.")

#========================================================================================
#===================CLASE 2 - Aprendizaje no supervisado (DBSCAN, GMM) ==================
#========================================================================================

    def ej6(self):
        # Ej6 (comentario en el informe)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej6")
        hecho = variables_derivadas(leer_gold(self.spark, config.EXPORT_GOLD_HECHO))
        matriz = matriz_correlacion(hecho, config.COLUMNAS_CORRELACION_EJ6)
        self.view.matriz(config.COLUMNAS_CORRELACION_EJ6, matriz)

    def ej7(self):
        # Ej7 (comentario en el informe)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej7")
        hecho = variables_derivadas(leer_gold(self.spark, config.EXPORT_GOLD_HECHO))
        self.view.valor("Correlación diaria entre Sentimiento y Return",
                        correlacion(hecho, "Sentimiento", "Return"))

    def ej8(self):
        # Ej8 (comentario en el informe)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej8")
        hecho = variables_derivadas(leer_gold(self.spark, config.EXPORT_GOLD_HECHO))
        empresas = leer_gold(self.spark, config.EXPORT_GOLD_DIM_EMPRESA)
        fechas = leer_gold(self.spark, config.EXPORT_GOLD_DIM_FECHA)
        tabla = sentimiento_mes_anterior(sector_mes(hecho, empresas, fechas))
        self.view.valor("Correlación entre SentMedioMes y RetMedioMes (mismo mes)",
                        correlacion(tabla, "SentMedioMes", "RetMedioMes"))
        self.view.valor("Correlación entre el SentMedioMes de un mes y el RetMedioMes del siguiente",
                        correlacion(tabla, "SentMesAnterior", "RetMedioMes"))

    def ej9(self):
        # Ej9 (opcional)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej9")
        # Objetivo: separar días tranquilos de días volátiles (filas empresa-día, variables
        # no redundantes según el Ej6, escaladas con StandardScaler)
        hecho = volumen_relativo(variables_derivadas(leer_gold(self.spark, config.EXPORT_GOLD_HECHO)))
        columnas, valores_k = config.FEATURES_EJ9, config.VALORES_K_EJ9

        # KMeans: k en el codo del SSE
        usar_experimento(config.EXPERIMENTO_KMEANS_EJ9)
        k_kmeans = k_codo(valores_k, probar_kmeans_escalado(hecho, columnas, valores_k, config.SEED))
        self.view.valor("KMeans - número de agrupaciones (codo del SSE)", k_kmeans)
        _, pred_kmeans = entrenar_escalado(hecho, columnas, crear_kmeans(k_kmeans, config.SEED))
        self.view.filas(perfil_clusters(pred_kmeans, columnas), n=k_kmeans)

        # Gaussian Mixture: k en el codo del AIC
        usar_experimento(config.EXPERIMENTO_GMM_EJ9)
        k_gmm = k_codo(valores_k, probar_gmm_escalado(hecho, columnas, valores_k, config.SEED))
        self.view.valor("Gaussian Mixture - número de componentes (codo del AIC)", k_gmm)
        _, pred_gmm = entrenar_escalado(hecho, columnas, crear_gmm(k_gmm, config.SEED))
        self.view.filas(perfil_clusters(pred_gmm, columnas), n=k_gmm)
