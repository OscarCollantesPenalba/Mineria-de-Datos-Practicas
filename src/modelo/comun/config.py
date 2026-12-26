"""Configuración central del proyecto de Minería de Datos (todas las prácticas).

Un único data lake (data/lake) por capas de medallón:
    bronze -> silver -> gold   (Práctica 1, se construye con `python main.py lake`)
    gold exportada a Parquet en data/export/gold (fuente de Power BI en la Práctica 2
                                                  y de los modelos de la Práctica 3)
    features                    (feature store de la Práctica 3)
"""
import os
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data"

# El lago se puede mover con la variable de entorno LAKE_DIR (útil si la ruta del
# proyecto tiene espacios o tildes y Hadoop/Delta dan problemas).
LAKE_DIR = Path(os.environ.get("LAKE_DIR", DATA_DIR / "lake"))
EXPORT_DIR = DATA_DIR / "export"
EXPORT_GOLD_DIR = EXPORT_DIR / "gold"

CSV_SENTIMIENTO = (DATA_DIR / "sentimiento_ibex.csv").as_posix()

#========================================================================================
#=================== PRÁCTICA 1 - Data lake (bronze / silver / gold) ====================
#========================================================================================

# Rutas con barras "/" (Spark las acepta también en Windows), agrupadas por capa del data lake.
# --- bronze: copia fiel de cada fuente ---
BRONZE_IBEX = (LAKE_DIR / "bronze" / "ibex").as_posix()
BRONZE_SENTIMIENTO = (LAKE_DIR / "bronze" / "sentimiento").as_posix()
BRONZE_EMPRESAS = (LAKE_DIR / "bronze" / "empresas").as_posix()
# --- silver: datos limpios y tipados ---
SILVER_IBEX = (LAKE_DIR / "silver" / "ibex").as_posix()
SILVER_SENTIMIENTO = (LAKE_DIR / "silver" / "sentimiento").as_posix()
SILVER_EMPRESAS = (LAKE_DIR / "silver" / "empresas").as_posix()
# --- gold: modelo en estrella (hecho + dimensiones) ---
GOLD_HECHO = (LAKE_DIR / "gold" / "hecho_cotizacion").as_posix()
GOLD_DIM_EMPRESA = (LAKE_DIR / "gold" / "dim_empresa").as_posix()
GOLD_DIM_FECHA = (LAKE_DIR / "gold" / "dim_fecha").as_posix()

# Periodo: últimos 2 años, con último día el 1 de octubre de 2026.
# En yfinance el parámetro end es EXCLUSIVO, por eso se pone el día siguiente.
INICIO = "2024-10-01"
FIN = "2026-10-02"

# IBEX-35. Composición estable desde el 9/07/2024 (Puig sustituyó a Meliá) hasta,
# al menos, junio de 2026, por lo que cubre todo el periodo.
TICKERS_IBEX = [
    "IBE.MC", "REP.MC", "NTGY.MC", "ELE.MC", "ENG.MC", "RED.MC", "SAN.MC",
    "BBVA.MC", "CABK.MC", "BKT.MC", "SAB.MC", "UNI.MC", "MAP.MC", "ACS.MC",
    "ANA.MC", "ANE.MC", "ACX.MC", "MTS.MC", "SCYR.MC", "CLNX.MC", "TEF.MC",
    "AENA.MC", "FER.MC", "ITX.MC", "AMS.MC", "IAG.MC", "GRF.MC", "FDR.MC",
    "SLR.MC", "ROVI.MC", "LOG.MC", "IDR.MC", "PUIG.MC", "COL.MC", "MRL.MC",
]


# Usado en: P1 Ej4
def hoy():
    """Fecha de hoy (YYYY-MM-DD). Usada como final EXCLUSIVO de la descarga: así se llega
    hasta la última sesión cerrada y no se guarda la sesión de hoy a medias."""
    # Herramienta IA usada: Claude
    return date.today().isoformat()


# Sector (nombre de Yahoo, que es también el del CSV de sentimiento) -> nombre en español para el dashboard
SECTORES_ES = {
    "Basic Materials": "Materiales básicos",
    "Communication Services": "Servicios de comunicación",
    "Consumer Cyclical": "Consumo cíclico",
    "Consumer Defensive": "Consumo defensivo",
    "Crypto": "Criptomonedas",
    "Energy": "Energía",
    "Financial Services": "Servicios financieros",
    "Healthcare": "Salud",
    "Industrials": "Industriales",
    "Real Estate": "Inmobiliario",
    "Technology": "Tecnología",
    "Utilities": "Servicios públicos",
}

#========================================================================================
#=================== PRÁCTICA 2 - Power BI ==============================================
#========================================================================================
# Power BI no ejecuta código del proyecto: lee la gold exportada por el Ej13 de la P1
# (data/export/gold) desde powerbi/practica2.pbix.

#========================================================================================
#=================== PRÁCTICA 3 - MLOps y aprendizaje no supervisado ====================
#========================================================================================

# --- Entrada: la gold exportada (la misma que consume Power BI), en Parquet ---
EXPORT_GOLD_HECHO = (EXPORT_GOLD_DIR / "hecho_cotizacion").as_posix()
EXPORT_GOLD_DIM_EMPRESA = (EXPORT_GOLD_DIR / "dim_empresa").as_posix()
EXPORT_GOLD_DIM_FECHA = (EXPORT_GOLD_DIR / "dim_fecha").as_posix()

# --- Feature store (Delta con columna version), dentro del mismo data lake ---
FEATURE_STORE = (LAKE_DIR / "features").as_posix()

# --- Reproducibilidad ---
SEED = 42

# --- Datos de cada ejercicio ---
TICKER_BBVA = "BBVA.MC"
FEATURES_EJ1 = ["Open", "Close"]
FEATURES_EJ5 = ["Variacion_Diaria_Pct", "Rango_Intradia_Pct"]   # otras columnas de BBVA (Ej5)
VERSION_FEATURES_EJ4 = 1                       # versión del feature store que se guarda y recupera
K_EJ4 = 6                                      # k elegido por Hyperopt en el Ej2
COLUMNAS_CORRELACION_EJ6 = ["Open", "High", "Low", "Close", "Volume",
                            "Return", "RangeLow", "RangeOpen", "Sentimiento"]
FEATURES_EJ9 = ["Return", "RangeOpen", "VolumenRelativo"]   # no redundantes según el Ej6
VALORES_K_EJ9 = [2, 3, 4, 5, 6]                # k probados en el Ej9 (KMeans y Gaussian Mixture)

# --- Hiperparámetros ---
VALORES_K_EJ1 = [2, 3, 4, 5, 6, 7, 8, 9, 10]   # k probados a mano en el Ej1 (curva del codo)
K_MIN_EJ2, K_MAX_EJ2 = 2, 10                   # espacio de búsqueda de Hyperopt: k = 2, 3, ..., 10
MAX_EVALS_EJ2 = 10                             # nº de intentos (runs) de Hyperopt

# --- Experimentos de MLflow (uno por algoritmo y dato) ---
EXPERIMENTO_EJ1 = "kmeans_BBVA_manual"     # Ej1: k probados a mano (sin Hyperopt)
EXPERIMENTO_KMEANS_BBVA = "kmeans_BBVA"    # Ej2: búsqueda con Hyperopt
EXPERIMENTO_EJ5 = "kmeans_BBVA_variacion"  # Ej5: misma búsqueda con otras columnas
EXPERIMENTO_KMEANS_EJ9 = "kmeans_tipo_dia"   # Ej9: KMeans sobre todas las empresas
EXPERIMENTO_GMM_EJ9 = "gmm_tipo_dia"         # Ej9: Gaussian Mixture sobre todas las empresas

#========================================================================================
#=================== PRÁCTICA 4 - Streaming en tiempo real ==============================
#========================================================================================

# --- Simulador (simulador/datos.py, no se modifica) ---
STREAM_HOST = "localhost"
STREAM_PUERTO = 8080

# --- StreamingContext ---
SEGUNDOS_MICROLOTE = 10          # cada cuántos segundos se agrupan los mensajes en un micro-lote
UMBRAL_LOTES_VACIOS = 3          # micro-lotes vacíos seguidos para dar el flujo por terminado

# --- Tipo de cambio en tiempo real (yfinance) ---
TICKER_EURUSD = "EURUSD=X"

# --- Cotizaciones del flujo en el data lake (Ej5) ---
BRONZE_STREAMING = (LAKE_DIR / "bronze" / "streaming").as_posix()
SILVER_STREAMING = (LAKE_DIR / "silver" / "streaming").as_posix()
GOLD_SESION_STREAMING = (LAKE_DIR / "gold" / "sesion_streaming").as_posix()
