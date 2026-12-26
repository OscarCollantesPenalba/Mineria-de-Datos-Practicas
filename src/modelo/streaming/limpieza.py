"""Limpieza y validación de las cotizaciones recibidas por el flujo."""
from pyspark.sql import functions as F

CAMPOS = ["ticker", "price", "high", "low", "volume"]


# Usado en: P4 Ej5
def es_coherente():
    """Condición de una cotización coherente: low <= price <= high, precios positivos y
    volumen no negativo."""
    return ((F.col("low") <= F.col("high"))
            & (F.col("price") >= F.col("low")) & (F.col("price") <= F.col("high"))
            & (F.col("low") > 0) & (F.col("volume") >= 0))


# Usado en: P4 Ej5
def resumen_problemas(df):
    """Cuántas cotizaciones tienen algún nulo, cuántas son incoherentes y cuántas son
    duplicados exactos (mismo mensaje recibido dos veces)."""
    sin_nulos = df.dropna(subset=CAMPOS)
    return {"nulos": df.count() - sin_nulos.count(),
            "incoherentes": sin_nulos.filter(~es_coherente()).count(),
            "duplicados": df.count() - df.dropDuplicates(CAMPOS).count()}


# Usado en: P4 Ej5
def limpiar_cotizaciones(df):
    """Quita las cotizaciones con nulos, las incoherentes y los mensajes duplicados."""
    return (df.dropna(subset=CAMPOS)
              .filter(es_coherente())
              .dropDuplicates(CAMPOS))
