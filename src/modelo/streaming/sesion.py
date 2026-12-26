"""Valores de sesión de cada empresa a partir de las cotizaciones recibidas por el flujo."""
from pyspark.sql import functions as F


# Usado en: P4 Ej4, Ej5
def valores_sesion(df):
    """Una fila por empresa y día con los valores de la sesión:
    - Open: precio de la primera cotización recibida (menor orden).
    - High / Low: máximo de los high y mínimo de los low recibidos.
    - Close: precio de la última cotización recibida (mayor orden).
    - Volume: suma de los volúmenes (cada mensaje trae el volumen desde la última actualización).
    - eur_usd: tipo de cambio medio durante la sesión."""
    sesion = (df.groupBy("ticker", "fecha")
                .agg(F.min("orden").alias("primero"),
                     F.max("orden").alias("ultimo"),
                     F.max("high").alias("High"),
                     F.min("low").alias("Low"),
                     F.sum("volume").alias("Volume"),
                     F.avg("eur_usd").alias("eur_usd")))
    aperturas = df.select(F.col("orden").alias("primero"), F.col("price").alias("Open"))
    cierres = df.select(F.col("orden").alias("ultimo"), F.col("price").alias("Close"))
    return (sesion.join(aperturas, "primero")
                  .join(cierres, "ultimo")
                  .select("ticker", "fecha", "Open", "High", "Low", "Close", "Volume", "eur_usd")
                  .orderBy("ticker"))
