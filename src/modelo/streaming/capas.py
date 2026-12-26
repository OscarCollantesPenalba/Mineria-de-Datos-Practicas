"""Escritura de las cotizaciones del flujo en las tres capas del data lake (Delta Lake)."""
from delta.tables import DeltaTable
from pyspark.sql import functions as F

from src.modelo.io.delta_io import escribir_delta


# Usado en: P4 Ej5
def a_bronze(df, ruta):
    """bronze: las cotizaciones tal como llegaron (también las erróneas). Se añaden (append):
    cada ejecución del flujo es una recepción nueva."""
    escribir_delta(df, ruta, "append")


# Usado en: P4 Ej5
def a_silver(df_limpio, ruta):
    """silver: las cotizaciones ya limpias y con la fecha como tipo fecha."""
    escribir_delta(df_limpio.withColumn("fecha", F.to_date("fecha")), ruta, "append")


# Usado en: P4 Ej5
def preparar_gold(sesion):
    """gold: valores de sesión con los nombres del modelo en estrella (Fecha, Ticker, Open...)
    para poder cruzarlos con dim_empresa / hecho_cotizacion, y el cierre en dólares."""
    return (sesion.select(F.to_date("fecha").alias("Fecha"), F.col("ticker").alias("Ticker"),
                          "Open", "High", "Low", "Close", "Volume",
                          F.round("eur_usd", 4).alias("EUR_USD"))
                  .withColumn("Close_USD", F.round(F.col("Close") * F.col("EUR_USD"), 3)))


# Usado en: P4 Ej5
def a_gold(spark, gold, ruta):
    """Una fila por (Ticker, Fecha). Si la tabla no existe se crea; si existe se hace MERGE:
    si la empresa ya tiene sesión ese día se actualiza y si no se inserta (repetir el flujo
    el mismo día no duplica filas)."""
    if not DeltaTable.isDeltaTable(spark, ruta):
        escribir_delta(gold, ruta, "overwrite")
        return
    (DeltaTable.forPath(spark, ruta).alias("d")
        .merge(gold.alias("n"), "d.Ticker = n.Ticker AND d.Fecha = n.Fecha")
        .whenMatchedUpdateAll()
        .whenNotMatchedInsertAll()
        .execute())
