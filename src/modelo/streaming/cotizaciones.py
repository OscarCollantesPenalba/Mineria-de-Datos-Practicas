"""Cotizaciones recibidas por el flujo: esquema de cada mensaje JSON, lectura de cada micro-lote
como DataFrame, enriquecimiento (EUR/USD y momento de la lectura) y consolidación final."""
from pyspark.sql.functions import lit
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType, StructField,
                               StructType)

from src.modelo.streaming.enriquecimiento import momento_lectura, tipo_cambio_eurusd


# Usado en: P4 Ej3, Ej4, Ej5
def esquema_cotizacion():
    """Esquema de cada mensaje del simulador. Fija el tipo de cada campo: los valores "null"
    que llegan como texto se convierten directamente a nulo."""
    return StructType([
        StructField("ticker", StringType(), True),
        StructField("price", DoubleType(), True),
        StructField("high", DoubleType(), True),
        StructField("low", DoubleType(), True),
        StructField("volume", LongType(), True),
    ])


# Usado en: P4 Ej3, Ej4, Ej5
def esquema_enriquecido():
    """Esquema del DataFrame final: los campos del mensaje + micro-lote en que llegó +
    momento de la lectura + tipo de cambio EUR/USD en ese momento."""
    return StructType(esquema_cotizacion().fields + [
        StructField("lote", IntegerType(), True),        # nº de micro-lote (1, 2, ...) = orden de llegada
        StructField("fecha", StringType(), True),        # YYYY-MM-DD
        StructField("hora", StringType(), True),         # HH:MM:SS
        StructField("dia_semana", IntegerType(), True),  # 0 = lunes, ..., 6 = domingo
        StructField("eur_usd", DoubleType(), True),      # dólares por euro al recibir el micro-lote
        StructField("orden", IntegerType(), True),       # orden de llegada de la cotización (1, 2, ...)
    ])


# Usado en: P4 Ej3, Ej4, Ej5
def leer_microlote(spark, rdd):
    """Micro-lote (RDD de líneas JSON, una por mensaje) -> DataFrame con el esquema fijado."""
    return spark.read.schema(esquema_cotizacion()).json(rdd)


# Usado en: P4 Ej3, Ej4, Ej5
def enriquecer(df, lote, eur_usd, momento):
    """Añade a cada cotización del micro-lote el nº de lote, la fecha, la hora y el día de la
    semana de la lectura y el tipo de cambio EUR/USD de ese momento (iguales para todo el lote)."""
    return (df.withColumn("lote", lit(lote).cast(IntegerType()))
              .withColumn("fecha", lit(momento["fecha"]))
              .withColumn("hora", lit(momento["hora"]))
              .withColumn("dia_semana", lit(momento["dia_semana"]).cast(IntegerType()))
              .withColumn("eur_usd", lit(eur_usd).cast(DoubleType())))


# Usado en: P4 Ej3, Ej4, Ej5
def crear_recolector(spark, ticker_eurusd):
    """Recolector de cotizaciones para foreachRDD.
    Devuelve (filas, procesar):
    - filas: lista (en el driver) con TODAS las cotizaciones recibidas, ya enriquecidas.
    - procesar(rdd): para cada micro-lote con datos lo convierte en DataFrame, lo enriquece con
      el EUR/USD y el momento de la lectura y CONSOLIDA sus filas con collect().
    Se consolida aquí, mientras el flujo sigue activo: los datos del micro-lote viven en los
    bloques del receiver y Spark los borra al parar el StreamingContext (error BlockRDD si se
    leyeran después de ssc.stop())."""
    filas = []
    estado = {"lote": 0}

    def procesar(rdd):
        if rdd.isEmpty():
            return
        estado["lote"] += 1
        df = enriquecer(leer_microlote(spark, rdd), estado["lote"],
                        tipo_cambio_eurusd(ticker_eurusd), momento_lectura())
        filas.extend(df.collect())

    return filas, procesar


# Usado en: P4 Ej3, Ej4, Ej5
def consolidar(spark, filas):
    """DataFrame con todas las cotizaciones recibidas en el flujo (independiente del receiver:
    se crea a partir de las filas ya recogidas en el driver). Se numera cada fila en el orden
    en que llegó (columna orden), que hace falta para saber cuál es la primera y la última."""
    numeradas = [tuple(fila) + (i,) for i, fila in enumerate(filas, start=1)]
    return spark.createDataFrame(numeradas, esquema_enriquecido())
