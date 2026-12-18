"""Spark Streaming (DStream): conexión con el socket del simulador, detección de
inactividad y arranque/parada ordenada del StreamingContext."""
from pyspark.streaming import StreamingContext


# Usado en: P4 Ej2
def crear_streaming_context(spark, segundos):
    """StreamingContext sobre la sesión de Spark del proyecto: punto de entrada a Spark Streaming.
    - spark.storage.replication = 1: una sola copia de cada bloque recibido (modo local,
      un único nodo; con más réplicas no habría dónde guardarlas).
    - segundos: tamaño del micro-lote (cada cuántos segundos se agrupan los mensajes)."""
    spark.conf.set("spark.storage.replication", "1")
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    return StreamingContext(sc, segundos)


# Usado en: P4 Ej2
def conectar_socket(ssc, host, puerto):
    """DStream con las líneas de texto que llegan al socket (una por mensaje JSON)."""
    return ssc.socketTextStream(host, puerto)


# Usado en: P4 Ej2
def crear_detector_inactividad(umbral):
    """Contador de micro-lotes vacíos.
    Devuelve (estado, contar):
    - estado: diccionario con el contador de lotes vacíos seguidos y la bandera "parar".
    - contar(rdd): función para foreachRDD; si el micro-lote viene vacío suma 1 al contador,
      si trae datos lo pone a 0. Al llegar al umbral activa la bandera.
    La bandera solo se activa aquí: el contexto se para desde el hilo principal
    (esperar_fin + parar), nunca dentro del foreachRDD."""
    estado = {"vacios": 0, "parar": False}

    def contar(rdd):
        if rdd.isEmpty():
            estado["vacios"] += 1
            if estado["vacios"] >= umbral:
                estado["parar"] = True
        else:
            estado["vacios"] = 0

    return estado, contar


# Usado en: P4 Ej2
def esperar_fin(ssc, estado):
    """Arranca el flujo y espera hasta que el detector activa la bandera "parar".
    awaitTerminationOrTimeout(1) espera como mucho 1 s y devuelve el control, así el hilo
    principal comprueba la bandera cada segundo en lugar de bloquearse para siempre."""
    ssc.start()
    while not estado["parar"]:
        ssc.awaitTerminationOrTimeout(1)


# Usado en: P4 Ej2
def parar(ssc):
    """Parada ordenada (graceful): termina de procesar los micro-lotes recibidos y cierra
    la conexión con el socket. No para el SparkContext (stopSparkContext=False), así la
    sesión de Spark sigue disponible para el resto de ejercicios."""
    ssc.stop(stopSparkContext=False, stopGraceFully=True)
