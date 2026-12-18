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
    - estado: diccionario con la bandera "iniciado" (ya han llegado datos), el contador de
      lotes vacíos seguidos y la bandera "parar".
    - contar(rdd): función para foreachRDD. Si el micro-lote trae datos, marca el flujo como
      iniciado y pone el contador a 0; si viene vacío y el flujo ya se había iniciado, suma 1.
      Al llegar al umbral activa la bandera "parar".
    Los lotes vacíos de antes de la primera llegada de datos no cuentan: así, si el simulador
    tarda en arrancar o en conectarse, el flujo no se da por terminado antes de empezar.
    La bandera solo se activa aquí: el contexto se para desde el hilo principal
    (esperar_fin + parar), nunca dentro del foreachRDD."""
    estado = {"iniciado": False, "vacios": 0, "parar": False}

    def contar(rdd):
        if not rdd.isEmpty():
            estado["iniciado"] = True
            estado["vacios"] = 0
        elif estado["iniciado"]:
            estado["vacios"] += 1
            if estado["vacios"] >= umbral:
                estado["parar"] = True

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
