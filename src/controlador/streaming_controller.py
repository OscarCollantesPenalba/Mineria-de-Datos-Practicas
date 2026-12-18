from src.modelo.comun import config
from src.modelo.streaming.cotizaciones import consolidar, crear_recolector
from src.modelo.streaming.enriquecimiento import momento_lectura, tipo_cambio_eurusd
from src.modelo.streaming.flujo import (conectar_socket, crear_detector_inactividad,
                                        crear_streaming_context, esperar_fin, parar)
from src.controlador.base_controller import BaseController


class StreamingController(BaseController):
    """Práctica 4: streaming en tiempo real con Spark Streaming (y Kafka).
    Los ejercicios de flujo necesitan el simulador en marcha ANTES de ejecutarlos:
        python simulador/datos.py
    Orquesta los ejercicios: llama a funciones del modelo y pasa los resultados a la vista.
    La lógica vive en src/modelo; aquí solo se encadenan llamadas y se muestran resultados."""

    # Ejercicios implementados, en orden de ejecución.
    EJERCICIOS = ["ej1", "ej2", "ej3"]

#========================================================================================
#===================CLASE 1 - Spark Streaming por socket =================================
#========================================================================================

    def ej1(self):
        # Ej1 - Herramienta IA usada: Claude
        self.view.titulo("Ej1")
        # Tipo de cambio EUR/USD en tiempo real (dólares por cada euro) y momento de la lectura.
        # En los siguientes ejercicios se añadirán a cada cotización recibida por el flujo.
        self.view.valor("Tipo de cambio EUR/USD", tipo_cambio_eurusd(config.TICKER_EURUSD))
        momento = momento_lectura()
        self.view.valor("Fecha", momento["fecha"])
        self.view.valor("Hora", momento["hora"])
        self.view.valor("Día de la semana (0 = lunes)", momento["dia_semana"])

    def ej2(self):
        # Ej2 - Herramienta IA usada: Claude
        self.view.titulo("Ej2")
        ssc = crear_streaming_context(self.spark, config.SEGUNDOS_MICROLOTE)
        lineas = conectar_socket(ssc, config.STREAM_HOST, config.STREAM_PUERTO)
        # Operación de salida: muestra cada micro-lote tal como llega (texto JSON).
        self.view.flujo(lineas)
        # Detección de inactividad: si llegan UMBRAL_LOTES_VACIOS micro-lotes vacíos seguidos,
        # el flujo se da por terminado (el simulador no envía datos indefinidamente).
        estado, contar_vacios = crear_detector_inactividad(config.UMBRAL_LOTES_VACIOS)
        lineas.foreachRDD(contar_vacios)
        esperar_fin(ssc, estado)
        parar(ssc)
        self.view.mensaje(f"Flujo detenido tras {config.UMBRAL_LOTES_VACIOS} micro-lotes vacíos seguidos.")

    def ej3(self):
        # Ej3 - Herramienta IA usada: Claude
        # Nuevo flujo: hay que relanzar python simulador/datos.py (envía sus datos una sola vez).
        self.view.titulo("Ej3")
        ssc = crear_streaming_context(self.spark, config.SEGUNDOS_MICROLOTE)
        lineas = conectar_socket(ssc, config.STREAM_HOST, config.STREAM_PUERTO)
        estado, contar_vacios = crear_detector_inactividad(config.UMBRAL_LOTES_VACIOS)
        lineas.foreachRDD(contar_vacios)
        # Cada micro-lote se convierte en DataFrame, se enriquece (EUR/USD, fecha, hora, día de la
        # semana) y se consolida dentro del foreachRDD, mientras el flujo sigue activo.
        filas, procesar = crear_recolector(self.spark, config.TICKER_EURUSD)
        lineas.foreachRDD(procesar)
        esperar_fin(ssc, estado)
        parar(ssc)
        # DataFrame con TODAS las cotizaciones recibidas.
        cotizaciones = consolidar(self.spark, filas)
        self.view.esquema(cotizaciones)
        self.view.valor("Cotizaciones recibidas", cotizaciones.count())
        self.view.filas(cotizaciones, n=10, truncate=False)
