from src.modelo.comun import config
from src.modelo.io.delta_io import contar_filas_delta, leer_delta
from src.modelo.streaming.capas import a_bronze, a_gold, a_silver, preparar_gold
from src.modelo.streaming.cotizaciones import consolidar, crear_recolector
from src.modelo.streaming.enriquecimiento import momento_lectura, tipo_cambio_eurusd
from src.modelo.streaming.flujo import (conectar_socket, crear_detector_inactividad,
                                        crear_streaming_context, esperar_fin, parar)
from src.modelo.streaming.limpieza import limpiar_cotizaciones, resumen_problemas
from src.modelo.streaming.sesion import valores_sesion
from src.controlador.base_controller import BaseController


class StreamingController(BaseController):
    """Práctica 4: streaming en tiempo real con Spark Streaming (y Kafka).
    Los ejercicios con flujo (Ej2 a Ej5) necesitan antes: python simulador/datos.py
    El simulador envía sus datos una sola vez: Ej3, Ej4 y Ej5 comparten la misma recepción
    (python main.py streaming ej3 ej4 ej5), pero el Ej2 necesita un lanzamiento aparte.
    Orquesta los ejercicios: llama a funciones del modelo y pasa los resultados a la vista.
    La lógica vive en src/modelo; aquí solo se encadenan llamadas y se muestran resultados."""

    # Ejercicios implementados, en orden de ejecución.
    EJERCICIOS = ["ej1", "ej2", "ej3", "ej4", "ej5"]

#========================================================================================
#===================CLASE 1 - Spark Streaming por socket =================================
#========================================================================================

    def ej1(self):
        # Ej1
        # Herramienta IA usada: Claude
        self.view.titulo("Ej1")
        self.view.valor("Tipo de cambio EUR/USD", tipo_cambio_eurusd(config.TICKER_EURUSD))
        momento = momento_lectura()
        self.view.valor("Fecha", momento["fecha"])
        self.view.valor("Hora", momento["hora"])
        self.view.valor("Día de la semana (0 = lunes)", momento["dia_semana"])

    def ej2(self):
        # Ej2
        # Herramienta IA usada: Claude
        self.view.titulo("Ej2")
        ssc = crear_streaming_context(self.spark, config.SEGUNDOS_MICROLOTE)
        lineas = conectar_socket(ssc, config.STREAM_HOST, config.STREAM_PUERTO)
        self.view.flujo(lineas)
        estado, contar_vacios = crear_detector_inactividad(config.UMBRAL_LOTES_VACIOS)
        lineas.foreachRDD(contar_vacios)
        esperar_fin(ssc, estado)
        parar(ssc)
        self.view.mensaje(f"Flujo detenido tras {config.UMBRAL_LOTES_VACIOS} micro-lotes vacíos seguidos.")

    def recibir_cotizaciones(self):
        # Flujo del Ej3. Se guarda el resultado para que Ej4 y Ej5 no tengan que volver a recibir
        if hasattr(self, "cotizaciones"):
            return self.cotizaciones
        ssc = crear_streaming_context(self.spark, config.SEGUNDOS_MICROLOTE)
        lineas = conectar_socket(ssc, config.STREAM_HOST, config.STREAM_PUERTO)
        estado, contar_vacios = crear_detector_inactividad(config.UMBRAL_LOTES_VACIOS)
        lineas.foreachRDD(contar_vacios)
        # Cada micro-lote se enriquece y se consolida dentro del foreachRDD, antes del stop
        filas, procesar = crear_recolector(self.spark, config.TICKER_EURUSD)
        lineas.foreachRDD(procesar)
        esperar_fin(ssc, estado)
        parar(ssc)
        self.cotizaciones = consolidar(self.spark, filas)
        return self.cotizaciones

    def ej3(self):
        # Ej3
        # Herramienta IA usada: Claude
        self.view.titulo("Ej3")
        cotizaciones = self.recibir_cotizaciones()
        self.view.esquema(cotizaciones)
        self.view.valor("Cotizaciones recibidas", cotizaciones.count())
        self.view.filas(cotizaciones, 10, False)

    def ej4(self):
        # Ej4 (opcional)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej4")
        # Sobre los datos tal como llegan (la limpieza es el Ej5)
        self.view.filas(valores_sesion(self.recibir_cotizaciones()), 10, False)

    def ej5(self):
        # Ej5 (opcional)
        # Herramienta IA usada: Claude
        self.view.titulo("Ej5")
        cotizaciones = self.recibir_cotizaciones()
        problemas = resumen_problemas(cotizaciones)
        limpias = limpiar_cotizaciones(cotizaciones)
        self.view.valor("Cotizaciones recibidas", cotizaciones.count())
        self.view.valor("Con algún nulo / incoherentes / duplicadas",
                        f"{problemas['nulos']} / {problemas['incoherentes']} / {problemas['duplicados']}")
        self.view.valor("Cotizaciones válidas", limpias.count())
        # bronze: datos crudos; silver: datos limpios; gold: valores de sesión (Ej4) sobre los limpios
        a_bronze(cotizaciones, config.BRONZE_STREAMING)
        a_silver(limpias, config.SILVER_STREAMING)
        a_gold(self.spark, preparar_gold(valores_sesion(limpias)), config.GOLD_SESION_STREAMING)
        self.view.valor("Filas en bronze/streaming", contar_filas_delta(self.spark, config.BRONZE_STREAMING))
        self.view.valor("Filas en silver/streaming", contar_filas_delta(self.spark, config.SILVER_STREAMING))
        self.view.filas(leer_delta(self.spark, config.GOLD_SESION_STREAMING).orderBy("Fecha", "Ticker"), 10, False)
