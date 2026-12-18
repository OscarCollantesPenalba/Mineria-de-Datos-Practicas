from src.modelo.comun import config
from src.modelo.streaming.enriquecimiento import momento_lectura, tipo_cambio_eurusd
from src.controlador.base_controller import BaseController


class StreamingController(BaseController):
    """Práctica 4: streaming en tiempo real con Spark Streaming (y Kafka).
    Los ejercicios de flujo necesitan el simulador en marcha ANTES de ejecutarlos:
        python simulador/datos.py
    Orquesta los ejercicios: llama a funciones del modelo y pasa los resultados a la vista.
    La lógica vive en src/modelo; aquí solo se encadenan llamadas y se muestran resultados."""

    # Ejercicios implementados, en orden de ejecución.
    EJERCICIOS = ["ej1"]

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
