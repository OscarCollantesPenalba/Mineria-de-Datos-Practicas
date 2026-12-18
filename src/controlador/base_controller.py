class BaseController:
    """Base de los controladores de cada práctica.
    Recibe la sesión de Spark y la vista (comunes a todo el proyecto, las crea main.py)
    y ejecuta los ejercicios pedidos llamando al método del mismo nombre."""

    # Cada controlador lista aquí sus ejercicios, en orden de ejecución.
    EJERCICIOS = []

    def __init__(self, spark, view):
        self.spark = spark
        self.view = view

    def run(self, ejercicios=None):
        for nombre in (ejercicios or self.EJERCICIOS):
            getattr(self, nombre.lower())()
