# main.py - punto de entrada único del proyecto de Minería de Datos
# Uso:
#   python main.py <modulo>                 -> ejecuta todos los ejercicios del módulo
#   python main.py <modulo> ej1 ej2 ...     -> ejecuta solo los ejercicios indicados
# Módulos:
#   lake        Práctica 1 - data lake bronze/silver/gold con Delta Lake
#   ml          Práctica 3 - MLOps y aprendizaje no supervisado (MLflow, Hyperopt)
#   streaming   Práctica 4 - streaming en tiempo real (antes: python simulador/datos.py)
# La Práctica 2 (Power BI) no tiene código: powerbi/practica2.pbix lee data/export/gold.
import sys

from src.controlador.lake_controller import LakeController
from src.controlador.ml_controller import MLController
from src.controlador.streaming_controller import StreamingController
from src.modelo.comun.spark_session import get_spark_session
from src.vista.consola_view import ConsolaView

MODULOS = {
    "lake": LakeController,
    "ml": MLController,
    "streaming": StreamingController,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in MODULOS:
        print("Uso: python main.py <modulo> [ejercicios...]")
        print("Módulos disponibles: " + ", ".join(MODULOS))
        sys.exit(1)
    spark = get_spark_session()
    try:
        MODULOS[sys.argv[1]](spark, ConsolaView()).run(sys.argv[2:] or None)
    finally:
        spark.stop()
