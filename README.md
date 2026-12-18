# Minería de Datos – Aplicación de datos sobre la bolsa española (IBEX-35)

Proyecto único de la asignatura. Cada práctica es un **módulo** de la misma aplicación y todas
comparten el mismo data lake, la misma configuración, la misma sesión de Spark y la misma vista.

| Práctica | Módulo | Qué hace |
|---|---|---|
| 1 | `lake` | Data lake por capas de medallón (bronze / silver / gold) con PySpark y Delta Lake: precios de Yahoo Finance + sentimiento por sector → modelo en estrella exportado a Parquet |
| 2 | `powerbi/` | Dashboard de Power BI sobre la gold exportada (sin código Python) |
| 3 | `ml` | MLOps y aprendizaje no supervisado: KMeans, Hyperopt, MLflow, feature store, correlaciones |

## Flujo de datos

    Yahoo Finance + CSV sentimiento
            │  (lake)
            ▼
    data/lake/bronze ──► data/lake/silver ──► data/lake/gold          (Delta)
                                                   │ Ej13 de la P1
                                                   ▼
                                           data/export/gold           (Parquet, versionado)
                                             │            │
                                   Power BI (P2)      ml (P3) ──► data/lake/features (Delta)

## Estructura (patrón MVC)

    main.py                         punto de entrada único (elige el módulo)
    data/
        sentimiento_ibex.csv        fuente del analista (P1)
        export/gold/                gold exportada en Parquet (fuente de P2 y P3)
        lake/                       data lake Delta (se genera al ejecutar)
    powerbi/                        practica2.pbix + tema
    informes/                       informes entregados
    docs/                           enunciados y apuntes
    lib/                            conector JDBC de MySQL
    src/
        controlador/
            base_controller.py      ejecuta los ejercicios pedidos (común)
            lake_controller.py      Práctica 1
            ml_controller.py        Práctica 3
        vista/consola_view.py       solo imprime (común a todas)
        modelo/
            comun/                  config, spark_session, calidad, semillas
            io/                     lectura/escritura Parquet y Delta
            lake/                   bronze/, silver/, gold/
            ml/                     datos, pipelines, evaluacion, tuning, correlacion,
                                    feature_store, tracking (MLflow)

Cada función del modelo indica en qué práctica y ejercicio se usa (`# Usado en: P3 Ej1, Ej2`).

## Ejecución

    pip install -r requirements.txt

    python main.py lake                 # Práctica 1 completa
    python main.py lake ej10 ej13       # solo los ejercicios indicados
    python main.py ml                   # Práctica 3
    mlflow ui                           # experimentos de la P3 (desde la raíz)

Atención: `python main.py lake ej13` vuelve a exportar `data/export/gold` con los datos descargados
ese día, y esa gold es la entrada de Power BI y de la P3 (sus resultados cambiarían).
