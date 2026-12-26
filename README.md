# Minería de Datos – Aplicación de datos sobre la bolsa española (IBEX-35)

Proyecto único de la asignatura. Cada práctica es un **módulo** de la misma aplicación y todas
comparten el mismo data lake, la misma configuración, la misma sesión de Spark y la misma vista.

| Práctica | Módulo | Qué hace |
|---|---|---|
| 1 | `lake` | Data lake por capas de medallón (bronze / silver / gold) con PySpark y Delta Lake: precios de Yahoo Finance + sentimiento por sector → modelo en estrella exportado a Parquet |
| 2 | `powerbi/` | Dashboard de Power BI sobre la gold exportada (sin código Python) |
| 3 | `ml` | MLOps y aprendizaje no supervisado: KMeans, Hyperopt, MLflow, feature store, correlaciones |
| 4 | `streaming` | Cotizaciones en tiempo real con Spark Streaming: enriquecimiento con EUR/USD, valores de sesión, limpieza y carga en el data lake |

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
    simulador/datos.py (socket) ──► streaming (P4) ──► data/lake/bronze|silver|gold (streaming)

## Estructura (patrón MVC)

    main.py                         punto de entrada único (elige el módulo)
    simulador/datos.py              simulador de cotizaciones de la P4 (no se modifica)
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
            streaming_controller.py Práctica 4
        vista/consola_view.py       solo imprime (común a todas)
        modelo/
            comun/                  config, spark_session, calidad, semillas
            io/                     lectura/escritura Parquet y Delta
            lake/                   bronze/, silver/, gold/
            ml/                     datos, pipelines, evaluacion, tuning, correlacion,
                                    feature_store, tracking (MLflow)
            streaming/              flujo, enriquecimiento, cotizaciones, sesion,
                                    limpieza, capas (escritura en el data lake)

Cada función del modelo indica en qué práctica y ejercicio se usa (`# Usado en: P3 Ej1, Ej2`).

## Ejecución

    pip install -r requirements.txt

    python main.py lake                 # Práctica 1 completa
    python main.py lake ej10 ej13       # solo los ejercicios indicados
    python main.py ml                   # Práctica 3
    mlflow ui                           # experimentos de la P3 (desde la raíz)

    # Práctica 4: primero el simulador en otro terminal
    python simulador/datos.py
    python main.py streaming ej3 ej4 ej5   # Ej3-Ej5 comparten la misma recepción

Atención: `python main.py lake ej13` vuelve a exportar `data/export/gold` con los datos descargados
ese día, y esa gold es la entrada de Power BI y de la P3 (sus resultados cambiarían).

El simulador acepta una sola conexión y termina al enviar sus datos: hay que relanzarlo antes de
cada ejecución del módulo `streaming` (y por separado para el Ej2). Si al relanzarlo da
`Address already in use`, esperar ~1 minuto.
