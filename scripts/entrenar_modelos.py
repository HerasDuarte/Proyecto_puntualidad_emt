"""
Entrenamiento Progresivo y Serialización de Modelos de Retraso EMT Madrid
=========================================================================
Ejecuta sobre data/processed/capa_silver.parquet la comparativa sistemática
de algoritmos (Ridge, Random Forest, LightGBM y XGBoost) a través de los
tres niveles de enriquecimiento progresivo:
- Nivel 1 (Baseline Estructural): GTFS + estacionalidad horaria.
- Nivel 2 (+ Tráfico Urbano IDW): Entorno vial en tiempo real (<= 500 m, lag <= 15 min).
- Nivel 3 (+ Meteorología Retiro): Condiciones atmosféricas y persistencia hídrica (lag <= 60 min).

Persiste en models/:
- Artefactos ganadores serializados (.joblib) por nivel y variable objetivo.
- Tabla consolidada de métricas (models/metricas_comparativas.json y .parquet)
  para auditoría en notebooks y consumo directo desde Streamlit.

Uso:
    python scripts/entrenar_modelos.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import polars as pl

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.modelos import (  # noqa: E402
    ESQUEMA_NIVELES,
    entrenar_y_comparar_candidatos,
    preparar_matriz_modelado,
    tabla_resumen_resultados,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

TARGETS_OBJETIVO: tuple[str, ...] = (
    "emt_desviacion_headway_seg",
    "emt_exceso_espera_seg",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenamiento comparativo de modelos EMT.")
    parser.add_argument(
        "--sin-random-forest",
        action="store_true",
        help="Omite RandomForestRegressor para acelerar el reentrenamiento continuo en CI.",
    )
    args = parser.parse_args()

    ruta_silver = ROOT_DIR / "data" / "processed" / "capa_silver.parquet"
    if not ruta_silver.exists():
        raise FileNotFoundError(f"No se encuentra {ruta_silver}. Ejecuta antes scripts/construir_capa_silver.py")

    dir_models = ROOT_DIR / "models"
    dir_models.mkdir(parents=True, exist_ok=True)

    logger.info("Cargando Capa Silver desde %s...", ruta_silver)
    df_silver = pl.read_parquet(ruta_silver)
    logger.info("Matriz cargada: %s filas x %d columnas", f"{df_silver.height:,}", df_silver.width)

    todos_resultados = []
    metadatos_artefactos = []

    for target in TARGETS_OBJETIVO:
        logger.info("\n================ VARIABLE OBJETIVO: %s ================", target)
        for nivel in ESQUEMA_NIVELES:
            logger.info("--- Entrenando %s ---", nivel)
            dataset = preparar_matriz_modelado(df_silver=df_silver, target=target, nivel=nivel)
            logger.info(
                "Muestras -> Train: %s | Val: %s | Test: %s | Features: %d num + %d cat",
                f"{len(dataset.y_train):,}",
                f"{len(dataset.y_val):,}",
                f"{len(dataset.y_test):,}",
                len(dataset.columnas_num),
                len(dataset.columnas_cat),
            )

            resultados_nivel, ganador = entrenar_y_comparar_candidatos(
                dataset=dataset,
                random_state=42,
                incluir_random_forest=not args.sin_random_forest,
            )
            todos_resultados.extend(resultados_nivel)

            nombre_artefacto = f"{nivel}_{target}.joblib"
            ruta_artefacto = dir_models / nombre_artefacto
            payload_modelo = {
                "nivel": nivel,
                "target": target,
                "algoritmo": ganador.algoritmo,
                "columnas_num": dataset.columnas_num,
                "columnas_cat": dataset.columnas_cat,
                "metricas_val": {
                    "mae": ganador.mae_val,
                    "rmse": ganador.rmse_val,
                    "r2": ganador.r2_val,
                },
                "metricas_test": {
                    "mae": ganador.mae_test,
                    "rmse": ganador.rmse_test,
                    "r2": ganador.r2_test,
                    "pct_dentro_2min": ganador.pct_dentro_2min_test,
                },
                "modelo": ganador.modelo,
                "fecha_entrenamiento_utc": datetime.now(timezone.utc).isoformat(),
            }
            joblib.dump(payload_modelo, ruta_artefacto, compress=3)

            metadatos_artefactos.append(
                {
                    "nivel": nivel,
                    "target": target,
                    "algoritmo_ganador": ganador.algoritmo,
                    "archivo": nombre_artefacto,
                    "mae_test_seg": round(ganador.mae_test, 2),
                    "rmse_test_seg": round(ganador.rmse_test, 2),
                    "r2_test": round(ganador.r2_test, 4),
                    "acierto_2min_pct": round(ganador.pct_dentro_2min_test, 2),
                }
            )
            logger.info(
                "-> Ganador %s [%s]: %s | MAE Test: %.2f s | RMSE Test: %.2f s | R2 Test: %.4f | Acierto <=2min: %.2f %%",
                nivel,
                target,
                ganador.algoritmo,
                ganador.mae_test,
                ganador.rmse_test,
                ganador.r2_test,
                ganador.pct_dentro_2min_test,
            )

    df_resumen = tabla_resumen_resultados(todos_resultados)
    ruta_parquet_resumen = dir_models / "metricas_comparativas.parquet"
    pl.from_pandas(df_resumen).write_parquet(ruta_parquet_resumen, compression="zstd")

    ruta_json_resumen = dir_models / "metricas_comparativas.json"
    resumen_json = {
        "fecha_entrenamiento_utc": datetime.now(timezone.utc).isoformat(),
        "filas_capa_silver": df_silver.height,
        "ganadores_por_nivel": metadatos_artefactos,
        "comparativa_completa": df_resumen.to_dict(orient="records"),
    }
    ruta_json_resumen.write_text(json.dumps(resumen_json, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("\n====== COMPARATIVA GLOBAL CONSOLIDADA ======")
    logger.info("\n%s", df_resumen.to_string(index=False))
    logger.info("Artefactos y métricas guardados en %s", dir_models)


if __name__ == "__main__":
    main()
