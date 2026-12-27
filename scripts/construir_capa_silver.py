"""
Ensamblaje de la Capa Silver Unificada (data/processed/capa_silver.parquet)
===========================================================================
Orquesta la integración espacio-temporal sin fuga de datos (data leakage) entre:
1. Llegadas reales de autobuses EMT Madrid (data/raw/realtime/emt/*.parquet),
   saneadas con limpiar_llegadas_emt_realtime (contrato dual df_limpio, df_cuarentena).
2. Predictores estructurales programados del catálogo GTFS (maestro_gtfs.parquet),
   enlazados por parada, código comercial normalizado (route_short_name), tipo de jornada
   y franja horaria oficial de Madrid.
3. Entorno de tráfico urbano en tiempo real (data/raw/realtime/trafico/*.parquet),
   agregado mediante interpolación espacial inversa a la distancia (IDW radio <= 500 m)
   y acoplado hacia atrás (join_asof strategy='backward', tolerancia 15 min).
4. Condiciones meteorológicas y persistencia hídrica (data/raw/realtime/meteorologia/*.parquet),
   acopladas hacia atrás (join_asof strategy='backward', tolerancia 60 min).
5. Partición cronológica estricta por días naturales completos (split_temporal:
   train / val / test) para garantizar una evaluación comparativa limpia entre
   el Modelo 1 (Baseline GTFS), Modelo 2 (+ Tráfico) y Modelo 3 (+ Meteorología).

Uso:
    python scripts/construir_capa_silver.py
    python scripts/construir_capa_silver.py --sin-sincronizar-hf
    python scripts/construir_capa_silver.py --fecha-corte-test 2026-12-15
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.descargar_historico_hf import descargar_historico_desde_hf  # noqa: E402
from src.limpieza import (  # noqa: E402
    limpiar_llegadas_emt_realtime,
    limpiar_meteorologia_realtime,
    limpiar_trafico_realtime,
)
from src.utils import (  # noqa: E402
    acoplar_meteorologia_temporal,
    acoplar_trafico_idw_temporal,
    asignar_particion_temporal,
    obtener_cliente_hf,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _fecha_iso_desde_archivo(ruta: Path) -> str:
    stem = ruta.stem.split("_")[-1]
    if len(stem) == 8 and stem.isdigit():
        return f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}"
    return stem


def cargar_y_sanear_fuentes(
    dir_raw: Path,
    dir_processed: Path,
    dir_quarantine: Path,
    fechas_excluir: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Carga las particiones Parquet diarias y ejecuta los pipelines oficiales de limpieza."""
    ruta_maestro = dir_processed / "maestro_gtfs.parquet"
    if not ruta_maestro.exists():
        raise FileNotFoundError(f"No se encuentra {ruta_maestro}. Ejecuta antes scripts/construir_maestro_gtfs.py")

    excluir = fechas_excluir or set()
    archivos_emt = [
        f
        for f in sorted((dir_raw / "realtime" / "emt").glob("emt_llegadas_*.parquet"))
        if _fecha_iso_desde_archivo(f) not in excluir
    ]
    archivos_trafico = [
        f
        for f in sorted((dir_raw / "realtime" / "trafico").glob("trafico_sensores_*.parquet"))
        if _fecha_iso_desde_archivo(f) not in excluir
    ]
    archivos_meteo = [
        f
        for f in sorted((dir_raw / "realtime" / "meteorologia").glob("meteo_madrid_*.parquet"))
        if _fecha_iso_desde_archivo(f) not in excluir
    ]

    if not archivos_emt or not archivos_trafico or not archivos_meteo:
        raise FileNotFoundError("Faltan particiones diarias Parquet en data/raw/realtime/ (emt, trafico o meteorologia).")

    logger.info(
        "Leyendo particiones diarias: %d EMT | %d Tráfico | %d Meteorología",
        len(archivos_emt),
        len(archivos_trafico),
        len(archivos_meteo),
    )

    df_maestro = pl.read_parquet(ruta_maestro)

    # 1. Llegadas EMT (con contrato dual df_limpio, df_cuarentena)
    lf_emt = pl.concat([pl.scan_parquet(f) for f in archivos_emt], how="diagonal_relaxed")
    df_emt_limpio, df_emt_cuarentena = limpiar_llegadas_emt_realtime(lf_emt, maestro_gtfs=df_maestro)

    dir_quarantine.mkdir(parents=True, exist_ok=True)
    if df_emt_cuarentena.height > 0:
        ruta_cuarentena = dir_quarantine / "emt_llegadas_cuarentena.parquet"
        df_emt_cuarentena.write_parquet(ruta_cuarentena, compression="zstd")
        logger.info("Cuarentena EMT persistida: %d filas en %s", df_emt_cuarentena.height, ruta_cuarentena.name)

    # 2. Tráfico urbano en tiempo real (saneo por partición diaria para acotar pico de RAM)
    lotes_trafico: list[pl.DataFrame] = []
    for f_traf in archivos_trafico:
        lf_dia = pl.scan_parquet(str(f_traf))
        cols_dia = lf_dia.collect_schema().names()
        if "nivelServicio" in cols_dia and "nivel_servicio" not in cols_dia:
            lf_dia = lf_dia.rename({"nivelServicio": "nivel_servicio"})
            cols_dia = lf_dia.collect_schema().names()
        faltantes = [
            pl.lit(None, dtype=pl.Float32).alias(c)
            for c in ("nivel_servicio", "lat", "lon")
            if c not in cols_dia
        ]
        if faltantes:
            lf_dia = lf_dia.with_columns(faltantes)
        lotes_trafico.append(limpiar_trafico_realtime(lf_dia))
    df_trafico_limpio = pl.concat(lotes_trafico, how="diagonal_relaxed")
    del lotes_trafico

    # 3. Meteorología en tiempo real
    lf_meteo = pl.concat([pl.scan_parquet(f) for f in archivos_meteo], how="diagonal_relaxed")
    df_meteo_limpio = limpiar_meteorologia_realtime(lf_meteo)

    logger.info(
        "Fuentes saneadas -> EMT: %s filas | Tráfico: %s filas | Meteo: %s filas",
        f"{df_emt_limpio.height:,}",
        f"{df_trafico_limpio.height:,}",
        f"{df_meteo_limpio.height:,}",
    )
    return df_maestro, df_emt_limpio, df_trafico_limpio, df_meteo_limpio


def enriquecer_con_gtfs_estructural(
    df_emt: pl.DataFrame,
    df_maestro: pl.DataFrame,
) -> pl.DataFrame:
    """
    Acopla los predictores estructurales de maestro_gtfs.parquet sobre las llegadas EMT
    enlazando por (stop_id, código comercial normalizado, tipo_jornada, hora_entera)
    para conformar la base de entrada del Modelo 1 (Baseline GTFS).
    """
    df_emt_keys = (
        df_emt.with_columns(
            pl.col("timestamp_captura_utc")
            .str.replace(r"Z$", "+00:00")
            .str.to_datetime(time_unit="us", time_zone="UTC")
            .alias("ts_emt_utc")
        )
        .with_columns(pl.col("ts_emt_utc").dt.convert_time_zone("Europe/Madrid").alias("_dt_mad"))
        .with_columns(
            [
                (pl.col("_dt_mad").dt.hour().cast(pl.Int32) % 24).alias("hora_entera"),
                pl.when(pl.col("_dt_mad").dt.weekday() >= 6)
                .then(pl.lit("FIN_DE_SEMANA"))
                .when(pl.col("_dt_mad").dt.weekday() == 5)
                .then(pl.lit("VIERNES_VISPERA"))
                .otherwise(pl.lit("LABORABLE"))
                .alias("tipo_jornada"),
                (2.0 * np.pi * pl.col("hora_decimal_madrid") / 24.0).sin().cast(pl.Float32).alias("hora_seno"),
                (2.0 * np.pi * pl.col("hora_decimal_madrid") / 24.0).cos().cast(pl.Float32).alias("hora_coseno"),
            ]
        )
        .drop("_dt_mad")
    )

    df_gtfs_agg = (
        df_maestro.with_columns(
            pl.col("route_short_name").cast(pl.String).str.strip_chars().str.to_uppercase().alias("_rsn_raw")
        )
        .with_columns(
            pl.when(pl.col("_rsn_raw").str.contains(r"^\d+$"))
            .then(pl.col("_rsn_raw").str.zfill(3))
            .otherwise(pl.col("_rsn_raw"))
            .alias("_route_key")
        )
        .group_by(["stop_id", "_route_key", "tipo_jornada", "hora_entera"])
        .agg(
            [
                pl.col("en_alta_densidad_real").first().alias("gtfs_en_alta_densidad_m30"),
                pl.col("distancia_centro_km0_m").median().cast(pl.Float32).alias("gtfs_distancia_centro_km0_m"),
                pl.col("saturacion_marquesina_15min").median().cast(pl.Float32).alias("gtfs_saturacion_marquesina_15min"),
                pl.col("friccion_acumulada_m30").median().cast(pl.Float32).alias("gtfs_friccion_acumulada_m30"),
                pl.col("indice_sinuosidad").median().cast(pl.Float32).alias("gtfs_indice_sinuosidad"),
                pl.col("hub_conectividad_parada").max().cast(pl.Int16).alias("gtfs_hub_conectividad_parada"),
                pl.col("es_cabecera_terminal").max().alias("gtfs_es_cabecera_terminal"),
                pl.col("velocidad_teorica_kmh").median().cast(pl.Float32).alias("gtfs_velocidad_teorica_kmh"),
            ]
        )
    )

    return df_emt_keys.join(
        df_gtfs_agg,
        left_on=["stop_id", "line", "tipo_jornada", "hora_entera"],
        right_on=["stop_id", "_route_key", "tipo_jornada", "hora_entera"],
        how="left",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Construcción de la Capa Silver Unificada EMT Madrid.")
    parser.add_argument(
        "--sin-sincronizar-hf",
        action="store_true",
        help="Omite la descarga inicial desde Hugging Face Hub y usa solo los ficheros locales actuales.",
    )
    parser.add_argument(
        "--fecha-corte-test",
        type=str,
        default=None,
        help="Fecha exacta opcional (YYYY-MM-DD en hora Madrid) a partir de la cual se asigna el conjunto 'test'.",
    )
    args = parser.parse_args()

    if not args.sin_sincronizar_hf:
        logger.info("Sincronizando últimas particiones históricas desde Hugging Face Hub...")
        descargar_historico_desde_hf()

    dir_raw = ROOT_DIR / "data" / "raw"
    dir_processed = ROOT_DIR / "data" / "processed"
    dir_quarantine = ROOT_DIR / "data" / "quarantine"
    dir_processed.mkdir(parents=True, exist_ok=True)

    df_silver_base: pl.DataFrame | None = None
    fechas_consolidadas: set[str] = set()
    if os.getenv("HF_TOKEN", "").strip():
        try:
            api_hf, repo_hf = obtener_cliente_hf()
            ruta_prev_hf = hf_hub_download(
                repo_id=repo_hf,
                filename="analytics/capa_silver.parquet",
                repo_type="dataset",
                token=api_hf.token,
            )
            df_prev = pl.read_parquet(ruta_prev_hf)
            if "ts_emt_utc" in df_prev.columns and df_prev.height > 0:
                fechas_prev = sorted(
                    set(df_prev["ts_emt_utc"].dt.date().cast(pl.String).to_list())
                )
                if len(fechas_prev) > 1:
                    fechas_consolidadas = set(fechas_prev[:-1])
                    df_silver_base = df_prev.filter(
                        pl.col("ts_emt_utc")
                        .dt.date()
                        .cast(pl.String)
                        .is_in(list(fechas_consolidadas))
                    )
                    if "split_temporal" in df_silver_base.columns:
                        df_silver_base = df_silver_base.drop("split_temporal")
                    logger.info(
                        "Capa Silver previa recuperada desde HF: %s filas (%d días consolidados).",
                        f"{df_silver_base.height:,}",
                        len(fechas_consolidadas),
                    )
        except Exception:
            logger.info("Sin Capa Silver previa en HF; construyendo histórico completo desde cero.")

    # 1. Carga y saneamiento oficial de las 4 fuentes (solo días pendientes)
    df_maestro, df_emt, df_trafico, df_meteo = cargar_y_sanear_fuentes(
        dir_raw=dir_raw,
        dir_processed=dir_processed,
        dir_quarantine=dir_quarantine,
        fechas_excluir=fechas_consolidadas,
    )

    # 2. Enriquecimiento estructural GTFS (base Modelo 1)
    logger.info("Acoplando predictores estructurales desde maestro_gtfs.parquet...")
    df_silver_nuevo = enriquecer_con_gtfs_estructural(df_emt=df_emt, df_maestro=df_maestro)

    # 3. Acoplamiento espacial IDW (<= 500 m) y temporal backward (15 min) de tráfico por lotes de 5 días
    logger.info("Calculando entorno espacial IDW y acoplando tráfico urbano por lotes (tolerancia 15 min)...")
    df_silver_nuevo = df_silver_nuevo.with_columns(
        pl.col("ts_emt_utc").dt.date().cast(pl.String).alias("_dia_utc")
    )
    df_trafico = df_trafico.with_columns(
        pl.col("timestamp_captura_utc").str.slice(0, 10).alias("_dia_utc")
    )
    dias_unicos = sorted(df_silver_nuevo["_dia_utc"].unique().to_list())
    lotes_silver_trafico: list[pl.DataFrame] = []
    for idx_b in range(0, len(dias_unicos), 5):
        dias_lote = set(dias_unicos[idx_b : idx_b + 5])
        emt_lote = df_silver_nuevo.filter(pl.col("_dia_utc").is_in(list(dias_lote))).drop("_dia_utc")
        traf_lote = df_trafico.filter(pl.col("_dia_utc").is_in(list(dias_lote))).drop("_dia_utc")
        lotes_silver_trafico.append(
            acoplar_trafico_idw_temporal(
                df_emt=emt_lote,
                df_maestro=df_maestro,
                df_trafico=traf_lote,
                radio_m=500.0,
                tolerancia="15m",
            )
        )
    df_silver_nuevo = pl.concat(lotes_silver_trafico, how="diagonal_relaxed")
    del lotes_silver_trafico, df_trafico

    # 4. Acoplamiento temporal backward (60 min) de meteorología (base Modelo 3)
    logger.info("Acoplando condiciones meteorológicas y persistencia hídrica (tolerancia 60 min)...")
    df_silver_nuevo = acoplar_meteorologia_temporal(
        df_emt=df_silver_nuevo,
        df_meteo=df_meteo,
        tolerancia="60m",
    )

    if df_silver_base is not None and df_silver_base.height > 0:
        df_silver = pl.concat([df_silver_base, df_silver_nuevo], how="diagonal_relaxed")
    else:
        df_silver = df_silver_nuevo

    # 5. Partición cronológica estricta por días naturales completos (train / val / test)
    logger.info("Asignando partición cronológica estricta por días completos (train / val / test)...")
    df_silver = asignar_particion_temporal(
        df=df_silver,
        col_ts="ts_emt_utc",
        ratio_train=0.75,
        ratio_val=0.10,
        fecha_corte_test=args.fecha_corte_test,
    )

    # 6. Persistencia optimizada en formato Apache Parquet ZSTD
    ruta_salida = dir_processed / "capa_silver.parquet"
    df_silver.write_parquet(ruta_salida, compression="zstd")

    if os.getenv("HF_TOKEN", "").strip():
        try:
            api_hf, repo_hf = obtener_cliente_hf()
            api_hf.upload_file(
                path_or_fileobj=str(ruta_salida),
                path_in_repo="analytics/capa_silver.parquet",
                repo_id=repo_hf,
                repo_type="dataset",
                commit_message="chore(silver): actualizar cache incremental analytics/capa_silver.parquet",
            )
            logger.info("Capa Silver incremental respaldada en Hugging Face Hub (analytics/capa_silver.parquet).")
        except Exception as exc_hf:
            logger.warning("No se pudo subir cache de Capa Silver a HF: %s", exc_hf)

    peso_mb = ruta_salida.stat().st_size / (1024 * 1024)
    resumen_splits = (
        df_silver.group_by("split_temporal")
        .agg(pl.len().alias("filas"))
        .sort("split_temporal")
        .to_dicts()
    )

    logger.info("====== CAPA SILVER CONSOLIDADA CON ÉXITO ======")
    logger.info("-> Archivo generado : %s (%.2f MB ZSTD)", ruta_salida, peso_mb)
    logger.info("-> Dimensiones      : %s filas x %d columnas", f"{df_silver.height:,}", df_silver.width)
    for item in resumen_splits:
        pct = (item["filas"] / df_silver.height) * 100.0
        logger.info("   - Split %-6s  : %s filas (%.2f %%)", item["split_temporal"], f"{item['filas']:,}", pct)


if __name__ == "__main__":
    main()

