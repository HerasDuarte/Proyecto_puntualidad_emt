"""
Módulo de Consolidación Relacional y Feature Engineering Estructural (GTFS EMT Madrid).

Ensambla las tablas saneadas del catálogo GTFS en un único Golden Dataset columnar
(maestro_gtfs.parquet, ~2,22 millones de registros) utilizando el motor de ejecución
diferida Polars Lazy para optimizar el plan de consultas, reducir el pico de RAM y
evitar explosiones cartesianas en los cruces relacionales.
"""

import logging
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def construir_tabla_maestra_gtfs(processed_dir=None, output_path=None):
    """
    Cruza las tablas limpias del catálogo GTFS e inyecta predictores estructurales y
    de interacción relacional validados:
      - hora_entera, hora_seno, hora_coseno (codificación cíclica continua de 24 h)
      - tipo_jornada (LABORABLE, VIERNES_VISPERA, FIN_DE_SEMANA)
      - es_linea_circular, tipo_servicio_emt, distancia_centro_km0_m
      - hub_conectividad_parada, es_cabecera_terminal
      - velocidad_teorica_kmh, friccion_acumulada_m30, saturacion_marquesina_15min

    Retorna el DataFrame consolidado de Polars (48 columnas optimizadas).
    """
    base_dir = Path(processed_dir) if processed_dir else Path("../data/processed")
    ruta_salida = (
        Path(output_path) if output_path else base_dir / "maestro_gtfs.parquet"
    )

    logging.info("Iniciando ensamblaje relacional en Polars Lazy...")

    # ==========================================================================
    # 1. ESCANEO DIFERIDO (LAZY) Y NORMALIZACIÓN DE CLAVES PRIMARIAS/FORÁNEAS
    # ==========================================================================
    # Se emplea scan_csv() con schema_overrides explícitos para impedir que Polars
    # infiera códigos numéricos (ej. route_id='001' o stop_id='0072') como enteros,
    # lo que rompería la integridad referencial en los cruces posteriores.
    lf_stop_times = pl.scan_csv(
        base_dir / "stop_times_limpio.csv",
        schema_overrides={"trip_id": pl.String, "stop_id": pl.String},
    )

    # Normalización de route_id a 3 dígitos con ceros a la izquierda (ej. '1' -> '001')
    # para asegurar coincidencia exacta entre trips.txt y routes.txt.
    lf_trips = pl.scan_csv(
        base_dir / "trips_limpio.csv",
        schema_overrides={
            "trip_id": pl.String,
            "route_id": pl.String,
            "service_id": pl.String,
            "block_id": pl.String,
            "shape_id": pl.String,
            "direction_id": pl.Int8,
        },
    ).with_columns(pl.col("route_id").str.zfill(3))

    lf_routes = (
        pl.scan_csv(
            base_dir / "routes_limpio.csv",
            schema_overrides={
                "route_id": pl.String,
                "route_short_name": pl.String,
                "tipo_servicio_emt": pl.String,
            },
        )
        .with_columns(
            [
                pl.col("route_id").str.zfill(3),
                pl.col("es_linea_circular").cast(pl.Boolean),
            ]
        )
        .select(
            [
                "route_id",
                "route_short_name",
                "cabecera_ruta",
                "destino_ruta",
                "regimen_horario",
                "es_linea_circular",
                "tipo_servicio_emt",
            ]
        )
    )

    lf_stops = pl.scan_csv(
        base_dir / "stops_limpio.csv",
        schema_overrides={"stop_id": pl.String, "stop_code": pl.String},
    ).select(
        [
            "stop_id",
            "stop_code",
            "stop_name",
            "stop_lat",
            "stop_lon",
            "calle_principal",
            pl.col("distancia_centro_km0_m").cast(pl.Float32),
            "en_alta_densidad_real",
            pl.col("Ubicación Territorial").alias("ubicacion_territorial"),
        ]
    )

    # Pre-agregación obligatoria de shapes a nivel 1:1 por shape_id antes del JOIN.
    # Evita multiplicar cada parada por los cientos de vértices GPS del trazado.
    lf_shapes_agg = (
        pl.scan_csv(
            base_dir / "shapes_limpio.csv",
            schema_overrides={"shape_id": pl.String},
        )
        .group_by("shape_id")
        .agg(
            [
                pl.col("shape_dist_traveled")
                .max()
                .cast(pl.Int32)
                .alias("longitud_total_ruta_m"),
                pl.col("indice_sinuosidad")
                .first()
                .cast(pl.Float32)
                .alias("indice_sinuosidad"),
                pl.col("puntos_por_km")
                .first()
                .cast(pl.Float32)
                .alias("puntos_por_km"),
            ]
        )
    )

    # Pre-agregación obligatoria de frequencies a nivel 1:1 por trip_id.
    # Un mismo viaje puede tener múltiples franjas horarias en frequencies.txt;
    # resumirlo previamente evita duplicar registros de stop_times en el cruce.
    lf_freq_agg = (
        pl.scan_csv(
            base_dir / "frequencies_limpio.csv",
            schema_overrides={"trip_id": pl.String},
        )
        .group_by("trip_id")
        .agg(
            [
                pl.col("headway_secs")
                .mean()
                .cast(pl.Float32)
                .alias("headway_medio_secs"),
                pl.col("autobuses_por_hora")
                .mean()
                .cast(pl.Float32)
                .alias("autobuses_hora_medio"),
                pl.col("duracion_franja_secs")
                .sum()
                .cast(pl.Int32)
                .alias("cobertura_total_franjas_secs"),
            ]
        )
    )

    # ==========================================================================
    # 2. ENSAMBLAJE RELACIONAL EN ESTRELLA (LEFT JOIN SOBRE STOP_TIMES)
    # ==========================================================================
    # Se utiliza LEFT JOIN tomando stop_times como tabla de hechos central para
    # garantizar que se conserva el 100 % de las secuencias de paso programadas.
    lf_unido = (
        lf_stop_times.join(lf_trips, on="trip_id", how="left")
        .join(lf_routes, on="route_id", how="left")
        .join(lf_stops, on="stop_id", how="left")
        .join(lf_shapes_agg, on="shape_id", how="left")
        .join(lf_freq_agg, on="trip_id", how="left")
    )

    # Materialización única del grafo de ejecución optimizado por Polars
    df_maestro = lf_unido.collect()

    # ==========================================================================
    # 3. FEATURE ENGINEERING RELACIONAL Y TOPOLÓGICO VECTORIZADO
    # ==========================================================================
    df_maestro = df_maestro.with_columns(
        [
            # Módulo 24 para normalizar servicios nocturnos GTFS que superan las 24:00 h
            (pl.col("hora_llegada_decimal").floor().cast(pl.Int32) % 24).alias(
                "hora_entera"
            ),
            # Índice de bloque cuartohorario (0..95) para calcular saturación en marquesina
            ((pl.col("hora_llegada_decimal") * 4.0).floor().cast(pl.Int32) % 96).alias(
                "_tramo_15min_tmp"
            ),
            # Clasificación del régimen operativo según nomenclatura oficial de service_id EMT
            pl.when(pl.col("service_id").str.contains("VV"))
            .then(pl.lit("VIERNES_VISPERA"))
            .when(pl.col("service_id").str.contains("SA|FE"))
            .then(pl.lit("FIN_DE_SEMANA"))
            .otherwise(pl.lit("LABORABLE"))
            .alias("tipo_jornada"),
            # Velocidad comercial programada del tramo acotada a [0, 80] km/h (límite urbano)
            pl.when(pl.col("tiempo_tramo_teorico_seg") > 0)
            .then(
                (pl.col("distancia_tramo_m") / pl.col("tiempo_tramo_teorico_seg")) * 3.6
            )
            .otherwise(0.0)
            .clip(0.0, 80.0)
            .cast(pl.Float32)
            .alias("velocidad_teorica_kmh"),
            # Interacción espacial: penalización acumulada conforme el bus avanza dentro de M-30
            (
                pl.col("en_alta_densidad_real").cast(pl.Float32)
                * pl.col("progreso_viaje_pct").cast(pl.Float32)
            )
            .cast(pl.Float32)
            .alias("friccion_acumulada_m30"),
            # Codificación trigonométrica cíclica para preservar continuidad entre 23:59 y 00:00
            (2.0 * np.pi * (pl.col("hora_llegada_decimal") % 24.0) / 24.0)
            .sin()
            .cast(pl.Float32)
            .alias("hora_seno"),
            (2.0 * np.pi * (pl.col("hora_llegada_decimal") % 24.0) / 24.0)
            .cos()
            .cast(pl.Float32)
            .alias("hora_coseno"),
        ]
    )

    # Variables de interacción de red calculadas mediante funciones ventana (.over)
    df_maestro = df_maestro.with_columns(
        [
            # Número de expediciones programadas que coinciden en esa marquesina cada 15 min
            pl.len()
            .over(["stop_id", "direction_id", "tipo_jornada", "_tramo_15min_tmp"])
            .cast(pl.Int32)
            .alias("saturacion_marquesina_15min"),
            # Grado de intercambiador: cuántas líneas distintas convergen en esa parada
            pl.col("route_id")
            .n_unique()
            .over("stop_id")
            .cast(pl.Int16)
            .alias("hub_conectividad_parada"),
            # Indicador booleano de cabecera o terminal (donde los tiempos son más estables)
            (
                (pl.col("stop_sequence") == 1)
                | (
                    pl.col("stop_sequence")
                    == pl.col("stop_sequence").max().over("trip_id")
                )
            ).alias("es_cabecera_terminal"),
        ]
    ).drop("_tramo_15min_tmp")

    # ==========================================================================
    # 4. PERSISTENCIA COLUMNAR COMPRIMIDA (APACHE PARQUET + ZSTD)
    # ==========================================================================
    # ZSTD ofrece la mejor relación entre tasa de compresión (~43 MB para 2,22 M filas)
    # y velocidad de lectura en Polars/PyArrow frente a Snappy o Gzip.
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    df_maestro.write_parquet(ruta_salida, compression="zstd")

    logging.info(
        f"Tabla Maestra consolidada con éxito: {df_maestro.height:,} filas x "
        f"{df_maestro.width} columnas -> {ruta_salida}"
    )
    return df_maestro


if __name__ == "__main__":
    construir_tabla_maestra_gtfs(processed_dir=Path("data/processed"))
