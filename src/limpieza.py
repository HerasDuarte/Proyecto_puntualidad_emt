import logging
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
from shapely.geometry import Point

from src.utils import (
    calcular_distancia_haversine,
    extraer_calle_principal,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def limpiar_routes(df_routes, output_dir=None):
    """
    Limpia y valida de forma segura el archivo de rutas (routes.txt) de la EMT.
    - Normaliza el route_id forzando string y rellenando con ceros (zfill(3)).
    - Sanea y elimina duplicados exactos 100% idénticos en bruto sobre el dataset original.
    - Prescinde de las variables secundarias innecesarias para el modelo predictivo.
    - Divide de forma segura route_long_name en variables de cabecera y destino.
    - Destapa vacíos fantasmas y aplica el algoritmo de rescate para líneas circulares.
    - FEATURE ENGINEERING: Crea de forma explícita la columna 'regimen_horario'.
    - Filtra y envía a cuarentena outliers de negocio o registros con nulos incorregibles.
    """

    df = df_routes.copy()

    # 1. Normalización inicial de la clave primaria garantizando el tipo PyArrow
    df["route_id"] = df["route_id"].astype(str).str.strip().str.zfill(3).astype("string[pyarrow]")

    # 2. Control de Duplicados en Bruto sobre las columnas originales
    total_duplicados_exactos = df.duplicated().sum()
    if total_duplicados_exactos > 0:
        logging.info(
            f"Limpieza de duplicados: Se eliminaron {total_duplicados_exactos} filas 100% idénticas en bruto dentro de 'routes'."
        )
        df = df.drop_duplicates()

    # 3. Optimización: Eliminación de las columnas secundarias opcionales
    columnas_a_eliminar = [
        "agency_id",
        "route_desc",
        "route_type",
        "route_url",
        "route_color",
        "route_text_color",
    ]
    columnas_existentes = [col for col in columnas_a_eliminar if col in df.columns]
    df = df.drop(columns=columnas_existentes)

    # 4. Extracción vectorial de variables operativas de texto
    df[["cabecera_ruta", "destino_ruta"]] = (
        df["route_long_name"].astype(str).str.split(" - ", n=1, expand=True).astype("string[pyarrow]")
    )

    # Normalización masiva de cadenas forzando mayúsculas y tipo de datos PyArrow
    for col in ["route_long_name", "cabecera_ruta", "destino_ruta"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper().astype("string[pyarrow]")

    # 5. Neutralización de vacíos fantasmas convirtiéndolos en nulos oficiales de Pandas
    df["destino_ruta"] = df["destino_ruta"].replace(["", "NAN", "NONE"], pd.NA).astype("string[pyarrow]")

    # 6. ALGORITMO DE RESCATE: Imputación automática para Líneas Circulares de Madrid
    es_circular = df["cabecera_ruta"].str.contains("CIRCULAR", na=False)
    destino_invalido = df["destino_ruta"].isna()
    mascara_rescate_circular = es_circular & destino_invalido

    if mascara_rescate_circular.any():
        num_rescatadas = mascara_rescate_circular.sum()
        logging.info(
            f"Rescate operativo: Se detectaron {num_rescatadas} líneas circulares sin destino explícito. "
            f"Asignando cabecera como destino reglamentario."
        )
        df.loc[mascara_rescate_circular, "destino_ruta"] = df.loc[mascara_rescate_circular, "cabecera_ruta"]

    # Saneamiento del guion residual al final de la cabecera
    df["cabecera_ruta"] = df["cabecera_ruta"].str.rstrip(" -").str.strip().astype("string[pyarrow]")

    # 7. FEATURE ENGINEERING: Creación de la columna de Régimen Horario Vectorizada
    if "route_short_name" in df.columns:
        df["route_short_name"] = (
            df["route_short_name"].astype(str).str.strip().str.upper().astype("string[pyarrow]")
        )

        # Condiciones lógicas de negocio basadas en el estándar oficial de la EMT
        condiciones = [
            df["route_short_name"].str.startswith("N"),
            (df["route_short_name"] == "203") | (df["route_long_name"].str.contains("AEROPUERTO", na=False)),
        ]
        categorias = ["Servicio Nocturno (Búho)", "Servicio 24 Horas"]

        # Inyección de las clases operativas sin el uso de funciones apply iterativas
        df["regimen_horario"] = np.select(condiciones, categorias, default="Servicio Diurno Regular")
        df["regimen_horario"] = df["regimen_horario"].astype("string[pyarrow]")

        # 7B. FEATURE ENGINEERING: Tipología comercial y circularidad de la línea
        df["es_linea_circular"] = (
            (df["cabecera_ruta"] == df["destino_ruta"]).fillna(False)
            | df["route_short_name"].str.startswith("C").fillna(False)
            | df["route_long_name"].str.contains("CIRCULAR", na=False)
        ).astype("boolean[pyarrow]")

        cond_tipo = [
            df["es_linea_circular"].to_numpy(dtype=bool),
            df["route_short_name"].str.startswith("SE").fillna(False).to_numpy(dtype=bool),
            (
                df["route_short_name"].str.match(r"^E\d+$").fillna(False)
                | (df["route_short_name"] == "203").fillna(False)
                | df["route_long_name"].str.contains("EXPRES|EXPRÉS|AEROPUERTO", na=False)
            ).to_numpy(dtype=bool),
            df["route_short_name"].isin(["A", "F", "G", "H", "U"]).fillna(False).to_numpy(dtype=bool),
            df["route_short_name"].str.startswith("N").fillna(False).to_numpy(dtype=bool),
        ]
        cats_tipo = ["Circular", "Especial", "Exprés", "Universitario", "Nocturno"]
        df["tipo_servicio_emt"] = np.select(cond_tipo, cats_tipo, default="Regular")
        df["tipo_servicio_emt"] = df["tipo_servicio_emt"].astype("string[pyarrow]")

    # 8. MÁSCARAS DE CONTROL DE CALIDAD ESTRICTO EN TIEMPO DE COMPILACIÓN
    mascara_nulos = (
        df[["route_id", "route_short_name", "cabecera_ruta", "destino_ruta", "regimen_horario"]]
        .isna()
        .any(axis=1)
    )

    mascara_colision_clave = df.duplicated(subset=["route_id"], keep=False)

    mascara_outliers = (
        (df["route_short_name"].str.len() > 5)
        | ((df["cabecera_ruta"].str.len() < 3) & df["cabecera_ruta"].notnull())
        | ((df["destino_ruta"].str.len() < 3) & df["destino_ruta"].notnull())
    )

    mascara_datos_correctos = (~mascara_nulos) & (~mascara_colision_clave) & (~mascara_outliers)

    # 9. Segmentación de la matriz relacional en producción y desvíos
    df_limpio = df[mascara_datos_correctos].copy()
    df_cuarentena = df[~mascara_datos_correctos].copy()

    # 10. Persistencia defensiva de la cuarentena dinámica si existieran anomalías
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros en 'routes.txt' "
            f"debido a nulos, colisiones o outliers de longitud comercial. Exportando a cuarentena."
        )
        ruta_cuarentena = (
            output_dir / "quarantine_routes.csv" if output_dir else "../data/processed/quarantine_routes.csv"
        )
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de calidad y atípicos de rutas correcto: El 100% de las líneas comerciales pasan limpias."
        )

    return df_limpio


def limpiar_stops(df_stops, output_dir=None):
    """
    Sanea, audita y valida estructuralmente el catálogo de paradas de la EMT.
    - Elimina duplicados absolutos en bruto.
    - Descarta variables muertas constantes o nulas (zone_id, parent_station, etc).
    - Normaliza a mayúsculas estrictas los nombres comerciales de las marquesinas.
    - FEATURE ENGINEERING: Extrae el eje vial centralizado mediante src.utils.extraer_calle_principal.
    - FEATURE ENGINEERING: Clasificación de alta fidelidad basada en el perímetro
      oficial de la M-30 cargado de forma dinámica.
    """

    df = df_stops.copy()

    # 1. Depuración defensiva de redundancias absolutas
    if df.duplicated().sum() > 0:
        df = df.drop_duplicates()

    # 2. Reducción de la dimensionalidad mediante eliminación de variables constantes o nulas
    columnas_muertas = ["stop_desc", "zone_id", "stop_url", "location_type", "parent_station"]
    df = df.drop(columns=[col for col in columnas_muertas if col in df.columns])

    # 3. Consolidación de tipos de datos y normalización vectorial bajo el motor de PyArrow
    columnas_texto = ["stop_id", "stop_code", "stop_name"]
    for col in columnas_texto:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper().astype("string[pyarrow]")

    # Compresión de coordenadas geográficas a precisión simple ligera
    if "stop_lat" in df.columns:
        df["stop_lat"] = df["stop_lat"].astype("float32[pyarrow]")
    if "stop_lon" in df.columns:
        df["stop_lon"] = df["stop_lon"].astype("float32[pyarrow]")

    # 4. MINERÍA DE TEXTO: Extracción centralizada del eje vial principal (DRY desde src.utils)
    if "stop_name" in df.columns:
        df["calle_principal"] = df["stop_name"].apply(extraer_calle_principal).astype("string[pyarrow]")

    # 4B. FEATURE ENGINEERING GEODÉSICO: Distancia al Km 0 (Puerta del Sol)
    if "stop_lat" in df.columns and "stop_lon" in df.columns:
        df["distancia_centro_km0_m"] = pd.Series(
            np.round(
                calcular_distancia_haversine(
                    40.4168,
                    -3.7038,
                    df["stop_lat"].to_numpy(dtype=float),
                    df["stop_lon"].to_numpy(dtype=float),
                ),
                1,
            ),
            index=df.index,
            dtype="float32[pyarrow]",
        )

    # 5. INTERSECCIÓN GEOESPACIAL: Algoritmo de contención espacial dinámico (Interior M-30)
    base_path = Path(output_dir) if output_dir else Path("data/processed")
    ruta_m30_local = base_path.parent / "processed" / "m30_oficial.geojson"

    if os.path.exists(ruta_m30_local) and "stop_lon" in df.columns and "stop_lat" in df.columns:
        try:
            # Carga del perímetro cartográfico oficial regional
            gdf_m30 = gpd.read_file(ruta_m30_local).to_crs("EPSG:4326")
            poligono_m30_real = gdf_m30.geometry.iloc[0]

            # Conversión de las paradas en una malla de puntos vectoriales
            geometria_paradas = [Point(xy) for xy in zip(df["stop_lon"], df["stop_lat"])]
            gdf_paradas = gpd.GeoDataFrame(df, crs="EPSG:4326", geometry=geometria_paradas)

            # Clasificación de contención espacial determinista
            df["en_alta_densidad_real"] = gdf_paradas.within(poligono_m30_real)

            # Inyección del descriptor auxiliar territorial cualitativo para el reporte
            df["Ubicación Territorial"] = (
                df["en_alta_densidad_real"]
                .map(
                    {
                        True: "Área de Alta Densidad Operativa (Interior M-30)",
                        False: "Periferia Exterior (Exterior M-30)",
                    }
                )
                .astype("string[pyarrow]")
            )

        except Exception as e:
            logging.error(f"Backend: Error en el cruce espacial del pipeline de paradas: {e}")
            df["en_alta_densidad_real"] = False
            df["Ubicación Territorial"] = np.nan
            df["Ubicación Territorial"] = df["Ubicación Territorial"].astype("string[pyarrow]")
    else:
        logging.warning("Backend: Cartografía local ausente o coordenadas incompletas. Omitiendo M-30.")
        df["en_alta_densidad_real"] = False
        df["Ubicación Territorial"] = np.nan
        df["Ubicación Territorial"] = df["Ubicación Territorial"].astype("string[pyarrow]")

    # 6. MÁSCARAS DE CONTROL DE CALIDAD Y FRONTERAS OPERATIVAS REGIONALES
    mascara_nulos = df[["stop_id", "stop_name", "stop_lat", "stop_lon", "calle_principal"]].isna().any(axis=1)
    mascara_colision = df.duplicated(subset=["stop_id"], keep=False)

    # Verificación de confinamiento de coordenadas dentro de los límites de la Comunidad de Madrid
    mascara_limites_madrid = (
        (df["stop_lat"] >= 40.0)
        & (df["stop_lat"] <= 41.0)
        & (df["stop_lon"] >= -4.0)
        & (df["stop_lon"] <= -3.3)
    )

    mascara_saludable = (~mascara_nulos) & (~mascara_colision) & mascara_limites_madrid

    # Segregación de la matriz transaccional
    df_limpio = df[mascara_saludable].copy()
    df_cuarentena = df[~mascara_saludable].copy()

    # 7. Aislamiento y persistencia defensiva de anomalías en el archivo de cuarentena
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros en 'stops.txt' debido a anomalías. Exportando a cuarentena."
        )
        ruta_cuarentena = (
            output_dir / "quarantine_stops.csv" if output_dir else "../data/processed/quarantine_stops.csv"
        )
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de calidad y atípicos de paradas correcto: El 100% de las marquesinas pasan limpias."
        )

    return df_limpio


def limpiar_shapes(df_shapes, output_dir=None):
    """
    Sanea, audita, valida y enriquece vectorialmente el catálogo de trazados geométricos (EMT).
    - Elimina duplicados absolutos en bruto.
    - Normaliza tipos de datos y fuerza el ordenamiento estricto por secuencia.
    - FEATURE ENGINEERING: Inyecta métricas avanzadas de delta de metros inter-nodo,
      índice de sinuosidad y puntos por kilómetro a nivel de trayecto reutilizando
      src.utils.calcular_distancia_haversine.
    - Filtra y envía a cuarentena outliers geográficos fuera de Madrid y distancias negativas.
    """

    df = df_shapes.copy()

    # 1. Control de Duplicados en Bruto sobre las columnas originales
    total_duplicados_exactos = df.duplicated().sum()
    if total_duplicados_exactos > 0:
        logging.info(
            f"Limpieza de duplicados: Se eliminaron {total_duplicados_exactos} filas 100% idénticas en bruto dentro de 'shapes'."
        )
        df = df.drop_duplicates()

    # 2. Normalización tipográfica estándar y ordenación secuencial rígida bajo tipos nativos
    df["shape_id"] = df["shape_id"].astype(str).str.strip().str.zfill(3).astype("string[python]")
    df["shape_pt_sequence"] = df["shape_pt_sequence"].astype("int32")
    df["shape_dist_traveled"] = df["shape_dist_traveled"].astype("int32")

    if "shape_pt_lat" in df.columns:
        df["shape_pt_lat"] = df["shape_pt_lat"].astype("float32")
    if "shape_pt_lon" in df.columns:
        df["shape_pt_lon"] = df["shape_pt_lon"].astype("float32")

    df = df.sort_values(by=["shape_id", "shape_pt_sequence"]).reset_index(drop=True)

    # ==============================================================================
    # MOTOR GEOMÉTRICO EXTENDIDO: ENRIQUECIMIENTO TOPOLÓGICO VECTORIAL
    # ==============================================================================
    try:
        # A) Cómputo del delta de distancia inter-nodo manteniendo precisión entera
        df["delta_dist_metros"] = (
            df.groupby("shape_id")["shape_dist_traveled"].diff().fillna(0).astype("int32")
        )

        # B) Agrupación temporal por trayecto para aislar coordenadas extremas de las cabeceras
        cabeceras = (
            df.groupby("shape_id")
            .agg(
                lat_origen=("shape_pt_lat", "first"),
                lon_origen=("shape_pt_lon", "first"),
                lat_destino=("shape_pt_lat", "last"),
                lon_destino=("shape_pt_lon", "last"),
                distancia_calles_metros=("shape_dist_traveled", "max"),
                total_nodos=("shape_pt_sequence", "count"),
            )
            .reset_index()
        )

        # Distancia recta pura calculada entre terminales reutilizando src.utils.calcular_distancia_haversine
        cabeceras["dist_recta"] = calcular_distancia_haversine(
            cabeceras["lat_origen"],
            cabeceras["lon_origen"],
            cabeceras["lat_destino"],
            cabeceras["lon_destino"],
        ).replace(0, 1.0)

        # Cómputo matemático directo de los descriptores de sinuosidad y densidad
        cabeceras["indice_sinuosidad"] = (
            cabeceras["distancia_calles_metros"] / cabeceras["dist_recta"]
        ).round(3)
        cabeceras["puntos_por_km"] = (
            cabeceras["total_nodos"] / (cabeceras["distancia_calles_metros"] / 1000.0)
        ).round(1)

        # 6. Fusión vectorizada directa (merge) en memoria de alta velocidad preservando el esquema
        df_aux_metricas = cabeceras[["shape_id", "indice_sinuosidad", "puntos_por_km"]].copy()
        df_aux_metricas["shape_id"] = df_aux_metricas["shape_id"].astype("string[python]")

        df = pd.merge(df, df_aux_metricas, on="shape_id", how="left")

        # Asignación de tipos nativos optimizados para las nuevas variables continuas
        df["indice_sinuosidad"] = df["indice_sinuosidad"].astype("float32")
        df["puntos_por_km"] = df["puntos_por_km"].astype("float32")

    except Exception as e:
        logging.error(f"Fallo crítico en el motor espacial del pipeline de shapes: {e}")
        df["delta_dist_metros"] = np.array([22], dtype="int32")[0]
        df["indice_sinuosidad"] = np.array([1.500], dtype="float32")[0]
        df["puntos_por_km"] = np.array([45.0], dtype="float32")[0]

    # ==============================================================================
    # 3. MÁSCARAS DE CONTROL DE CALIDAD ESTRICTO Y VALORES ATÍPICOS (OUTLIERS)
    # ==============================================================================
    # Control A: Control de completitud en variables raíz y columnas enriquecidas
    columnas_control = [
        "shape_id",
        "shape_pt_lat",
        "shape_pt_lon",
        "shape_pt_sequence",
        "shape_dist_traveled",
        "indice_sinuosidad",
        "puntos_por_km",
    ]
    mascara_nulos = df[columnas_control].isna().any(axis=1)

    # Control B: Filtro de Outliers Geográficos (Límites de la Comunidad de Madrid)
    lat_min, lat_max = 40.0, 41.0
    lon_min, lon_max = -4.0, -3.3
    mascara_geografia_ok = (
        (df["shape_pt_lat"] >= lat_min)
        & (df["shape_pt_lat"] <= lat_max)
        & (df["shape_pt_lon"] >= lon_min)
        & (df["shape_pt_lon"] <= lon_max)
    )

    # Control C: Filtro de Outliers de Distancias Negativas Directas
    mascara_distancia_positiva = df["shape_dist_traveled"] >= 0

    # Control D: Filtro de Coherencia Topológica (Exclusión de vectores con deltas decrecientes)
    mascara_secuencia_ok = df["delta_dist_metros"] >= 0

    # Unificación de criterios sanitarios de producción
    mascara_datos_correctos = (
        (~mascara_nulos) & mascara_geografia_ok & mascara_distancia_positiva & mascara_secuencia_ok
    )

    # 4. Separación de la matriz transaccional
    df_limpio = df[mascara_datos_correctos].copy()
    df_cuarentena = df[~mascara_datos_correctos].copy()

    # 5. Exportación automática de anomalías detectadas hacia el archivo de cuarentena
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros en 'shapes.txt' "
            f"debido a nulos, coordenadas fuera de Madrid o vectores de distancia decrecientes. Exportando a cuarentena."
        )
        ruta_cuarentena = (
            output_dir / "quarantine_shapes.csv"
            if output_dir
            else Path("../data/processed/quarantine_shapes.csv")
        )
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de calidad y topología lineal de 'shapes' correcto: El 100% de los trazados pasan limpias."
        )

    return df_limpio


def limpiar_calendar(df_calendar, output_dir=None):
    """
    Sanea, audita y valida cronológicamente el catálogo maestro de disponibilidad (calendar.txt).
    - Asegura el tipado estricto alfabético del identificador de servicio.
    - Sanea y elimina duplicados absolutos o colisiones de clave primaria.
    - SANEAMIENTO TEMPORAL: Parsea y fuerza marcas de tiempo ligeras de PyArrow (timestamp[us]).
    - Aplica un filtro defensivo de coherencia temporal (exclusión de horizontes invertidos).
    """

    df = df_calendar.copy()

    # 1. Control de Duplicados en Bruto (Filas 100% idénticas)
    total_duplicados = df.duplicated().sum()
    if total_duplicados > 0:
        logging.info(
            f"Limpieza de duplicados: Se eliminaron {total_duplicados} filas redundantes en 'calendar'."
        )
        df = df.drop_duplicates()

    # 2. Normalización tipográfica de identificadores alfabéticos y compresión de banderas semanales
    df["service_id"] = df["service_id"].astype(str).str.strip().str.upper().astype("string[python]")

    columnas_dias = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for col in columnas_dias:
        if col in df.columns:
            df[col] = df[col].astype("int8")

    # 3. SANEAMIENTO Y PARSEO CRONOLÓGICO RÍGIDO (INGENIERÍA DE CARACTERÍSTICAS)
    try:
        df["start_date"] = pd.to_datetime(df["start_date"].astype(str), format="%Y%m%d").astype(
            "timestamp[us][pyarrow]"
        )
        df["end_date"] = pd.to_datetime(df["end_date"].astype(str), format="%Y%m%d").astype(
            "timestamp[us][pyarrow]"
        )
    except Exception as e:
        logging.error(f"Backend: Fallo en el formateo de variables de fecha en calendar: {e}")
        df["start_date"] = pd.to_datetime(
            df["start_date"].astype(str), format="%Y%m%d", errors="coerce"
        ).astype("timestamp[us][pyarrow]")
        df["end_date"] = pd.to_datetime(df["end_date"].astype(str), format="%Y%m%d", errors="coerce").astype(
            "timestamp[us][pyarrow]"
        )

    # ==============================================================================
    # MÁSCARAS DE CONTROL DE CALIDAD Y CONSISTENCIA TEMPORAL
    # ==============================================================================
    # Control A: Control de completitud (Cero nulos tras el parseo vectorial de fechas)
    mascara_nulos = df[["service_id", "start_date", "end_date"]].isna().any(axis=1)

    # Control B: Un identificador de servicio debe ser único (Evitamos colisiones relacionales de clave)
    mascara_colision_clave = df.duplicated(subset=["service_id"], keep="first")

    # Control C: Leyes físicas del tiempo (La fecha de fin debe ser posterior o igual al inicio del servicio)
    mascara_cronologia_ok = df["end_date"] >= df["start_date"]

    # Unificación de criterios sanitarios de producción
    mascara_datos_correctos = (~mascara_nulos) & (~mascara_colision_clave) & mascara_cronologia_ok

    # 4. Separación del DataFrame en la matriz transaccional limpia y desvíos
    df_limpio = df[mascara_datos_correctos].copy()
    df_cuarentena = df[~mascara_datos_correctos].copy()

    # 5. Si se detectan anomalías cronológicas o colisiones de clave, se exportan a cuarentena
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros en 'calendar.txt' "
            f"debido a claves duplicadas o rangos de fecha invertidos. Exportando a cuarentena."
        )
        ruta_cuarentena = (
            output_dir / "quarantine_calendar.csv"
            if output_dir
            else Path("../data/processed/quarantine_calendar.csv")
        )
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de consistencia temporal de 'calendar' correcto: El 100% de las reglas pasan limpias."
        )

    return df_limpio


def limpiar_calendar_dates(df_calendar_dates, output_dir=None):
    """
    Sanea, audita y valida la matriz de excepciones cronológicas (calendar_dates.txt).
    - Sanea y elimina duplicados absolutos en bruto.
    - Asegura la consistencia tipográfica del service_id bajo cadenas optimizadas.
    - SANEAMIENTO TEMPORAL: Parsea y fuerza marcas de tiempo ligeras de PyArrow (timestamp[us]).
    - CONTROL DE DOMINIO: Aplica filtros defensivos sobre la clave compuesta
      y restringe los códigos de excepción estrictamente al dominio válido (1 y 2).
    """

    df = df_calendar_dates.copy()


    # 1. Control de Duplicados en Bruto (Filas 100% idénticas)
    total_duplicados = df.duplicated().sum()
    if total_duplicados > 0:
        logging.info(
            f"Limpieza de duplicados: Se eliminaron {total_duplicados} filas redundantes en 'calendar_dates'."
        )
        df = df.drop_duplicates()

    # 2. Normalización tipográfica del identificador y compresión del código de excepción
    df["service_id"] = df["service_id"].astype(str).str.strip().str.upper().astype("string[python]")
    if "exception_type" in df.columns:
        df["exception_type"] = df["exception_type"].astype("int8")

    # 3. SANEAMIENTO Y PARSEO CRONOLÓGICO RÍGIDO (INGENIERÍA DE CARACTERÍSTICAS)
    try:
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d").astype("timestamp[us][pyarrow]")
    except Exception as e:
        logging.error(f"Backend: Fallo en el formateo de variables de fecha en calendar_dates: {e}")
        df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce").astype(
            "timestamp[us][pyarrow]"
        )

    # ==============================================================================
    # MÁSCARAS DE CONTROL DE CALIDAD Y CONSISTENCIA ESTRUCTURAL
    # ==============================================================================
    # Control A: Control de completitud (Cero nulos tras el parseo vectorial de fechas)
    mascara_nulos = df[["service_id", "date", "exception_type"]].isna().any(axis=1)

    # Control B: Unicidad de Clave Compuesta (Evitamos contradicciones lógicas en el mismo día)
    mascara_colision_clave = df.duplicated(subset=["service_id", "date"], keep="first")

    # Control C: Validación de Dominio Cerrado (Códigos estandarizados GTFS: 1 o 2)
    valores_permitidos = [1, 2]
    mascara_dominio_ok = df["exception_type"].isin(valores_permitidos)

    # Unificación de criterios sanitarios de producción
    mascara_datos_correctos = (~mascara_nulos) & (~mascara_colision_clave) & mascara_dominio_ok

    # 4. Separación del DataFrame en la matriz transaccional limpia y desvíos
    df_limpio = df[mascara_datos_correctos].copy()
    df_cuarentena = df[~mascara_datos_correctos].copy()

    # 5. Si se detectan contradicciones lógicas o códigos corruptos, se desvían a aislamiento
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros en 'calendar_dates.txt' "
            f"debido a claves duplicadas, nulos o códigos de excepción inválidos. Exportando a cuarentena."
        )
        ruta_cuarentena = (
            output_dir / "quarantine_calendar_dates.csv"
            if output_dir
            else Path("../data/processed/quarantine_calendar_dates.csv")
        )
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de consistencia de 'calendar_dates' correcto: El 100% de las excepciones pasan limpias."
        )

    return df_limpio


def limpiar_trips(df_trips, routes_clean, calendar_clean, shapes_clean, output_dir=None):
    """
    Sanea, audita y enriquece la matriz tractora de asignación relacional (trips.txt).
    - Elimina redundancias absolutas en bruto.
    - Normaliza tipográficamente los identificadores bajo tipos ligeros de PyArrow.
    - AUDITORÍA RELACIONAL: Filtra y aísla registros huérfanos cruzando contra los maestros sanitizados.
    - FEATURE ENGINEERING: Inyecta de forma vectorizada la variable continua de
      fatiga operativa 'volumen_viajes_bloque' e 'indice_rotacion_bloque' (float32[pyarrow]).
    """

    df = df_trips.copy()
    base_path = Path(output_dir) if output_dir else Path("../data/processed")

    # 1. Control de duplicados absolutos en bruto
    total_duplicados = df.duplicated().sum()
    if total_duplicados > 0:
        logging.info(
            f"Limpieza de duplicados: Se eliminaron {total_duplicados} registros idénticos en 'trips'."
        )
        df = df.drop_duplicates()

    # 2. Normalización tipográfica y optimización de tipos en PyArrow
    def _normalizar_route_id(serie):
        s = serie.astype(str).str.strip()
        return s.where(~s.str.isdigit(), s.str.zfill(3))

    df["route_id"] = _normalizar_route_id(df["route_id"]).astype("string[pyarrow]")
    df["service_id"] = df["service_id"].astype(str).str.strip().astype("string[pyarrow]")
    df["trip_id"] = df["trip_id"].astype(str).str.strip().astype("string[pyarrow]")
    df["block_id"] = df["block_id"].astype(str).str.strip().astype("string[pyarrow]")

    if "trip_headsign" in df.columns:
        df["trip_headsign"] = df["trip_headsign"].astype(str).str.strip().astype("string[pyarrow]")
    if "shape_id" in df.columns:
        df["shape_id"] = df["shape_id"].astype(str).str.strip().astype("string[pyarrow]")
    if "direction_id" in df.columns:
        df["direction_id"] = df["direction_id"].astype("int8[pyarrow]")

    # 3. Auditoría de integridad referencial contra catálogos maestros sanitizados
    r_routes = _normalizar_route_id(routes_clean["route_id"])
    c_services = calendar_clean["service_id"].astype(str).str.strip()
    s_shapes = shapes_clean["shape_id"].astype(str).str.strip()

    mascara_route_ok = df["route_id"].isin(r_routes)
    mascara_service_ok = df["service_id"].isin(c_services)
    mascara_shape_ok = df["shape_id"].isin(s_shapes) if "shape_id" in df.columns else True

    mascara_integridad_ok = mascara_route_ok & mascara_service_ok & mascara_shape_ok

    # 4. Control de dominio cerrado (direction_id) y completitud vectorial (.isna)
    valores_sentido_validos = [0, 1]
    mascara_dominio_direccion = df["direction_id"].isin(valores_sentido_validos)
    mascara_completitud_nulos = df[["trip_id", "route_id", "service_id", "block_id"]].isna().any(axis=1)

    mascara_datos_correctos = mascara_integridad_ok & mascara_dominio_direccion & (~mascara_completitud_nulos)

    # 5. Separación en matriz limpia y registros en cuarentena
    df_limpio = df[mascara_datos_correctos].copy()
    df_cuarentena = df[~mascara_datos_correctos].copy()

    # 6. Feature Engineering vectorizado sobre el conjunto saneado
    if len(df_limpio) > 0:
        df_limpio["volumen_viajes_bloque"] = (
            df_limpio.groupby("block_id")["trip_id"].transform("size").astype("int16[pyarrow]")
        )

        # Índice de Rotación de Bloque (Progreso relativo del turno del vehículo: 0.0 a 1.0)
        # Asignamos orden secuencial dentro del bloque simulando rotación cronológica
        df_limpio["_orden_turno"] = df_limpio.groupby("block_id").cumcount() + 1
        df_limpio["indice_rotacion_bloque"] = (
            df_limpio["_orden_turno"] / df_limpio["volumen_viajes_bloque"]
        ).astype("float32[pyarrow]")
        df_limpio = df_limpio.drop(columns=["_orden_turno"])

    # 7. Exportación defensiva de anomalías a cuarentena
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros de viaje en 'trips.txt' "
            f"debido a rupturas de integridad referencial o códigos corruptos. Exportando a cuarentena."
        )
        ruta_cuarentena = base_path / "quarantine_trips.csv"
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de integridad y linaje de 'trips' correcto: El 100% de las expediciones pasan limpias."
        )

    return df_limpio


def limpiar_frequencies(df_frequencies, df_trips_clean, output_dir=None):
    """
    Sanea, audita y enriquece el catálogo de intervalos de paso (frequencies.txt).
    - Elimina redundancias exactas en bruto y normaliza tipográficamente las cadenas.
    - Transforma vectorialmente las horas extendidas (hasta 30:00:00) a segundos absolutos.
    - Valida consistencia temporal, dominio positivo de cadencia (headway_secs > 0) e integridad referencial.
    - Inyecta las 3 variables de ingeniería de características: 'autobuses_por_hora',
      'duracion_franja_secs' y 'hora_central_franja' bajo esquema ligero PyArrow.
    """

    df = df_frequencies.copy()
    base_path = Path(output_dir) if output_dir else Path("../data/processed")

    # 1. Control de duplicados absolutos en bruto
    total_duplicados = df.duplicated().sum()
    if total_duplicados > 0:
        logging.info(
            f"Limpieza de duplicados: Se eliminaron {total_duplicados} filas idénticas en 'frequencies'."
        )
        df = df.drop_duplicates()

    # 2. Normalización tipográfica y optimización de tipos base en PyArrow
    for col in ["trip_id", "start_time", "end_time"]:
        df[col] = df[col].astype(str).str.strip().str.upper().astype("string[pyarrow]")
    df["headway_secs"] = df["headway_secs"].astype("int32[pyarrow]")

    # 3. Conversión vectorizada de horas extendidas (H:MM:SS -> segundos absolutos desde medianoche)
    partes_start = df["start_time"].str.split(":", expand=True).astype("int32")
    df["start_time_secs"] = (
        partes_start.iloc[:, 0] * 3600 + partes_start.iloc[:, 1] * 60 + partes_start.iloc[:, 2]
    ).astype("int32[pyarrow]")

    partes_end = df["end_time"].str.split(":", expand=True).astype("int32")
    df["end_time_secs"] = (
        partes_end.iloc[:, 0] * 3600 + partes_end.iloc[:, 1] * 60 + partes_end.iloc[:, 2]
    ).astype("int32[pyarrow]")

    # 4. Máscaras de control de calidad (Cronología, Cadencia Positiva, Unicidad e Integridad Referencial)
    mascara_tiempo_ok = df["start_time_secs"] < df["end_time_secs"]
    mascara_headway_ok = df["headway_secs"] > 0
    mascara_colision_clave = df.duplicated(subset=["trip_id", "start_time"], keep=False)

    trips_clean_ids = df_trips_clean["trip_id"].astype(str).str.strip().str.upper()
    mascara_referencial_ok = df["trip_id"].isin(trips_clean_ids)

    mascara_datos_correctos = (
        mascara_tiempo_ok & mascara_headway_ok & (~mascara_colision_clave) & mascara_referencial_ok
    )

    # 5. Separación en matriz limpia y registros en cuarentena
    df_limpio = df[mascara_datos_correctos].copy()
    df_cuarentena = df[~mascara_datos_correctos].copy()

    # 6. Feature Engineering vectorizado sobre el conjunto saneado
    if len(df_limpio) > 0:
        df_limpio["autobuses_por_hora"] = (3600.0 / df_limpio["headway_secs"]).astype("float32[pyarrow]")
        df_limpio["duracion_franja_secs"] = (
            df_limpio["end_time_secs"] - df_limpio["start_time_secs"] + 1
        ).astype("int32[pyarrow]")
        df_limpio["hora_central_franja"] = (
            ((df_limpio["start_time_secs"] + df_limpio["end_time_secs"]) / 2.0) / 3600.0
        ).astype("float32[pyarrow]")


    # 7. Exportación defensiva de anomalías a cuarentena
    if len(df_cuarentena) > 0:
        logging.warning(
            f"¡Alerta de Calidad! Se han aislado {len(df_cuarentena)} registros en 'frequencies.txt' "
            f"debido a franjas invertidas, cadencias inválidas, colisiones de clave o viajes huérfanos. Exportando a cuarentena."
        )
        ruta_cuarentena = base_path / "quarantine_frequencies.csv"
        df_cuarentena.to_csv(ruta_cuarentena, index=False, encoding="utf-8")
    else:
        logging.info(
            "Control de frecuencias correcto: El 100% de los intervalos pasan limpios y validados numéricamente."
        )

    return df_limpio


def limpiar_stop_times(output_dir=None):
    """
    Sanea, audita y enriquece la matriz transaccional masiva de horarios (stop_times.txt).
    - Aplica un filtro de integridad relacional Semi Join contra viajes válidos.
    - Purga las columnas con 100% de nulidad absoluta identificadas en el laboratorio.
    - Normaliza vectorialmente las cadenas de texto y valida la consistencia cronológica.
    - Inyecta la suite completa de 5 variables de ingeniería de características endógenas.
    - Consolida el esquema definitivo de salida en 11 columnas limpias de producción.
    """

    base_path = Path(output_dir) if output_dir else Path("../data/processed")
    raw_path = base_path.parent / "raw" / "gtfs" / "stop_times.txt"

    print("\n====== BACKEND: INICIANDO PIPELINE DE PRODUCCIÓN BIG DATA (STOP_TIMES) ======")
    logging.info(f"Cargando origen desde: {raw_path}")
    logging.info("Procesando 'stop_times.txt' mediante motor síncrono de Polars...")

    # 1. Carga de viajes limpios para el escudo relacional en disco
    try:
        trips_clean_lazy = pl.scan_csv(
            base_path / "trips_limpio.csv", schema_overrides={"trip_id": pl.String}
        ).select(pl.col("trip_id").str.strip_chars().str.to_uppercase())
    except Exception as e:
        logging.error(f"Fallo crítico al acceder a 'trips_limpio.csv' para el Semi Join: {e}")
        raise FileNotFoundError("Se requiere 'trips_limpio.csv' en la ruta de procesamiento. Abortando.")

    # 2. Definición del esquema físico optimizado para la lectura
    stop_times_dtypes = {
        "trip_id": pl.String,
        "arrival_time": pl.String,
        "departure_time": pl.String,
        "stop_id": pl.String,
        "stop_sequence": pl.Int16,
        "stop_headsign": pl.String,
        "pickup_type": pl.Int8,
        "drop_off_type": pl.Int8,
        "shape_dist_traveled": pl.Float32,
    }

    # 3. Construcción del grafo Lazy: normalización inicial, filtro relacional y purga de nulos absolutos
    columnas_muertas = ["stop_headsign", "pickup_type", "drop_off_type"]

    plan_carga = (
        pl.scan_csv(raw_path, schema_overrides=stop_times_dtypes)
        .with_columns(
            [
                pl.col("trip_id").str.strip_chars().str.to_uppercase(),
                pl.col("stop_id").str.strip_chars().str.to_uppercase(),
                pl.col("arrival_time").str.strip_chars(),
                pl.col("departure_time").str.strip_chars(),
            ]
        )
        .join(trips_clean_lazy, on="trip_id", how="semi")
        .drop(columnas_muertas)
        .unique()
    )

    # 4. Motor de parseo horario: conversión a segundos absolutos (soporta reloj extendido >24h)
    plan_segundos = plan_carga.with_columns(
        [
            (
                pl.col("arrival_time").str.split(":").list.get(0).cast(pl.Int64) * 3600
                + pl.col("arrival_time").str.split(":").list.get(1).cast(pl.Int64) * 60
                + pl.col("arrival_time").str.split(":").list.get(2).cast(pl.Int64)
            ).alias("arrival_time_seg"),
            (
                pl.col("departure_time").str.split(":").list.get(0).cast(pl.Int64) * 3600
                + pl.col("departure_time").str.split(":").list.get(1).cast(pl.Int64) * 60
                + pl.col("departure_time").str.split(":").list.get(2).cast(pl.Int64)
            ).alias("departure_time_seg"),
        ]
    )

    # 5. Ordenación secuencial y extracción de rezagos por expedición (.over("trip_id"))
    plan_ordenado = plan_segundos.sort(["trip_id", "stop_sequence"])

    plan_rezagos = plan_ordenado.with_columns(
        [
            pl.col("departure_time_seg").shift(1).over("trip_id").alias("prev_departure_time_seg"),
            pl.col("shape_dist_traveled").shift(1).over("trip_id").alias("prev_shape_dist_traveled"),
            pl.col("stop_sequence").max().over("trip_id").alias("max_sequence_viaje"),
        ]
    )

    # 6. Filtro defensivo de consistencia cronológica y secuencial
    plan_validado = plan_rezagos.filter(
        (pl.col("departure_time_seg") >= pl.col("arrival_time_seg"))
        & (
            pl.col("prev_departure_time_seg").is_null()
            | (pl.col("arrival_time_seg") >= pl.col("prev_departure_time_seg"))
        )
    )

    # 7. Motor de ingeniería de características: inyección de las 5 variables continuas
    plan_features = plan_validado.with_columns(
        [
            (pl.col("arrival_time_seg") - pl.col("prev_departure_time_seg"))
            .fill_null(0)
            .alias("tiempo_tramo_teorico_seg"),
            (pl.col("shape_dist_traveled") - pl.col("prev_shape_dist_traveled"))
            .fill_null(0.0)
            .alias("distancia_tramo_m"),
            (pl.col("arrival_time_seg") / 3600.0).alias("hora_llegada_decimal"),
            (pl.col("stop_sequence") / pl.col("max_sequence_viaje"))
            .cast(pl.Float32)
            .alias("progreso_viaje_pct"),
            pl.when(pl.col("shape_dist_traveled") > 0.0)
            .then(pl.col("stop_sequence") / (pl.col("shape_dist_traveled") / 1000.0))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("densidad_paradas_acumuladas"),
        ]
    )

    # 8. Purga de variables auxiliares intermedias
    columnas_ruido = [
        "arrival_time_seg",
        "departure_time_seg",
        "prev_departure_time_seg",
        "prev_shape_dist_traveled",
        "max_sequence_viaje",
    ]
    plan_produccion = plan_features.drop(columnas_ruido)

    # 9. Ejecución del grafo optimizado
    df_stop_times_limpio = plan_produccion.collect()

    logging.info(
        f"Control de calidad y enriquecimiento de 'stop_times' correcto. "
        f"Exportando {df_stop_times_limpio.height:,} filas y {df_stop_times_limpio.width} columnas."
    )
    print(f"-> [ÉXITO] Matriz estabilizada en producción: {df_stop_times_limpio.height:,} registros.")
    print(f"   -> Esquema unificado persistido: {list(df_stop_times_limpio.columns)}")

    return df_stop_times_limpio

def limpiar_trafico_realtime(
    datos: pl.LazyFrame | pl.DataFrame,
    descartar_velocidad: bool = True,
) -> pl.DataFrame:
    """
    Sanea y enriquece los boletines longitudinales de sensores de tráfico urbano:
    - Deduplica colisiones de clave primaria compuesta (timestamp_captura_utc, idelem).
    - Normaliza cadenas y propaga coordenadas geográficas (lat, lon) por idelem.
    - Anula códigos centinela (-1) y rebotes electrónicos (> 15.000 veh/h).
    - Acota porcentajes de ocupación y carga al dominio físico [0.0, 100.0].
    - Inyecta los 5 predictores sintéticos temporales y de régimen operativo.
    """
    lf = datos.lazy() if isinstance(datos, pl.DataFrame) else datos

    lf = (
        lf.with_columns(
            [
                pl.col("idelem").cast(pl.String).str.strip_chars().str.to_uppercase(),
                pl.col("descripcion").cast(pl.String).str.strip_chars(),
                pl.col("intensidad").cast(pl.Float32),
                pl.col("ocupacion").cast(pl.Float32),
                pl.col("carga").cast(pl.Float32),
                pl.col("nivel_servicio").cast(pl.Float32),
                pl.col("lat").cast(pl.Float32),
                pl.col("lon").cast(pl.Float32),
            ]
        )
        .unique(subset=["timestamp_captura_utc", "idelem"], keep="first")
    )

    if descartar_velocidad:
        esquema_actual = lf.collect_schema().names()
        if "velocidad_trafico" in esquema_actual:
            lf = lf.drop("velocidad_trafico")

    df = lf.collect()

    # Propagar coordenadas (lat, lon) por sensor idelem desde lecturas geolocalizadas válidas
    catalogo_coords = (
        df.filter(
            pl.col("lat").is_between(40.30, 40.65)
            & pl.col("lon").is_between(-3.90, -3.50)
        )
        .group_by("idelem")
        .agg(
            [
                pl.col("lat").last().alias("_lat_ref"),
                pl.col("lon").last().alias("_lon_ref"),
            ]
        )
    )

    df = (
        df.join(catalogo_coords, on="idelem", how="left")
        .with_columns(
            [
                pl.when(pl.col("lat").is_between(40.30, 40.65))
                .then(pl.col("lat"))
                .otherwise(pl.col("_lat_ref"))
                .cast(pl.Float32)
                .alias("lat"),
                pl.when(pl.col("lon").is_between(-3.90, -3.50))
                .then(pl.col("lon"))
                .otherwise(pl.col("_lon_ref"))
                .cast(pl.Float32)
                .alias("lon"),
            ]
        )
        .drop(["_lat_ref", "_lon_ref"])
    )

    # Saneamiento físico e inyección de los 5 predictores sintéticos endógenos
    df = (
        df.with_columns(
            [
                pl.when((pl.col("intensidad") < 0.0) | (pl.col("intensidad") > 15000.0))
                .then(None)
                .otherwise(pl.col("intensidad"))
                .cast(pl.Float32)
                .alias("intensidad"),
                pl.when(pl.col("ocupacion") < 0.0)
                .then(None)
                .otherwise(pl.col("ocupacion").clip(0.0, 100.0))
                .cast(pl.Float32)
                .alias("ocupacion"),
                pl.when(pl.col("carga") < 0.0)
                .then(None)
                .otherwise(pl.col("carga").clip(0.0, 100.0))
                .cast(pl.Float32)
                .alias("carga"),
            ]
        )
        .with_columns(
            [
                (
                    (pl.col("ocupacion") * pl.col("carga"))
                    / pl.max_horizontal(pl.col("intensidad"), pl.lit(1.0))
                )
                .cast(pl.Float32)
                .alias("trafico_indice_friccion"),
                (pl.col("carga") / pl.max_horizontal(pl.col("intensidad"), pl.lit(1.0)))
                .cast(pl.Float32)
                .alias("trafico_ratio_carga_intensidad"),
                pl.when(pl.col("carga").is_null() | pl.col("ocupacion").is_null())
                .then(None)
                .when((pl.col("carga") < 20.0) & (pl.col("ocupacion") < 10.0))
                .then(pl.lit("Libre"))
                .when(
                    (pl.col("carga") >= 65.0)
                    & (pl.col("ocupacion") >= 45.0)
                    & (pl.col("intensidad") < 400.0)
                )
                .then(pl.lit("Colapso_Estatico"))
                .when(pl.col("carga") >= 50.0)
                .then(pl.lit("Saturado_Con_Movimiento"))
                .otherwise(pl.lit("Fluido"))
                .alias("trafico_regimen"),
                pl.col("timestamp_captura_utc")
                .str.to_datetime(time_zone="UTC")
                .dt.convert_time_zone("Europe/Madrid")
                .alias("_ts_madrid"),
            ]
        )
        .with_columns(
            [
                (
                    pl.col("_ts_madrid").dt.hour().cast(pl.Float32)
                    + pl.col("_ts_madrid").dt.minute().cast(pl.Float32) / 60.0
                ).alias("hora_decimal_madrid"),
                (pl.col("_ts_madrid").dt.weekday() >= 6).alias("es_fin_de_semana"),
            ]
        )
        .drop("_ts_madrid")
    )

    return df


def limpiar_meteorologia_realtime(
    datos: pl.LazyFrame | pl.DataFrame,
    descartar_wmo: bool = True,
) -> pl.DataFrame:
    """
    Sanea y enriquece los boletines longitudinales meteorológicos de Madrid (Retiro 3195):
    - Concilia posibles alias nominales entre la captura local inicial y Cloudflare D1.
    - Deduplica colisiones de clave primaria temporal (timestamp_captura_utc).
    - Aplica saneamiento físico determinista sobre temperatura, humedad, precipitación,
      visibilidad y viento sin imputación sintética sobre nulos estructurales de respaldo.
    - Inyecta los 11 predictores sintéticos temporales, de persistencia hídrica y adversidad vial.
    """
    lf = datos.lazy() if isinstance(datos, pl.DataFrame) else datos
    columnas_disponibles = lf.collect_schema().names()

    # 1. Conciliar alias históricos si coexisten particiones iniciales y de producción
    exprs_alias = []
    if "timestamp_api_madrid" in columnas_disponibles and "timestamp_meteo_local" in columnas_disponibles:
        exprs_alias.append(
            pl.coalesce(["timestamp_api_madrid", "timestamp_meteo_local"]).alias("timestamp_api_madrid")
        )
    elif "timestamp_meteo_local" in columnas_disponibles:
        exprs_alias.append(pl.col("timestamp_meteo_local").alias("timestamp_api_madrid"))

    if "viento_velocidad_kmh" in columnas_disponibles and "velocidad_viento_kmh" in columnas_disponibles:
        exprs_alias.append(
            pl.coalesce(["viento_velocidad_kmh", "velocidad_viento_kmh"]).alias("viento_velocidad_kmh")
        )
    elif "velocidad_viento_kmh" in columnas_disponibles:
        exprs_alias.append(pl.col("velocidad_viento_kmh").alias("viento_velocidad_kmh"))

    if "viento_rachas_kmh" in columnas_disponibles and "rachas_viento_kmh" in columnas_disponibles:
        exprs_alias.append(
            pl.coalesce(["viento_rachas_kmh", "rachas_viento_kmh"]).alias("viento_rachas_kmh")
        )
    elif "rachas_viento_kmh" in columnas_disponibles:
        exprs_alias.append(pl.col("rachas_viento_kmh").alias("viento_rachas_kmh"))

    if exprs_alias:
        lf = lf.with_columns(exprs_alias)

    # 2. Compactación defensiva de tipos (solo sobre columnas presentes) y deduplicación UTC
    cols_actuales = lf.collect_schema().names()
    cols_float32 = [
        c
        for c in (
            "temperatura_c",
            "sensacion_termica_c",
            "humedad_relativa_pct",
            "precipitacion_mm",
            "lluvia_mm",
            "nevadas_cm",
            "visibilidad_m",
            "viento_velocidad_kmh",
            "viento_rachas_kmh",
        )
        if c in cols_actuales
    ]

    exprs_cast = [
        pl.col("timestamp_captura_utc").cast(pl.String).str.strip_chars(),
        *[pl.col(c).cast(pl.Float32) for c in cols_float32],
    ]
    if "es_de_dia" in cols_actuales:
        exprs_cast.append(pl.col("es_de_dia").cast(pl.Int8))

    lf = (
        lf.with_columns(exprs_cast)
        .unique(subset=["timestamp_captura_utc"], keep="last")
        .sort("timestamp_captura_utc")
    )

    if descartar_wmo:
        if "codigo_tiempo_wmo" in cols_actuales:
            lf = lf.drop("codigo_tiempo_wmo")
    elif "codigo_tiempo_wmo" in cols_actuales:
        lf = lf.with_columns(
            pl.when(pl.col("codigo_tiempo_wmo").is_between(0, 99))
            .then(pl.col("codigo_tiempo_wmo").cast(pl.Int16))
            .otherwise(None)
            .alias("codigo_tiempo_wmo")
        )

    # 3. Saneamiento físico determinista + Feature Engineering temporal y compuesto
    df = (
        lf.collect()
        .with_columns(
            [
                pl.when(pl.col("temperatura_c").is_between(-25.0, 55.0))
                .then(pl.col("temperatura_c"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("temperatura_c"),
                pl.when(pl.col("sensacion_termica_c").is_between(-35.0, 60.0))
                .then(pl.col("sensacion_termica_c"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("sensacion_termica_c"),
                pl.when(pl.col("humedad_relativa_pct") < 0.0)
                .then(None)
                .otherwise(pl.col("humedad_relativa_pct").clip(0.0, 100.0))
                .cast(pl.Float32)
                .alias("humedad_relativa_pct"),
                pl.when(pl.col("precipitacion_mm") >= 0.0)
                .then(pl.col("precipitacion_mm"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("precipitacion_mm"),
                pl.when(pl.col("lluvia_mm") >= 0.0)
                .then(pl.col("lluvia_mm"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("lluvia_mm"),
                pl.when(pl.col("nevadas_cm") >= 0.0)
                .then(pl.col("nevadas_cm"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("nevadas_cm"),
                pl.when(pl.col("visibilidad_m") >= 0.0)
                .then(pl.col("visibilidad_m"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("visibilidad_m"),
                pl.when(pl.col("viento_velocidad_kmh").is_between(0.0, 250.0))
                .then(pl.col("viento_velocidad_kmh"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("viento_velocidad_kmh"),
                pl.when(pl.col("viento_rachas_kmh").is_between(0.0, 300.0))
                .then(pl.col("viento_rachas_kmh"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias("viento_rachas_kmh"),
                pl.col("timestamp_captura_utc")
                .str.replace(r"Z$", "+00:00")
                .str.to_datetime(time_unit="us", time_zone="UTC")
                .alias("_dt_utc"),
            ]
        )
        .sort("_dt_utc")
        .with_columns(
            pl.col("_dt_utc").dt.convert_time_zone("Europe/Madrid").alias("_dt_madrid")
        )
        .with_columns(
            [
                (
                    pl.col("_dt_madrid").dt.hour().cast(pl.Float32)
                    + pl.col("_dt_madrid").dt.minute().cast(pl.Float32) / 60.0
                ).alias("hora_decimal_madrid"),
                (pl.col("_dt_madrid").dt.weekday() >= 6).alias("es_fin_de_semana"),
                (pl.col("precipitacion_mm") > 0.0).cast(pl.Int8).alias("meteo_es_lluvia"),
                pl.when(pl.col("precipitacion_mm").is_null())
                .then(None)
                .when(pl.col("precipitacion_mm") <= 0.0)
                .then(pl.lit("Seco"))
                .when(pl.col("precipitacion_mm") < 0.5)
                .then(pl.lit("Llovizna_Debil"))
                .when(pl.col("precipitacion_mm") < 2.0)
                .then(pl.lit("Lluvia_Moderada"))
                .otherwise(pl.lit("Lluvia_Intensa"))
                .alias("meteo_regimen_lluvia"),
                pl.col("precipitacion_mm")
                .cast(pl.Float64)
                .rolling_sum(window_size=4, min_samples=1)
                .round(3)
                .cast(pl.Float32)
                .alias("meteo_precip_acum_1h_mm"),
                (pl.col("temperatura_c") - pl.col("temperatura_c").shift(4))
                .round(2)
                .cast(pl.Float32)
                .alias("meteo_delta_temp_1h"),
                pl.when(pl.col("temperatura_c").is_null())
                .then(None)
                .when(pl.col("temperatura_c") < 5.0)
                .then(pl.lit("Frio_Intenso"))
                .when(pl.col("temperatura_c") < 12.0)
                .then(pl.lit("Fresco"))
                .when(pl.col("temperatura_c") <= 26.0)
                .then(pl.lit("Confort"))
                .otherwise(pl.lit("Calor"))
                .alias("meteo_regimen_termico"),
                (pl.col("visibilidad_m") < 5000.0).cast(pl.Int8).alias("meteo_baja_visibilidad"),
                (
                    (pl.col("viento_velocidad_kmh") >= 20.0)
                    | (pl.col("viento_rachas_kmh").fill_null(0.0) >= 35.0)
                )
                .cast(pl.Int8)
                .alias("meteo_alerta_viento"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("precipitacion_mm").is_null())
                .then(None)
                .otherwise((pl.col("meteo_precip_acum_1h_mm") >= 0.05).cast(pl.Int8))
                .alias("meteo_calzada_mojada"),
                (
                    pl.col("precipitacion_mm").fill_null(0.0) * 3.0
                    + pl.col("meteo_precip_acum_1h_mm").fill_null(0.0) * 1.5
                    + pl.when(pl.col("visibilidad_m") < 5000.0)
                    .then((5000.0 - pl.col("visibilidad_m")) / 2500.0)
                    .otherwise(0.0)
                    + pl.when(pl.col("viento_velocidad_kmh") > 15.0)
                    .then((pl.col("viento_velocidad_kmh") - 15.0) / 15.0)
                    .otherwise(0.0)
                    + pl.when(pl.col("temperatura_c") < 3.0)
                    .then((3.0 - pl.col("temperatura_c")) / 3.0)
                    .otherwise(0.0)
                )
                .round(3)
                .cast(pl.Float32)
                .alias("meteo_indice_adversidad"),
            ]
        )
        .drop(["_dt_utc", "_dt_madrid"])
    )

    return df


def limpiar_llegadas_emt_realtime(
    datos: pl.LazyFrame | pl.DataFrame,
    maestro_gtfs: pl.LazyFrame | pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Sanea y enriquece las estimaciones longitudinales de llegada en tiempo real de EMT Madrid,
    devolviendo la tupla estándar (df_limpio, df_cuarentena) homogénea con todo src/limpieza.py.
    """
    lf = datos.lazy() if isinstance(datos, pl.DataFrame) else datos
    columnas_disponibles = lf.collect_schema().names()

    cols_sesion = [
        c for c in ("session_id", "session_start_utc", "session_end_utc") if c in columnas_disponibles
    ]
    if cols_sesion:
        lf = lf.drop(cols_sesion)

    exprs_norm = [
        pl.col("timestamp_captura_utc").cast(pl.String).str.strip_chars(),
        pl.col("stop_id").cast(pl.String).str.strip_chars().str.to_uppercase(),
        pl.col("line").cast(pl.String).str.strip_chars().str.to_uppercase().alias("_line_raw"),
        pl.when(
            pl.col("destination").is_null()
            | pl.col("destination").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "none", "null", "nan"])
        )
        .then(None)
        .otherwise(pl.col("destination").cast(pl.String).str.strip_chars().str.to_uppercase())
        .alias("destination"),
        pl.when(
            pl.col("bus_id").is_null()
            | pl.col("bus_id").cast(pl.String).str.strip_chars().str.to_lowercase().is_in(["", "none", "null", "nan"])
        )
        .then(None)
        .otherwise(pl.col("bus_id").cast(pl.String).str.strip_chars().str.to_uppercase())
        .alias("bus_id"),
        pl.col("estimate_arrive_sec").cast(pl.Int64, strict=False).alias("_arrive_raw"),
        pl.when(pl.col("distance_bus_m") < 0)
        .then(None)
        .otherwise(pl.col("distance_bus_m"))
        .cast(pl.Int32)
        .alias("distance_bus_m"),
        (
            (pl.col("is_head").cast(pl.String).str.to_lowercase() == "true")
            | (pl.col("estimate_arrive_sec") == 888888)
        ).alias("is_head"),
    ]
    if "position_type_bus" in columnas_disponibles:
        exprs_norm.append(pl.col("position_type_bus").cast(pl.Int8, strict=False))

    df_base = (
        lf.with_columns(exprs_norm)
        .with_columns(
            pl.when(pl.col("_line_raw").str.contains(r"^\d+$"))
            .then(pl.col("_line_raw").str.zfill(3))
            .otherwise(pl.col("_line_raw"))
            .alias("line")
        )
        .drop("_line_raw")
        .collect()
    )

    cond_clave_nula = (
        pl.col("timestamp_captura_utc").is_null()
        | (pl.col("timestamp_captura_utc") == "")
        | pl.col("stop_id").is_null()
        | (pl.col("stop_id") == "")
        | pl.col("line").is_null()
        | (pl.col("line") == "")
    )
    cond_tiempo_corrupto = (
        pl.col("_arrive_raw").is_null()
        | (pl.col("_arrive_raw") < 0)
        | ((pl.col("_arrive_raw") > 7200) & (~pl.col("_arrive_raw").is_in([888888, 999999])))
    )

    df_gtfs_ref = None
    if maestro_gtfs is not None:
        lf_gtfs = maestro_gtfs.lazy() if isinstance(maestro_gtfs, pl.DataFrame) else maestro_gtfs
        df_gtfs_ref = (
            lf_gtfs.select(
                ["stop_id", "route_short_name", "tipo_jornada", "hora_entera", "headway_medio_secs", "velocidad_teorica_kmh"]
            )
            .with_columns(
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
                    pl.col("headway_medio_secs")
                    .filter(pl.col("headway_medio_secs").is_not_null() & (pl.col("headway_medio_secs") > 0))
                    .median()
                    .cast(pl.Float32)
                    .alias("emt_headway_teorico_seg"),
                    pl.col("velocidad_teorica_kmh").median().cast(pl.Float32).alias("_vel_teorica_gtfs_kmh"),
                ]
            )
            .collect()
        )
        pares_validos_gtfs = df_gtfs_ref.select(["stop_id", "_route_key"]).unique().with_columns(
            pl.lit(True).alias("_existe_en_gtfs")
        )
        df_base = df_base.join(
            pares_validos_gtfs,
            left_on=["stop_id", "line"],
            right_on=["stop_id", "_route_key"],
            how="left",
        )
        cond_huerfano_gtfs = pl.col("_existe_en_gtfs").is_null()
    else:
        cond_huerfano_gtfs = pl.lit(False)

    df_evaluado = df_base.with_columns(
        pl.when(cond_clave_nula)
        .then(pl.lit("CLAVE_NULA_O_VACIA"))
        .when(cond_tiempo_corrupto)
        .then(pl.lit("TIEMPO_ESTIMADO_FUERA_DE_DOMINIO"))
        .when(cond_huerfano_gtfs)
        .then(pl.lit("PARADA_O_LINEA_HUERFANA_GTFS"))
        .otherwise(None)
        .alias("motivo_cuarentena")
    )

    cols_aux = [c for c in ("_arrive_raw", "_existe_en_gtfs") if c in df_evaluado.columns]

    df_cuarentena = (
        df_evaluado.filter(pl.col("motivo_cuarentena").is_not_null())
        .with_columns(pl.col("_arrive_raw").alias("estimate_arrive_sec"))
        .drop(cols_aux)
    )

    df_limpio = (
        df_evaluado.filter(pl.col("motivo_cuarentena").is_null())
        .drop(["motivo_cuarentena", *(c for c in ("_existe_en_gtfs",) if c in df_evaluado.columns)])
        .with_columns(
            pl.when(pl.col("_arrive_raw") >= 888888)
            .then(None)
            .otherwise(pl.col("_arrive_raw"))
            .cast(pl.Int32)
            .alias("estimate_arrive_sec")
        )
        .drop("_arrive_raw")
        .unique(
            subset=["timestamp_captura_utc", "stop_id", "line", "bus_id", "estimate_arrive_sec"],
            keep="first",
        )
        .with_columns(
            pl.col("timestamp_captura_utc")
            .str.replace(r"Z$", "+00:00")
            .str.to_datetime(time_unit="us", time_zone="UTC")
            .alias("_dt_utc")
        )
        .with_columns(pl.col("_dt_utc").dt.convert_time_zone("Europe/Madrid").alias("_dt_madrid"))
        .with_columns(
            [
                (
                    pl.col("_dt_madrid").dt.hour().cast(pl.Float32)
                    + pl.col("_dt_madrid").dt.minute().cast(pl.Float32) / 60.0
                ).alias("hora_decimal_madrid"),
                (pl.col("_dt_madrid").dt.weekday() >= 6).alias("es_fin_de_semana"),
                (pl.col("_dt_madrid").dt.hour().cast(pl.Int32) % 24).alias("_hora_entera"),
                pl.when(pl.col("_dt_madrid").dt.weekday() >= 6)
                .then(pl.lit("FIN_DE_SEMANA"))
                .when(pl.col("_dt_madrid").dt.weekday() == 5)
                .then(pl.lit("VIERNES_VISPERA"))
                .otherwise(pl.lit("LABORABLE"))
                .alias("_tipo_jornada"),
                (pl.col("estimate_arrive_sec").cast(pl.Float32) / 60.0).round(2).alias("emt_espera_min"),
                pl.when((pl.col("estimate_arrive_sec") > 0) & (pl.col("distance_bus_m") >= 0))
                .then(
                    ((pl.col("distance_bus_m").cast(pl.Float32) / pl.col("estimate_arrive_sec").cast(pl.Float32)) * 3.6)
                    .clip(0.0, 80.0)
                    .round(2)
                )
                .otherwise(None)
                .cast(pl.Float32)
                .alias("emt_velocidad_aprox_kmh"),
                pl.when(pl.col("is_head"))
                .then(pl.lit("En_Cabecera"))
                .when(pl.col("estimate_arrive_sec").is_null())
                .then(pl.lit("Sin_Estimacion"))
                .when(pl.col("estimate_arrive_sec") <= 120)
                .then(pl.lit("Inminente_<2min"))
                .when(pl.col("estimate_arrive_sec") <= 900)
                .then(pl.lit("Aproximacion_Media"))
                .otherwise(pl.lit("Lejano_>15min"))
                .alias("emt_estado_operativo"),
            ]
        )
        .sort(["timestamp_captura_utc", "stop_id", "line", "estimate_arrive_sec"], nulls_last=True)
        .with_columns(
            [
                pl.cum_count("line")
                .over(["timestamp_captura_utc", "stop_id", "line"])
                .cast(pl.Int8)
                .alias("emt_orden_arribo_linea"),
                (
                    pl.col("estimate_arrive_sec")
                    - pl.col("estimate_arrive_sec").shift(1).over(["timestamp_captura_utc", "stop_id", "line"])
                )
                .cast(pl.Float32)
                .alias("emt_intervalo_entre_buses_seg"),
            ]
        )
    )

    if df_gtfs_ref is not None:
        df_limpio = (
            df_limpio.join(
                df_gtfs_ref,
                left_on=["stop_id", "line", "_tipo_jornada", "_hora_entera"],
                right_on=["stop_id", "_route_key", "tipo_jornada", "hora_entera"],
                how="left",
            )
            .with_columns(
                [
                    pl.when(pl.col("emt_orden_arribo_linea") == 1)
                    .then((pl.col("estimate_arrive_sec").cast(pl.Float32) - (pl.col("emt_headway_teorico_seg") / 2.0)).round(1))
                    .otherwise(None)
                    .cast(pl.Float32)
                    .alias("emt_exceso_espera_seg"),
                    (pl.col("emt_intervalo_entre_buses_seg") - pl.col("emt_headway_teorico_seg"))
                    .round(1)
                    .cast(pl.Float32)
                    .alias("emt_desviacion_headway_seg"),
                    pl.when(pl.col("emt_headway_teorico_seg") > 0)
                    .then((pl.col("emt_intervalo_entre_buses_seg") / pl.col("emt_headway_teorico_seg")).round(3))
                    .otherwise(None)
                    .cast(pl.Float32)
                    .alias("emt_ratio_regularidad"),
                    (pl.col("emt_velocidad_aprox_kmh") - pl.col("_vel_teorica_gtfs_kmh"))
                    .round(2)
                    .cast(pl.Float32)
                    .alias("emt_deficit_velocidad_kmh"),
                ]
            )
            .drop("_vel_teorica_gtfs_kmh")
        )

    df_limpio = df_limpio.drop(["_dt_utc", "_dt_madrid", "_hora_entera", "_tipo_jornada"])
    return df_limpio, df_cuarentena
