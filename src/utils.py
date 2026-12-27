"""
Módulo de Funciones Auxiliares y Utilidades Matemáticas del Proyecto.
Centraliza algoritmos genéricos reutilizables en múltiples fases del pipeline.
"""

import base64
import csv
import gzip
import hashlib
import io
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import requests
from huggingface_hub import HfApi

from src.config import (
    DIR_PROCESSED,
    HF_DATASET_ID_DEFECTO,
    RUTA_PARADAS_WORKER_TS,
    TABLAS_GTFS_OPERATIVAS,
    URL_GTFS_OFICIAL_EMT,
)

ZONA_MADRID = ZoneInfo("Europe/Madrid")
HEADERS_HTTP_PROYECTO = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "ProyectoPuntualidadEMT/1.0"
    ),
    "Accept": "application/json",
}


def formatear_hora_madrid(ts_iso: str | None) -> str:
    """Convierte un timestamp ISO UTC a hora local de Madrid legible."""
    if not ts_iso:
        return "Sin datos"
    try:
        dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        return dt.astimezone(ZONA_MADRID).strftime("%d/%m/%Y %H:%M:%S")
    except ValueError:
        return ts_iso


def extraer_contexto_madrid(ts_iso: str | None = None) -> tuple[str, int]:
    """Devuelve (tipo_dia GTFS, hora 0-23) en horario local de Madrid."""
    try:
        dt = (
            datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
            if ts_iso
            else datetime.now(ZONA_MADRID)
        ).astimezone(ZONA_MADRID)
    except ValueError:
        dt = datetime.now(ZONA_MADRID)
    dia_sem = dt.weekday()
    tipo_dia = "SA" if dia_sem == 5 else ("FE" if dia_sem == 6 else "LA")
    return tipo_dia, dt.hour


def sanear_xml_madrid(contenido_bytes: bytes) -> str:
    """Decodifica el XML municipal y sanea caracteres de control o '&' sueltos."""
    try:
        texto = contenido_bytes.decode("utf-8")
    except UnicodeDecodeError:
        texto = contenido_bytes.decode("latin-1", errors="replace")

    texto = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", texto)
    texto = re.sub(
        r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)",
        "&amp;",
        texto,
    )
    return texto


def punto_en_poligono(x, y, poligono):
    """
    Algoritmo matemático nativo de Ray-Casting para determinar si un punto (x, y)
    se encuentra dentro de un polígono irregular de N vértices.
    Evita la importación de librerías gráficas pesadas en entornos de producción.
    """
    dentro = False
    n = len(poligono)
    if n == 0:
        return dentro
    p1x, p1y = poligono[0]
    for i in range(n + 1):
        p2x, p2y = poligono[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xints:
                        dentro = not dentro
        p1x, p1y = p2x, p2y
    return dentro

def clasificar_regimen_horario(codigo_corto):
    """
    Segmenta las líneas de la EMT de Madrid en tres regímenes de operación
    basándose en las convenciones nomencláteras del estándar comercial GTFS.
    """
    codigo_str = str(codigo_corto).strip().upper()
    if codigo_str.startswith('N'):
        return 'Servicio Nocturno (Búho)'
    elif codigo_str == '203' or 'AEROPUERTO' in codigo_str:
        return 'Servicio 24 Horas'
    else:
        return 'Servicio Diurno Regular'

def extraer_calle_principal(nombre_parada):
    """
    Aísla la arteria vial principal del literal comercial de la parada de la EMT
    mediante expresiones regulares (Regex), eliminando cruces secundarios y portales.
    """
    txt = str(nombre_parada).strip()
    partes = re.split(r'\s*-\s*|\s+AND\s+|\s+Y\s+', txt, maxsplit=1)
    calle = partes[0].strip()
    calle = re.sub(r'\s*\d+$', '', calle).strip()
    return calle


def categorizar_tramos(total_marquesinas):
    """
    Segmenta las arterias viales de Madrid en tramos discretos según
    la densidad y frecuencia de marquesinas que soportan.
    """
    if total_marquesinas <= 3:
        return 'Capilaridad Local\n(1-3 paradas)'
    elif total_marquesinas <= 10:
        return 'Ejes Secundarios\n(4-10 paradas)'
    else:
        return 'Grandes Arterias\n(>10 paradas)'

def calcular_distancia_haversine(lat1, lon1, lat2, lon2):
    """
    Calcula la distancia en línea recta en metros entre dos puntos geográficos
    utilizando la fórmula del Haversine, optimizada para matrices de NumPy.
    """
    R = 6371000.0  # Radio medio de la Tierra en metros
    rad_lat1, rad_lon1 = np.radians(lat1), np.radians(lon1)
    rad_lat2, rad_lon2 = np.radians(lat2), np.radians(lon2)
    dlat, dlon = rad_lat2 - rad_lat1, rad_lon2 - rad_lon1
    a = np.sin(dlat/2.0)**2 + np.cos(rad_lat1) * np.cos(rad_lat2) * np.sin(dlon/2.0)**2
    return R * (2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a)))

def clasificar_extension(km):
    """
    Clasifica los trayectos comerciales de la EMT según su extensión kilométrica total.
    """
    if km <= 5.0:
        return 'Líneas Cortas / Barrio\n(0-5 km)'
    elif km <= 15.0:
        return 'Líneas Medias / Regulares\n(5-15 km)'
    else:
        return 'Largo Recorrido\n(>15 km)'

def clasificar_territorio_avanzado(ratio):
    """
    Determina el nivel de complejidad vial y fricción urbana de un trayecto
    combinando su índice de tortuosidad y la densidad de su muestreo geométrico.
    """
    if ratio == 1.0:
        return 'Interior Puro\n(Centro)'
    elif ratio == 0.0:
        return 'Exterior Puro\n(Periferia)'
    elif ratio <= 0.30:
        return 'Transversal\nPeriférica (0-30%)'
    elif ratio <= 0.60:
        return 'Transversal\nEquilibrada (30-60%)'
    else:
        return 'Transversal\nInvasiva (>60%)'

def firmar_grafico_emt(fig) -> None:
    """Añade la atribución oficial exigida por MobilityLabs EMT al pie de la figura."""
    fig.text(
        0.99,
        0.005,
        "Fuente: Powered by EMT de Madrid (http://emtmadrid.es) | Ayuntamiento de Madrid | AEMET",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#555555",
        style="italic",
    )

def validar_esquema_realtime(
    df: pd.DataFrame,
    columnas_obligatorias: list[str],
    nombre_tabla: str = "realtime",
) -> None:
    """
    Valida que el DataFrame contenga todas las columnas mínimas exigidas,
    no esté completamente vacío en sus claves y tenga timestamps no nulos.
    Lanza ValueError si detecta una ruptura de esquema en origen.
    """
    if df.empty:
        raise ValueError(f"[Esquema {nombre_tabla}] El DataFrame está vacío.")

    faltantes = [col for col in columnas_obligatorias if col not in df.columns]
    if faltantes:
        raise ValueError(
            f"[Esquema {nombre_tabla}] Faltan columnas obligatorias: {faltantes}. "
            f"Columnas recibidas: {list(df.columns)}"
        )

    if "timestamp_captura_utc" in df.columns and df["timestamp_captura_utc"].isna().all():
        raise ValueError(
            f"[Esquema {nombre_tabla}] Todos los timestamps de captura son nulos."
        )


def ejecutar_con_reintentos(
    funcion,
    *args,
    intentos: int = 3,
    espera_base_seg: float = 2.0,
    descripcion: str = "operación remota",
    **kwargs,
):
    """
    Ejecuta una función de red/API con reintentos y backoff exponencial
    (2s, 4s, 8s...) ante fallos transitorios de conexión o HTTP 5xx.
    """
    ultimo_error: Exception | None = None
    for intento in range(1, intentos + 1):
        try:
            return funcion(*args, **kwargs)
        except Exception as exc:
            ultimo_error = exc
            if intento == intentos:
                break
            pausa = espera_base_seg * (2 ** (intento - 1))
            logging.warning(
                f"[Reintento {intento}/{intentos}] Fallo en {descripcion} ({exc}). "
                f"Reintentando en {pausa:.1f}s..."
            )
            time.sleep(pausa)
    raise RuntimeError(
        f"Error definitivo tras {intentos} intentos en {descripcion}: {ultimo_error}"
    ) from ultimo_error

def anexar_parquet_deduplicado(df_nuevo: pd.DataFrame, ruta_parquet: Path, cols_dedup: list[str]) -> int:
    """
    Anexa filas nuevas a un fichero Parquet evitando duplicados, optimiza
    enteros a 32 bits y guarda con compresión ZSTD (nivel 3).
    """
    ruta_parquet.parent.mkdir(parents=True, exist_ok=True)
    if ruta_parquet.exists():
        df_existente = pd.read_parquet(ruta_parquet)
        df_total = pd.concat([df_existente, df_nuevo], ignore_index=True)
    else:
        df_total = df_nuevo.copy()

    df_total = df_total.drop_duplicates(subset=cols_dedup, keep="last").reset_index(drop=True)

    # Compactación segura de enteros a 32 bits sin alterar precisión decimal
    for col in df_total.select_dtypes(include=["int64"]).columns:
        if df_total[col].min() >= -2_147_483_648 and df_total[col].max() <= 2_147_483_647:
            df_total[col] = df_total[col].astype("int32")

    df_total.to_parquet(
        ruta_parquet,
        index=False,
        compression="zstd",
        compression_level=3,
    )
    return len(df_total)

def parsear_xml_trafico_gzip(xml_gzip_b64: str, ts_captura_utc: str) -> pd.DataFrame:
    """Descomprime un boletín XML GZIP de D1 y devuelve los sensores operativos saneados."""
    if not xml_gzip_b64:
        return pd.DataFrame()
    try:
        comprimido = base64.b64decode(xml_gzip_b64)
        xml_limpio = sanear_xml_madrid(gzip.decompress(comprimido))
        raiz = ET.fromstring(xml_limpio)
    except (ValueError, OSError, ET.ParseError) as exc:
        logging.warning("Boletín XML de tráfico inválido o corrupto: %s", exc)
        return pd.DataFrame()

    fecha_hora_el = raiz.find("fecha_hora")
    fecha_boletin = fecha_hora_el.text.strip() if fecha_hora_el is not None and fecha_hora_el.text else ""

    registros = list()
    for pm in raiz.findall("pm"):
        error_sensor = (pm.findtext("error") or "").strip()
        if error_sensor != "N":
            continue
        registros.append({
            "timestamp_captura_utc": ts_captura_utc,
            "fecha_hora_boletin": fecha_boletin,
            "idelem": (pm.findtext("idelem") or "").strip(),
            "descripcion": (pm.findtext("descripcion") or "").strip(),
            "tipo_elem": (pm.findtext("tipo_elem") or "").strip(),
            "intensidad": pd.to_numeric(pm.findtext("intensidad"), errors="coerce"),
            "ocupacion": pd.to_numeric(pm.findtext("ocupacion"), errors="coerce"),
            "carga": pd.to_numeric(pm.findtext("carga"), errors="coerce"),
            "nivelServicio": pd.to_numeric(pm.findtext("nivelServicio"), errors="coerce"),
            "velocidad": pd.to_numeric(pm.findtext("velocidad"), errors="coerce"),
            "st_x": pd.to_numeric((pm.findtext("st_x") or "").replace(",", "."), errors="coerce"),
            "st_y": pd.to_numeric((pm.findtext("st_y") or "").replace(",", "."), errors="coerce"),
        })
    df_res = pd.DataFrame(registros)
    if df_res.empty:
        return df_res
    for col in ("intensidad", "ocupacion", "carga", "nivelServicio", "velocidad"):
        df_res.loc[df_res[col] < 0, col] = np.nan
    for col_pct in ("ocupacion", "carga"):
        df_res.loc[df_res[col_pct] > 100, col_pct] = np.nan
    return df_res

def descargar_zip_gtfs_oficial(
    timeout: int = 90, reintentos: int = 3
) -> bytes:
    """Descarga gtfs_emt.zip desde CKAN EMT Madrid con reintentos ante fallos de red."""
    ultimo_error: Exception | None = None
    for intento in range(1, max(reintentos, 1) + 1):
        try:
            resp_zip = requests.get(
                URL_GTFS_OFICIAL_EMT,
                headers={"User-Agent": HEADERS_HTTP_PROYECTO["User-Agent"]},
                timeout=timeout,
            )
            resp_zip.raise_for_status()
            if not zipfile.is_zipfile(io.BytesIO(resp_zip.content)):
                raise ValueError(
                    "El archivo descargado desde datos.emtmadrid.es no es un ZIP válido."
                )
            return resp_zip.content
        except (requests.RequestException, ValueError) as exc:
            ultimo_error = exc
            if intento < reintentos:
                espera = 2 * intento
                logging.warning(
                    "Reintento %d/%d descargando GTFS en %ds (%s).",
                    intento,
                    reintentos,
                    espera,
                    exc,
                )
                time.sleep(espera)
    raise RuntimeError(
        f"No se pudo descargar gtfs_emt.zip tras {reintentos} intentos: {ultimo_error}"
    )


def calcular_hashes_operativos_zip(zip_bytes: bytes) -> dict[str, str]:
    """Calcula el SHA-256 de las 8 tablas operativas del paquete GTFS (excluye agency y feed_info)."""
    hashes = dict()
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for nombre in sorted(zf.namelist()):
            nombre_limpio = Path(nombre).name
            if nombre_limpio in TABLAS_GTFS_OPERATIVAS:
                hashes[nombre_limpio] = hashlib.sha256(zf.read(nombre)).hexdigest()
    return hashes


def obtener_cliente_hf() -> tuple[HfApi, str]:
    """Inicializa el cliente oficial de Hugging Face y valida credenciales desde variables de entorno."""
    hf_token = os.getenv("HF_TOKEN", "").strip()
    dataset_id = os.getenv("HF_DATASET_ID", HF_DATASET_ID_DEFECTO).strip() or HF_DATASET_ID_DEFECTO
    if not hf_token:
        raise ValueError("Falta HF_TOKEN en las variables de entorno o archivo .env")
    return HfApi(token=hf_token), dataset_id


def _leer_csv_desde_zip(zf: zipfile.ZipFile, nombre_archivo: str) -> list[dict[str, str]]:
    """Lee un archivo .txt dentro de un ZIP GTFS buscando coincidencia por nombre."""
    objetivo = next(
        (n for n in zf.namelist() if Path(n).name == nombre_archivo),
        None,
    )
    if not objetivo:
        return []
    with zf.open(objetivo, "r") as fh:
        lector = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig"))
        return list(lector)


def _hora_gtfs_a_segundos(valor: str | None) -> int | None:
    """Convierte una hora GTFS HH:MM:SS a segundos o None si es inválida."""
    if not valor:
        return None
    partes = valor.strip().split(":")
    if len(partes) != 3:
        return None
    try:
        return int(partes[0]) * 3600 + int(partes[1]) * 60 + int(partes[2])
    except ValueError:
        return None


def comparar_zips_gtfs(
    zip_anterior_bytes: bytes | None, zip_nuevo_bytes: bytes
) -> dict[str, object]:
    """Compara dos paquetes ZIP GTFS y resume altas, bajas y variaciones clave."""
    def _extraer_metricas(raw: bytes) -> dict[str, object]:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            stops = {
                (r.get("stop_id") or "").strip()
                for r in _leer_csv_desde_zip(zf, "stops.txt")
                if (r.get("stop_id") or "").strip()
            }
            routes = {
                (r.get("route_short_name") or r.get("route_id") or "").strip()
                for r in _leer_csv_desde_zip(zf, "routes.txt")
                if (r.get("route_short_name") or r.get("route_id") or "").strip()
            }
            trips = _leer_csv_desde_zip(zf, "trips.txt")
            freqs = _leer_csv_desde_zip(zf, "frequencies.txt")
            return {
                "stops": stops,
                "routes": routes,
                "n_trips": len(trips),
                "n_freqs": len(freqs),
            }

    nuevo = _extraer_metricas(zip_nuevo_bytes)
    if not zip_anterior_bytes:
        return {
            "total_paradas": len(nuevo["stops"]),
            "total_lineas": len(nuevo["routes"]),
            "total_viajes": nuevo["n_trips"],
            "paradas_altas": 0,
            "paradas_bajas": 0,
            "lineas_altas": 0,
            "lineas_bajas": 0,
            "viajes_delta": 0,
            "frecuencias_delta": 0,
        }

    prev = _extraer_metricas(zip_anterior_bytes)
    altas_p = sorted(nuevo["stops"] - prev["stops"])
    bajas_p = sorted(prev["stops"] - nuevo["stops"])
    altas_l = sorted(nuevo["routes"] - prev["routes"])
    bajas_l = sorted(prev["routes"] - nuevo["routes"])

    return {
        "total_paradas": len(nuevo["stops"]),
        "total_lineas": len(nuevo["routes"]),
        "total_viajes": nuevo["n_trips"],
        "paradas_altas": len(altas_p),
        "paradas_bajas": len(bajas_p),
        "lineas_altas": len(altas_l),
        "lineas_bajas": len(bajas_l),
        "viajes_delta": int(nuevo["n_trips"]) - int(prev["n_trips"]),
        "frecuencias_delta": int(nuevo["n_freqs"]) - int(prev["n_freqs"]),
        "ejemplos_paradas_altas": altas_p[:8],
        "ejemplos_paradas_bajas": bajas_p[:8],
        "ejemplos_lineas_altas": altas_l[:8],
        "ejemplos_lineas_bajas": bajas_l[:8],
    }


def auditar_cuarentenas_gtfs_zip(
    zip_bytes: bytes,
) -> dict[str, dict[str, object]]:
    """Audita integridad referencial y física del ZIP GTFS devolviendo cuarentenas y motivo."""
    incidencias: dict[str, dict[str, object]] = {}
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        routes_rows = _leer_csv_desde_zip(zf, "routes.txt")
        stops_rows = _leer_csv_desde_zip(zf, "stops.txt")
        cal_rows = _leer_csv_desde_zip(zf, "calendar.txt")
        cal_dates_rows = _leer_csv_desde_zip(zf, "calendar_dates.txt")
        trips_rows = _leer_csv_desde_zip(zf, "trips.txt")
        freq_rows = _leer_csv_desde_zip(zf, "frequencies.txt")

    route_ids = {
        (r.get("route_id") or "").strip()
        for r in routes_rows
        if (r.get("route_id") or "").strip()
    }
    service_ids = {
        (r.get("service_id") or "").strip()
        for r in cal_rows + cal_dates_rows
        if (r.get("service_id") or "").strip()
    }
    trip_ids_validos: set[str] = set()

    stops_invalidas = 0
    for r in stops_rows:
        try:
            lat = float(r.get("stop_lat", ""))
            lon = float(r.get("stop_lon", ""))
            if not (40.1 <= lat <= 40.8 and -4.2 <= lon <= -3.2):
                stops_invalidas += 1
        except ValueError:
            stops_invalidas += 1
    if stops_invalidas > 0:
        incidencias["stops.txt"] = {
            "cantidad": stops_invalidas,
            "motivo": "Coordenadas vacías o fuera del ámbito geográfico de Madrid",
        }

    trips_huerfanos = 0
    for r in trips_rows:
        tid = (r.get("trip_id") or "").strip()
        rid = (r.get("route_id") or "").strip()
        sid = (r.get("service_id") or "").strip()
        if not tid or rid not in route_ids or sid not in service_ids:
            trips_huerfanos += 1
        else:
            trip_ids_validos.add(tid)
    if trips_huerfanos > 0:
        incidencias["trips.txt"] = {
            "cantidad": trips_huerfanos,
            "motivo": "Viajes huérfanos sin route_id o service_id válido",
        }

    freq_huerfanas = 0
    freq_invertidas = 0
    for r in freq_rows:
        tid = (r.get("trip_id") or "").strip()
        ini = _hora_gtfs_a_segundos(r.get("start_time"))
        fin = _hora_gtfs_a_segundos(r.get("end_time"))
        try:
            headway = float(r.get("headway_secs", "0"))
        except ValueError:
            headway = 0.0
        if tid not in trip_ids_validos:
            freq_huerfanas += 1
        elif ini is None or fin is None or ini >= fin or headway <= 0:
            freq_invertidas += 1

    if freq_huerfanas + freq_invertidas > 0:
        motivos = []
        if freq_huerfanas > 0:
            motivos.append(f"{freq_huerfanas} huérfanas sin trip_id válido")
        if freq_invertidas > 0:
            motivos.append(f"{freq_invertidas} con franja invertida o headway <= 0")
        incidencias["frequencies.txt"] = {
            "cantidad": freq_huerfanas + freq_invertidas,
            "motivo": "; ".join(motivos),
        }

    return incidencias


def calcular_indice_friccion(ocupacion: np.ndarray | float, carga: np.ndarray | float, intensidad: np.ndarray | float) -> np.ndarray | float:
    """Calcula el índice de fricción vial penalizando la alta ocupación/carga con baja intensidad."""
    intensidad_segura = np.maximum(intensidad, 1.0)
    return (ocupacion * carga) / intensidad_segura


def calcular_regimen_trafico(carga: np.ndarray | float, intensidad: np.ndarray | float) -> np.ndarray | str:
    """Segmenta el régimen de tráfico en función de la saturación (carga) y el flujo (intensidad)."""
    return np.select(
        [
            (carga >= 70.0) & (intensidad < 200.0),
            (carga >= 40.0) & (intensidad >= 200.0),
            (carga < 40.0) & (intensidad >= 200.0),
        ],
        [
            "Colapso_Estatico",
            "Saturado_Con_Movimiento",
            "Fluido",
        ],
        default="Libre",
    )

def construir_lista_paradas_estratificada(
    ruta_stops: Path | None = None,
    df_stops: pd.DataFrame | None = None,
) -> list[str]:
    """
    Construye una secuencia intercalada 50 % interior M-30 / 50 % periferia
    a partir de stops_limpio.csv o de un DataFrame de paradas ya cargado.
    """
    if df_stops is None:
        ruta_csv = ruta_stops or (DIR_PROCESSED / "stops_limpio.csv")
        if not ruta_csv.exists():
            raise FileNotFoundError(
                f"No existe {ruta_csv}. Ejecuta primero scripts/pipeline_limpieza.py."
            )
        df_stops = pd.read_csv(ruta_csv, dtype={"stop_id": str})
    else:
        df_stops = df_stops.copy()
        df_stops["stop_id"] = df_stops["stop_id"].astype(str)

    if "en_alta_densidad_real" not in df_stops.columns:
        df_stops["en_alta_densidad_real"] = False

    df_stops = df_stops.sort_values("stop_id").reset_index(drop=True)
    m30 = df_stops.loc[df_stops["en_alta_densidad_real"].fillna(False), "stop_id"].tolist()
    periferia = df_stops.loc[~df_stops["en_alta_densidad_real"].fillna(False), "stop_id"].tolist()

    secuencia: list[str] = list()
    max_len = max(len(m30), len(periferia))
    for i in range(max_len):
        if i < len(m30):
            secuencia.append(m30[i])
        if i < len(periferia):
            secuencia.append(periferia[i])
    return secuencia


def exportar_paradas_worker_ts(
    ruta_stops: Path | None = None,
    df_stops: pd.DataFrame | None = None,
    ruta_salida_ts: Path | None = None,
) -> int:
    """
    Regenera el archivo TypeScript `cloudflare_worker/src/paradas.ts` aplicando
    la estratificación M-30 / Periferia y devuelve el total de paradas exportadas.
    """
    ruta_destino = ruta_salida_ts or RUTA_PARADAS_WORKER_TS
    secuencia = construir_lista_paradas_estratificada(ruta_stops=ruta_stops, df_stops=df_stops)

    lineas = [
        "// Archivo autogenerado automáticamente desde src/utils.py (estratificación M-30 / Periferia)",
        f"// Total de paradas vigentes en catálogo GTFS: {len(secuencia)}",
        "export const PARADAS_ESTRATIFICADAS: string[] = [",
    ]
    for stop_id in secuencia:
        lineas.append(f'  "{stop_id}",')
    lineas.append("];\n")

    ruta_destino.parent.mkdir(parents=True, exist_ok=True)
    ruta_destino.write_text("\n".join(lineas), encoding="utf-8")
    logging.info(f"[GTFS] {ruta_destino} actualizado con {len(secuencia)} paradas estratificadas.")
    return len(secuencia)

def detectar_huecos_temporales(
    df: pd.DataFrame,
    umbral_min: float,
    col_ts: str = "timestamp_captura_utc",
) -> pd.DataFrame:
    """Detecta saltos entre timestamps únicos consecutivos mayores que `umbral_min`."""
    if col_ts not in df.columns:
        raise ValueError(f"La columna '{col_ts}' no existe en el DataFrame.")
    if umbral_min <= 0:
        raise ValueError("umbral_min debe ser mayor que 0.")

    columnas = ["inicio_utc", "fin_utc", "duracion_min"]
    serie = (
        pd.to_datetime(df[col_ts], utc=True, errors="coerce")
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if len(serie) < 2:
        return pd.DataFrame(columns=columnas)

    inicio = serie.iloc[:-1].reset_index(drop=True)
    fin = serie.iloc[1:].reset_index(drop=True)
    diff_min = (fin - inicio).dt.total_seconds() / 60.0
    mask = diff_min > umbral_min

    return pd.DataFrame(
        {
            "inicio_utc": inicio[mask],
            "fin_utc": fin[mask],
            "duracion_min": diff_min[mask].round(2).astype(float),
        }
    ).reset_index(drop=True)


def enviar_notificacion_telegram(
    mensaje: str,
    bot_token: str | None = None,
    chat_id: str | None = None,
) -> bool:
    """Envía una notificación en Markdown vía Telegram Bot API si existen credenciales."""
    token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    destino = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    if not token or not destino:
        logging.debug("[TELEGRAM] Credenciales no configuradas; notificación omitida.")
        return False

    dominio = "api.telegram.org"
    url = f"https://{dominio}/bot{token}/sendMessage"
    payload = {
        "chat_id": destino,
        "text": mensaje,
        "parse_mode": "Markdown",
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()
    return True


def calcular_entorno_idw_paradas(
    df_paradas: pd.DataFrame,
    df_sensores_estado: pd.DataFrame,
    radio_m: float = 500.0,
) -> pd.DataFrame:
    """
    Proyecta los 8 predictores espaciales IDW de entorno vial sobre el catálogo de paradas EMT
    mediante vecindad geodésica (cKDTree) en un radio operativo `radio_m`.
    """

    resultado = df_paradas.copy()
    n_paradas = len(resultado)

    n_sensores = np.zeros(n_paradas, dtype=np.int16)
    dist_cercano = np.full(n_paradas, np.nan, dtype=np.float32)
    carga_ent = np.full(n_paradas, np.nan, dtype=np.float32)
    ocup_ent = np.full(n_paradas, np.nan, dtype=np.float32)
    int_ent = np.full(n_paradas, np.nan, dtype=np.float32)
    fric_ent = np.full(n_paradas, np.nan, dtype=np.float32)
    ns_max = np.full(n_paradas, -1, dtype=np.int8)

    sensores_validos = df_sensores_estado.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if not sensores_validos.empty and n_paradas > 0:
        lat_ref_rad = np.deg2rad(40.4168)
        m_por_deg_lat = 111_132.0
        m_por_deg_lon = 111_320.0 * np.cos(lat_ref_rad)

        coords_s = np.column_stack(
            [
                sensores_validos["lat"].to_numpy(dtype=np.float64) * m_por_deg_lat,
                sensores_validos["lon"].to_numpy(dtype=np.float64) * m_por_deg_lon,
            ]
        )
        coords_p = np.column_stack(
            [
                resultado["stop_lat"].to_numpy(dtype=np.float64) * m_por_deg_lat,
                resultado["stop_lon"].to_numpy(dtype=np.float64) * m_por_deg_lon,
            ]
        )
        from scipy.spatial import cKDTree
        arbol = cKDTree(coords_s)
        d_min, _ = arbol.query(coords_p, k=1)
        dist_cercano = d_min.astype(np.float32)
        vecinos = arbol.query_ball_point(coords_p, r=radio_m)

        arr_c = sensores_validos["carga"].to_numpy(dtype=np.float64)
        arr_o = sensores_validos["ocupacion"].to_numpy(dtype=np.float64)
        arr_i = sensores_validos["intensidad"].to_numpy(dtype=np.float64)
        arr_f = sensores_validos["trafico_indice_friccion"].to_numpy(dtype=np.float64)
        arr_ns = (
            sensores_validos["nivel_servicio"].fillna(0).to_numpy(dtype=np.int8)
            if "nivel_servicio" in sensores_validos.columns
            else np.zeros(len(sensores_validos), dtype=np.int8)
        )

        for i, idxs in enumerate(vecinos):
            n_sensores[i] = len(idxs)
            if not idxs:
                continue
            idx_arr = np.asarray(idxs, dtype=np.int32)
            d = np.linalg.norm(coords_s[idx_arr] - coords_p[i], axis=1)
            w = 1.0 / np.maximum(d, 10.0) ** 2

            val_c = arr_c[idx_arr]
            mask_c = ~np.isnan(val_c)
            if mask_c.any():
                w_c = w[mask_c] / w[mask_c].sum()
                carga_ent[i] = float(np.sum(val_c[mask_c] * w_c))
                ocup_ent[i] = float(np.nanmean(arr_o[idx_arr]))
                int_ent[i] = float(np.nanmean(arr_i[idx_arr]))
                fric_ent[i] = float(np.nanmean(arr_f[idx_arr]))
            ns_max[i] = int(np.max(arr_ns[idx_arr]))

    resultado["trafico_n_sensores_radio"] = n_sensores
    resultado["trafico_dist_sensor_cercano_m"] = dist_cercano
    resultado["trafico_carga_entorno"] = carga_ent
    resultado["trafico_ocupacion_entorno"] = ocup_ent
    resultado["trafico_intensidad_entorno"] = int_ent
    resultado["trafico_friccion_entorno"] = fric_ent
    resultado["trafico_nivel_servicio_max"] = ns_max
    resultado["trafico_presion_entorno"] = (
        resultado["trafico_carga_entorno"]
        * (1.0 + np.log1p(np.maximum(resultado["trafico_friccion_entorno"], 0.0)))
    ).astype(np.float32)

    return resultado


def acoplar_trafico_idw_temporal(
    df_emt: pl.DataFrame,
    df_maestro: pl.DataFrame,
    df_trafico: pl.DataFrame,
    radio_m: float = 500.0,
    tolerancia: str = "15m",
) -> pl.DataFrame:
    """
    Calcula la matriz estática de pesos IDW (<= 500 m) entre paradas EMT y sensores viales,
    agrega cada boletín de tráfico únicamente sobre los (stop_id, ts_trafico_utc) necesarios
    para la ventana backward y acopla mediante join_asof sin fuga temporal.
    """
    from scipy.spatial import cKDTree
    df_paradas = (
        df_maestro.select(["stop_id", "stop_lat", "stop_lon"])
        .unique(subset=["stop_id"])
        .filter(
            pl.col("stop_id").is_in(df_emt["stop_id"].unique().implode())
            & pl.col("stop_lat").is_not_null()
            & pl.col("stop_lon").is_not_null()
        )
        .to_pandas()
    )
    df_sensores = (
        df_trafico.filter(pl.col("lat").is_not_null() & pl.col("lon").is_not_null())
        .select(["idelem", "lat", "lon"])
        .unique(subset=["idelem"])
        .to_pandas()
    )

    lat_ref_rad = np.deg2rad(40.4168)
    m_por_deg_lat = 111_132.0
    m_por_deg_lon = 111_320.0 * np.cos(lat_ref_rad)

    coords_paradas = np.column_stack(
        [df_paradas["stop_lat"].to_numpy() * m_por_deg_lat, df_paradas["stop_lon"].to_numpy() * m_por_deg_lon]
    )
    coords_sensores = np.column_stack(
        [df_sensores["lat"].to_numpy() * m_por_deg_lat, df_sensores["lon"].to_numpy() * m_por_deg_lon]
    )

    arbol = cKDTree(coords_sensores)
    dist_min_m, _ = arbol.query(coords_paradas, k=1)
    vecinos = arbol.query_ball_point(coords_paradas, r=radio_m)

    pares_stop = []
    pares_idelem = []
    pares_peso = []
    stop_ids_arr = df_paradas["stop_id"].to_numpy()
    idelems_arr = df_sensores["idelem"].to_numpy()

    for i, idxs in enumerate(vecinos):
        if not idxs:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int32)
        d = np.linalg.norm(coords_sensores[idx_arr] - coords_paradas[i], axis=1)
        w = 1.0 / (np.maximum(d, 10.0) ** 2)
        pares_stop.extend([stop_ids_arr[i]] * len(idx_arr))
        pares_idelem.extend(idelems_arr[idx_arr].tolist())
        pares_peso.extend(w.tolist())

    df_estatico_paradas = pl.DataFrame(
        {
            "stop_id": pl.Series(df_paradas["stop_id"].tolist(), dtype=pl.String),
            "trafico_n_sensores_radio": pl.Series([len(v) for v in vecinos], dtype=pl.Int16),
            "trafico_dist_sensor_cercano_m": pl.Series(dist_min_m.astype(np.float32), dtype=pl.Float32),
        }
    )

    df_pesos = pl.DataFrame(
        {
            "stop_id": pl.Series(pares_stop, dtype=pl.String),
            "idelem": pl.Series(pares_idelem, dtype=df_trafico["idelem"].dtype),
            "peso_idw": pl.Series(pares_peso, dtype=pl.Float64),
        }
    )

    # Pre-filtrar los pares activos (stop_id, ts_trafico_utc) presentes en la ventana backward de df_emt
    # para evitar multiplicar 35M lecturas por todas las paradas no consultadas en cada minuto
    df_slots_emt = (
        df_emt.select(["stop_id", "ts_emt_utc"])
        .with_columns(pl.col("ts_emt_utc").dt.truncate("5m").alias("ts_base"))
        .select(
            [
                pl.col("stop_id"),
                pl.concat_list(
                    [
                        pl.col("ts_base"),
                        pl.col("ts_base") - pl.duration(minutes=5),
                        pl.col("ts_base") - pl.duration(minutes=10),
                        pl.col("ts_base") - pl.duration(minutes=15),
                    ]
                ).alias("ts_trafico_utc"),
            ]
        )
        .explode("ts_trafico_utc")
        .unique()
    )

    df_pares_activos = df_slots_emt.join(df_pesos, on="stop_id", how="inner")

    df_trafico_ts = (
        df_trafico.filter(pl.col("idelem").is_in(df_pesos["idelem"].unique().implode()))
        .with_columns(
            pl.col("timestamp_captura_utc")
            .str.replace(r"Z$", "+00:00")
            .str.to_datetime(time_unit="us", time_zone="UTC")
            .dt.truncate("5m")
            .alias("ts_trafico_utc")
        )
        .select(
            [
                "ts_trafico_utc",
                "idelem",
                "carga",
                "ocupacion",
                "intensidad",
                "trafico_indice_friccion",
                "nivel_servicio",
            ]
        )
        .unique(subset=["ts_trafico_utc", "idelem"], keep="last")
    )

    df_trafico_parada = (
        df_pares_activos.join(df_trafico_ts, on=["ts_trafico_utc", "idelem"], how="inner")
        .with_columns(
            pl.when(pl.col("carga").is_not_null())
            .then(pl.col("peso_idw"))
            .otherwise(0.0)
            .alias("_w_carga")
        )
        .group_by(["stop_id", "ts_trafico_utc"])
        .agg(
            [
                pl.when(pl.col("_w_carga").sum() > 0)
                .then((pl.col("carga") * pl.col("_w_carga")).sum() / pl.col("_w_carga").sum())
                .otherwise(None)
                .cast(pl.Float32)
                .alias("trafico_carga_entorno"),
                pl.col("ocupacion").mean().cast(pl.Float32).alias("trafico_ocupacion_entorno"),
                pl.col("intensidad").mean().cast(pl.Float32).alias("trafico_intensidad_entorno"),
                pl.col("trafico_indice_friccion").mean().cast(pl.Float32).alias("trafico_friccion_entorno"),
                pl.col("nivel_servicio").max().fill_null(0).cast(pl.Int8).alias("trafico_nivel_servicio_max"),
            ]
        )
        .with_columns(
            (
                pl.col("trafico_carga_entorno")
                * (1.0 + pl.col("trafico_friccion_entorno").clip(lower_bound=0.0).log1p())
            )
            .cast(pl.Float32)
            .alias("trafico_presion_entorno")
        )
        .sort(["stop_id", "ts_trafico_utc"])
    )

    df_emt_ord = df_emt.sort(["stop_id", "ts_emt_utc"])
    df_con_trafico = df_emt_ord.join_asof(
    df_trafico_parada,
    left_on="ts_emt_utc",
    right_on="ts_trafico_utc",
    by="stop_id",
    strategy="backward",
    tolerance=tolerancia,
    check_sortedness=False,
)

    return df_con_trafico.join(df_estatico_paradas, on="stop_id", how="left")


def acoplar_meteorologia_temporal(
    df_emt: pl.DataFrame,
    df_meteo: pl.DataFrame,
    tolerancia: str = "60m",
) -> pl.DataFrame:
    """
    Acopla la serie meteorológica saneada (Madrid-Retiro) sobre las llegadas EMT
    mediante join_asof hacia atrás (strategy='backward', tolerancia 60 min) sin fuga temporal.
    """
    cols_meteo = [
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
            "meteo_es_lluvia",
            "meteo_regimen_lluvia",
            "meteo_precip_acum_1h_mm",
            "meteo_delta_temp_1h",
            "meteo_regimen_termico",
            "meteo_baja_visibilidad",
            "meteo_alerta_viento",
            "meteo_calzada_mojada",
            "meteo_indice_adversidad",
        )
        if c in df_meteo.columns
    ]

    df_meteo_ord = (
        df_meteo.with_columns(
            pl.col("timestamp_captura_utc")
            .str.replace(r"Z$", "+00:00")
            .str.to_datetime(time_unit="us", time_zone="UTC")
            .alias("ts_meteo_utc")
        )
        .select(["ts_meteo_utc", *cols_meteo])
        .unique(subset=["ts_meteo_utc"], keep="last")
        .sort("ts_meteo_utc")
    )

    return df_emt.sort("ts_emt_utc").join_asof(
        df_meteo_ord,
        left_on="ts_emt_utc",
        right_on="ts_meteo_utc",
        strategy="backward",
        tolerance=tolerancia,
    )


def asignar_particion_temporal(
    df: pl.DataFrame,
    col_ts: str = "ts_emt_utc",
    ratio_train: float = 0.75,
    ratio_val: float = 0.10,
    fecha_corte_test: str | None = None,
) -> pl.DataFrame:
    """
    Asigna la partición cronológica estricta ('train', 'val', 'test') por días naturales
    completos en horario oficial de Madrid (Europe/Madrid) para evitar fuga temporal
    por autocorrelación entre minutos consecutivos.

    Si se especifica fecha_corte_test ('YYYY-MM-DD'), todos los registros a partir de
    ese día (inclusive) van a 'test' y el bloque previo se divide en 'train' / 'val'.
    """
    df_con_dia = df.with_columns(
        pl.col(col_ts).dt.convert_time_zone("Europe/Madrid").dt.strftime("%Y-%m-%d").alias("_dia_madrid")
    )
    dias_unicos = sorted(df_con_dia["_dia_madrid"].unique().to_list())
    n_dias = len(dias_unicos)

    if n_dias < 3:
        raise ValueError(f"Se requieren al menos 3 días distintos para particionar (detectados: {n_dias}).")

    if fecha_corte_test is not None:
        dias_previos = [d for d in dias_unicos if d < fecha_corte_test]
        dias_test = [d for d in dias_unicos if d >= fecha_corte_test]
        if not dias_previos or not dias_test:
            raise ValueError(
                f"fecha_corte_test='{fecha_corte_test}' deja vacío el bloque previo ({len(dias_previos)} días) "
                f"o el bloque de test ({len(dias_test)} días)."
            )
        idx_val = max(1, int(round(len(dias_previos) * (ratio_train / (ratio_train + ratio_val)))))
        if idx_val >= len(dias_previos):
            idx_val = len(dias_previos) - 1
        corte_val = dias_previos[idx_val]
        corte_test = dias_test[0]
    else:
        idx_train = max(1, int(round(n_dias * ratio_train)))
        idx_val = max(idx_train + 1, int(round(n_dias * (ratio_train + ratio_val))))
        if idx_val >= n_dias:
            idx_val = n_dias - 1
            idx_train = max(1, idx_val - 1)
        corte_val = dias_unicos[idx_train]
        corte_test = dias_unicos[idx_val]

    return df_con_dia.with_columns(
        pl.when(pl.col("_dia_madrid") < corte_val)
        .then(pl.lit("train"))
        .when(pl.col("_dia_madrid") < corte_test)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split_temporal")
    ).drop("_dia_madrid")
