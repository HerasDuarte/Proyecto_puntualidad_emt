"""
Servicios compartidos de acceso en tiempo real (Cloudflare Workers + D1),
catálogo GTFS en Hugging Face Hub y evaluación de disponibilidad de fuentes
para las aplicaciones Streamlit (App Ciudadana y Panel de Gestión MLOps).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError
from pyproj import Transformer

from src.config import (
    DIR_PROCESSED,
    HF_DATASET_ID_DEFECTO,
    RUTA_HISTORIAL_GTFS_HF,
    RUTA_HISTORIAL_GTFS_LOCAL,
    RUTA_TENSION_DIARIA_HF,
)
from src.utils import HEADERS_HTTP_PROYECTO, parsear_xml_trafico_gzip

URL_API_BASE = os.getenv(
    "URL_API_BASE_EMT",
    "https://orquestador-emt-madrid.herasduarte.workers.dev",
).rstrip("/")
URL_API_LIVE = os.getenv("URL_API_LIVE_EMT", f"{URL_API_BASE}/api/live")
URL_API_TRAFICO_LIVE = os.getenv(
    "URL_API_TRAFICO_LIVE", f"{URL_API_BASE}/api/trafico-live"
)
URL_API_PARADA = os.getenv("URL_API_PARADA", f"{URL_API_BASE}/api/parada")
URL_API_TENSION = os.getenv("URL_API_TENSION", f"{URL_API_BASE}/api/tension-hoy")

DIR_CATALOGO_LOCAL = DIR_PROCESSED / "catalogo_dashboard"
TRANSFORMADOR_UTM_A_WGS84 = Transformer.from_crs(
    "EPSG:25830", "EPSG:4326", always_xy=True
)


def obtener_config_hf(secrets_obj: Any = None) -> tuple[str, str | None]:
    """Obtiene dataset ID y token de Hugging Face desde entorno o secrets."""
    dataset_id = os.getenv("HF_DATASET_ID", "").strip()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if (not dataset_id or not hf_token) and secrets_obj is not None:
        try:
            dataset_id = dataset_id or str(
                secrets_obj.get("HF_DATASET_ID", "")
            ).strip()
            hf_token = hf_token or str(secrets_obj.get("HF_TOKEN", "")).strip()
        except Exception:
            pass
    return (dataset_id or HF_DATASET_ID_DEFECTO), (hf_token or None)


def fetch_datos_en_vivo(url: str = URL_API_LIVE) -> dict[str, Any]:
    """Consulta el endpoint /api/live de Cloudflare Workers."""
    resp = requests.get(url, headers=HEADERS_HTTP_PROYECTO, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_parada_en_vivo(
    stop_id: str, url_base: str = URL_API_PARADA
) -> dict[str, Any]:
    """Consulta /api/parada?id=XXXX en tiempo real."""
    resp = requests.get(
        url_base, params={"id": stop_id}, headers=HEADERS_HTTP_PROYECTO, timeout=15
    )
    resp.raise_for_status()
    return resp.json()


def fetch_tension_hoy(url: str = URL_API_TENSION) -> dict[str, Any]:
    """Consulta /api/tension-hoy con las mayores esperas reales del día."""
    resp = requests.get(url, headers=HEADERS_HTTP_PROYECTO, timeout=15)
    resp.raise_for_status()
    return resp.json()


def fetch_trafico_en_vivo(
    url: str = URL_API_TRAFICO_LIVE,
) -> tuple[pd.DataFrame, str | None]:
    """Descarga el último boletín XML GZIP de D1 y proyecta UTM a lat/lon."""
    resp = requests.get(url, headers=HEADERS_HTTP_PROYECTO, timeout=20)
    resp.raise_for_status()
    payload = resp.json().get("trafico") or {}
    xml_b64 = payload.get("xml_gzip_base64")
    ts_utc = payload.get("timestamp_captura_utc")
    if not xml_b64 or not ts_utc:
        return pd.DataFrame(), ts_utc

    df = parsear_xml_trafico_gzip(xml_b64, ts_utc)
    if df.empty:
        return df, ts_utc

    df = df.dropna(subset=["st_x", "st_y", "carga"]).copy()
    lons, lats = TRANSFORMADOR_UTM_A_WGS84.transform(
        df["st_x"].to_numpy(), df["st_y"].to_numpy()
    )
    df["lon"] = lons
    df["lat"] = lats
    filtro_madrid = df["lat"].between(40.25, 40.65) & df["lon"].between(
        -3.95, -3.45
    )
    return df.loc[filtro_madrid].copy(), ts_utc


def fetch_catalogo_gtfs(
    dataset_id: str, hf_token: str | None
) -> dict[str, pd.DataFrame]:
    """Carga los 5 Parquet ligeros desde disco local o Hugging Face Hub."""
    nombres = (
        "paradas",
        "lineas",
        "recorridos_paradas",
        "trazados",
        "frecuencias_oficiales",
    )
    catalogo: dict[str, pd.DataFrame] = {}
    for nombre in nombres:
        archivo = f"{nombre}.parquet"
        ruta_local = DIR_CATALOGO_LOCAL / archivo
        if ruta_local.exists():
            catalogo[nombre] = pd.read_parquet(ruta_local)
            continue
        ruta_hf = hf_hub_download(
            repo_id=dataset_id,
            filename=f"catalogo_dashboard/{archivo}",
            repo_type="dataset",
            token=hf_token,
        )
        catalogo[nombre] = pd.read_parquet(ruta_hf)
    return catalogo


def fetch_historial_gtfs(
    dataset_id: str, hf_token: str | None
) -> tuple[list[dict[str, Any]], str]:
    """Carga el historial GTFS desde Hugging Face o desde repositorio local."""
    try:
        ruta_remota = hf_hub_download(
            repo_id=dataset_id,
            filename=RUTA_HISTORIAL_GTFS_HF,
            repo_type="dataset",
            token=hf_token,
            force_download=True,
        )
        datos = json.loads(Path(ruta_remota).read_text(encoding="utf-8"))
        return datos, "Hugging Face Hub (nube)"
    except (EntryNotFoundError, HfHubHTTPError):
        if RUTA_HISTORIAL_GTFS_LOCAL.exists():
            datos = json.loads(
                RUTA_HISTORIAL_GTFS_LOCAL.read_text(encoding="utf-8")
            )
            return (
                datos,
                "Repositorio local (pendiente de sincronización en nube)",
            )
        return [], "Sin registros todavía"


def fetch_historico_tension(
    dataset_id: str, hf_token: str | None
) -> pd.DataFrame:
    """Descarga el histórico acumulado de tensión diaria desde Hugging Face."""
    ruta_hist_ten = hf_hub_download(
        repo_id=dataset_id,
        filename=RUTA_TENSION_DIARIA_HF,
        repo_type="dataset",
        token=hf_token,
    )
    return pd.read_parquet(ruta_hist_ten)


def evaluar_salud_fuentes(
    datos_live: dict[str, Any],
    historial_gtfs: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Evalúa de forma centralizada la disponibilidad de las 4 fuentes externas
    a partir de los pulsos registrados en D1 y el historial GTFS.
    """
    ahora_utc = datetime.now(timezone.utc)

    def _minutos_desde(ts_iso: str | None) -> float | None:
        if not ts_iso:
            return None
        try:
            dt = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
            return (ahora_utc - dt).total_seconds() / 60.0
        except Exception:
            return None

    cuota_cron = datos_live.get("estado_cuota_emt") or {}
    reqs_hoy = int(cuota_cron.get("peticiones_realizadas", 0))
    ult_llegadas = datos_live.get("ultimas_llegadas") or []
    ts_emt = (
        ult_llegadas[0].get("timestamp_captura_utc") if ult_llegadas else None
    )
    min_emt = _minutos_desde(ts_emt)

    if reqs_hoy == 0 and ahora_utc.hour >= 1:
        emt_ok = False
        msg_emt = (
            "⏸️ **Servicio MobilityLabs EMT sin respuesta en origen:** "
            "No se han recibido lecturas en tiempo real hoy. El recolector "
            "permanece en espera protegida sin consumir cuota hasta su restablecimiento."
        )
    elif min_emt is not None and min_emt > 25:
        emt_ok = False
        msg_emt = (
            f"⏸️ **API MobilityLabs EMT degradada:** Última lectura recibida "
            f"hace {int(min_emt)} min. Esperando restablecimiento del servidor."
        )
    else:
        emt_ok = True
        msg_emt = "✅ API MobilityLabs EMT operativa."

    vigente = historial_gtfs[-1] if historial_gtfs else {}
    estado_gtfs = vigente.get("estado_ultimo_intento", "ok")
    if estado_gtfs == "error":
        gtfs_ok = False
        msg_gtfs = (
            "⚠️ **Portal CKAN (`datos.emtmadrid.es`) sin servicio:** "
            "No ha sido posible descargar el paquete `gtfs_emt.zip` en la "
            "última auditoría. Se mantiene activo el último catálogo validado."
        )
    else:
        gtfs_ok = True
        msg_gtfs = "✅ Portal CKAN GTFS operativo."

    trafico_s = datos_live.get("trafico_actual") or {}
    min_traf = _minutos_desde(trafico_s.get("timestamp_captura_utc"))
    if min_traf is None or min_traf > 35:
        traf_ok = False
        msg_traf = "⚠️ Boletín de Tráfico Informo con retraso o sin datos recientes."
    else:
        traf_ok = True
        msg_traf = f"✅ Tráfico Madrid operativo (última toma hace {int(min_traf)} min)."

    meteo_s = datos_live.get("meteo_actual") or {}
    min_met = _minutos_desde(meteo_s.get("timestamp_captura_utc"))
    if min_met is None or min_met > 45:
        met_ok = False
        msg_met = "⚠️ Servicio meteorológico sin lecturas recientes."
    else:
        met_ok = True
        msg_met = f"✅ Meteorología operativa (última toma hace {int(min_met)} min)."

    return {
        "emt": {"ok": emt_ok, "mensaje": msg_emt},
        "gtfs": {"ok": gtfs_ok, "mensaje": msg_gtfs},
        "trafico": {"ok": traf_ok, "mensaje": msg_traf},
        "meteo": {"ok": met_ok, "mensaje": msg_met},
    }


def registrar_prediccion_online(
    *,
    stop_id: str,
    line: str,
    destination: str,
    distance_bus_m: float,
    pred_emt_seg: float,
    pred_ia_seg: float,
    modelo_version: str = "LightGBM",
    origen: str = "HUMANO",
) -> bool:
    """
    Envía de forma silenciosa y no bloqueante la predicción emitida en vivo
    al Worker de Cloudflare D1 para cruzarla posteriormente con la llegada real.
    """
    try:
        resp = requests.post(
            f"{URL_API_BASE}/api/registrar-prediccion",
            json={
                "stop_id": str(stop_id).strip(),
                "line": str(line).strip().upper(),
                "destination": str(destination).strip(),
                "distance_bus_m": float(distance_bus_m),
                "pred_emt_seg": float(pred_emt_seg),
                "pred_ia_seg": float(pred_ia_seg),
                "modelo_version": str(modelo_version).strip(),
                "origen": str(origen).strip().upper(),
            },
            headers=HEADERS_HTTP_PROYECTO,
            timeout=3,
        )
        return bool(resp.ok)
    except Exception:
        return False


def fetch_evaluacion_online() -> dict[str, Any]:
    """Consulta en Cloudflare D1 la precisión real medida en vivo (EMT vs. IA)."""
    try:
        resp = requests.get(
            f"{URL_API_BASE}/api/evaluacion-online",
            headers=HEADERS_HTTP_PROYECTO,
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {
            "total_registradas": 0,
            "total_validadas": 0,
            "mae_emt_vivo_seg": None,
            "mae_ia_vivo_seg": None,
            "ultimas_validadas": [],
        }
