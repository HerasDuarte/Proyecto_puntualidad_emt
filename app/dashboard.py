import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError
from pyproj import Transformer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import (  # noqa: E402
    DIR_PROCESSED,
    HF_DATASET_ID_DEFECTO,
    RUTA_HISTORIAL_GTFS_HF,
    RUTA_HISTORIAL_GTFS_LOCAL,
)
from src.modelos import (  # noqa: E402
    buscar_alternativas_en_vivo,
    cargar_artefacto_modelo,
    predecir_exceso_espera_punto,
)
from src.utils import (  # noqa: E402
    HEADERS_HTTP_PROYECTO,
    calcular_distancia_haversine,
    extraer_contexto_madrid,
    formatear_hora_madrid,
    parsear_xml_trafico_gzip,
)

load_dotenv()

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
USA_SCATTERMAP = hasattr(go, "Scattermap")
TRANSFORMADOR_UTM_A_WGS84 = Transformer.from_crs(
    "EPSG:25830", "EPSG:4326", always_xy=True
)
ESTILO_OSM_GRIS: dict[str, Any] = {
    "version": 8,
    "sources": {
        "osm": {
            "type": "raster",
            "tiles": ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
            "tileSize": 256,
            "attribution": "© OpenStreetMap contributors",
        }
    },
    "layers": [
        {
            "id": "osm-escala-grises",
            "type": "raster",
            "source": "osm",
            "paint": {"raster-saturation": -1},
        }
    ],
}

st.set_page_config(
    page_title="Monitor Puntualidad EMT Madrid",
    page_icon="🚌",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem !important;
    }
    .stTabs button[data-baseweb="tab"] p {
        text-transform: none !important;
        font-variant: normal !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<script>document.documentElement.setAttribute("translate", "no");</script>', unsafe_allow_html=True)

def obtener_config_hf() -> tuple[str, str | None]:
    """Obtiene dataset ID y token de Hugging Face desde entorno o secrets."""
    dataset_id = os.getenv("HF_DATASET_ID", "").strip()
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not dataset_id or not hf_token:
        try:
            dataset_id = dataset_id or str(
                st.secrets.get("HF_DATASET_ID", "")
            ).strip()
            hf_token = hf_token or str(st.secrets.get("HF_TOKEN", "")).strip()
        except Exception:
            pass
    return (dataset_id or HF_DATASET_ID_DEFECTO), (hf_token or None)


@st.cache_data(ttl=120)
def cargar_datos_en_vivo(url: str) -> dict[str, Any]:
    """Consulta el endpoint /api/live de Cloudflare Workers (caché 2 min)."""
    resp = requests.get(url, headers=HEADERS_HTTP_PROYECTO, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=120)
def consultar_parada_en_vivo(url_base: str, stop_id: str) -> dict[str, Any]:
    """Consulta /api/parada?id=XXXX con caché local de 2 minutos."""
    resp = requests.get(
        url_base, params={"id": stop_id}, headers=HEADERS_HTTP_PROYECTO, timeout=15
    )
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300)
def cargar_tension_hoy(url: str) -> dict[str, Any]:
    """Consulta /api/tension-hoy con las mayores esperas reales del día."""
    resp = requests.get(url, headers=HEADERS_HTTP_PROYECTO, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300)
def cargar_trafico_en_vivo(url: str) -> tuple[pd.DataFrame, str | None]:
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


@st.cache_data(ttl=3600)
def cargar_catalogo_gtfs() -> dict[str, pd.DataFrame]:
    """Carga los 5 Parquet ligeros desde disco local o Hugging Face Hub."""
    nombres = (
        "paradas",
        "lineas",
        "recorridos_paradas",
        "trazados",
        "frecuencias_oficiales",
    )
    catalogo: dict[str, pd.DataFrame] = {}
    dataset_id, hf_token = obtener_config_hf()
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


@st.cache_data(ttl=1800)
def cargar_historial_gtfs() -> tuple[list[dict[str, Any]], str]:
    """Carga el historial GTFS desde Hugging Face o desde repositorio local."""
    dataset_id, hf_token = obtener_config_hf()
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


@st.cache_resource(show_spinner="Cargando modelo predictivo LightGBM...")
def obtener_modelo_ml(
    nombre_archivo: str = "nivel_3_meteo_emt_exceso_espera_seg.joblib",
) -> dict[str, Any]:
    ruta = ROOT_DIR / "models" / nombre_archivo
    return cargar_artefacto_modelo(ruta)
    if not ruta.exists():
        return None
    try:
        return cargar_artefacto_modelo(ruta)
    except Exception:
        return None

def configurar_layout_mapa(
    fig: go.Figure,
    lat: float,
    lon: float,
    zoom: float = 11.7,
    estilo: str | dict[str, Any] | None = None,
    altura: int = 520,
) -> None:
    """Aplica configuración de mapa minimalista compatible con Plotly 5 y 6."""
    estilo_final = estilo or (
        ESTILO_OSM_GRIS if USA_SCATTERMAP else "open-street-map"
    )
    cfg_mapa = {
        "style": estilo_final,
        "center": {"lat": lat, "lon": lon},
        "zoom": zoom,
    }
    if USA_SCATTERMAP:
        fig.update_layout(map=cfg_mapa)
    else:
        fig.update_layout(mapbox=cfg_mapa)
    fig.update_layout(height=altura, margin={"l": 0, "r": 0, "t": 10, "b": 0})


def traza_mapa(**kwargs: Any) -> Any:
    """Construye Scattermap o Scattermapbox según la versión de Plotly."""
    return (
        go.Scattermap(**kwargs) if USA_SCATTERMAP else go.Scattermapbox(**kwargs)
    )


def traza_densidad_mapa(**kwargs: Any) -> Any:
    """Construye Densitymap o Densitymapbox según la versión de Plotly."""
    return (
        go.Densitymap(**kwargs) if USA_SCATTERMAP else go.Densitymapbox(**kwargs)
    )

def evaluar_salud_fuentes(
    datos_live: dict[str, Any],
    historial_gtfs: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Evalúa de forma centralizada la disponibilidad de las 4 fuentes externas
    a partir de los pulsos registrados en D1 y el historial GTFS, sin realizar
    peticiones adicionales de red.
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

    # 1. API Tiempo Real EMT (MobilityLabs)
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

    # 2. Portal CKAN GTFS (datos.emtmadrid.es)
    vigente = historial_gtfs[-1] if historial_gtfs else {}
    estado_gtfs = vigente.get("estado_ultimo_intento", "ok")
    if estado_gtfs == "error":
        gtfs_ok = False
        msg_gtfs = (
            "⚠️ **Portal CKAN (`datos.emtmadrid.es`) sin servicio:** "
            "No ha sido posible descargar el paquete `gtfs_emt.zip`, en la "
            "última auditoría. Se mantiene activo el último catálogo validado."
        )
    else:
        gtfs_ok = True
        msg_gtfs = "✅ Portal CKAN GTFS operativo."

    # 3. Tráfico Ayuntamiento de Madrid (Informo)
    trafico_s = datos_live.get("trafico_actual") or {}
    min_traf = _minutos_desde(trafico_s.get("timestamp_captura_utc"))
    if min_traf is None or min_traf > 35:
        traf_ok = False
        msg_traf = "⚠️ Boletín de Tráfico Informo con retraso o sin datos recientes."
    else:
        traf_ok = True
        msg_traf = f"✅ Tráfico Madrid operativo (última toma hace {int(min_traf)} min)."

    # 4. Meteorología (AEMET Retiro / MET Norway)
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

# --- Carga compartida inicial ---
datos_live: dict[str, Any] = {}
error_live: str | None = None
try:
    datos_live = cargar_datos_en_vivo(URL_API_LIVE)
except Exception as exc:
    error_live = str(exc)

df_traf_global = pd.DataFrame()
ts_traf_global: str | None = None
error_traf_global: str | None = None
try:
    df_traf_global, ts_traf_global = cargar_trafico_en_vivo(
        URL_API_TRAFICO_LIVE
    )
except Exception as exc:
    error_traf_global = str(exc)

catalogo: dict[str, pd.DataFrame] = {}
error_catalogo: str | None = None
try:
    catalogo = cargar_catalogo_gtfs()
except Exception as exc:
    error_catalogo = str(exc)

historial_gtfs: list[dict[str, Any]] = []
origen_gtfs_hist = "Sin registros todavía"
error_hist_gtfs: str | None = None
try:
    historial_gtfs, origen_gtfs_hist = cargar_historial_gtfs()
except Exception as exc:
    error_hist_gtfs = str(exc)

salud_fuentes = evaluar_salud_fuentes(datos_live, historial_gtfs)

# --- Cabecera principal ---
col_titulo, col_boton = st.columns((4, 1))
with col_titulo:
    st.title("🚌 Monitor de Puntualidad y Movilidad — EMT Madrid")
    st.caption(
        "Ingesta autónoma 24/7 (Cloudflare Workers + D1) · Lakehouse "
        "(Hugging Face) · Powered by EMT de Madrid"
    )
with col_boton:
    st.write("")
    if st.button("🔄 Actualizar ahora", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

tab_viajero, tab_trafico, tab_ml, tab_salud = st.tabs(
    (
        "🚌 Tu Parada y Línea (Tiempo Real)",
        "🚦 Tráfico en Vivo (Madrid)",
        "🎯 Predicción ML en Tiempo Real",
        "🛠️ Salud del Sistema y Auditoría GTFS",
    )
)


# --- Pestaña 1: Experiencia útil para el viajero EMT ---
with tab_viajero:
    if error_catalogo:
        st.error(f"No se pudo cargar el catálogo GTFS ({error_catalogo}).")
    else:
        df_paradas = catalogo["paradas"]
        df_lineas = catalogo["lineas"]
        df_recorridos = catalogo["recorridos_paradas"]
        df_trazados = catalogo["trazados"]
        df_frecuencias = catalogo["frecuencias_oficiales"]

        meteo = datos_live.get("meteo_actual") or {}
        temp_act = meteo.get("temperatura_c")
        lluvia_act = meteo.get("lluvia_mm")
        viento_act = meteo.get("viento_velocidad_kmh")

        # --- Bloque A: Consulta de parada y ruta ---
        st.subheader("Consulta Tu Parada, Línea y Estado del Trayecto")
        df_paradas_con_linea = df_paradas.loc[
            df_paradas["lineas"].str.len() > 0
        ].copy()
        df_paradas_con_linea["etiqueta"] = (
            df_paradas_con_linea["stop_id"]
            + " — "
            + df_paradas_con_linea["stop_name"]
            + " (Líneas: "
            + df_paradas_con_linea["lineas"]
            + ")"
        )
        etiquetas = df_paradas_con_linea["etiqueta"].tolist()
        idx_defecto = next(
            (i for i, e in enumerate(etiquetas) if e.startswith("923 —")),
            0,
        )

        col_sel, col_btn = st.columns((3.2, 1.0))
        with col_sel:
            parada_elegida = st.selectbox(
                "Busca tu parada por número, calle o línea:",
                etiquetas,
                index=idx_defecto,
            )
        stop_sel = parada_elegida.split(" — ", 1)[0].strip()
        fila_parada = df_paradas_con_linea.loc[
            df_paradas_con_linea["stop_id"] == stop_sel
        ].iloc[0]

        with col_btn:
            st.write("")
            st.write("")
            if st.button(
                "🔍 Ver llegadas en vivo",
                type="primary",
                use_container_width=True,
            ):
                try:
                    st.session_state["ultima_parada_id"] = stop_sel
                    st.session_state["ultima_parada_resp"] = (
                        consultar_parada_en_vivo(URL_API_PARADA, stop_sel)
                    )
                    cargar_datos_en_vivo.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error al consultar la parada ({exc}).")

        # Contexto inmediato de clima y tráfico alrededor de la parada
        carga_entorno = None
        sensores_cerca = 0
        if not df_traf_global.empty:
            dists = calcular_distancia_haversine(
                float(fila_parada["stop_lat"]),
                float(fila_parada["stop_lon"]),
                df_traf_global["lat"].to_numpy(),
                df_traf_global["lon"].to_numpy(),
            )
            cercanos = df_traf_global.loc[dists <= 600]
            sensores_cerca = len(cercanos)
            if sensores_cerca > 0:
                carga_entorno = float(cercanos["carga"].mean())

        m1, m2, m3 = st.columns(3)
        m1.metric(
            "📍 Parada seleccionada",
            f"Parada {stop_sel}",
            str(fila_parada["stop_name"])[:40],
        )
        m2.metric(
            "🚦 Tráfico entorno (< 600 m)",
            f"{carga_entorno:.0f} % carga"
            if carga_entorno is not None
            else "Sin sensores < 600 m",
            f"{sensores_cerca} sensores activos cerca",
        )
        m3.metric(
            "🌡️ Clima en Madrid ahora",
            f"{temp_act:.1f} °C" if temp_act is not None else "N/D",
            (
                f"Lluvia: {lluvia_act:.1f} mm · Viento: "
                f"{viento_act or 0:.0f} km/h"
            )
            if lluvia_act is not None
            else "Sin datos recientes",
        )

        # Resultado de llegadas en directo si el usuario consultó esta parada
        if st.session_state.get("ultima_parada_id") == stop_sel:
            resp_par = st.session_state.get("ultima_parada_resp") or {}
            if resp_par.get("cupo_web_agotado"):
                st.warning(
                    "⚠️ **Cupo diario de consultas web en vivo agotado "
                    f"({resp_par.get('peticiones_web_hoy', 150)} / "
                    f"{resp_par.get('limite_web_diario', 150)}).** "
                    "Este dato no se volverá a actualizar en tiempo real hasta "
                    "el reinicio de la cuota diaria (`00:00 UTC`). Se muestra "
                    "la última lectura guardada por el recolector automático."
                )
            else:
                st.success(
                    f"Lectura en directo (**{formatear_hora_madrid(resp_par.get('timestamp_lectura_utc'))}**"
                    f" · Consultas web hoy: "
                    f"**{resp_par.get('peticiones_web_hoy', 0)} / "
                    f"{resp_par.get('limite_web_diario', 150)}**)"
                )

            lleg_par = resp_par.get("llegadas") or []
            if lleg_par:
                df_lp = pd.DataFrame(lleg_par)
                df_lp["Llegada"] = df_lp["estimate_arrive_sec"].apply(
                    lambda s: "En parada" if s < 45 else f"{round(s / 60, 1)} min"
                )
                df_lp["Cabecera"] = df_lp["is_head"].apply(
                    lambda x: "Sí" if str(x).strip().lower() in ("true", "1") else "En ruta"
                )
                vista_lp = df_lp[
                    ["line", "destination", "Llegada", "distance_bus_m", "Cabecera"]
                ].rename(
                    columns={
                        "line": "Línea",
                        "destination": "Destino",
                        "distance_bus_m": "Distancia (m)",
                    }
                )
                st.dataframe(
                    vista_lp, use_container_width=True, hide_index=True
                )
            else:
                st.info(
                    "No hay estimaciones de llegada disponibles ahora mismo "
                    "para esta parada."
                )

        st.divider()

        # --- Planificador visual de línea, destino y tráfico en ruta ---
        st.subheader("Trazado de Tu Línea, Tráfico en Ruta y Destino")
        lineas_de_parada = [
            x.strip()
            for x in str(fila_parada["lineas"]).split(",")
            if x.strip()
        ]
        todas_lineas = sorted(df_lineas["line"].unique().tolist())
        opciones_linea = lineas_de_parada + [
            ln for ln in todas_lineas if ln not in lineas_de_parada
        ]

        c_l1, c_l2, c_l3 = st.columns((1.0, 1.3, 1.5))
        with c_l1:
            linea_sel = st.selectbox("Línea EMT:", opciones_linea)

        sentidos_linea = df_lineas.loc[df_lineas["line"] == linea_sel].copy()
        sentidos_linea["desc_sentido"] = (
            "Sentido "
            + sentidos_linea["direction_id"].astype(str)
            + " → "
            + sentidos_linea["headsign"]
        )
        # Preferir sentido que contenga la parada seleccionada
        idx_sentido = 0
        for i, row_s in enumerate(sentidos_linea.itertuples()):
            tiene_parada = not df_recorridos.loc[
                (df_recorridos["line"] == linea_sel)
                & (df_recorridos["direction_id"] == row_s.direction_id)
                & (df_recorridos["stop_id"] == stop_sel)
            ].empty
            if tiene_parada:
                idx_sentido = i
                break

        with c_l2:
            sentido_lbl = st.selectbox(
                "Sentido / Destino:",
                sentidos_linea["desc_sentido"].tolist(),
                index=idx_sentido,
            )
        fila_sentido = sentidos_linea.loc[
            sentidos_linea["desc_sentido"] == sentido_lbl
        ].iloc[0]
        dir_sel = int(fila_sentido["direction_id"])
        shape_sel = str(fila_sentido["shape_id"])

        df_rec_linea = df_recorridos.loc[
            (df_recorridos["line"] == linea_sel)
            & (df_recorridos["direction_id"] == dir_sel)
        ].sort_values("stop_sequence")

        # Determinar paradas destino posibles
        origen_en_rec = df_rec_linea.loc[df_rec_linea["stop_id"] == stop_sel]
        if not origen_en_rec.empty:
            seq_orig = int(origen_en_rec.iloc[0]["stop_sequence"])
            min_orig = float(origen_en_rec.iloc[0]["min_desde_cabecera"])
            dist_orig_m = int(origen_en_rec.iloc[0]["dist_m"])
            df_destinos = df_rec_linea.loc[
                df_rec_linea["stop_sequence"] > seq_orig
            ].copy()
        else:
            seq_orig = -1
            min_orig = 0.0
            dist_orig_m = 0
            df_destinos = df_rec_linea.copy()

        opciones_dest = ["(Solo ver recorrido completo)"] + (
            df_destinos["stop_id"] + " — " + df_destinos["stop_name"]
        ).tolist()
        with c_l3:
            dest_lbl = st.selectbox(
                "Parada donde te bajas (opcional):", opciones_dest
            )

        # Frecuencia oficial ahora mismo para la línea elegida
        tipo_hoy, hora_hoy = extraer_contexto_madrid(None)
        freq_linea = df_frecuencias.loc[
            (df_frecuencias["line"] == linea_sel)
            & (df_frecuencias["direction_id"] == dir_sel)
            & (df_frecuencias["tipo_dia"] == tipo_hoy)
            & (df_frecuencias["hora"] == hora_hoy)
        ]
        headway_act = (
            float(freq_linea["headway_min"].iloc[0])
            if not freq_linea.empty
            else None
        )

        r1, r2, r3 = st.columns(3)
        r1.metric(
            "⏱ Frecuencia oficial GTFS ahora",
            f"Cada {headway_act:.1f} min"
            if headway_act is not None
            else "Según horario fijo",
            f"Tipo día: {tipo_hoy} · {hora_hoy:02d}:00 h",
        )
        if not dest_lbl.startswith("("):
            stop_dest = dest_lbl.split(" — ", 1)[0].strip()
            fila_dest = df_rec_linea.loc[
                df_rec_linea["stop_id"] == stop_dest
            ].iloc[0]
            duracion_min = max(
                1.0, float(fila_dest["min_desde_cabecera"]) - min_orig
            )
            n_paradas_tramo = (
                int(fila_dest["stop_sequence"]) - seq_orig
                if seq_orig >= 0
                else int(fila_dest["stop_sequence"])
            )
            dist_km = max(0.1, (int(fila_dest["dist_m"]) - dist_orig_m) / 1000)
            r2.metric(
                "🕒 Tiempo teórico de trayecto",
                f"~{duracion_min:.0f} min",
                f"{n_paradas_tramo} paradas · {dist_km:.1f} km",
            )
        else:
            stop_dest = None
            r2.metric(
                "🚏 Paradas del recorrido",
                f"{len(df_rec_linea)}",
                str(fila_sentido["route_long_name"])[:40],
            )

        # Sensores de tráfico próximos al corredor de la línea (< 450 m)
        sensores_corredor = pd.DataFrame()
        if not df_traf_global.empty and not df_rec_linea.empty:
            lat_rec = df_rec_linea["stop_lat"].to_numpy()
            lon_rec = df_rec_linea["stop_lon"].to_numpy()
            lat_tr = df_traf_global["lat"].to_numpy()
            lon_tr = df_traf_global["lon"].to_numpy()
            min_dist = np.full(len(df_traf_global), np.inf)
            for la, lo in zip(lat_rec, lon_rec, strict=True):
                d = calcular_distancia_haversine(float(la), float(lo), lat_tr, lon_tr)
                min_dist = np.minimum(min_dist, d)
            sensores_corredor = df_traf_global.loc[
                (min_dist <= 450) & (df_traf_global["carga"] >= 20)
            ].sort_values("carga", ascending=True)

        carga_corredor = (
            float(sensores_corredor["carga"].mean())
            if not sensores_corredor.empty
            else None
        )
        r3.metric(
            "🛣️ Tráfico en tu recorrido (< 450 m)",
            f"{carga_corredor:.0f} % carga media"
            if carga_corredor is not None
            else "Fluido (< 20 %)",
            f"{len(sensores_corredor)} sensores en el entorno",
        )

        fig_ruta = go.Figure()

        # 1. Capa inferior: Mapa de calor de congestión a lo largo del corredor
        if not sensores_corredor.empty:
            fig_ruta.add_trace(
                traza_densidad_mapa(
                    lat=sensores_corredor["lat"],
                    lon=sensores_corredor["lon"],
                    z=sensores_corredor["carga"].clip(0, 100),
                    radius=24,
                    opacity=0.75,
                    colorscale=[
                        [0.0, "rgba(16, 185, 129, 0.0)"],
                        [0.25, "#10B981"],
                        [0.55, "#F59E0B"],
                        [0.85, "#EF4444"],
                        [1.0, "#991B1B"],
                    ],
                    colorbar={
                        "title": "Carga (%)",
                        "len": 0.65,
                        "y": 0.5,
                        "x": 1.02,
                    },
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        # 2. Capa intermedia: Recorrido oficial de la línea (ribete blanco + línea azul)
        df_trazo = df_trazados.loc[
            df_trazados["shape_id"] == shape_sel
        ].sort_values("seq")
        if not df_trazo.empty:
            fig_ruta.add_trace(
                traza_mapa(
                    lat=df_trazo["lat"],
                    lon=df_trazo["lon"],
                    mode="lines",
                    line={"width": 6, "color": "#FFFFFF"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig_ruta.add_trace(
                traza_mapa(
                    lat=df_trazo["lat"],
                    lon=df_trazo["lon"],
                    mode="lines",
                    line={"width": 4, "color": "#2563EB"},
                    name=f"Ruta Línea {linea_sel}",
                    hoverinfo="skip",
                )
            )

        # 3. Capa superior: Paradas con estilo Citymapper (círculo blanco + aro azul marino)
        if not df_rec_linea.empty:
            fig_ruta.add_trace(
                traza_mapa(
                    lat=df_rec_linea["stop_lat"],
                    lon=df_rec_linea["stop_lon"],
                    mode="markers",
                    marker={
                        "size": 8,
                        "color": "#FFFFFF",
                        "opacity": 1.0,
                    },
                    text=(
                        df_rec_linea["stop_id"]
                        + " — "
                        + df_rec_linea["stop_name"]
                        + " (Min: +"
                        + df_rec_linea["min_desde_cabecera"].astype(str)
                        + ")"
                    ),
                    hoverinfo="text",
                    name="Paradas intermedias",
                )
            )
            fig_ruta.add_trace(
                traza_mapa(
                    lat=df_rec_linea["stop_lat"],
                    lon=df_rec_linea["stop_lon"],
                    mode="markers",
                    marker={
                        "size": 5,
                        "color": "#1E3A8A",
                        "opacity": 1.0,
                    },
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        # 4. Parada origen destacada en verde esmeralda con ribete blanco
        fig_ruta.add_trace(
            traza_mapa(
                lat=[float(fila_parada["stop_lat"])],
                lon=[float(fila_parada["stop_lon"])],
                mode="markers",
                marker={"size": 17, "color": "#FFFFFF", "opacity": 1.0},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig_ruta.add_trace(
            traza_mapa(
                lat=[float(fila_parada["stop_lat"])],
                lon=[float(fila_parada["stop_lon"])],
                mode="markers",
                marker={"size": 13, "color": "#059669", "opacity": 1.0},
                text=[f"Tu parada (Origen): {stop_sel} — {fila_parada['stop_name']}"],
                hoverinfo="text",
                name="Tu parada (Origen)",
            )
        )

        # 5. Parada destino destacada en rojo carmesí con ribete blanco
        if stop_dest:
            fila_d_map = df_rec_linea.loc[
                df_rec_linea["stop_id"] == stop_dest
            ].iloc[0]
            fig_ruta.add_trace(
                traza_mapa(
                    lat=[float(fila_d_map["stop_lat"])],
                    lon=[float(fila_d_map["stop_lon"])],
                    mode="markers",
                    marker={"size": 17, "color": "#FFFFFF", "opacity": 1.0},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig_ruta.add_trace(
                traza_mapa(
                    lat=[float(fila_d_map["stop_lat"])],
                    lon=[float(fila_d_map["stop_lon"])],
                    mode="markers",
                    marker={"size": 13, "color": "#DC2626", "opacity": 1.0},
                    text=[f"Tu destino: {stop_dest} — {fila_d_map['stop_name']}"],
                    hoverinfo="text",
                    name="Tu destino",
                )
            )

        lat_c = (
            float(df_rec_linea["stop_lat"].mean())
            if not df_rec_linea.empty
            else float(fila_parada["stop_lat"])
        )
        lon_c = (
            float(df_rec_linea["stop_lon"].mean())
            if not df_rec_linea.empty
            else float(fila_parada["stop_lon"])
        )
        fig_ruta.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.01,
                "xanchor": "left",
                "x": 0,
            }
        )
        configurar_layout_mapa(fig_ruta, lat_c, lon_c, zoom=12.4, altura=460)
        st.plotly_chart(fig_ruta, use_container_width=True)

        st.divider()

        # --- Bloque B: Semáforo de Líneas Tensionadas HOY + Histórico ---
        st.subheader("🚦 Semáforo de Líneas Tensionadas HOY y Recurrencia Histórica")
        st.caption(
            "Cruza las esperas reales medidas hoy frente a la frecuencia oficial GTFS, "
            "agregando además la recurrencia histórica de paradas reincidentes."
        )
        try:
            # 1. Cargar histórico acumulado de tensión desde HF si existe
            ds_id_th, hf_tok_th = obtener_config_hf()
            df_historico_ten = pd.DataFrame()
            try:
                ruta_hist_ten = hf_hub_download(
                    repo_id=ds_id_th,
                    filename="analytics/resumen_tension_diaria.parquet",
                    repo_type="dataset",
                    token=hf_tok_th,
                )
                df_historico_ten = pd.read_parquet(ruta_hist_ten)
            except Exception:
                pass

            # 2. Datos de hoy desde el Worker
            datos_ten = cargar_tension_hoy(URL_API_TENSION)
            regs = datos_ten.get("registros") or []
            if not regs:
                if not salud_fuentes["emt"]["ok"]:
                    st.info(salud_fuentes["emt"]["mensaje"])
                else:
                    st.info(
                        "Aún no hay suficientes capturas en el día de hoy para "
                        "calcular el semáforo de tensión."
                    )
            if regs or not df_historico_ten.empty:
                if regs:
                    df_ten = pd.DataFrame(regs)
                    df_ten["stop_id"] = df_ten["stop_id"].astype(str).str.strip()
                    df_ten["line"] = df_ten["line"].astype(str).str.strip()

                    ctx_list = df_ten["ultima_captura_utc"].apply(
                        extraer_contexto_madrid
                    )
                    df_ten["tipo_dia"] = [c[0] for c in ctx_list]
                    df_ten["hora"] = [c[1] for c in ctx_list]

                    df_freq_agg = (
                        df_frecuencias.groupby(
                            ["line", "tipo_dia", "hora"], as_index=False
                        )["headway_min"]
                        .median()
                    )
                    df_ten = df_ten.merge(
                        df_freq_agg, on=["line", "tipo_dia", "hora"], how="left"
                    ).merge(
                        df_paradas[["stop_id", "stop_name"]],
                        on="stop_id",
                        how="left",
                    )
                    df_ten["exceso_min"] = (
                        df_ten["espera_media_min"] - df_ten["headway_min"]
                    ).round(1)

                    df_anom = df_ten.dropna(subset=["headway_min"]).copy()
                    if not df_anom.empty:
                        def etiquetar_semaforo(exc: float) -> str:
                            if exc >= 10:
                                return "🔴 Alta (+10 min)"
                            if exc >= 4:
                                return "🟠 Moderada (+4 a +10 min)"
                            return "🟢 En rango habitual"

                        df_anom["Estado"] = df_anom["exceso_min"].apply(etiquetar_semaforo)
                        df_anom["Parada"] = (
                            df_anom["stop_id"] + " — " + df_anom["stop_name"].fillna("Parada EMT")
                        )
                        st.markdown("##### 📌 Instantánea de Anomalías Registradas HOY")
                        vista_ten = df_anom.sort_values("exceso_min", ascending=False).head(20)[
                            [
                                "Estado",
                                "line",
                                "Parada",
                                "destination",
                                "headway_min",
                                "espera_media_min",
                                "exceso_min",
                            ]
                        ].rename(
                            columns={
                                "line": "Línea",
                                "destination": "Destino",
                                "headway_min": "Frecuencia GTFS",
                                "espera_media_min": "Espera media",
                                "exceso_min": "Exceso (min)",
                            }
                        )
                        st.dataframe(vista_ten, use_container_width=True, hide_index=True)

                # 3. Ranking de recurrencia histórica si existe acumulado
                if not df_historico_ten.empty:
                    st.markdown("##### 📈 Ranking Histórico de Reincidencia (Paradas más tensionadas)")
                    df_rec_agg = (
                        df_historico_ten.groupby(
                            ["line", "stop_id", "destination"], as_index=False
                        )
                        .agg(
                            dias_afectados=("fecha_madrid", "nunique"),
                            exceso_historico_medio=("exceso_min", "mean"),
                        )
                        .sort_values(["dias_afectados", "exceso_historico_medio"], ascending=[False, False])
                        .merge(df_paradas[["stop_id", "stop_name"]], on="stop_id", how="left")
                    )
                    df_rec_agg["Parada"] = df_rec_agg["stop_id"] + " — " + df_rec_agg["stop_name"].fillna("Parada EMT")
                    df_rec_agg["Exceso medio"] = df_rec_agg["exceso_historico_medio"].round(1)
                    vista_rec = df_rec_agg.head(15)[
                        ["dias_afectados", "line", "Parada", "destination", "Exceso medio"]
                    ].rename(
                        columns={
                            "dias_afectados": "Días reincidentes",
                            "line": "Línea",
                            "destination": "Destino",
                        }
                    )
                    st.dataframe(vista_rec, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"No se pudo calcular el semáforo de tensión ({exc}).")

# --- Pestaña 2: Tráfico en vivo (Madrid) ---
with tab_trafico:
    st.subheader(
        "Mapa de Congestión del Tráfico en Tiempo Real (Ayuntamiento de Madrid)"
    )
    if error_traf_global:
        st.error(
            f"No se pudo cargar el mapa de tráfico en vivo ({error_traf_global})."
        )
    elif df_traf_global.empty:
        st.warning(
            "No hay datos de sensores de tráfico disponibles en este momento."
        )
    else:
        st.caption(
            f"Último boletín Informo capturado: "
            f"**{formatear_hora_madrid(ts_traf_global)}** "
            "(refresco automático cada 5 min · lectura simultánea de la ciudad)"
        )

        col_f1, col_f2, col_f3 = st.columns((1.5, 0.8, 1.1))
        with col_f1:
            umbral = st.radio(
                "Nivel de carga vial a mostrar:",
                (
                    "🔴 Congestión y carga alta (carga ≥ 50 %)",
                    "🟣 Tráfico moderado y alto (carga ≥ 25 %)",
                    "🌐 Todos los sensores operativos",
                ),
                horizontal=True,
            )
        with col_f2:
            tipos_disp = ["Todos"] + sorted(
                t for t in df_traf_global["tipo_elem"].dropna().unique() if t
            )
            tipo_sel = st.selectbox("Tipo de vía:", tipos_disp)
        with col_f3:
            modo_vista = st.radio(
                "Modo de visualización:",
                ("🔥 Mapa de calor", "📍 Sensores individuales"),
                horizontal=True,
            )

        df_filtrado = df_traf_global.copy()
        if tipo_sel != "Todos":
            df_filtrado = df_filtrado.loc[
                df_filtrado["tipo_elem"] == tipo_sel
            ].copy()

        t1, t2, t3, t4 = st.columns(4)
        t1.metric(
            "📡 Sensores operativos", f"{len(df_filtrado):,}".replace(",", ".")
        )
        n_cong = int((df_filtrado["carga"] >= 50).sum())
        t2.metric("🔴 Puntos con carga ≥ 50 %", f"{n_cong:,}".replace(",", "."))
        t3.metric("📊 Carga media", f"{df_filtrado['carga'].mean():.1f} %")
        peor_pto = df_filtrado.sort_values("carga", ascending=False).iloc[0]
        t4.metric(
            "⚠ Punto más cargado",
            f"{int(peor_pto['carga'])} %",
            str(peor_pto["descripcion"])[:34],
        )

        if umbral.startswith("🔴"):
            df_mapa = df_filtrado.loc[df_filtrado["carga"] >= 50].copy()
        elif umbral.startswith("🟣"):
            df_mapa = df_filtrado.loc[df_filtrado["carga"] >= 25].copy()
        else:
            df_mapa = df_filtrado

        if df_mapa.empty:
            st.success(
                "Sin sensores por encima de ese umbral de carga ahora mismo."
            )
        else:
            fig_traf = go.Figure()
            if modo_vista.startswith("🔥"):
                fig_traf.add_trace(
                    traza_densidad_mapa(
                        lat=df_mapa["lat"],
                        lon=df_mapa["lon"],
                        z=df_mapa["carga"].clip(0, 100),
                        radius=16,
                        opacity=0.8,
                        colorscale=[
                            [0.0, "rgba(16, 185, 129, 0.0)"],
                            [0.25, "#10B981"],
                            [0.55, "#F59E0B"],
                            [0.85, "#EF4444"],
                            [1.0, "#991B1B"],
                        ],
                        colorbar={"title": "Congestión", "len": 0.85},
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
            else:
                df_ord = df_mapa.sort_values("carga", ascending=True)
                tamano_pto = 6 if len(df_ord) > 800 else 8
                texto_traf = [
                    f"<b>{r['descripcion'] or r['idelem']}</b> "
                    f"({r['tipo_elem']})<br>"
                    f"Carga: {int(r['carga'])} % · Intensidad: "
                    f"{int(r['intensidad'] or 0)} veh/h<br>"
                    f"Ocupación: {int(r['ocupacion'] or 0)} % · "
                    f"Nivel servicio: {int(r['nivelServicio'] or 0)}"
                    for _, r in df_ord.iterrows()
                ]
                fig_traf.add_trace(
                    traza_mapa(
                        lat=df_ord["lat"],
                        lon=df_ord["lon"],
                        mode="markers",
                        marker={
                            "size": tamano_pto + 2,
                            "color": "#FFFFFF",
                            "opacity": 0.9,
                        },
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
                fig_traf.add_trace(
                    traza_mapa(
                        lat=df_ord["lat"],
                        lon=df_ord["lon"],
                        mode="markers",
                        marker={
                            "size": tamano_pto,
                            "opacity": 0.95,
                            "color": df_ord["carga"],
                            "cmin": 0,
                            "cmax": 100,
                            "colorscale": [
                                [0.0, "#10B981"],
                                [0.35, "#F59E0B"],
                                [0.70, "#EF4444"],
                                [1.0, "#991B1B"],
                            ],
                            "showscale": True,
                            "colorbar": {"title": "Carga (%)", "len": 0.85},
                        },
                        text=texto_traf,
                        hoverinfo="text",
                        showlegend=False,
                    )
                )
            configurar_layout_mapa(
                fig_traf,
                float(df_mapa["lat"].mean()),
                float(df_mapa["lon"].mean()),
                zoom=11.7,
            )
            st.plotly_chart(fig_traf, use_container_width=True)

        st.subheader("Top 15 tramos con mayor carga vial en este momento")
        cols_top = [
            "descripcion",
            "tipo_elem",
            "carga",
            "intensidad",
            "ocupacion",
            "nivelServicio",
        ]
        top_traf = (
            df_filtrado.sort_values(
                ["carga", "intensidad"], ascending=[False, False]
            )
            .head(15)
            .loc[:, cols_top]
            .rename(
                columns={
                    "descripcion": "Ubicación",
                    "tipo_elem": "Tipo",
                    "carga": "Carga (%)",
                    "intensidad": "Intensidad (veh/h)",
                    "ocupacion": "Ocupación (%)",
                    "nivelServicio": "Nivel servicio",
                }
            )
        )
        st.dataframe(top_traf, use_container_width=True, hide_index=True)

# --- Pestaña 3: Predicción ML en Tiempo Real ---
with tab_ml:
    st.markdown(
        '<h3 translate="no" style="margin-bottom:0.2rem;">🎯 Predicción de Llegadas en Tiempo Real (IA)</h3>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Comparativa en directo entre la estimación oficial de marquesina EMT y la predicción "
        "de llegada calculada por nuestro modelo ganador LightGBM (GTFS + Tráfico IDW + Meteorología)."
    )

    try:
        artefacto_ml = obtener_modelo_ml("nivel_3_meteo_emt_exceso_espera_seg.joblib")
        error_modelo_ml = None
    except Exception as exc_mod:
        artefacto_ml = None
        error_modelo_ml = str(exc_mod)

    if error_modelo_ml:
        st.error(f"No se pudo cargar el modelo predictivo: {error_modelo_ml}")
    elif error_catalogo:

        st.info("Carga el catálogo GTFS para habilitar la predicción sobre parada y línea.")
    else:
        opciones_paradas_ml = [
            f"{row_p['stop_id']} — {row_p['stop_name']} (Líneas: {row_p.get('lineas', '-')})"
            for _, row_p in df_paradas.iterrows()
        ]
        idx_def_ml = 0
        for i_p, etq_p in enumerate(opciones_paradas_ml):
            if etq_p.startswith("923 "):
                idx_def_ml = i_p
                break

        col_sel_ml1, col_sel_ml2, col_sel_ml3 = st.columns((1.3, 0.8, 1.3))
        with col_sel_ml1:
            etiqueta_ml_orig = st.selectbox(
                "1. Parada de subida (origen):",
                options=opciones_paradas_ml,
                index=idx_def_ml,
                key="ml_select_origen",
            )
        stop_ml_orig = etiqueta_ml_orig.split(" — ")[0].strip().upper()
        fila_parada_ml = df_paradas[df_paradas["stop_id"] == stop_ml_orig].iloc[0]

        lineas_disp_ml = [
            x.strip().upper()
            for x in str(fila_parada_ml.get("lineas", "")).split(",")
            if x.strip()
        ] or ["001"]

        with col_sel_ml2:
            linea_ml_sel = st.selectbox(
                "2. Línea EMT:",
                options=lineas_disp_ml,
                index=0,
                key="ml_select_linea",
            )
        linea_ml_norm = linea_ml_sel.zfill(3) if linea_ml_sel.isdigit() else linea_ml_sel

        # Filtrar paradas posteriores de esa línea desde stop_ml_orig hasta cabecera final
        opciones_bajada_ml = ["(Cualquier destino de la línea)"]
        if not df_recorridos.empty:
            rec_linea = df_recorridos[
                df_recorridos["line"].astype(str).str.strip().str.upper().isin([linea_ml_sel, linea_ml_norm])
            ].copy()
            rec_linea["stop_id_norm"] = rec_linea["stop_id"].astype(str).str.strip().str.upper()
            en_origen = rec_linea[rec_linea["stop_id_norm"] == stop_ml_orig]
            if not en_origen.empty:
                dir_sel = en_origen.iloc[0]["direction_id"]
                seq_orig = int(en_origen.iloc[0]["stop_sequence"])
                posteriores = (
                    rec_linea[(rec_linea["direction_id"] == dir_sel) & (rec_linea["stop_sequence"] > seq_orig)]
                    .sort_values("stop_sequence")
                )
                mapa_nombres_p = dict(zip(df_paradas["stop_id"].astype(str), df_paradas["stop_name"].astype(str)))
                for _, r_post in posteriores.iterrows():
                    s_post = r_post["stop_id_norm"]
                    nom_post = mapa_nombres_p.get(s_post, s_post)
                    opciones_bajada_ml.append(f"{s_post} — {nom_post} (Parada #{int(r_post['stop_sequence'])})")

        with col_sel_ml3:
            etiqueta_ml_dest = st.selectbox(
                "3. Parada de bajada en el recorrido:",
                options=opciones_bajada_ml,
                index=0,
                key="ml_select_destino",
            )
        stop_ml_dest = (
            None
            if etiqueta_ml_dest.startswith("(")
            else etiqueta_ml_dest.split(" — ")[0].strip().upper()
        )

        btn_predecir_ml = st.button(
            "🎯 Consultar autobuses y calcular predicción en vivo",
            type="primary",
            key="btn_ml_consultar_vivo",
        )

        # Tráfico en vivo específico alrededor de stop_ml_orig (<= 500 m)
        carga_viva_ml: float | None = None
        sensores_cerca_ml = 0
        df_traf_ml = df_traf_global if not error_traf_global and not df_traf_global.empty else pd.DataFrame()

        if isinstance(df_traf_ml, pd.DataFrame) and not df_traf_ml.empty and {"lat", "lon", "carga"}.issubset(df_traf_ml.columns):
            lat_o = float(fila_parada_ml["stop_lat"])
            lon_o = float(fila_parada_ml["stop_lon"])
            dlat_t = np.radians(df_traf_ml["lat"].to_numpy(dtype=float) - lat_o)
            dlon_t = np.radians(df_traf_ml["lon"].to_numpy(dtype=float) - lon_o)
            a_t = (
                np.sin(dlat_t / 2.0) ** 2
                + np.cos(np.radians(lat_o))
                * np.cos(np.radians(df_traf_ml["lat"].to_numpy(dtype=float)))
                * np.sin(dlon_t / 2.0) ** 2
            )
            dists_t = 6_371_000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a_t, 0.0, 1.0)))
            mask_500 = (dists_t <= 500.0) & df_traf_ml["carga"].notna().to_numpy()
            sensores_cerca_ml = int(np.sum(dists_t <= 500.0))
            if np.any(mask_500):
                pesos_t = 1.0 / np.maximum(dists_t[mask_500], 10.0) ** 2
                cargas_t = df_traf_ml.loc[mask_500, "carga"].to_numpy(dtype=float)
                carga_viva_ml = float(np.sum(cargas_t * pesos_t) / np.sum(pesos_t))

        m_test = artefacto_ml.get("metricas_test") or {}
        meteo_ml = datos_live.get("meteo_actual") or {}
        temp_vivo = float(meteo_ml["temperatura_c"] if meteo_ml.get("temperatura_c") is not None else 12.0)
        hum_vivo = float(meteo_ml["humedad_relativa_pct"] if meteo_ml.get("humedad_relativa_pct") is not None else 60.0)
        precip_vivo = float(meteo_ml["precipitacion_mm"] if meteo_ml.get("precipitacion_mm") is not None else 0.0)
        viento_vivo = float(meteo_ml["viento_velocidad_kmh"] if meteo_ml.get("viento_velocidad_kmh") is not None else 8.0)

        c_ctx1, c_ctx2, c_ctx3, c_ctx4 = st.columns(4)
        c_ctx1.metric(
            "Modelo activo en producción",
            f"{artefacto_ml.get('algoritmo', 'LightGBM')}",
            delta=f"R² Test: {m_test.get('r2', 0.0):.3f} | Acierto ±2m: {m_test.get('pct_dentro_2min', 0.0):.1f}%",
            delta_color="off",
        )
        c_ctx2.metric(
            "Tráfico entorno IDW (<= 500 m)",
            f"{carga_viva_ml:.1f} %" if carga_viva_ml is not None else "Sin boletín <15m",
            delta=f"{sensores_cerca_ml} sensores próximos",
            delta_color="off",
        )
        c_ctx3.metric(
            "Meteorología Madrid-Retiro",
            f"{temp_vivo:.1f} °C",
            delta=f"Lluvia: {precip_vivo:.1f} mm | Viento: {viento_vivo:.0f} km/h",
            delta_color="off",
        )
        tipo_hoy_ml, hora_hoy_ml = extraer_contexto_madrid(None)
        c_ctx4.metric(
            "Contexto horario Madrid",
            f"{int(hora_hoy_ml):02d}:{int((hora_hoy_ml % 1) * 60):02d} h",
            delta=tipo_hoy_ml,
            delta_color="off",
        )

        st.divider()

        mapa_jornada = {
            "LABORABLE": "LABORABLE",
            "VIERNES": "VIERNES_VISPERA",
            "SABADO": "FIN_DE_SEMANA",
            "FESTIVO": "FIN_DE_SEMANA",
        }
        jornada_actual_ml = mapa_jornada.get(tipo_hoy_ml, "LABORABLE")

        def _evaluar_buses_reales(
            df_buses_raw: pd.DataFrame,
            col_stop_ref: str = "stop_id",
        ) -> pd.DataFrame:
            filas_eval = []
            for _, row_b in df_buses_raw.iterrows():
                s_id = str(row_b[col_stop_ref]).strip().upper()
                l_cod = str(row_b["line"]).strip().upper()
                l_norm = l_cod.zfill(3) if l_cod.isdigit() else l_cod
                est_sec = float(row_b["estimate_arrive_sec"])
                dist_m = float(row_b.get("distance_bus_m") or max(100.0, est_sec * 3.5))

                p_info = df_paradas[df_paradas["stop_id"] == s_id]
                if not p_info.empty:
                    dist_km0 = float(
                        calcular_distancia_haversine(
                            float(p_info.iloc[0]["stop_lat"]),
                            float(p_info.iloc[0]["stop_lon"]),
                            40.4168,
                            -3.7038,
                        )
                    )
                    n_lin_p = len(
                        [x for x in str(p_info.iloc[0].get("lineas", "")).split(",") if x.strip()]
                    )
                else:
                    dist_km0 = 3500.0
                    n_lin_p = 1

                hw_sec = 600.0
                if not df_frecuencias.empty:
                    sub_f = df_frecuencias[
                        (df_frecuencias["line"].astype(str).str.strip().str.upper().isin([l_cod, l_norm]))
                        & (df_frecuencias["tipo_dia"] == tipo_hoy_ml)
                        & (df_frecuencias["hora"] == int(hora_hoy_ml) % 24)
                    ]
                    if not sub_f.empty:
                        hw_sec = float(sub_f["headway_min"].median()) * 60.0

                res_p = predecir_exceso_espera_punto(
                    artefacto_ml,
                    line=l_norm,
                    tipo_jornada=jornada_actual_ml,
                    hora_decimal_madrid=float(hora_hoy_ml),
                    headway_teorico_seg=hw_sec,
                    distance_bus_m=dist_m,
                    distancia_centro_km0_m=dist_km0,
                    en_alta_densidad_m30=(dist_km0 <= 4500.0),
                    hub_conectividad_parada=max(1, n_lin_p),
                    trafico_carga_entorno=carga_viva_ml,
                    trafico_n_sensores_radio=max(0, int(sensores_cerca_ml)),
                    trafico_dist_sensor_cercano_m=140.0 if sensores_cerca_ml > 0 else None,
                    temperatura_c=temp_vivo,
                    humedad_relativa_pct=hum_vivo,
                    precipitacion_mm=precip_vivo,
                    viento_velocidad_kmh=viento_vivo,
                )

                emt_min = est_sec / 60.0
                ia_min = max(0.2, emt_min + (float(res_p["exceso_espera_seg"]) / 60.0) * 0.35)
                diff_min = ia_min - emt_min

                if diff_min >= 2.0:
                    sem = "🔴 Retraso elevado previsto"
                elif diff_min >= 0.7:
                    sem = "🟠 Demora moderada prevista"
                else:
                    sem = "🟢 En hora según modelo IA"

                fila_out = {
                    "Parada subida": f"{s_id} · {row_b.get('nombre_subida', fila_parada_ml['stop_name'])}",
                    "Línea": l_norm,
                    "Destino": str(row_b.get("destination", "-")),
                    "Distancia GPS (m)": int(round(dist_m)),
                    "Tiempo EMT Oficial (min)": round(emt_min, 1),
                    "Predicción IA (min)": round(ia_min, 1),
                    "Diferencia IA vs EMT (min)": round(diff_min, 1),
                    "Diagnóstico": sem,
                }
                if "nombre_bajada" in row_b and pd.notna(row_b["nombre_bajada"]):
                    fila_out["Parada bajada (Destino)"] = f"{row_b['stop_bajada']} · {row_b['nombre_bajada']}"
                    fila_out["Caminata total (m)"] = int(row_b["caminata_total_m"])
                elif "dist_origen_m" in row_b and pd.notna(row_b["dist_origen_m"]):
                    fila_out["Distancia a pie (m)"] = int(row_b["dist_origen_m"])
                filas_eval.append(fila_out)
            return pd.DataFrame(filas_eval)
        clave_consulta_ml = f"{stop_ml_orig}|{linea_ml_norm}"
        if btn_predecir_ml:
            if not salud_fuentes["emt"]["ok"]:
                st.error("El servicio en vivo de EMT no está disponible en este instante.")
            else:
                try:
                    with st.spinner(f"Consultando llegadas en directo para la parada {stop_ml_orig}..."):
                        resp_ml_vivo = consultar_parada_en_vivo(URL_API_PARADA, stop_ml_orig)
                    st.session_state["ml_ultima_clave"] = clave_consulta_ml
                    st.session_state["ml_ultima_resp"] = resp_ml_vivo
                    cargar_datos_en_vivo.clear()
                    st.rerun()
                except Exception as exc_ml:
                    st.error(f"No se pudo consultar la parada {stop_ml_orig} en vivo: {exc_ml}")

        if st.session_state.get("ml_ultima_clave") != clave_consulta_ml:
            st.info(
                "👆 Selecciona tu **parada de subida**, la **línea EMT** y la **parada de bajada**, "
                "y pulsa **Consultar autobuses y calcular predicción en vivo** para obtener la estimación en directo."
            )
        else:
            resp_guardada = st.session_state.get("ml_ultima_resp") or {}
            lista_vivas = []
            for item_l in resp_guardada.get("llegadas") or []:
                fila_l = dict(item_l)
                fila_l.setdefault("stop_id", stop_ml_orig)
                lista_vivas.append(fila_l)

            df_lleg_todas = pd.DataFrame(lista_vivas) if lista_vivas else pd.DataFrame()
            df_buses_parada = pd.DataFrame()
            if not df_lleg_todas.empty:
                tmp_p = df_lleg_todas.copy()
                tmp_p["estimate_arrive_sec"] = pd.to_numeric(tmp_p["estimate_arrive_sec"], errors="coerce")
                tmp_p["line_norm"] = tmp_p["line"].astype(str).str.strip().str.upper().apply(
                    lambda x: x.zfill(3) if x.isdigit() else x
                )
                df_activos_stop = (
                    tmp_p[tmp_p["estimate_arrive_sec"].between(1, 7200)]
                    .drop_duplicates(subset=["line_norm", "bus_id", "estimate_arrive_sec"])
                    .sort_values("estimate_arrive_sec")
                )
                mostrando_otras_lineas = False
                df_buses_parada = df_activos_stop[df_activos_stop["line_norm"] == linea_ml_norm]
                if df_buses_parada.empty and not df_activos_stop.empty:
                    st.info(
                        f"La **Línea {linea_ml_norm}** no tiene autobuses en ruta ahora mismo hacia esta parada, "
                        "pero sí hay vehículos activos en otras líneas de esta misma marquesina:"
                    )
                    df_buses_parada = df_activos_stop
                    mostrando_otras_lineas = True

            if not df_buses_parada.empty:
                if mostrando_otras_lineas:
                    st.markdown(
                        f"#### 🚏 Próximos autobuses activos en Parada {stop_ml_orig} ({fila_parada_ml['stop_name']})"
                    )
                else:
                    subtitulo_dest = f" → bajada en **{stop_ml_dest}**" if stop_ml_dest else ""
                    st.markdown(
                        f"#### 🚏 Próximos autobuses de la Línea {linea_ml_norm} en Parada {stop_ml_orig} ({fila_parada_ml['stop_name']}){subtitulo_dest}"
                    )

                df_pred_directa = _evaluar_buses_reales(df_buses_parada.head(6))

                cols_cards = st.columns(min(3, len(df_pred_directa)))
                for idx_c, col_card in enumerate(cols_cards):
                    r_c = df_pred_directa.iloc[idx_c]
                    with col_card:
                        st.info(
                            f"**Línea {r_c['Línea']}** → {r_c['Destino']} *(a {r_c['Distancia GPS (m)']} m)*\n\n"
                            f"• **Marquesina EMT:** `{r_c['Tiempo EMT Oficial (min)']:.1f} min`\n"
                            f"• **Predicción IA:** **`{r_c['Predicción IA (min)']:.1f} min`** "
                            f"(`{r_c['Diferencia IA vs EMT (min)']:+.1f} min`)\n"
                            f"• {r_c['Diagnóstico']}"
                        )

                st.dataframe(
                    df_pred_directa.drop(columns=["Parada subida"]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.warning(
                    f"En este instante no hay autobuses de la **Línea {linea_ml_norm}** en aproximación hacia la "
                    f"**Parada {stop_ml_orig} ({fila_parada_ml['stop_name']})** (pueden estar en cabecera o fuera de horario de servicio)."
                )
                ult_d1 = datos_live.get("ultimas_llegadas") or []
                df_d1_alt = pd.DataFrame(ult_d1) if isinstance(ult_d1, list) and ult_d1 else pd.DataFrame()
                es_noche = (hora_hoy_ml >= 0.5) and (hora_hoy_ml < 5.75)
                df_rec_compat = df_recorridos.rename(columns={"direction_id": "direction"})
                modo_alt, df_alt = buscar_alternativas_en_vivo(
                    stop_origen_id=stop_ml_orig,
                    stop_dest_id=stop_ml_dest,
                    df_paradas=df_paradas,
                    df_lineas_paradas=df_rec_compat,
                    df_llegadas_vivas=df_d1_alt,
                    es_horario_nocturno=es_noche,
                    radio_caminata_m=800.0,
                    max_opciones=5,
                )
                # Filtrar estrictamente alternativas caminables <= 800 m
                if not df_alt.empty and "dist_origen_m" in df_alt.columns:
                    df_alt = df_alt[df_alt["dist_origen_m"] <= 800]

                if not df_alt.empty:
                    st.markdown("#### 🧭 Alternativas cercanas a pie (<= 800 m) con buses activos ahora mismo")
                    df_pred_alt = _evaluar_buses_reales(df_alt)
                    st.dataframe(df_pred_alt, width="stretch", hide_index=True)

# --- Pestaña 4: Salud del Sistema y Auditoría GTFS ---
with tab_salud:
    st.subheader("Latido del Sistema Serverless 24/7 (Cloudflare Workers + D1)")
    if error_live:
        st.error(
            f"No se pudo conectar con el servicio en tiempo real ({error_live})."
        )
    else:
        meteo_s = datos_live.get("meteo_actual") or {}
        trafico_s = datos_live.get("trafico_actual") or {}
        cuota_cron = datos_live.get("estado_cuota_emt") or {}
        cuota_web = datos_live.get("estado_cuota_web") or {}
        limites = datos_live.get("limites_emt") or {}

        lim_cron = int(limites.get("cron_diario", 4800))
        lim_web = int(limites.get("web_diario", 150))
        hechas_cron = int(cuota_cron.get("peticiones_realizadas", 0))
        hechas_web = int(cuota_web.get("peticiones_realizadas", 0))

        st.info(
            f"Último pulso del servidor: "
            f"**{formatear_hora_madrid(datos_live.get('generado_utc'))}** "
            "(hora local de Madrid)"
        )

        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            "📡 Cuota Recolector 24/7",
            f"{hechas_cron:,} / {lim_cron:,}".replace(",", "."),
            f"Parada índice: {cuota_cron.get('indice_parada_actual', 0)}",
        )
        s2.metric(
            "🔎 Cuota Consultas Web",
            f"{hechas_web} / {lim_web}",
            "Cupo protegido (reinicio 00:00 UTC)",
        )
        hora_traf_s = formatear_hora_madrid(
            trafico_s.get("timestamp_captura_utc")
        ).split(" ")[-1]
        kb_traf_s = round(
            (trafico_s.get("tamano_bytes_original") or 0) / 1024, 1
        )
        s3.metric("🚦 Último pulso Tráfico", hora_traf_s, f"{kb_traf_s} KB XML")
        hora_met_s = formatear_hora_madrid(
            meteo_s.get("timestamp_captura_utc")
        ).split(" ")[-1]
        temp_s = meteo_s.get("temperatura_c")
        s4.metric(
            "🌡️ Último pulso AEMET",
            hora_met_s,
            f"{temp_s:.1f} °C" if temp_s is not None else "N/D",
        )
    st.markdown("##### 🩺 Estado de Disponibilidad de Fuentes Externas")
    e1, e2, e3, e4 = st.columns(4)
    e1.write(salud_fuentes["emt"]["mensaje"].split(":")[0].replace("**", ""))
    e2.write(salud_fuentes["gtfs"]["mensaje"].split(":")[0].replace("**", ""))
    e3.write(salud_fuentes["trafico"]["mensaje"].split("(")[0])
    e4.write(salud_fuentes["meteo"]["mensaje"].split("(")[0])

    st.divider()
    st.subheader(
        "Control de Versiones Oficiales del Catálogo GTFS (EMT Madrid)"
    )
    try:
        historial_gtfs, origen_gtfs_hist = cargar_historial_gtfs()
        st.caption(f"Origen de datos: **{origen_gtfs_hist}**")
        if historial_gtfs:
            vigente = historial_gtfs[-1]
            c1, c2, c3 = st.columns([1, 1.4, 1.4])
            c1.metric(
                "📦 Versión GTFS vigente", vigente.get("version_tag", "N/D")
            )
            c2.metric(
                "📅 Fecha de detección",
                formatear_hora_madrid(vigente.get("detectado_utc")),
            )
            c3.metric(
                "🔍 Última verificación",
                formatear_hora_madrid(
                    vigente.get("ultima_verificacion_utc")
                    or vigente.get("detectado_utc")
                ),
            )

            if not salud_fuentes["gtfs"]["ok"]:
                st.warning(salud_fuentes["gtfs"]["mensaje"])

            for item in reversed(historial_gtfs):
                v_tag = item.get("version_tag", "N/D")
                det = formatear_hora_madrid(item.get("detectado_utc"))
                rev = formatear_hora_madrid(
                    item.get("ultima_verificacion_utc") or item.get("detectado_utc")
                )
                tabs = ", ".join(item.get("tablas_modificadas") or ("Inicial",))
                zip_ruta = item.get("ruta_zip", "Inicial")

                with st.expander(f"📦 Versión GTFS: {v_tag} (Detectada: {det})"):
                    col_h1, col_h2 = st.columns(2)
                    col_h1.write(f"**Última revisión:** {rev}")
                    col_h1.write(f"**Tablas modificadas:** {tabs}")
                    col_h2.write(f"**Snapshot ZIP remoto:** `{zip_ruta}`")

                    # Mostrar resumen de cambios (diff) si existe
                    diff = item.get("resumen_cambios")
                    if diff:
                        st.markdown("**📊 Resumen de Cambios (Diff frente a versión previa):**")
                        d1, d2, d3, d4 = st.columns(4)
                        d1.metric("Total Paradas", f"{diff.get('total_paradas', 0):,}".replace(",", "."))
                        d2.metric("Total Líneas", f"{diff.get('total_lineas', 0)}")
                        d3.metric("Delta Viajes", f"{diff.get('viajes_delta', 0):+d}")
                        d4.metric("Delta Frecuencias", f"{diff.get('frecuencias_delta', 0):+d}")

                    # Mostrar cuarentenas auditadas si existen
                    cuar = item.get("cuarentenas")
                    if cuar:
                        st.markdown("**🛡️ Auditoría de Cuarentenas e Incidencias en este ZIP:**")
                        filas_c = [
                            {"Tabla": tbl, "Registros afectados": info.get("cantidad", 0), "Motivo": info.get("motivo", "")}
                            for tbl, info in cuar.items()
                        ]
                        st.dataframe(pd.DataFrame(filas_c), use_container_width=True, hide_index=True)
                    elif v_tag != "20261118_inicial":
                        st.caption("Sin incidencias de cuarentena registradas en esta versión.")
        else:
            st.info(
                "Aún no hay registros en el historial. Aparecerán "
                "automáticamente tras la próxima ejecución programada."
            )
    except Exception as exc:
        st.warning(f"No se pudo cargar el historial ({exc}).")
