"""
Cuadro de Mando Ciudadano en Tiempo Real — Puntualidad EMT Madrid.
Interfaz pública enfocada al viajero:
1) Consulta unificada de llegadas en directo, predicción de demora IA (LightGBM)
   y trazado estilo Citymapper con mapa de calor de congestión del corredor.
2) Mapa de calor del tráfico urbano de Madrid en tiempo real.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.modelos import (  # noqa: E402
    cargar_artefacto_modelo,
    predecir_exceso_espera_punto,
)
from src.servicios_live import (  # noqa: E402
    evaluar_salud_fuentes,
    fetch_catalogo_gtfs,
    fetch_datos_en_vivo,
    fetch_historial_gtfs,
    fetch_parada_en_vivo,
    fetch_trafico_en_vivo,
    obtener_config_hf,
    registrar_prediccion_online,
)
from src.utils import (  # noqa: E402
    calcular_distancia_haversine,
    extraer_contexto_madrid,
    formatear_hora_madrid,
)

USA_SCATTERMAP = hasattr(go, "Scattermap")
ESTILO_OSM_GRIS: dict[str, Any] = {
    "version": 8,
    "sources": {
        "osm": {
            "type": "raster",
            "tiles": ["https://tile" + ".openstreetmap.org/" + "{z}/{x}/{y}.png"],
            "tileSize": 256,
            "attribution": "© OpenStreetMap contributors · © CARTO",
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
    page_title="EMT Madrid · Llegadas y Predicción en Tiempo Real",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="collapsed",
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

@st.cache_data(ttl=120)
def cargar_datos_en_vivo() -> dict[str, Any]:
    return fetch_datos_en_vivo()

@st.cache_data(ttl=120)
def consultar_parada_en_vivo(stop_id: str) -> dict[str, Any]:
    return fetch_parada_en_vivo(stop_id)

@st.cache_data(ttl=300)
def cargar_trafico_en_vivo() -> tuple[pd.DataFrame, str | None]:
    return fetch_trafico_en_vivo()

@st.cache_data(ttl=3600)
def cargar_catalogo_gtfs() -> dict[str, pd.DataFrame]:
    ds_id, token = obtener_config_hf(st.secrets)
    return fetch_catalogo_gtfs(ds_id, token)

@st.cache_data(ttl=1800)
def cargar_historial_gtfs() -> tuple[list[dict[str, Any]], str]:
    ds_id, token = obtener_config_hf(st.secrets)
    return fetch_historial_gtfs(ds_id, token)

def _resolver_archivo_champion() -> str:
    puntero = ROOT_DIR / "models" / "modelo_activo.json"
    if puntero.exists():
        try:
            import json

            datos_p = json.loads(puntero.read_text(encoding="utf-8"))
            arch = str(datos_p.get("archivo_joblib", "")).strip()
            if arch and (ROOT_DIR / "models" / arch).exists():
                return arch
        except Exception:
            pass
    return "nivel_3_meteo_emt_exceso_espera_seg.joblib"

@st.cache_resource(show_spinner="Cargando modelo predictivo vigente...")
def obtener_modelo_ml(
    nombre_archivo: str | None = None,
) -> dict[str, Any] | None:
    archivo_final = nombre_archivo or _resolver_archivo_champion()
    ruta = ROOT_DIR / "models" / archivo_final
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
    return (
        go.Scattermap(**kwargs) if USA_SCATTERMAP else go.Scattermapbox(**kwargs)
    )

def traza_densidad_mapa(**kwargs: Any) -> Any:
    return (
        go.Densitymap(**kwargs) if USA_SCATTERMAP else go.Densitymapbox(**kwargs)
    )

# --- Carga compartida inicial ---
datos_live: dict[str, Any] = {}
try:
    datos_live = cargar_datos_en_vivo()
except Exception:
    datos_live = {}

df_traf_global = pd.DataFrame()
ts_traf_global: str | None = None
error_traf_global: str | None = None
try:
    df_traf_global, ts_traf_global = cargar_trafico_en_vivo()
except Exception as exc:
    error_traf_global = str(exc)

catalogo: dict[str, pd.DataFrame] = {}
error_catalogo: str | None = None
try:
    catalogo = cargar_catalogo_gtfs()
except Exception as exc:
    error_catalogo = str(exc)

historial_gtfs: list[dict[str, Any]] = []
try:
    historial_gtfs, _ = cargar_historial_gtfs()
except Exception:
    historial_gtfs = []

salud_fuentes = evaluar_salud_fuentes(datos_live, historial_gtfs)
artefacto_ml = obtener_modelo_ml()

with st.sidebar:
    st.markdown("### 🚌 EMT Madrid en Vivo")
    st.caption(
        "Consulta tiempos oficiales de llegada, predicción de demora mediante "
        "Machine Learning y estado del tráfico urbano en tiempo real."
    )
    st.divider()
    st.markdown("**Guía de diagnóstico IA:**")
    st.markdown(
        "- 🟢 **En hora:** Llegada alineada con la programación.\n"
        "- 🟠 **Demora moderada:** Posible retraso leve (+0,7 a +2 min).\n"
        "- 🔴 **Retraso elevado:** Congestión o incidencia (+2 min o más)."
    )
    st.divider()
    st.markdown(
        "📁 [Código fuente y arquitectura en GitHub](https://github.com/HerasDuarte/Proyecto_puntualidad_emt)"
    )

st.title("🚌 EMT Madrid · Llegadas en Directo y Predicción IA")
st.caption(
    "Telemetría en tiempo real · Predicción mediante LightGBM · Powered by EMT de Madrid"
)

tab_viajero, tab_trafico = st.tabs(
    (
        "🚌 Tu Parada y Predicción en Vivo",
        "🚦 Tráfico en Vivo (Madrid)",
    )
)

# ==============================================================================
# PESTAÑA 1: TU PARADA Y PREDICCIÓN EN VIVO (FLUJO UNIFICADO)
# ==============================================================================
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
        hum_act = meteo.get("humedad_relativa_pct")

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

        c_sel1, c_sel2, c_sel3 = st.columns((1.45, 0.75, 1.35))
        with c_sel1:
            parada_elegida = st.selectbox(
                "1. Parada de subida (origen):",
                etiquetas,
                index=idx_defecto,
                key="viajero_stop_origen",
            )
        stop_sel = parada_elegida.split(" — ", 1)[0].strip()
        fila_parada = df_paradas_con_linea.loc[
            df_paradas_con_linea["stop_id"] == stop_sel
        ].iloc[0]

        lineas_de_parada = [
            x.strip()
            for x in str(fila_parada["lineas"]).split(",")
            if x.strip()
        ] or ["001"]

        with c_sel2:
            linea_sel = st.selectbox(
                "2. Línea EMT:",
                lineas_de_parada,
                index=0,
                key="viajero_linea",
            )
        linea_norm = linea_sel.zfill(3) if linea_sel.isdigit() else linea_sel

        # Sentido oficial de la línea que contiene la parada seleccionada
        sentidos_linea = df_lineas.loc[df_lineas["line"] == linea_sel].copy()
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

        if not sentidos_linea.empty:
            fila_sentido = sentidos_linea.iloc[idx_sentido]
            dir_sel = int(fila_sentido["direction_id"])
            shape_sel = str(fila_sentido["shape_id"])
        else:
            dir_sel = 0
            shape_sel = ""

        df_rec_linea = df_recorridos.loc[
            (df_recorridos["line"] == linea_sel)
            & (df_recorridos["direction_id"] == dir_sel)
        ].sort_values("stop_sequence")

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
        with c_sel3:
            dest_lbl = st.selectbox(
                "3. Parada de bajada opcional:",
                opciones_dest,
                key="viajero_stop_destino",
            )
        stop_dest = (
            None
            if dest_lbl.startswith("(")
            else dest_lbl.split(" — ", 1)[0].strip()
        )

        # Contexto inmediato de clima y tráfico alrededor de la parada (< 600 m)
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

        clave_consulta = f"{stop_sel}|{linea_norm}"
        if st.button(
            "🔍 Ver llegadas en directo y predicción IA",
            type="primary",
            key="btn_viajero_unificado",
        ):
            if not salud_fuentes["emt"]["ok"]:
                st.warning(salud_fuentes["emt"]["mensaje"])
            else:
                try:
                    with st.spinner(
                        f"Consultando llegadas en directo para la parada {stop_sel}..."
                    ):
                        resp_vivo = consultar_parada_en_vivo(stop_sel)
                    st.session_state["viajero_ultima_clave"] = clave_consulta
                    st.session_state["viajero_ultima_resp"] = resp_vivo
                    cargar_datos_en_vivo.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error al consultar la parada ({exc}).")

        if st.session_state.get("viajero_ultima_clave") != clave_consulta:
            st.info(
                "👆 Pulsa **Ver llegadas en directo y predicción IA** para obtener "
                "los tiempos oficiales de la EMT junto con la estimación ajustada por nuestro modelo predictivo."
            )
        else:
            resp_par = st.session_state.get("viajero_ultima_resp") or {}
            if resp_par.get("cupo_web_agotado"):
                st.warning(
                    "⚠️ **Consultas en directo pausadas temporalmente por límite diario.** "
                    "Puedes seguir consultando los horarios oficiales GTFS y el mapa de tráfico."
                )

            lleg_par = resp_par.get("llegadas") or []
            if not lleg_par:
                st.info(
                    "No hay estimaciones de llegada disponibles ahora mismo para esta parada."
                )
            else:
                df_lp = pd.DataFrame(lleg_par)
                df_lp["estimate_arrive_sec"] = pd.to_numeric(
                    df_lp["estimate_arrive_sec"], errors="coerce"
                )
                df_lp["line_norm"] = (
                    df_lp["line"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .apply(lambda x: x.zfill(3) if x.isdigit() else x)
                )
                df_activos = (
                    df_lp[df_lp["estimate_arrive_sec"].between(1, 7200)]
                    .drop_duplicates(subset=["line_norm", "bus_id", "estimate_arrive_sec"])
                    .sort_values("estimate_arrive_sec")
                )

                mostrando_otras = False
                df_mostrar = df_activos[df_activos["line_norm"] == linea_norm]
                if df_mostrar.empty and not df_activos.empty:
                    st.info(
                        f"La **Línea {linea_norm}** no tiene autobuses en ruta ahora mismo hacia esta parada, "
                        "pero sí hay vehículos activos en otras líneas de esta misma marquesina:"
                    )
                    df_mostrar = df_activos
                    mostrando_otras = True

                if df_mostrar.empty:
                    st.warning(
                        "Los vehículos reportados en esta parada permanecen estacionados en cabecera."
                    )
                else:
                    tipo_hoy, hora_hoy = extraer_contexto_madrid(None)
                    mapa_jornada = {
                        "LABORABLE": "LABORABLE",
                        "VIERNES": "VIERNES_VISPERA",
                        "SABADO": "FIN_DE_SEMANA",
                        "FESTIVO": "FIN_DE_SEMANA",
                    }
                    jornada_act = mapa_jornada.get(tipo_hoy, "LABORABLE")
                    dist_km0 = float(
                        calcular_distancia_haversine(
                            float(fila_parada["stop_lat"]),
                            float(fila_parada["stop_lon"]),
                            40.4168,
                            -3.7038,
                        )
                    )

                    filas_tabla = []
                    for _, rb in df_mostrar.head(6).iterrows():
                        l_cod = str(rb["line_norm"])
                        est_s = float(rb["estimate_arrive_sec"])
                        dist_b = float(
                            rb.get("distance_bus_m") or max(100.0, est_s * 3.5)
                        )
                        emt_min = round(est_s / 60.0, 1)

                        hw_s = 600.0
                        if not df_frecuencias.empty:
                            sub_f = df_frecuencias[
                                (
                                    df_frecuencias["line"]
                                    .astype(str)
                                    .str.strip()
                                    .str.upper()
                                    .isin([l_cod, l_cod.lstrip("0")])
                                )
                                & (df_frecuencias["tipo_dia"] == tipo_hoy)
                                & (df_frecuencias["hora"] == int(hora_hoy) % 24)
                            ]
                            if not sub_f.empty:
                                hw_s = float(sub_f["headway_min"].median()) * 60.0

                        if artefacto_ml is not None:
                            res_ia = predecir_exceso_espera_punto(
                                artefacto_ml,
                                line=l_cod,
                                tipo_jornada=jornada_act,
                                hora_decimal_madrid=float(hora_hoy),
                                headway_teorico_seg=hw_s,
                                distance_bus_m=dist_b,
                                distancia_centro_km0_m=dist_km0,
                                en_alta_densidad_m30=(dist_km0 <= 4500.0),
                                hub_conectividad_parada=max(1, len(lineas_de_parada)),
                                trafico_carga_entorno=carga_entorno,
                                trafico_n_sensores_radio=sensores_cerca,
                                trafico_dist_sensor_cercano_m=140.0
                                if sensores_cerca > 0
                                else None,
                                temperatura_c=float(temp_act)
                                if temp_act is not None
                                else 12.0,
                                humedad_relativa_pct=float(hum_act)
                                if hum_act is not None
                                else 60.0,
                                precipitacion_mm=float(lluvia_act)
                                if lluvia_act is not None
                                else 0.0,
                                viento_velocidad_kmh=float(viento_act)
                                if viento_act is not None
                                else 8.0,
                            )
                            ia_min = round(
                                max(
                                    0.2,
                                    emt_min
                                    + (float(res_ia["exceso_espera_seg"]) / 60.0)
                                    * 0.35,
                                ),
                                1,
                            )
                            factores_ia = str(res_ia.get("explicacion_shap", "")).strip()
                        else:
                            ia_min = emt_min
                            factores_ia = ""

                        diff_min = round(ia_min - emt_min, 1)
                        if diff_min >= 2.0:
                            diag = "🔴 Retraso elevado previsto"
                        elif diff_min >= 0.7:
                            diag = "🟠 Demora moderada prevista"
                        else:
                            diag = "🟢 En hora según modelo IA"

                        puntos_ocup = 0
                        motivos_ocup: list[str] = []
                        if hw_s > 0 and ((emt_min * 60.0) / hw_s) >= 1.35:
                            puntos_ocup += 2
                            motivos_ocup.append("intervalo acumulado")
                        if jornada_act == "LABORABLE" and (
                            7.5 <= float(hora_hoy) <= 9.5
                            or 13.5 <= float(hora_hoy) <= 15.5
                            or 18.0 <= float(hora_hoy) <= 20.5
                        ):
                            puntos_ocup += 1
                            motivos_ocup.append("hora punta")
                        if lluvia_act is not None and float(lluvia_act) > 0.0:
                            puntos_ocup += 1
                            motivos_ocup.append("lluvia")
                        if dist_km0 <= 4500.0:
                            puntos_ocup += 1

                        if puntos_ocup >= 3:
                            ocup_txt = "🔴 Alta"
                        elif puntos_ocup >= 2:
                            ocup_txt = "🟡 Media"
                        else:
                            ocup_txt = "🟢 Baja"
                        if motivos_ocup:
                            ocup_txt += f" ({', '.join(motivos_ocup)})"

                        filas_tabla.append(
                            {
                                "Línea": l_cod,
                                "Destino": str(rb.get("destination", "-")),
                                "Distancia (m)": int(round(dist_b)),
                                "Tiempo EMT Oficial (min)": emt_min,
                                "Predicción IA (min)": ia_min,
                                "Diferencia (min)": diff_min,
                                "Diagnóstico IA": diag,
                                "Factores IA": factores_ia,
                                "Ocupación estimada": ocup_txt,
                            }
                        )

                    def _fmt_seg(segundos: float) -> str:
                        s_tot = max(0, int(round(segundos)))
                        if s_tot <= 20:
                            return "Llegada inminente"
                        mins, segs = divmod(s_tot, 60)
                        if mins == 0:
                            return f"Pasará en {segs} seg"
                        if segs == 0:
                            return f"Pasará en {mins} min"
                        return f"Pasará en {mins} min {segs:02d} seg"

                    ahora_mad_dt = datetime.now(ZoneInfo("Europe/Madrid"))
                    df_res_viajero = pd.DataFrame(filas_tabla)
                    if not df_res_viajero.empty:
                        primera_f = df_res_viajero.iloc[0]
                        registrar_prediccion_online(
                            stop_id=str(stop_sel),
                            line=str(primera_f["Línea"]),
                            destination=str(primera_f["Destino"]),
                            distance_bus_m=float(primera_f["Distancia (m)"]),
                            pred_emt_seg=float(primera_f["Tiempo EMT Oficial (min)"]) * 60.0,
                            pred_ia_seg=float(primera_f["Predicción IA (min)"]) * 60.0,
                        )

                    if mostrando_otras:
                        st.markdown(
                            f"#### 🚏 Próximos autobuses en Parada {stop_sel} · {fila_parada['stop_name']}"
                        )
                    else:
                        st.markdown(
                            f"#### 🚏 Próximos autobuses · Línea {linea_norm} → {fila_parada['stop_name']}"
                        )

                    cols_bus = st.columns(min(2, len(df_res_viajero)))
                    for idx_c, col_b in enumerate(cols_bus):
                        rc = df_res_viajero.iloc[idx_c]
                        etq_orden = "1.er autobús" if idx_c == 0 else "2.º autobús"
                        emt_seg = float(rc["Tiempo EMT Oficial (min)"]) * 60.0
                        ia_seg = float(rc["Predicción IA (min)"]) * 60.0
                        hora_emt_str = (ahora_mad_dt + timedelta(seconds=emt_seg)).strftime("%H:%M")
                        hora_ia_str = (ahora_mad_dt + timedelta(seconds=ia_seg)).strftime("%H:%M")

                        with col_b, st.container(border=True):
                            st.markdown(
                                f"**{etq_orden} · Línea {rc['Línea']}** → {rc['Destino']} *(a {rc['Distancia (m)']} m)*"
                            )
                            m_emt, m_ia = st.columns(2)
                            m_emt.metric(
                                "Predicción EMT",
                                _fmt_seg(emt_seg),
                                delta=f"🕒 Hora estimada ~{hora_emt_str} h",
                                delta_color="off",
                            )
                            m_ia.metric(
                                "Predicción Modelo IA",
                                _fmt_seg(ia_seg),
                                delta=f"🕒 Hora estimada ~{hora_ia_str} h",
                                delta_color="inverse"
                                if rc["Diferencia (min)"] >= 0.7
                                else "off",
                            )
                            st.caption(f"Diagnóstico operativo: **{rc['Diagnóstico IA']}**")
                            if rc["Diferencia (min)"] < 0.7:
                                st.caption("✨ *Motivo:* Circulación fluida y frecuencia habitual")
                            elif str(rc.get("Factores IA", "")).strip():
                                 st.caption(f"🔍 *Motivo del retraso:* {rc['Factores IA']}")
                            if str(rc.get("Ocupación estimada", "")).strip():
                                 st.caption(f"👥 *Ocupación orientativa:* {rc['Ocupación estimada']}")
                    st.caption(
                        "ℹ️ *Nota metodológica:* EMT OpenData no publica el aforo real a bordo; "
                        "la ocupación orientativa se estima a partir del intervalo acumulado respecto "
                        "a la frecuencia teórica, franja punta, lluvia y densidad M-30."
                    )
        st.divider()

        st.subheader(f"Trazado de la Línea {linea_sel}, Tráfico en Ruta y Destino")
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
        if stop_dest:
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
            r2.metric(
                "🚏 Paradas del recorrido",
                f"{len(df_rec_linea)}",
                str(fila_sentido["headsign"])[:40]
                if not sentidos_linea.empty
                else "",
            )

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

        if not df_rec_linea.empty:
            fig_ruta.add_trace(
                traza_mapa(
                    lat=df_rec_linea["stop_lat"],
                    lon=df_rec_linea["stop_lon"],
                    mode="markers",
                    marker={"size": 8, "color": "#FFFFFF", "opacity": 1.0},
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
                    marker={"size": 5, "color": "#1E3A8A", "opacity": 1.0},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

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
        st.plotly_chart(fig_ruta, width="stretch")

# ==============================================================================
# PESTAÑA 2: TRÁFICO EN VIVO (MADRID) — MAPA DE CALOR CONTINUO
# ==============================================================================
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

        umbral = st.radio(
            "Nivel de carga vial a mostrar:",
            (
                "🔴 Congestión y carga alta (carga ≥ 50 %)",
                "🟣 Tráfico moderado y alto (carga ≥ 25 %)",
                "🌐 Todos los sensores operativos",
            ),
            horizontal=True,
        )

        t1, t2, t3, t4 = st.columns(4)
        t1.metric(
            "📡 Sensores operativos",
            f"{len(df_traf_global):,}".replace(",", "."),
        )
        n_cong = int((df_traf_global["carga"] >= 50).sum())
        t2.metric(
            "🔴 Puntos con carga ≥ 50 %", f"{n_cong:,}".replace(",", ".")
        )
        t3.metric("📊 Carga media", f"{df_traf_global['carga'].mean():.1f} %")
        peor_pto = df_traf_global.sort_values("carga", ascending=False).iloc[0]
        t4.metric(
            "⚠ Punto más cargado",
            f"{int(peor_pto['carga'])} %",
            str(peor_pto["descripcion"])[:34],
        )

        if umbral.startswith("🔴"):
            df_mapa = df_traf_global.loc[df_traf_global["carga"] >= 50].copy()
        elif umbral.startswith("🟣"):
            df_mapa = df_traf_global.loc[df_traf_global["carga"] >= 25].copy()
        else:
            df_mapa = df_traf_global

        if df_mapa.empty:
            st.success(
                "Sin sensores por encima de ese umbral de carga ahora mismo."
            )
        else:
            fig_traf = go.Figure()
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
            configurar_layout_mapa(
                fig_traf,
                float(df_mapa["lat"].mean()),
                float(df_mapa["lon"].mean()),
                zoom=11.7,
            )
            st.plotly_chart(fig_traf, width="stretch")
