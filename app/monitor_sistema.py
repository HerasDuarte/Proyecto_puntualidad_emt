"""
Panel de Control Técnico, Observabilidad 24/7 y MLOps — EMT Madrid.
Uso administrativo: monitorización de ingestas Cloudflare D1, cuotas API,
auditoría de versiones GTFS, analítica de congestión/tensión y modelos ML.
"""

from __future__ import annotations

import hmac
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.modelos import cargar_artefacto_modelo  # noqa: E402
from src.servicios_live import (  # noqa: E402
    evaluar_salud_fuentes,
    fetch_catalogo_gtfs,
    fetch_datos_en_vivo,
    fetch_evaluacion_online,
    fetch_historial_gtfs,
    fetch_historico_tension,
    fetch_tension_hoy,
    fetch_trafico_en_vivo,
    obtener_config_hf,
)
from src.utils import formatear_hora_madrid  # noqa: E402

st.set_page_config(
    page_title="Monitor del Sistema y MLOps · EMT Madrid",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
        div[data-testid="stMetricValue"] {
            font-size: 1.05rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

load_dotenv()

def _verificar_acceso_admin() -> bool:
    """
    Control de acceso Fail-Closed para el panel técnico:
    exige ADMIN_PASSWORD en st.secrets o variables de entorno y valida
    en tiempo constante mediante hmac.compare_digest.
    """
    clave_admin = os.getenv("ADMIN_PASSWORD", "").strip()
    if not clave_admin:
        try:
            clave_admin = str(st.secrets.get("ADMIN_PASSWORD", "")).strip()
        except Exception:
            clave_admin = ""

    if not clave_admin:
        st.markdown("## 🛠️ Panel de Control Técnico y MLOps — Acceso Protegido")
        st.warning(
            "Acceso bloqueado por seguridad (`Fail-Closed`): define la variable "
            "`ADMIN_PASSWORD` en `st.secrets` (Streamlit Cloud) o en tu `.env` local."
        )
        return False

    if st.session_state.get("admin_autenticado", False):
        return True

    st.markdown("## 🛠️ Panel de Control Técnico y MLOps — Acceso Restringido")
    st.caption(
        "Área privada de observabilidad 24/7, auditoría GTFS y monitorización MLOps."
    )
    with st.form("form_login_admin", clear_on_submit=False):
        clave_ingresada = st.text_input(
            "Contraseña de administración:", type="password"
        )
        enviado = st.form_submit_button("Acceder al panel técnico", type="primary")
        if enviado:
            if hmac.compare_digest(
                clave_ingresada.encode("utf-8"), clave_admin.encode("utf-8")
            ):
                st.session_state["admin_autenticado"] = True
                st.rerun()
            else:
                st.error("Contraseña incorrecta.")
    return False


if not _verificar_acceso_admin():
    st.stop()


@st.cache_data(ttl=55)
def _cargar_live_admin() -> dict[str, Any]:
    return fetch_datos_en_vivo()


@st.cache_data(ttl=300)
def _cargar_trafico_admin() -> tuple[pd.DataFrame, str | None]:
    return fetch_trafico_en_vivo()


@st.cache_data(ttl=300)
def _cargar_tension_admin() -> dict[str, Any]:
    return fetch_tension_hoy()


@st.cache_data(ttl=3600)
def _cargar_catalogo_admin() -> dict[str, pd.DataFrame]:
    ds_id, token = obtener_config_hf(st.secrets)
    return fetch_catalogo_gtfs(ds_id, token)


@st.cache_data(ttl=1800)
def _cargar_historial_gtfs_admin() -> tuple[list[dict[str, Any]], str]:
    ds_id, token = obtener_config_hf(st.secrets)
    return fetch_historial_gtfs(ds_id, token)


@st.cache_data(ttl=3600)
def _cargar_hist_tension_admin() -> pd.DataFrame:
    ds_id, token = obtener_config_hf(st.secrets)
    return fetch_historico_tension(ds_id, token)


with st.sidebar:
    st.markdown("### 🛠️ Administración EMT")
    st.caption("Panel técnico de observabilidad 24/7, auditoría GTFS y modelos predictivos.")
    if st.button("🔄 Actualizar telemetría y cachés", type="primary", width="stretch"):
        _cargar_live_admin.clear()
        _cargar_trafico_admin.clear()
        _cargar_tension_admin.clear()
        _cargar_historial_gtfs_admin.clear()
        st.rerun()
    st.divider()
    st.markdown(
        "- 🌐 [App Pública Ciudadana](https://proyecto-emt-madrid-live.streamlit.app/)\n"
        "- 📁 [Repositorio GitHub](https://github.com/HerasDuarte/Proyecto_puntualidad_emt)"
    )
    st.divider()
    if st.button("🔒 Cerrar sesión", width="stretch"):
        st.session_state["admin_autenticado"] = False
        st.rerun()


st.title("🛠️ Panel de Control Técnico y MLOps — EMT Madrid")

try:
    datos_live = _cargar_live_admin()
    error_live = None
except Exception as exc:
    datos_live = {}
    error_live = str(exc)

try:
    historial_gtfs, origen_gtfs = _cargar_historial_gtfs_admin()
except Exception:
    historial_gtfs, origen_gtfs = [], "Error de lectura"

try:
    df_traf_global, ts_traf_global = _cargar_trafico_admin()
    error_traf = None
except Exception as exc:
    df_traf_global, ts_traf_global = pd.DataFrame(), None
    error_traf = str(exc)

salud = evaluar_salud_fuentes(datos_live, historial_gtfs)

tab_salud, tab_auditoria, tab_mlops = st.tabs(
    (
        "📡 Salud de Ingestas y Cuota API",
        "🗂️ Auditoría GTFS e Insights de Red",
        "🧠 Modelos ML en Producción (MLOps)",
    )
)

# ==============================================================================
# PESTAÑA 1: SALUD DE INGESTAS Y CUOTA API (REFRESCO AUTOMÁTICO CADA 60 S)
# ==============================================================================
@st.fragment(run_every="60s")
def _panel_salud_auto_refresco() -> None:
    st.subheader("Latido del Sistema Serverless 24/7 (Cloudflare Workers + D1)")
    try:
        live_fresco = _cargar_live_admin()
        err_fresco = None
    except Exception as exc_f:
        live_fresco = {}
        err_fresco = str(exc_f)

    salud_fresca = evaluar_salud_fuentes(live_fresco, historial_gtfs)

    if err_fresco:
        st.error(f"Error al consultar el Worker de Cloudflare ({err_fresco}).")
    else:
        ts_srv = formatear_hora_madrid(live_fresco.get("generado_utc"))
        st.info(
            f"🛰️ Último pulso del servidor Cloudflare D1: **{ts_srv}** "
            "*(actualización automática cada 60 s)*"
        )

        cuota_cron = live_fresco.get("estado_cuota_emt") or {}
        cuota_web = live_fresco.get("estado_cuota_web") or {}
        limites = live_fresco.get("limites_emt") or {}
        reqs_cron = int(cuota_cron.get("peticiones_realizadas", 0))
        lim_cron = int(limites.get("cron_diario", 49850))
        reqs_web = int(cuota_web.get("peticiones_realizadas", 0))
        lim_web = int(limites.get("web_diario", 150))

        traf_s = live_fresco.get("trafico_actual") or {}
        met_s = live_fresco.get("meteo_actual") or {}
        peso_xml_kb = round(float(traf_s.get("tamano_bytes_original", 0)) / 1024.0, 1)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Cuota recolector 24/7",
            f"{reqs_cron:,} / {lim_cron:,}".replace(",", "."),
        )
        k2.metric("Cuota consultas web hoy", f"{reqs_web} / {lim_web}")
        k3.metric(
            "Último pulso Tráfico XML",
            formatear_hora_madrid(traf_s.get("timestamp_captura_utc")),
            f"{peso_xml_kb} KB comprimidos",
        )
        k4.metric(
            "Último pulso Meteorología",
            formatear_hora_madrid(met_s.get("timestamp_captura_utc")),
            f"{met_s.get('temperatura_c', '-')} °C · {met_s.get('fuente', 'AEMET')}",
        )

    st.divider()
    st.subheader("Estado de Disponibilidad de Fuentes Externas")
    s1, s2 = st.columns(2)
    with s1:
        st.write(salud_fresca["emt"]["mensaje"])
        st.write(salud_fresca["gtfs"]["mensaje"])
    with s2:
        st.write(salud_fresca["trafico"]["mensaje"])
        st.write(salud_fresca["meteo"]["mensaje"])


with tab_salud:
    _panel_salud_auto_refresco()


# ==============================================================================
# PESTAÑA 2: AUDITORÍA GTFS E INSIGHTS OPERATIVOS DE RED
# ==============================================================================
with tab_auditoria:
    st.subheader("Control de Versiones Oficiales del Catálogo GTFS (EMT Madrid)")
    st.caption(f"Origen de datos: **{origen_gtfs}**")

    if not historial_gtfs:
        st.info(
            "Aún no hay registros en el historial. Aparecerán automáticamente tras la primera auditoría."
        )
    else:
        vigente = historial_gtfs[-1]
        c1, c2, c3 = st.columns([1, 1.4, 1.4])
        c1.metric("📦 Versión GTFS vigente", vigente.get("version_tag", "N/D"))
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

        if not salud["gtfs"]["ok"]:
            st.warning(salud["gtfs"]["mensaje"])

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

                diff = item.get("resumen_cambios")
                if diff:
                    st.markdown(
                        "**📊 Resumen de Cambios (Diff frente a versión previa):**"
                    )
                    d1, d2, d3, d4 = st.columns(4)
                    d1.metric(
                        "Total Paradas",
                        f"{diff.get('total_paradas', 0):,}".replace(",", "."),
                    )
                    d2.metric("Total Líneas", f"{diff.get('total_lineas', 0)}")
                    d3.metric("Delta Viajes", f"{diff.get('viajes_delta', 0):+d}")
                    d4.metric(
                        "Delta Frecuencias",
                        f"{diff.get('frecuencias_delta', 0):+d}",
                    )

                cuar = item.get("cuarentenas")
                if cuar:
                    st.markdown(
                        "**🛡️ Auditoría de Cuarentenas e Incidencias en este ZIP:**"
                    )
                    filas_c = [
                        {
                            "Tabla": tbl,
                            "Registros afectados": info.get("cantidad", 0),
                            "Motivo": info.get("motivo", ""),
                        }
                        for tbl, info in cuar.items()
                    ]
                    st.dataframe(
                        pd.DataFrame(filas_c), width="stretch", hide_index=True
                    )
                elif v_tag != "20261118_inicial":
                    st.caption(
                        "Sin incidencias de cuarentena registradas en esta versión."
                    )

    st.divider()
    st.subheader("Semáforo de Líneas Tensionadas HOY y Recurrencia Histórica")
    try:
        datos_ten = _cargar_tension_admin()
        tension_hoy = datos_ten.get("registros") or []
        if tension_hoy:
            df_ten_hoy = pd.DataFrame(tension_hoy)
            st.markdown("**Instantánea de anomalías registradas hoy (D1):**")
            st.dataframe(df_ten_hoy.head(15), width="stretch", hide_index=True)
        else:
            st.info("Sin anomalías severas de espera registradas hoy.")
    except Exception as exc_t:
        st.warning(f"No se pudo consultar la tensión diaria ({exc_t}).")

    try:
        df_hist_ten = _cargar_hist_tension_admin()
        if not df_hist_ten.empty and {"stop_id", "line"}.issubset(df_hist_ten.columns):
            ranking_hist = (
                df_hist_ten.groupby(["stop_id", "line"], as_index=False)
                .agg(
                    dias_tension=("fecha_madrid", "nunique"),
                    espera_media_min=("espera_max_min", "mean"),
                )
                .sort_values(["dias_tension", "espera_media_min"], ascending=[False, False])
                .head(15)
            )
            st.markdown("**Ranking histórico de reincidencia (Top 15 parada-línea más tensionadas):**")
            st.dataframe(ranking_hist, width="stretch", hide_index=True)
    except Exception:
        pass

    st.divider()
    st.subheader("Top 15 Tramos con Mayor Carga Vial en Este Momento")
    if error_traf or df_traf_global.empty:
        st.info("Sin boletín de tráfico disponible en este momento.")
    else:
        st.caption(f"Boletín Informo: **{formatear_hora_madrid(ts_traf_global)}**")
        cols_top = [
            c
            for c in ("descripcion", "tipo_elem", "carga", "intensidad", "ocupacion", "nivelServicio")
            if c in df_traf_global.columns
        ]
        top_traf = (
            df_traf_global.sort_values("carga", ascending=False)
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
        st.dataframe(top_traf, width="stretch", hide_index=True)

# ==============================================================================
# PESTAÑA 3: MODELOS ML EN PRODUCCIÓN (MLOPS)
# ==============================================================================
with tab_mlops:
    st.subheader("Modelo Predictivo Activo en Producción (Champion MLOps)")

    puntero_champ = ROOT_DIR / "models" / "modelo_activo.json"
    archivo_champ = "nivel_3_meteo_emt_exceso_espera_seg.joblib"
    estrategia_champ = "entrenamiento_inicial"
    actualizado_champ = None
    linaje_champ: dict[str, Any] = {}

    if puntero_champ.exists():
        try:
            import json

            info_champ = json.loads(puntero_champ.read_text(encoding="utf-8"))
            archivo_champ = str(info_champ.get("archivo_joblib", archivo_champ))
            estrategia_champ = str(info_champ.get("estrategia", estrategia_champ))
            actualizado_champ = info_champ.get("actualizado_utc")
            linaje_champ = info_champ.get("linaje_datos") or {}
        except Exception:
            pass

    algoritmo_activo = "LightGBM"
    ruta_ganador = ROOT_DIR / "models" / archivo_champ
    if ruta_ganador.exists():
        try:
            art = cargar_artefacto_modelo(ruta_ganador)
            algoritmo_activo = str(art.get("algoritmo", "LightGBM")).replace("_", " ")
            m_test = art.get("metricas_test") or {}
            if actualizado_champ:
                st.caption(
                    f"Prediciendo en vivo desde: **{formatear_hora_madrid(actualizado_champ)}** · "
                    f"Artefacto activo: `{archivo_champ}` · Estrategia: `{estrategia_champ}`"
                )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Algoritmo Champion", str(art.get("algoritmo", "LightGBM")))
            m2.metric("MAE en Test ciego", f"{m_test.get('mae', 0.0):.2f} s")
            m3.metric("R² en Test ciego", f"{m_test.get('r2', 0.0):.4f}")
            m4.metric(
                "Acierto banda ±2 min",
                f"{m_test.get('pct_dentro_2min', 0.0):.2f} %",
            )
            if linaje_champ:
                st.info(
                    f"🧬 **Linaje del Modelo:** GTFS `{linaje_champ.get('gtfs_version_tag', '-')}` · "
                    f"Ventana Silver: `{linaje_champ.get('silver_fecha_inicio', '-')}` → "
                    f"`{linaje_champ.get('silver_fecha_fin', '-')}` "
                    f"(`{linaje_champ.get('silver_filas_entrenamiento', 0):,}` filas · "
                    f"`{linaje_champ.get('total_variables_modelo', 0)}` variables) · "
                    f"Commit: `{linaje_champ.get('git_commit_sha', '-')}`".replace(",", ".")
                )
        except Exception as exc_m:
            st.error(f"Error al inspeccionar artefacto ganador: {exc_m}")
    else:
        st.warning(f"No se encontró `{ruta_ganador}`.")

    ruta_hist_champs = ROOT_DIR / "models" / "historial_champions.json"
    if ruta_hist_champs.exists():
        try:
            import json

            champs_list = json.loads(ruta_hist_champs.read_text(encoding="utf-8"))
            if champs_list:
                st.divider()
                st.markdown("#### 🏆 Histórico de Modelos Ganadores en Producción (Champions)")
                filas_c = []
                for c in reversed(champs_list):
                    f_ini = formatear_hora_madrid(c.get("fecha_inicio_utc"))
                    f_fin_raw = c.get("fecha_fin_utc")
                    f_fin = formatear_hora_madrid(f_fin_raw) if f_fin_raw else "🟢 En activo"
                    filas_c.append(
                        {
                            "Inicio vigencia (Madrid)": f_ini,
                            "Fin vigencia (Madrid)": f_fin,
                            "Algoritmo": c.get("algoritmo", "-"),
                            "Estrategia": c.get("estrategia", "-"),
                            "MAE Test (s)": c.get("mae_test_seg"),
                            "R² Test": c.get("r2_test"),
                            "Acierto ±2 min (%)": c.get("pct_dentro_2min"),
                            "Filas": c.get("filas_entrenamiento"),
                            "Commit": c.get("git_commit_sha", "-"),
                        }
                    )
                st.dataframe(pd.DataFrame(filas_c), width="stretch", hide_index=True)
        except Exception:
            pass

    ruta_hist_mlops = ROOT_DIR / "models" / "historial_entrenamientos.json"
    if ruta_hist_mlops.exists():
        try:
            import json

            hist_ml = json.loads(ruta_hist_mlops.read_text(encoding="utf-8"))
            if hist_ml:
                st.divider()
                st.markdown("#### 📈 Evolución de Ciclos de Reentrenamiento (Aprendizaje Continuo)")
                df_hist_ml = pd.DataFrame(hist_ml)
                st.dataframe(
                    df_hist_ml.iloc[::-1], width="stretch", hide_index=True
                )
        except Exception:
            pass

        st.divider()
    st.markdown("#### 🎯 Evaluación Real en Vivo (Ground Truth Loop — EMT vs. IA)")
    eval_live = fetch_evaluacion_online()
    tot_reg = int(eval_live.get("total_registradas", 0))
    tot_val = int(eval_live.get("total_validadas", 0))
    ult_val = eval_live.get("ultimas_validadas") or []

    if ult_val:
        import altair as alt

        df_val = pd.DataFrame(ult_val).copy()
        if "origen" not in df_val.columns:
            df_val["origen"] = "HUMANO"
        df_val["origen"] = df_val["origen"].fillna("HUMANO").astype(str).str.upper()

        filtro_origen = st.radio(
            "Filtrar muestra evaluada por origen:",
            [
                "Todas las validaciones",
                "Solo consultas humanas (HUMANO)",
                "Solo sonda automática 24/7 (SONDA_24H)",
            ],
            horizontal=True,
        )
        if filtro_origen == "Solo consultas humanas (HUMANO)":
            df_val = df_val[df_val["origen"] == "HUMANO"].copy()
        elif filtro_origen == "Solo sonda automática 24/7 (SONDA_24H)":
            df_val = df_val[df_val["origen"] == "SONDA_24H"].copy()

        for col_n in ("pred_emt_min", "pred_ia_min", "real_min", "error_emt_min", "error_ia_min"):
            df_val[col_n] = pd.to_numeric(df_val[col_n], errors="coerce")
        df_val = df_val.dropna(subset=["pred_emt_min", "pred_ia_min", "real_min"]).copy()

        # Estadísticas robustas frente a outliers
        med_emt = float(df_val["error_emt_min"].median())
        med_ia = float(df_val["error_ia_min"].median())
        n_muestra = len(df_val)
        ia_gana = int((df_val["error_ia_min"] < df_val["error_emt_min"] - 0.05).sum())
        empates = int(((df_val["error_ia_min"] - df_val["error_emt_min"]).abs() <= 0.05).sum())
        win_rate_pct = (ia_gana / max(1, n_muestra)) * 100.0

        banda_2m_emt = float((df_val["error_emt_min"] <= 2.0).mean() * 100.0)
        banda_2m_ia = float((df_val["error_ia_min"] <= 2.0).mean() * 100.0)
        sesgo_emt = float((df_val["real_min"] - df_val["pred_emt_min"]).median())
        sesgo_ia = float((df_val["real_min"] - df_val["pred_ia_min"]).median())

        e1, e2, e3, e4 = st.columns(4)
        e1.metric(
            "Muestra validada en vivo",
            f"{tot_val} / {tot_reg}",
            help="Consultas ciudadanas cruzadas con el paso real del autobús en parada.",
        )
        e2.metric(
            "Error Mediano (MedAE)",
            f"IA: {med_ia:.1f} min",
            delta=f"{med_ia - med_emt:+.1f} min vs EMT ({med_emt:.1f} min)",
            delta_color="inverse",
            help="La mediana evita que valores atípicos puntuales distorsionen la comparación.",
        )
        e3.metric(
            "Tasa de acierto relativo IA",
            f"{win_rate_pct:.1f} %",
            delta=f"{ia_gana} victorias · {empates} empates de {n_muestra}",
            delta_color="normal",
        )
        e4.metric(
            "Precisión banda ±2 min",
            f"IA: {banda_2m_ia:.1f} %",
            delta=f"{banda_2m_ia - banda_2m_emt:+.1f} pts vs EMT ({banda_2m_emt:.1f} %)",
            delta_color="normal",
        )

        st.caption(
            f"📐 **Diagnóstico honesto de sesgo (mediana `Real - Predicción`):** "
            f"EMT Oficial presenta un sesgo de **`{sesgo_emt:+.1f} min`** "
            f"({'subestima la espera real' if sesgo_emt > 0.2 else 'sobrestima la espera' if sesgo_emt < -0.2 else 'centrada'}), "
            f"mientras que el Modelo IA sitúa su sesgo en **`{sesgo_ia:+.1f} min`**."
        )

        # Preparar orden cronológico para gráfico comparativo limpio
        df_plot = df_val.iloc[::-1].reset_index(drop=True).copy()
        df_plot["Consulta"] = [
            f"#{i + 1} · L{r['line']} (P.{r['stop_id']})"
            for i, r in df_plot.iterrows()
        ]

        AZUL_EMT = "#1D70B8"
        ROJO_EMT = "#E30613"
        VERDE_EMT = "#00A859"

        tab_g1, tab_g2, tab_g3, tab_g4, tab_g5 = st.tabs(
            [
                "⚖️ Ventaja Neta por Consulta",
                "📈 Trayectoria: Paso Real vs. Predicciones",
                "🎯 Dispersión Global (Predicción vs. Realidad)",
                "📊 Distribución Global por Margen de Error",
                "🚦 Riesgo Operativo (Perder el Bus)",
            ]
        )

        df_reciente = df_plot.tail(30).copy()

        with tab_g1:
            df_reciente["Ventaja_IA_min"] = (
                df_reciente["error_emt_min"] - df_reciente["error_ia_min"]
            ).round(2)
            df_reciente["Resultado"] = df_reciente["Ventaja_IA_min"].apply(
                lambda v: "IA mejora a EMT"
                if v > 0.05
                else ("EMT más cercana" if v < -0.05 else "Empate técnico")
            )
            max_abs_v = max(
                10.0,
                float(df_reciente["Ventaja_IA_min"].abs().max()) + 1.5,
            )
            barras_ventaja = (
                alt.Chart(df_reciente)
                .mark_bar(cornerRadius=3)
                .encode(
                    x=alt.X("Consulta:N", sort=None, title="Últimas 30 consultas validadas"),
                    y=alt.Y(
                        "Ventaja_IA_min:Q",
                        title="Ventaja neta IA sobre EMT (minutos)",
                        scale=alt.Scale(domain=[-max_abs_v, max_abs_v]),
                    ),
                    color=alt.Color(
                        "Resultado:N",
                        scale=alt.Scale(
                            domain=[
                                "IA mejora a EMT",
                                "Empate técnico",
                                "EMT más cercana",
                            ],
                            range=[ROJO_EMT, VERDE_EMT, AZUL_EMT],
                        ),
                        legend=alt.Legend(orient="top", title=None, labelLimit=220),
                    ),
                    tooltip=[
                        "Consulta",
                        "Resultado",
                        alt.Tooltip("Ventaja_IA_min:Q", format="+.1f", title="Ventaja IA (min)"),
                        alt.Tooltip("error_emt_min:Q", format=".1f", title="Error EMT (min)"),
                        alt.Tooltip("error_ia_min:Q", format=".1f", title="Error IA (min)"),
                    ],
                )
                .properties(height=450)
            )
            linea_cero = (
                alt.Chart(pd.DataFrame({"y": [0]}))
                .mark_rule(color="#94a3b8", strokeDash=[4, 4])
                .encode(y="y:Q")
            )
            st.altair_chart(barras_ventaja + linea_cero, width="stretch")

        with tab_g2:
            df_traj_long = df_reciente.melt(
                id_vars=["Consulta"],
                value_vars=["real_min", "pred_emt_min", "pred_ia_min"],
                var_name="Serie",
                value_name="Minutos",
            )
            df_traj_long["Serie"] = df_traj_long["Serie"].map(
                {
                    "real_min": "Paso Real en Parada",
                    "pred_emt_min": "Predicción EMT Oficial",
                    "pred_ia_min": "Predicción Modelo IA",
                }
            )
            max_traj = max(40.0, float(df_traj_long["Minutos"].max()) + 3.0)
            chart_traj = (
                alt.Chart(df_traj_long)
                .mark_line(point=alt.OverlayMarkDef(size=35), strokeWidth=1.5)
                .encode(
                    x=alt.X("Consulta:N", sort=None, title="Últimas 30 consultas validadas"),
                    y=alt.Y(
                        "Minutos:Q",
                        title="Tiempo de espera (minutos)",
                        scale=alt.Scale(domain=[0, max_traj]),
                    ),
                    color=alt.Color(
                        "Serie:N",
                        scale=alt.Scale(
                            domain=[
                                "Paso Real en Parada",
                                "Predicción EMT Oficial",
                                "Predicción Modelo IA",
                            ],
                            range=[VERDE_EMT, AZUL_EMT, ROJO_EMT],
                        ),
                        legend=alt.Legend(orient="top", title=None, labelLimit=220),
                    ),
                    tooltip=[
                        "Consulta",
                        "Serie",
                        alt.Tooltip("Minutos:Q", format=".1f", title="Minutos"),
                    ],
                )
                .properties(height=450)
            )
            st.altair_chart(chart_traj, width="stretch")
        with tab_g3:
            etiqueta_ia = f"Modelo IA ({algoritmo_activo})"
            df_disp = df_plot.melt(
                id_vars=["Consulta", "real_min"],
                value_vars=["pred_emt_min", "pred_ia_min"],
                var_name="Serie",
                value_name="Prediccion_min",
            )
            df_disp["Serie"] = df_disp["Serie"].map(
                {
                    "pred_emt_min": "EMT Oficial",
                    "pred_ia_min": etiqueta_ia,
                }
            )
            max_eje = max(
                40.0,
                float(
                    max(
                        df_plot["real_min"].max(),
                        df_plot["pred_emt_min"].max(),
                        df_plot["pred_ia_min"].max(),
                    )
                )
                + 2.0,
            )
            df_diag = pd.DataFrame(
                {
                    "x": [0.0, max_eje],
                    "y": [0.0, max_eje],
                    "Serie": ["Acierto perfecto (y = x)", "Acierto perfecto (y = x)"],
                }
            )
            escala_color_disp = alt.Scale(
                domain=["EMT Oficial", etiqueta_ia, "Acierto perfecto (y = x)"],
                range=[AZUL_EMT, ROJO_EMT, VERDE_EMT],
            )
            puntos_disp = (
                alt.Chart(df_disp)
                .mark_circle(size=42, opacity=0.72)
                .encode(
                    x=alt.X(
                        "real_min:Q",
                        title="Tiempo real medido en parada (minutos)",
                        scale=alt.Scale(domain=[0, max_eje]),
                    ),
                    y=alt.Y(
                        "Prediccion_min:Q",
                        title="Tiempo predicho (minutos)",
                        scale=alt.Scale(domain=[0, max_eje]),
                    ),
                    color=alt.Color(
                        "Serie:N",
                        scale=escala_color_disp,
                        legend=alt.Legend(orient="top", title=None, labelLimit=220),
                    ),
                    tooltip=[
                        "Consulta",
                        "Serie",
                        alt.Tooltip("real_min:Q", format=".1f", title="Real (min)"),
                        alt.Tooltip("Prediccion_min:Q", format=".1f", title="Predicho (min)"),
                    ],
                )
                .properties(height=450)
            )
            diag_line = (
                alt.Chart(df_diag)
                .mark_line(strokeDash=[6, 4], strokeWidth=2.0)
                .encode(
                    x="x:Q",
                    y="y:Q",
                    color=alt.Color("Serie:N", scale=escala_color_disp),
                )
            )
            st.altair_chart(diag_line + puntos_disp, width="stretch")
        with tab_g4:
            def _clasificar_tramo(err: float) -> str:
                if err <= 1.0:
                    return "≤ 1 min (Acierto exacto)"
                if err <= 2.0:
                    return "1 – 2 min (Banda operativa)"
                if err <= 5.0:
                    return "2 – 5 min (Desviación leve)"
                return "> 5 min (Desviación alta)"

            tramos_orden = [
                "≤ 1 min (Acierto exacto)",
                "1 – 2 min (Banda operativa)",
                "2 – 5 min (Desviación leve)",
                "> 5 min (Desviación alta)",
            ]
            filas_tramos: list[dict[str, Any]] = []
            n_tot_g = max(1, len(df_plot))
            for t_nom in tramos_orden:
                cnt_emt = int((df_plot["error_emt_min"].apply(_clasificar_tramo) == t_nom).sum())
                cnt_ia = int((df_plot["error_ia_min"].apply(_clasificar_tramo) == t_nom).sum())
                filas_tramos.append(
                    {
                        "Tramo": t_nom,
                        "Sistema": "EMT Oficial",
                        "Porcentaje": round((cnt_emt / n_tot_g) * 100.0, 1),
                        "Consultas": cnt_emt,
                    }
                )
                filas_tramos.append(
                    {
                        "Tramo": t_nom,
                        "Sistema": etiqueta_ia,
                        "Porcentaje": round((cnt_ia / n_tot_g) * 100.0, 1),
                        "Consultas": cnt_ia,
                    }
                )

            df_tramos = pd.DataFrame(filas_tramos)
            max_pct_t = min(100.0, float(df_tramos["Porcentaje"].max()) + 10.0)
            barras_tramos = (
                alt.Chart(df_tramos)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y(
                        "Tramo:N",
                        sort=tramos_orden,
                        title=None,
                        axis=alt.Axis(labelLimit=260),
                    ),
                    yOffset="Sistema:N",
                    x=alt.X(
                        "Porcentaje:Q",
                        title="% de consultas validadas en cada margen de error",
                        scale=alt.Scale(domain=[0, max_pct_t]),
                    ),
                    color=alt.Color(
                        "Sistema:N",
                        scale=alt.Scale(
                            domain=["EMT Oficial", etiqueta_ia],
                            range=[AZUL_EMT, ROJO_EMT],
                        ),
                        legend=alt.Legend(orient="top", title=None, labelLimit=220),
                    ),
                    tooltip=[
                        "Tramo",
                        "Sistema",
                        alt.Tooltip("Porcentaje:Q", format=".1f", title="% Consultas"),
                        "Consultas",
                    ],
                )
                .properties(height=380)
            )
            etiquetas_tramos = (
                alt.Chart(df_tramos)
                .mark_text(align="left", baseline="middle", dx=5, color="#cbd5e1", fontSize=11)
                .encode(
                    y=alt.Y("Tramo:N", sort=tramos_orden),
                    yOffset="Sistema:N",
                    x="Porcentaje:Q",
                    text=alt.Text("Porcentaje:Q", format=".1f"),
                )
            )
            st.altair_chart(barras_tramos + etiquetas_tramos, width="stretch")

        with tab_g5:
            etiqueta_ia_r = f"Modelo IA ({algoritmo_activo})"

            def _clasificar_riesgo_viajero(pred_min: float, real_min: float) -> str:
                diff = pred_min - real_min
                if diff > 1.5:
                    return "🔴 Riesgo de perder el bus (Predicción > Real + 1,5 min)"
                if diff < -1.5:
                    return "🟡 Espera extra en parada (Predicción < Real − 1,5 min)"
                return "🟢 Acierto operativo (|Error| ≤ 1,5 min)"

            estados_riesgo = [
                "🟢 Acierto operativo (|Error| ≤ 1,5 min)",
                "🟡 Espera extra en parada (Predicción < Real − 1,5 min)",
                "🔴 Riesgo de perder el bus (Predicción > Real + 1,5 min)",
            ]
            res_emt_r = [
                _clasificar_riesgo_viajero(p, r)
                for p, r in zip(df_plot["pred_emt_min"], df_plot["real_min"], strict=False)
            ]
            res_ia_r = [
                _clasificar_riesgo_viajero(p, r)
                for p, r in zip(df_plot["pred_ia_min"], df_plot["real_min"], strict=False)
            ]
            n_tot_r = max(1, len(df_plot))

            pct_riesgo_emt = (sum(1 for x in res_emt_r if x.startswith("🔴")) / n_tot_r) * 100.0
            pct_riesgo_ia = (sum(1 for x in res_ia_r if x.startswith("🔴")) / n_tot_r) * 100.0
            pct_ok_emt = (sum(1 for x in res_emt_r if x.startswith("🟢")) / n_tot_r) * 100.0
            pct_ok_ia = (sum(1 for x in res_ia_r if x.startswith("🟢")) / n_tot_r) * 100.0
            pct_esp_emt = (sum(1 for x in res_emt_r if x.startswith("🟡")) / n_tot_r) * 100.0
            pct_esp_ia = (sum(1 for x in res_ia_r if x.startswith("🟡")) / n_tot_r) * 100.0

            r1, r2, r3 = st.columns(3)
            r1.metric(
                "🔴 Riesgo de perder el bus (> +1,5 min)",
                f"IA: {pct_riesgo_ia:.1f} %",
                delta=f"{pct_riesgo_ia - pct_riesgo_emt:+.1f} pts vs EMT ({pct_riesgo_emt:.1f} %)",
                delta_color="inverse",
            )
            r2.metric(
                "🟢 Acierto operativo (±1,5 min)",
                f"IA: {pct_ok_ia:.1f} %",
                delta=f"{pct_ok_ia - pct_ok_emt:+.1f} pts vs EMT ({pct_ok_emt:.1f} %)",
                delta_color="normal",
            )
            r3.metric(
                "🟡 Espera extra en parada (< −1,5 min)",
                f"IA: {pct_esp_ia:.1f} %",
                delta=f"{pct_esp_ia - pct_esp_emt:+.1f} pts vs EMT ({pct_esp_emt:.1f} %)",
                delta_color="off",
            )

            filas_riesgo: list[dict[str, Any]] = []
            for est_nom in estados_riesgo:
                c_emt = sum(1 for x in res_emt_r if x == est_nom)
                c_ia = sum(1 for x in res_ia_r if x == est_nom)
                filas_riesgo.append(
                    {
                        "Impacto": est_nom,
                        "Sistema": "EMT Oficial",
                        "Porcentaje": round((c_emt / n_tot_r) * 100.0, 1),
                        "Consultas": c_emt,
                    }
                )
                filas_riesgo.append(
                    {
                        "Impacto": est_nom,
                        "Sistema": etiqueta_ia_r,
                        "Porcentaje": round((c_ia / n_tot_r) * 100.0, 1),
                        "Consultas": c_ia,
                    }
                )

            df_riesgo = pd.DataFrame(filas_riesgo)
            max_pct_r = min(100.0, float(df_riesgo["Porcentaje"].max()) + 10.0)
            barras_riesgo = (
                alt.Chart(df_riesgo)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y(
                        "Impacto:N",
                        sort=estados_riesgo,
                        title=None,
                        axis=alt.Axis(labelLimit=340),
                    ),
                    yOffset="Sistema:N",
                    x=alt.X(
                        "Porcentaje:Q",
                        title="% de consultas validadas por impacto real en el viajero",
                        scale=alt.Scale(domain=[0, max_pct_r]),
                    ),
                    color=alt.Color(
                        "Sistema:N",
                        scale=alt.Scale(
                            domain=["EMT Oficial", etiqueta_ia_r],
                            range=[AZUL_EMT, ROJO_EMT],
                        ),
                        legend=alt.Legend(orient="top", title=None, labelLimit=220),
                    ),
                    tooltip=[
                        "Impacto",
                        "Sistema",
                        alt.Tooltip("Porcentaje:Q", format=".1f", title="% Consultas"),
                        "Consultas",
                    ],
                )
                .properties(height=340)
            )
            etiquetas_riesgo = (
                alt.Chart(df_riesgo)
                .mark_text(align="left", baseline="middle", dx=5, color="#cbd5e1", fontSize=11)
                .encode(
                    y=alt.Y("Impacto:N", sort=estados_riesgo),
                    yOffset="Sistema:N",
                    x="Porcentaje:Q",
                    text=alt.Text("Porcentaje:Q", format=".1f"),
                )
            )
            st.altair_chart(barras_riesgo + etiquetas_riesgo, width="stretch")

        with st.expander("📋 Ver detalle tabular de las últimas llegadas validadas", expanded=False):
            st.dataframe(df_val, width="stretch", hide_index=True)
    else:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Predicciones registradas", f"{tot_reg:,}".replace(",", "."))
        e2.metric("Validadas en parada", f"{tot_val:,}".replace(",", "."))
        e3.metric("Error Mediano EMT", "Pendiente muestra")
        e4.metric("Error Mediano Modelo IA", "Pendiente muestra")
        st.caption(
            "Las consultas de la App Ciudadana se cruzan automáticamente cuando el autobús alcanza la parada para auditar el error real en calle."
        )

    st.divider()
    ruta_metricas = ROOT_DIR / "models" / "metricas_comparativas.parquet"
    if ruta_metricas.exists():
        st.markdown("#### Tabla Comparativa Completa (Niveles 1, 2 y 3 · 4 Algoritmos)")
        df_met = pd.read_parquet(ruta_metricas)
        if {"Target", "MAE_Test_seg"}.issubset(df_met.columns):
            df_met = df_met.sort_values(
                ["Target", "MAE_Test_seg"], ascending=[False, True]
            ).reset_index(drop=True)
            es_ganador = df_met["MAE_Test_seg"] == df_met.groupby("Target")["MAE_Test_seg"].transform("min")
            df_met.insert(
                0,
                "Selección",
                ["🏆 Mejor candidato" if g else "Candidato" for g in es_ganador],
            )

            def _resaltar_ganador(fila: pd.Series) -> list[str]:
                if fila.get("Selección") == "🏆 Mejor candidato":
                    return ["background-color: rgba(0, 168, 89, 0.18); font-weight: 600"] * len(fila)
                return [""] * len(fila)

            st.dataframe(
                df_met.style.apply(_resaltar_ganador, axis=1),
                width="stretch",
                hide_index=True,
            )
        else:
            st.dataframe(df_met, width="stretch", hide_index=True)
    else:
        st.info("No se encontró `models/metricas_comparativas.parquet`.")
