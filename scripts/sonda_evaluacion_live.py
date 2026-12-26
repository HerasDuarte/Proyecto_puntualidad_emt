"""
Sonda sintética 24/7 para evaluación continua en vivo (Ground Truth Loop).
Selecciona paradas aleatorias del catálogo vigente, consulta llegadas reales
usando el cupo reservado de auditoría (X-Sync-Token, sin gastar cupo web),
ejecuta el modelo Champion activo y registra la predicción como SONDA_24H.
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import HF_DATASET_ID_DEFECTO  # noqa: E402
from src.modelos import (  # noqa: E402
    cargar_artefacto_modelo,
    predecir_exceso_espera_punto,
)
from src.servicios_live import (  # noqa: E402
    URL_API_BASE,
    URL_API_PARADA,
    fetch_catalogo_gtfs,
    fetch_datos_en_vivo,
    fetch_trafico_en_vivo,
    registrar_prediccion_online,
)
from src.utils import (  # noqa: E402
    HEADERS_HTTP_PROYECTO,
    ZONA_MADRID,
    calcular_distancia_haversine,
)

DIR_MODELS = ROOT_DIR / "models"


def _cargar_champion_activo() -> tuple[dict[str, Any], str]:
    puntero = DIR_MODELS / "modelo_activo.json"
    archivo = "nivel_3_meteo_emt_exceso_espera_seg.joblib"
    if puntero.exists():
        try:
            info = json.loads(puntero.read_text(encoding="utf-8"))
            archivo = str(info.get("archivo_joblib", archivo))
        except Exception:
            pass
    art = cargar_artefacto_modelo(DIR_MODELS / archivo)
    return art, str(art.get("algoritmo", "LightGBM"))


def ejecutar_sonda_evaluacion(max_intentos_parada: int = 8) -> dict[str, Any]:
    """Ejecuta una consulta sintética aleatoria y la registra en D1."""
    load_dotenv(ROOT_DIR / ".env")
    sync_token = os.getenv("SYNC_SECRET_TOKEN", "").strip()
    if not sync_token:
        raise RuntimeError("Falta SYNC_SECRET_TOKEN para usar el cupo aislado de sonda.")

    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    catalogo = fetch_catalogo_gtfs(HF_DATASET_ID_DEFECTO, hf_token)
    df_paradas: pd.DataFrame = catalogo.get("paradas", pd.DataFrame())
    df_frecuencias: pd.DataFrame = catalogo.get(
        "frecuencias_oficiales", pd.DataFrame()
    )
    df_recorridos: pd.DataFrame = catalogo.get(
        "recorridos_paradas", pd.DataFrame()
    )
    if df_paradas.empty:
        return {"ok": False, "motivo": "Catálogo de paradas vacío"}

    artefacto_ml, nombre_modelo = _cargar_champion_activo()
    datos_live = fetch_datos_en_vivo()
    df_trafico, _ = fetch_trafico_en_vivo()

    meteo_s = datos_live.get("meteo_actual") or {}
    temp_act = meteo_s.get("temperatura_c")
    hum_act = meteo_s.get("humedad_relativa_pct")
    lluvia_act = meteo_s.get("precipitacion_mm")
    viento_act = meteo_s.get("viento_velocidad_kmh")

    ahora_mad = datetime.now(ZONA_MADRID)
    hora_hoy = ahora_mad.hour + ahora_mad.minute / 60.0
    jornada_act = "FIN_DE_SEMANA" if ahora_mad.weekday() >= 5 else "LABORABLE"
    tipo_hoy = "FE" if ahora_mad.weekday() == 6 else ("SA" if ahora_mad.weekday() == 5 else "LA")

    df_pool = df_paradas.copy()
    if not df_recorridos.empty and {"line", "stop_id"}.issubset(df_recorridos.columns):
        lineas_rec = df_recorridos["line"].astype(str).str.strip().str.upper()
        if 0.0 <= hora_hoy < 6.0:
            mask_horario = lineas_rec.str.startswith("N") | (lineas_rec == "203")
        else:
            mask_horario = ~lineas_rec.str.startswith("N")
        stops_validos = set(
            df_recorridos.loc[mask_horario, "stop_id"].astype(str).str.strip()
        )
        sub_pool = df_pool[df_pool["stop_id"].astype(str).str.strip().isin(stops_validos)]
        if not sub_pool.empty:
            df_pool = sub_pool

    pesos_parada = (
        df_pool["lineas"]
        .fillna("")
        .astype(str)
        .apply(lambda s: max(1, len([x for x in s.split(",") if x.strip()])))
    )
    candidatas = df_pool.sample(
        n=min(max_intentos_parada * 2, len(df_pool)),
        weights=pesos_parada,
        random_state=random.SystemRandom().randint(1, 999_999),
    )

    headers_sonda = {**HEADERS_HTTP_PROYECTO, "X-Sync-Token": sync_token}

    for _, fila_p in candidatas.head(max_intentos_parada).iterrows():
        stop_id = str(fila_p["stop_id"]).strip()
        resp = requests.get(
            URL_API_PARADA,
            params={"id": stop_id},
            headers=headers_sonda,
            timeout=15,
        )
        if not resp.ok:
            continue
        payload = resp.json()
        if payload.get("cupo_web_agotado"):
            return {"ok": False, "motivo": "Cupo diario de sonda alcanzado (120/120)"}

        llegadas = [
            x
            for x in (payload.get("llegadas") or [])
            if 120 <= float(x.get("estimate_arrive_sec", 0)) <= 2100
        ]
        if not llegadas:
            continue

        bus = random.SystemRandom().choice(llegadas)
        l_cod = str(bus.get("line", "")).strip().upper()
        emt_sec = float(bus["estimate_arrive_sec"])
        emt_min = round(emt_sec / 60.0, 1)
        dist_b = float(bus.get("distance_bus_m") or 800.0)

        lat_p = float(fila_p["stop_lat"])
        lon_p = float(fila_p["stop_lon"])
        dist_km0 = float(calcular_distancia_haversine(lat_p, lon_p, 40.416775, -3.703790))

        carga_entorno: float | None = None
        sensores_cerca = 0
        if not df_trafico.empty and {"latitud", "longitud", "carga"}.issubset(df_trafico.columns):
            dists_t = calcular_distancia_haversine(
                lat_p,
                lon_p,
                df_trafico["latitud"].to_numpy(dtype=float),
                df_trafico["longitud"].to_numpy(dtype=float),
            )
            mask_r = dists_t <= 1000.0
            sensores_cerca = int(mask_r.sum())
            if sensores_cerca > 0:
                pesos = 1.0 / np.maximum(dists_t[mask_r], 30.0) ** 2
                cargas = df_trafico.loc[mask_r, "carga"].to_numpy(dtype=float)
                carga_entorno = float(np.sum(pesos * cargas) / np.sum(pesos))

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

        lineas_str = str(fila_p.get("lineas", ""))
        n_lineas_p = max(1, len([x for x in lineas_str.split(",") if x.strip()]))

        res_ia = predecir_exceso_espera_punto(
            artefacto_ml,
            line=l_cod,
            tipo_jornada=jornada_act,
            hora_decimal_madrid=float(hora_hoy),
            headway_teorico_seg=hw_s,
            distance_bus_m=dist_b,
            distancia_centro_km0_m=dist_km0,
            en_alta_densidad_m30=(dist_km0 <= 4500.0),
            hub_conectividad_parada=n_lineas_p,
            trafico_carga_entorno=carga_entorno,
            trafico_n_sensores_radio=sensores_cerca,
            trafico_dist_sensor_cercano_m=140.0 if sensores_cerca > 0 else None,
            temperatura_c=float(temp_act) if temp_act is not None else 12.0,
            humedad_relativa_pct=float(hum_act) if hum_act is not None else 60.0,
            precipitacion_mm=float(lluvia_act) if lluvia_act is not None else 0.0,
            viento_velocidad_kmh=float(viento_act) if viento_act is not None else 8.0,
        )
        ia_min = round(
            max(0.2, emt_min + (float(res_ia["exceso_espera_seg"]) / 60.0) * 0.35),
            1,
        )
        ia_sec = round(ia_min * 60.0, 1)

        registrado = registrar_prediccion_online(
            stop_id=stop_id,
            line=l_cod,
            destination=str(bus.get("destination", "-")),
            distance_bus_m=dist_b,
            pred_emt_seg=emt_sec,
            pred_ia_seg=ia_sec,
            modelo_version=nombre_modelo,
            origen="SONDA_24H",
        )
        return {
            "ok": registrado,
            "stop_id": stop_id,
            "line": l_cod,
            "pred_emt_min": emt_min,
            "pred_ia_min": ia_min,
            "worker_url": URL_API_BASE,
        }

    return {"ok": False, "motivo": "Sin autobuses en rango (2-50 min) en las paradas muestreadas"}


if __name__ == "__main__":
    resultado = ejecutar_sonda_evaluacion()
    print(f"[SONDA-24H] {json.dumps(resultado, ensure_ascii=False)}")
