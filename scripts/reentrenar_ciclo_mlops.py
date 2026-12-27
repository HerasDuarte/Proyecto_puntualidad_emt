"""
Orquestador de Aprendizaje Continuo y Reentrenamiento Automatizado (MLOps).
Implementa:
1) Descarga acotada de Hugging Face dentro de ventana deslizante (365 días).
2) Saneamiento de días con cobertura degradada de sensores/meteorología.
3) Puerta de calidad Champion vs. Challenger con autorreparación (Self-Healing):
   - Auto-Tuning si el modelo lleva >= 3 ciclos en estado ESTANCADA.
   - Ventana corta adaptativa (90 días) y fallback de nivel si hay DEGRADACIÓN.
4) Actualización del puntero dinámico models/modelo_activo.json, historial
   acotado (104 ciclos) y notificación por Telegram.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DIR_PROCESSED,
    DIR_RAW,
    HF_DATASET_ID_DEFECTO,
)

DIR_MODELS = ROOT_DIR / "models"

from src.modelos import cargar_artefacto_modelo  # noqa: E402
from src.utils import (  # noqa: E402
    descargar_zip_gtfs_oficial,
    enviar_notificacion_telegram,
)

load_dotenv()

VENTANA_DIAS_ENTRENAMIENTO = 365
VENTANA_DIAS_DRIFT_CORTO = 90
MAX_HISTORIAL_CICLOS = 104
MIN_FILAS_ENTRENAMIENTO = 20_000
UMBRAL_R2_MINIMO = 0.80
MARGEN_TOLERANCIA_MAE_SEG = 0.50

RUTA_MODELO_ACTIVO = DIR_MODELS / "modelo_activo.json"
RUTA_HISTORIAL_MLOPS = DIR_MODELS / "historial_entrenamientos.json"
RUTA_METRICAS_PARQUET = DIR_MODELS / "metricas_comparativas.parquet"
RUTA_CAPA_SILVER = DIR_PROCESSED / "capa_silver.parquet"

def cargar_historial_mlops(
    ruta: Path = RUTA_HISTORIAL_MLOPS,
) -> list[dict[str, Any]]:
    if not ruta.exists():
        return []
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except Exception:
        return []

def guardar_historial_mlops(
    historial: list[dict[str, Any]],
    ruta: Path = RUTA_HISTORIAL_MLOPS,
) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    recortado = historial[-MAX_HISTORIAL_CICLOS:]
    ruta.write_text(
        json.dumps(recortado, ensure_ascii=False, indent=2), encoding="utf-8"
    )

def obtener_champion_vigente(
    ruta_activo: Path = RUTA_MODELO_ACTIVO,
) -> dict[str, Any]:
    """Lee el puntero del modelo Champion o lo inicializa desde disco."""
    if ruta_activo.exists():
        try:
            return json.loads(ruta_activo.read_text(encoding="utf-8"))
        except Exception:
            pass

    archivo_def = "nivel_3_meteo_emt_exceso_espera_seg.joblib"
    ruta_j = DIR_MODELS / archivo_def
    if ruta_j.exists():
        art = cargar_artefacto_modelo(ruta_j)
        m_test = art.get("metricas_test") or {}
        return {
            "archivo_joblib": archivo_def,
            "nivel": "nivel_3_meteo",
            "algoritmo": str(art.get("algoritmo", "LightGBM")),
            "mae_test_seg": float(m_test.get("mae", 97.0)),
            "r2_test": float(m_test.get("r2", 0.887)),
            "pct_dentro_2min": float(m_test.get("pct_dentro_2min", 76.7)),
            "actualizado_utc": datetime.now(timezone.utc).isoformat(),
        }
    return {}
def descargar_ventana_hf(
    ventana_dias: int = VENTANA_DIAS_ENTRENAMIENTO,
) -> int:
    """
    Descarga desde Hugging Face únicamente los ficheros Parquet diarios
    comprendidos dentro de la ventana móvil (evita saturar disco tras años).
    """
    dataset_id = os.getenv("HF_DATASET_ID", "").strip() or HF_DATASET_ID_DEFECTO
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    api = HfApi(token=hf_token)

    fecha_corte = (
        datetime.now(timezone.utc) - timedelta(days=ventana_dias)
    ).strftime("%Y%m%d")
    archivos_repo = api.list_repo_files(
        repo_id=dataset_id, repo_type="dataset"
    )

    descargados = 0
    patron_fecha = re.compile(r"(\d{8})\.parquet$")
    for ruta_remota in archivos_repo:
        if not ruta_remota.endswith(".parquet"):
            continue
        m_fecha = patron_fecha.search(ruta_remota)
        if m_fecha and m_fecha.group(1) < fecha_corte:
            continue

        destino_local = DIR_RAW / "realtime" / Path(ruta_remota).name
        if "emt" in ruta_remota:
            destino_local = DIR_RAW / "realtime" / "emt" / Path(ruta_remota).name
        elif "trafico" in ruta_remota:
            destino_local = (
                DIR_RAW / "realtime" / "trafico" / Path(ruta_remota).name
            )
        elif "meteo" in ruta_remota:
            destino_local = (
                DIR_RAW / "realtime" / "meteorologia" / Path(ruta_remota).name
            )
        else:
            continue

        if destino_local.exists():
            continue

        destino_local.parent.mkdir(parents=True, exist_ok=True)
        ruta_cache = hf_hub_download(
            repo_id=dataset_id,
            filename=ruta_remota,
            repo_type="dataset",
            token=hf_token,
        )
        shutil.copy2(ruta_cache, destino_local)
        descargados += 1

    return descargados

def diagnosticar_evolucion_modelo(
    historial: list[dict[str, Any]],
    mae_nuevo: float,
    mae_champion: float,
    r2_nuevo: float,
) -> tuple[str, int]:
    """
    Clasifica la trayectoria del modelo en:
    - 'DEGRADADA' si empeora fuera de tolerancia o cae R2.
    - 'ESTANCADA' si lleva >= 3 ciclos con variación <= 0.5 s.
    - 'OPTIMA' si mejora el error o mantiene adaptación saludable.
    Devuelve (estado, rechazos_consecutivos_previos).
    """
    rechazos_prev = 0
    for reg in reversed(historial):
        if reg.get("accion") == "RECHAZADO":
            rechazos_prev += 1
        else:
            break

    if r2_nuevo < UMBRAL_R2_MINIMO or mae_nuevo > (
        mae_champion + MARGEN_TOLERANCIA_MAE_SEG
    ):
        return "DEGRADADA", rechazos_prev

    if len(historial) >= 2:
        ultimos_mae = [
            float(h["mae_test_seg"])
            for h in historial[-2:]
            if h.get("mae_test_seg") is not None
        ] + [mae_nuevo]
        if len(ultimos_mae) == 3 and (max(ultimos_mae) - min(ultimos_mae)) <= 0.50:
            return "ESTANCADA", rechazos_prev

    return "OPTIMA", rechazos_prev
def aplicar_ventana_y_saneamiento_silver(
    ventana_dias: int = VENTANA_DIAS_ENTRENAMIENTO,
    ruta_silver: Path = RUTA_CAPA_SILVER,
) -> int:
    """
    Recorta capa_silver.parquet a la ventana móvil activa y descarta días
    con cobertura corrupta de sensores (< 50 %) antes de entrenar.
    """
    if not ruta_silver.exists():
        return 0

    df = pd.read_parquet(ruta_silver)
    if df.empty:
        return 0

    col_ts = next(
        (
            c
            for c in ("timestamp_captura_utc", "fecha_hora_madrid", "fecha_madrid")
            if c in df.columns
        ),
        None,
    )
    if col_ts is not None:
        fechas = pd.to_datetime(df[col_ts], utc=True, errors="coerce")
        corte = datetime.now(timezone.utc) - timedelta(days=ventana_dias)
        df = df.loc[fechas >= corte].copy()

    if "trafico_carga_entorno" in df.columns and col_ts is not None:
        dia_str = pd.to_datetime(df[col_ts], utc=True, errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
        cob_dia = df["trafico_carga_entorno"].notna().groupby(dia_str).mean()
        dias_sanos = set(cob_dia[cob_dia >= 0.50].index)
        if dias_sanos:
            df = df.loc[dia_str.isin(dias_sanos)].copy()

    if col_ts is not None and not df.empty:
        dias_act = pd.to_datetime(df[col_ts], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        dias_unicos = sorted(dias_act.dropna().unique().tolist())
        n_d = len(dias_unicos)
        if n_d >= 3:
            corte_train = max(1, min(n_d - 2, int(round(n_d * 0.75))))
            corte_val = max(corte_train + 1, min(n_d - 1, int(round(n_d * 0.85))))
            set_train = set(dias_unicos[:corte_train])
            set_val = set(dias_unicos[corte_train:corte_val])
            df["split_temporal"] = [
                "train" if d in set_train else ("val" if d in set_val else "test")
                for d in dias_act
            ]

    df.to_parquet(ruta_silver, index=False, compression="zstd")
    return len(df)
def seleccionar_mejor_candidato(
    ruta_metricas: Path = RUTA_METRICAS_PARQUET,
) -> dict[str, Any] | None:
    """
    Evalúa los 3 niveles (nivel_3_meteo, nivel_2_trafico, nivel_1_gtfs)
    para el target principal y devuelve el candidato con menor MAE en Test.
    """
    if not ruta_metricas.exists():
        return None
    df_m = pd.read_parquet(ruta_metricas)
    sub = df_m[df_m["Target"] == "emt_exceso_espera_seg"].copy()
    if sub.empty:
        return None

    mejor_fila = sub.sort_values("MAE_Test_seg", ascending=True).iloc[0]
    nivel = str(mejor_fila["Nivel"])
    archivo = f"{nivel}_emt_exceso_espera_seg.joblib"
    if not (DIR_MODELS / archivo).exists():
        return None

    return {
        "archivo_joblib": archivo,
        "nivel": nivel,
        "algoritmo": str(mejor_fila["Algoritmo"]),
        "mae_test_seg": float(mejor_fila["MAE_Test_seg"]),
        "r2_test": float(mejor_fila["R2_Test"]),
        "pct_dentro_2min": float(mejor_fila.get("Pct_Dentro_2min", 0.0)),
    }

def _ejecutar_pipeline_entrenamiento(auto_tuning: bool = False) -> None:
    env_sub = os.environ.copy()
    if auto_tuning:
        env_sub["MLOPS_AUTO_TUNING"] = "1"
    subprocess.run(
        [sys.executable, "-m", "scripts.entrenar_modelos"],
        cwd=str(ROOT_DIR),
        check=True,
    )

def _construir_linaje_modelo(
    archivo_joblib: str,
    n_filas_silver: int,
    ruta_silver: Path = RUTA_CAPA_SILVER,
) -> dict[str, Any]:
    """Recopila metadatos de trazabilidad (GTFS, fechas Silver, features y commit SHA)."""
    fecha_min, fecha_max = None, None
    if ruta_silver.exists():
        try:
            df_s = pd.read_parquet(ruta_silver, columns=["timestamp_captura_utc"])
            ts = pd.to_datetime(df_s["timestamp_captura_utc"], utc=True, errors="coerce").dropna()
            if not ts.empty:
                fecha_min = ts.min().strftime("%Y-%m-%d")
                fecha_max = ts.max().strftime("%Y-%m-%d")
        except Exception:
            pass

    versiones_gtfs = sorted(
        (DIR_PROCESSED / "versiones_gtfs").glob("maestro_gtfs_*.parquet")
    )
    gtfs_tag = (
        versiones_gtfs[-1].stem.replace("maestro_gtfs_", "")
        if versiones_gtfs
        else "gtfs_nube_vigente"
    )

    n_features = 0
    ruta_art = DIR_MODELS / archivo_joblib
    if ruta_art.exists():
        try:
            art = cargar_artefacto_modelo(ruta_art)
            n_features = len(art.get("columnas_num", [])) + len(
                art.get("columnas_cat", [])
            )
        except Exception:
            pass

    try:
        commit_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT_DIR),
            text=True,
        ).strip()
    except Exception:
        commit_sha = "desconocido"

    return {
        "gtfs_version_tag": gtfs_tag,
        "silver_fecha_inicio": fecha_min,
        "silver_fecha_fin": fecha_max,
        "silver_filas_entrenamiento": n_filas_silver,
        "total_variables_modelo": n_features,
        "git_commit_sha": commit_sha,
    }

def ejecutar_ciclo_mlops() -> dict[str, Any]:
    ahora_iso = datetime.now(timezone.utc).isoformat()
    historial = cargar_historial_mlops()
    champion = obtener_champion_vigente()
    mae_champ = float(champion.get("mae_test_seg", 999.0))

    # Respaldar artefactos Champion actuales por si hay que revertir
    backup_dir = DIR_MODELS / "_backup_champion"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for f_job in DIR_MODELS.glob("*.joblib"):
        shutil.copy2(f_job, backup_dir / f_job.name)

    n_desc = descargar_ventana_hf(VENTANA_DIAS_ENTRENAMIENTO)
    ruta_maestro = ROOT_DIR / "data" / "processed" / "maestro_gtfs.parquet"
    if not ruta_maestro.exists():
        import io
        import zipfile

        dir_gtfs_raw = ROOT_DIR / "data" / "raw" / "gtfs"
        dir_gtfs_raw.mkdir(parents=True, exist_ok=True)
        zips_gtfs = sorted((ROOT_DIR / "data" / "raw" / "versiones_gtfs").glob("gtfs_*.zip"))
        zip_bytes = zips_gtfs[-1].read_bytes() if zips_gtfs else descargar_zip_gtfs_oficial()
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for miembro in zf.infolist():
                if not miembro.is_dir() and miembro.filename.lower().endswith(".txt"):
                    nombre_txt = Path(miembro.filename).name
                    (dir_gtfs_raw / nombre_txt).write_bytes(zf.read(miembro.filename))
        subprocess.run(
            [sys.executable, "-m", "scripts.pipeline_limpieza"],
            cwd=str(ROOT_DIR),
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "scripts.construir_maestro_gtfs"],
            cwd=str(ROOT_DIR),
            check=True,
        )

    subprocess.run(
        [sys.executable, "-m", "scripts.construir_capa_silver", "--sin-sincronizar-hf"],
        cwd=str(ROOT_DIR),
        check=True,
    )
    n_filas = aplicar_ventana_y_saneamiento_silver(VENTANA_DIAS_ENTRENAMIENTO)

    if n_filas < MIN_FILAS_ENTRENAMIENTO:
        shutil.rmtree(backup_dir, ignore_errors=True)
        return {"accion": "OMITIDO", "motivo": f"Muestra insuficiente ({n_filas} filas)"}

    # Comprobar si venimos de >= 3 ciclos estancados para activar Auto-Tuning
    activar_tuning = (
        len(historial) >= 3
        and all(h.get("estado_evolucion") == "ESTANCADA" for h in historial[-3:])
    )
    _ejecutar_pipeline_entrenamiento(auto_tuning=activar_tuning)
    candidato = seleccionar_mejor_candidato()

    estrategia = "ventana_365d_autotuning" if activar_tuning else "ventana_365d"
    estado_ev, rechazos_prev = diagnosticar_evolucion_modelo(
        historial,
        mae_nuevo=float(candidato["mae_test_seg"]) if candidato else 999.0,
        mae_champion=mae_champ,
        r2_nuevo=float(candidato["r2_test"]) if candidato else 0.0,
    )

    # Autorreparación ante DEGRADACIÓN: probar ventana corta adaptativa (90 días)
    if estado_ev == "DEGRADADA":
        n_corto = aplicar_ventana_y_saneamiento_silver(VENTANA_DIAS_DRIFT_CORTO)
        if n_corto >= MIN_FILAS_ENTRENAMIENTO // 2:
            _ejecutar_pipeline_entrenamiento(auto_tuning=True)
            cand_90 = seleccionar_mejor_candidato()
            if cand_90 and cand_90["mae_test_seg"] < (
                float(candidato["mae_test_seg"]) if candidato else 999.0
            ):
                candidato = cand_90
                estrategia = "autorreparacion_ventana_90d"
                estado_ev, rechazos_prev = diagnosticar_evolucion_modelo(
                    historial,
                    mae_nuevo=float(candidato["mae_test_seg"]),
                    mae_champion=mae_champ,
                    r2_nuevo=float(candidato["r2_test"]),
                )

    promovido = (
        candidato is not None
        and candidato["r2_test"] >= UMBRAL_R2_MINIMO
        and candidato["mae_test_seg"] <= (mae_champ + MARGEN_TOLERANCIA_MAE_SEG)
    )

    if promovido and candidato is not None:
        linaje = _construir_linaje_modelo(candidato["archivo_joblib"], n_filas)
        nuevo_champ = {
            **candidato,
            "actualizado_utc": ahora_iso,
            "estrategia": estrategia,
            "filas_entrenamiento": n_filas,
            "linaje_datos": linaje,
        }

        RUTA_MODELO_ACTIVO.write_text(
            json.dumps(nuevo_champ, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        ruta_hist_champ = DIR_MODELS / "historial_champions.json"
        hist_champs: list[dict[str, Any]] = []
        if ruta_hist_champ.exists():
            try:
                hist_champs = json.loads(ruta_hist_champ.read_text(encoding="utf-8"))
            except Exception:
                hist_champs = []
        if hist_champs and hist_champs[-1].get("fecha_fin_utc") is None:
            hist_champs[-1]["fecha_fin_utc"] = ahora_iso
        hist_champs.append(
            {
                "fecha_inicio_utc": ahora_iso,
                "fecha_fin_utc": None,
                "algoritmo": candidato.get("algoritmo", "LightGBM"),
                "archivo_joblib": candidato.get("archivo_joblib"),
                "estrategia": estrategia,
                "mae_test_seg": candidato.get("mae_test_seg"),
                "r2_test": candidato.get("r2_test"),
                "pct_dentro_2min": candidato.get("pct_dentro_2min"),
                "filas_entrenamiento": n_filas,
                "git_commit_sha": linaje.get("git_commit_sha", "-"),
            }
        )
        ruta_hist_champ.write_text(
            json.dumps(hist_champs[-104:], ensure_ascii=False, indent=2), encoding="utf-8"
        )

        accion = "PROMOVIDO"
        rechazos_act = 0
    else:
        # Restaurar artefactos Champion intactos (Fail-Safe Rollback)
        for f_bak in backup_dir.glob("*.joblib"):
            shutil.copy2(f_bak, DIR_MODELS / f_bak.name)
        accion = "RECHAZADO"
        rechazos_act = rechazos_prev + 1

    shutil.rmtree(backup_dir, ignore_errors=True)

    registro = {
        "fecha_utc": ahora_iso,
        "accion": accion,
        "estado_evolucion": estado_ev,
        "estrategia": estrategia,
        "nuevos_parquets_hf": n_desc,
        "filas_silver": n_filas,
        "nivel": candidato["nivel"] if candidato else champion.get("nivel"),
        "algoritmo": candidato["algoritmo"] if candidato else champion.get("algoritmo"),
        "mae_test_seg": round(candidato["mae_test_seg"], 2) if candidato else mae_champ,
        "r2_test": round(candidato["r2_test"], 4) if candidato else champion.get("r2_test"),
        "pct_dentro_2min": round(candidato["pct_dentro_2min"], 2) if candidato else 0.0,
        "rechazos_consecutivos": rechazos_act,
    }
    historial.append(registro)
    guardar_historial_mlops(historial)

    nombres_nivel = {
        "nivel_3_meteo": "Nivel 3 (GTFS + Tráfico + Meteo)",
        "nivel_2_trafico": "Nivel 2 (GTFS + Tráfico)",
        "nivel_1_gtfs": "Nivel 1 (Solo GTFS)",
    }
    nombres_estrategia = {
        "ventana_365d": "Histórico completo (hasta 365 días)",
        "ventana_365d_autotuning": "Histórico completo con ajuste fino",
        "autorreparacion_ventana_90d": "Autorreparación (últimos 90 días)",
    }
    nivel_legible = nombres_nivel.get(str(registro["nivel"]), str(registro["nivel"]).replace("_", " "))
    estrategia_legible = nombres_estrategia.get(estrategia, estrategia.replace("_", " "))
    algo_legible = str(registro["algoritmo"]).replace("_", " ")
    mae_nuevo_min = round(float(registro["mae_test_seg"]) / 60.0, 2)
    mae_champ_min = round(mae_champ / 60.0, 2)

    if accion == "PROMOVIDO":
        cabecera_res = "✅ *Nuevo modelo ganador activado en producción*"
        pie_res = "La aplicación pública ya está prediciendo con este nuevo modelo."
    else:
        cabecera_res = "🛡️ *Se mantiene el modelo activo sin cambios*"
        pie_res = (
            "El mejor candidato entrenado esta semana (entre los 24 modelos evaluados) no superó al modelo vigente "
            f"(diagnóstico: {estado_ev.lower()}), por lo que la app sigue operando con el ganador anterior."
        )

    msg_tg = (
        f"🧠 *Reentrenamiento Semanal MLOps · EMT Madrid*\n\n"
        f"{cabecera_res}\n"
        f"• *Mejor candidato:* {algo_legible} — {nivel_legible}\n"
        f"• *Estrategia:* {estrategia_legible} ({n_filas:,} registros)\n".replace(",", ".")
        + f"• *Error medio (MAE):* {registro['mae_test_seg']} s ({mae_nuevo_min} min) frente a {mae_champ:.2f} s ({mae_champ_min} min) del modelo activo\n"
        f"• *Ajuste (R²):* {registro['r2_test']} | *Acierto en ±2 min:* {registro['pct_dentro_2min']} %\n\n"
        f"ℹ️ {pie_res}"
    )
    if rechazos_act >= 3:
        msg_tg += (
            "\n\n🚨 *AVISO DE DERIVA (DRIFT):* Llevamos 3 semanas consecutivas sin mejorar al modelo activo. "
            "Conviene revisar la calidad de los datos de entrada."
        )
    enviar_notificacion_telegram(msg_tg)

    return registro

if __name__ == "__main__":
    res = ejecutar_ciclo_mlops()
    print(json.dumps(res, ensure_ascii=False, indent=2))
