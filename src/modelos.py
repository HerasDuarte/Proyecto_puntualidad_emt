"""
Módulo de Entrenamiento Progresivo y Evaluación de Modelos de Retraso EMT Madrid
===============================================================================
Implementa el pipeline reproducible de Machine Learning sobre la Capa Silver
(data/processed/capa_silver.parquet) evaluando tres niveles de enriquecimiento:
1. Nivel 1 (Baseline Estructural): Oferta programada GTFS + estacionalidad horaria.
2. Nivel 2 (+ Tráfico Urbano IDW): Entorno vial en tiempo real (<= 500 m, lag <= 15 min).
3. Nivel 3 (+ Meteorología Retiro): Condiciones atmosféricas y persistencia hídrica (lag <= 60 min).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

logger = logging.getLogger(__name__)

TARGETS_DISPONIBLES: tuple[str, ...] = (
    "emt_desviacion_headway_seg",
    "emt_exceso_espera_seg",
    "emt_deficit_velocidad_kmh",
)

# Predictores base Nivel 1: Estructura GTFS + calendario + posición en línea (sin fuga de target)
FEATURES_NUM_NIVEL_1: list[str] = [
    "hora_decimal_madrid",
    "hora_seno",
    "hora_coseno",
    "emt_headway_teorico_seg",
    "emt_orden_arribo_linea",
    "distance_bus_m",
    "gtfs_distancia_centro_km0_m",
    "gtfs_saturacion_marquesina_15min",
    "gtfs_friccion_acumulada_m30",
    "gtfs_indice_sinuosidad",
    "gtfs_hub_conectividad_parada",
    "gtfs_velocidad_teorica_kmh",
]

FEATURES_BOOL_NIVEL_1: list[str] = [
    "es_fin_de_semana",
    "gtfs_en_alta_densidad_m30",
    "gtfs_es_cabecera_terminal",
]

FEATURES_CAT_NIVEL_1: list[str] = [
    "line",
    "tipo_jornada",
]

# Predictores añadidos Nivel 2: Entorno espacial de tráfico urbano IDW (<= 500 m)
FEATURES_NUM_NIVEL_2: list[str] = [
    "trafico_n_sensores_radio",
    "trafico_dist_sensor_cercano_m",
    "trafico_carga_entorno",
    "trafico_ocupacion_entorno",
    "trafico_intensidad_entorno",
    "trafico_friccion_entorno",
    "trafico_presion_entorno",
    "trafico_nivel_servicio_max",
]

# Predictores añadidos Nivel 3: Meteorología y persistencia hídrica (Madrid-Retiro)
FEATURES_NUM_NIVEL_3: list[str] = [
    "temperatura_c",
    "sensacion_termica_c",
    "humedad_relativa_pct",
    "precipitacion_mm",
    "lluvia_mm",
    "nevadas_cm",
    "visibilidad_m",
    "viento_velocidad_kmh",
    "viento_rachas_kmh",
    "meteo_precip_acum_1h_mm",
    "meteo_delta_temp_1h",
    "meteo_indice_adversidad",
]

FEATURES_BOOL_NIVEL_3: list[str] = [
    "meteo_es_lluvia",
    "meteo_baja_visibilidad",
    "meteo_alerta_viento",
    "meteo_calzada_mojada",
]

FEATURES_CAT_NIVEL_3: list[str] = [
    "meteo_regimen_lluvia",
    "meteo_regimen_termico",
]

ESQUEMA_NIVELES: dict[str, dict[str, list[str]]] = {
    "nivel_1_gtfs": {
        "num": FEATURES_NUM_NIVEL_1 + FEATURES_BOOL_NIVEL_1,
        "cat": FEATURES_CAT_NIVEL_1,
    },
    "nivel_2_trafico": {
        "num": FEATURES_NUM_NIVEL_1 + FEATURES_BOOL_NIVEL_1 + FEATURES_NUM_NIVEL_2,
        "cat": FEATURES_CAT_NIVEL_1,
    },
    "nivel_3_meteo": {
        "num": FEATURES_NUM_NIVEL_1 + FEATURES_BOOL_NIVEL_1 + FEATURES_NUM_NIVEL_2 + FEATURES_NUM_NIVEL_3 + FEATURES_BOOL_NIVEL_3,
        "cat": FEATURES_CAT_NIVEL_1 + FEATURES_CAT_NIVEL_3,
    },
}


@dataclass
class DatasetParticionado:
    """Contenedor tipado de matrices Train / Validation / Test listas para modelado."""

    nivel: str
    target: str
    columnas_num: list[str]
    columnas_cat: list[str]
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray


def preparar_matriz_modelado(
    df_silver: pl.DataFrame,
    target: str = "emt_desviacion_headway_seg",
    nivel: str = "nivel_3_meteo",
    acotar_target_percentiles: tuple[float, float] | None = (0.005, 0.995),
) -> DatasetParticionado:
    """
    Extrae las columnas correspondientes al nivel de enriquecimiento solicitado,
    filtra observaciones con target válido (excluyendo vehículos detenidos en cabecera
    o sin estimación), acota extremos extremos solo en entrenamiento si se indica,
    y separa estrictamente por split_temporal ('train', 'val', 'test').
    """
    if target not in TARGETS_DISPONIBLES:
        raise ValueError(f"Target '{target}' no soportado. Opciones válidas: {TARGETS_DISPONIBLES}")
        raise ValueError(f"Nivel '{nivel}' no soportado. Opciones válidas: {list(ESQUEMA_NIVELES.keys())}")

    esquema = ESQUEMA_NIVELES[nivel]
    cols_num = [c for c in esquema["num"] if c in df_silver.columns]
    cols_cat = [c for c in esquema["cat"] if c in df_silver.columns]
    todas_features = cols_num + cols_cat

    # Filtrar filas con target válido y vehículo activo en ruta (no en cabecera)
    df_valido = (
        df_silver.filter(
            pl.col(target).is_not_null()
            & (~pl.col("is_head").fill_null(False))
            & pl.col("split_temporal").is_in(["train", "val", "test"])
        )
        .select(["split_temporal", target, *todas_features])
        .with_columns(
            [
                *[pl.col(c).cast(pl.Float32) for c in cols_num],
                *[pl.col(c).cast(pl.String).fill_null("DESCONOCIDO") for c in cols_cat],
                pl.col(target).cast(pl.Float32),
            ]
        )
    )

    # Recorte suave de outliers extremos de telemetría únicamente sobre 'train'
    if acotar_target_percentiles is not None:
        p_low, p_high = acotar_target_percentiles
        s_train = df_valido.filter(pl.col("split_temporal") == "train")[target]
        if s_train.len() > 100:
            lim_inf = float(s_train.quantile(p_low))
            lim_sup = float(s_train.quantile(p_high))
            df_valido = df_valido.filter(
                (pl.col("split_temporal") != "train")
                | pl.col(target).is_between(lim_inf, lim_sup)
            )

    def _extraer_split(nombre_split: str) -> tuple[pd.DataFrame, np.ndarray]:
        sub = df_valido.filter(pl.col("split_temporal") == nombre_split)
        X_pd = sub.select(todas_features).to_pandas()
        y_arr = sub[target].to_numpy().astype(np.float32)
        return X_pd, y_arr

    X_train, y_train = _extraer_split("train")
    X_val, y_val = _extraer_split("val")
    X_test, y_test = _extraer_split("test")

    for c in cols_cat:
        categorias_train = sorted(X_train[c].dropna().unique().tolist())
        cat_dtype = pd.CategoricalDtype(categories=categorias_train, ordered=False)
        X_train[c] = X_train[c].astype(cat_dtype)
        X_val[c] = X_val[c].astype(cat_dtype)
        X_test[c] = X_test[c].astype(cat_dtype)

    return DatasetParticionado(
        nivel=nivel,
        target=target,
        columnas_num=cols_num,
        columnas_cat=cols_cat,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )


@dataclass
class ResultadoModelo:
    """Métricas y artefacto entrenado de un algoritmo candidato sobre un nivel y target."""

    nivel: str
    target: str
    algoritmo: str
    mae_val: float
    rmse_val: float
    r2_val: float
    mae_test: float
    rmse_test: float
    r2_test: float
    pct_dentro_2min_test: float
    modelo: Any


def calcular_metricas_regresion(y_real: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula MAE, RMSE, R2 y tasa de acierto operativo (< 120 s de error absoluto)."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae = float(mean_absolute_error(y_real, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_real, y_pred)))
    r2 = float(r2_score(y_real, y_pred))
    pct_2min = float(np.mean(np.abs(y_real - y_pred) <= 120.0) * 100.0)
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pct_dentro_2min": pct_2min,
    }


def _construir_preprocesador_sklearn(columnas_num: list[str], columnas_cat: list[str]) -> Any:
    """Preprocesador sin fuga de datos para modelos clásicos de scikit-learn (Ridge y Random Forest)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler
    pipe_num = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    pipe_cat = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="DESCONOCIDO")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", pipe_num, columnas_num),
            ("cat", pipe_cat, columnas_cat),
        ],
        remainder="drop",
    )


def entrenar_y_comparar_candidatos(
    dataset: DatasetParticionado,
    random_state: int = 42,
    incluir_random_forest: bool = True,
) -> tuple[list[ResultadoModelo], ResultadoModelo]:
    """
    Entrena los algoritmos candidatos sobre dataset.X_train / y_train,
    selecciona el ganador según menor MAE en dataset.X_val / y_val (evitando fuga sobre test)
    y reporta las métricas finales sobre dataset.X_test / y_test.
    """

    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    resultados: list[ResultadoModelo] = []

    # 1. Baseline Lineal Regularizado (Ridge)
    pre_ridge = _construir_preprocesador_sklearn(dataset.columnas_num, dataset.columnas_cat)
    modelo_ridge = Pipeline(
        steps=[
            ("prep", pre_ridge),
            ("reg", Ridge(alpha=10.0, random_state=random_state)),
        ]
    )
    modelo_ridge.fit(dataset.X_train, dataset.y_train)
    m_val = calcular_metricas_regresion(dataset.y_val, modelo_ridge.predict(dataset.X_val))
    m_test = calcular_metricas_regresion(dataset.y_test, modelo_ridge.predict(dataset.X_test))
    resultados.append(
        ResultadoModelo(
            nivel=dataset.nivel,
            target=dataset.target,
            algoritmo="Ridge_Lineal",
            mae_val=m_val["mae"],
            rmse_val=m_val["rmse"],
            r2_val=m_val["r2"],
            mae_test=m_test["mae"],
            rmse_test=m_test["rmse"],
            r2_test=m_test["r2"],
            pct_dentro_2min_test=m_test["pct_dentro_2min"],
            modelo=modelo_ridge,
        )
    )

    # 2. Random Forest (ensamble bagging no lineal)
    if incluir_random_forest:
        pre_rf = _construir_preprocesador_sklearn(dataset.columnas_num, dataset.columnas_cat)
        modelo_rf = Pipeline(
            steps=[
                ("prep", pre_rf),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=120,
                        max_depth=16,
                        min_samples_leaf=20,
                        max_samples=0.4,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        modelo_rf.fit(dataset.X_train, dataset.y_train)
        m_val = calcular_metricas_regresion(dataset.y_val, modelo_rf.predict(dataset.X_val))
        m_test = calcular_metricas_regresion(dataset.y_test, modelo_rf.predict(dataset.X_test))
        resultados.append(
            ResultadoModelo(
                nivel=dataset.nivel,
                target=dataset.target,
                algoritmo="Random_Forest",
                mae_val=m_val["mae"],
                rmse_val=m_val["rmse"],
                r2_val=m_val["r2"],
                mae_test=m_test["mae"],
                rmse_test=m_test["rmse"],
                r2_test=m_test["r2"],
                pct_dentro_2min_test=m_test["pct_dentro_2min"],
                modelo=modelo_rf,
            )
        )

    # 3. LightGBM (Gradient Boosting con soporte categórico nativo y early stopping en Val)
    # Pérdida cuantílica asimétrica (percentil 0,38): penaliza ~1,6x más pasarse
    # por arriba (riesgo de perder el bus) que quedarse corto (espera extra en parada).
    modelo_lgb = lgb.LGBMRegressor(
        objective="quantile",
        alpha=0.38,
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=30,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    modelo_lgb.fit(
        dataset.X_train,
        dataset.y_train,
        eval_X=dataset.X_val, eval_y=dataset.y_val,
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    m_val = calcular_metricas_regresion(dataset.y_val, modelo_lgb.predict(dataset.X_val))
    m_test = calcular_metricas_regresion(dataset.y_test, modelo_lgb.predict(dataset.X_test))
    resultados.append(
        ResultadoModelo(
            nivel=dataset.nivel,
            target=dataset.target,
            algoritmo="LightGBM",
            mae_val=m_val["mae"],
            rmse_val=m_val["rmse"],
            r2_val=m_val["r2"],
            mae_test=m_test["mae"],
            rmse_test=m_test["rmse"],
            r2_test=m_test["r2"],
            pct_dentro_2min_test=m_test["pct_dentro_2min"],
            modelo=modelo_lgb,
        )
    )

    # 4. XGBoost (Gradient Boosting con soporte categórico experimental nativo y early stopping en Val)
    # Regresión cuantílica nativa de XGBoost (percentil 0,38) alineada con el
    # coste asimétrico de transporte público (minimizar riesgo de perder el bus).
    modelo_xgb = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=0.38,
        n_estimators=800,
        learning_rate=0.05,
        max_depth=8,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_weight=20,
        enable_categorical=True,
        tree_method="hist",
        early_stopping_rounds=40,
        eval_metric="mae",
        random_state=random_state,
        n_jobs=-1,
    )
    modelo_xgb.fit(
        dataset.X_train,
        dataset.y_train,
        eval_set=[(dataset.X_val, dataset.y_val)],
        verbose=False,
    )
    m_val = calcular_metricas_regresion(dataset.y_val, modelo_xgb.predict(dataset.X_val))
    m_test = calcular_metricas_regresion(dataset.y_test, modelo_xgb.predict(dataset.X_test))
    resultados.append(
        ResultadoModelo(
            nivel=dataset.nivel,
            target=dataset.target,
            algoritmo="XGBoost",
            mae_val=m_val["mae"],
            rmse_val=m_val["rmse"],
            r2_val=m_val["r2"],
            mae_test=m_test["mae"],
            rmse_test=m_test["rmse"],
            r2_test=m_test["r2"],
            pct_dentro_2min_test=m_test["pct_dentro_2min"],
            modelo=modelo_xgb,
        )
    )

    resultados.sort(key=lambda r: r.mae_val)
    ganador = resultados[0]
    return resultados, ganador


def tabla_resumen_resultados(resultados: list[ResultadoModelo]) -> pd.DataFrame:
    """Convierte una lista de ResultadoModelo en una tabla comparativa ordenada."""
    return pd.DataFrame(
        [
            {
                "Nivel": r.nivel,
                "Target": r.target,
                "Algoritmo": r.algoritmo,
                "MAE_Val_seg": round(r.mae_val, 2),
                "RMSE_Val_seg": round(r.rmse_val, 2),
                "R2_Val": round(r.r2_val, 4),
                "MAE_Test_seg": round(r.mae_test, 2),
                "RMSE_Test_seg": round(r.rmse_test, 2),
                "R2_Test": round(r.r2_test, 4),
                "Acierto_<=2min_%": round(r.pct_dentro_2min_test, 2),
            }
            for r in resultados
        ]
    )


def cargar_artefacto_modelo(
    ruta_modelo: Path | str,
) -> dict[str, Any]:
    """Carga un artefacto .joblib serializado desde models/."""
    ruta = Path(ruta_modelo)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el artefacto de modelo: {ruta}")
    return joblib.load(ruta)

def predecir_exceso_espera_punto(
    artefacto: dict[str, Any],
    *,
    line: str,
    tipo_jornada: str,
    hora_decimal_madrid: float,
    headway_teorico_seg: float,
    distance_bus_m: float,
    distancia_centro_km0_m: float,
    en_alta_densidad_m30: bool,
    hub_conectividad_parada: int,
    es_cabecera_terminal: bool = False,
    orden_arribo_linea: int = 1,
    saturacion_marquesina_15min: float = 4.0,
    friccion_acumulada_m30: float = 0.5,
    indice_sinuosidad: float = 1.25,
    velocidad_teorica_kmh: float = 13.5,
    trafico_carga_entorno: float | None = None,
    trafico_n_sensores_radio: int = 0,
    trafico_dist_sensor_cercano_m: float | None = None,
    temperatura_c: float | None = None,
    humedad_relativa_pct: float | None = None,
    precipitacion_mm: float | None = None,
    viento_velocidad_kmh: float | None = None,
) -> dict[str, float | str]:
    """
    Ejecuta inferencia puntual en tiempo real sobre un artefacto entrenado
    (Nivel 1 GTFS, Nivel 2 Tráfico o Nivel 3 Multimodal) construyendo todas las
    variables derivadas con exactamente el mismo esquema que la Capa Silver.
    """
    line_norm = str(line).strip().upper()
    if line_norm.isdigit():
        line_norm = line_norm.zfill(3)

    es_finde = 1.0 if tipo_jornada == "FIN_DE_SEMANA" else 0.0
    hora_seno = float(np.sin(2.0 * np.pi * hora_decimal_madrid / 24.0))
    hora_coseno = float(np.cos(2.0 * np.pi * hora_decimal_madrid / 24.0))

    carga_val = float(trafico_carga_entorno) if trafico_carga_entorno is not None else np.nan
    friccion_traf = (carga_val / 25.0) if not np.isnan(carga_val) else np.nan
    presion_traf = (
        float(carga_val * (1.0 + np.log1p(max(0.0, friccion_traf))))
        if not np.isnan(carga_val)
        else np.nan
    )
    nivel_serv = (
        0.0 if np.isnan(carga_val) else (3.0 if carga_val >= 75 else (2.0 if carga_val >= 50 else (1.0 if carga_val >= 25 else 0.0)))
    )

    precip_val = float(precipitacion_mm) if precipitacion_mm is not None else 0.0
    es_lluvia = 1.0 if precip_val > 0.0 else 0.0
    calzada_mojada = 1.0 if precip_val >= 0.05 else 0.0
    temp_val = float(temperatura_c) if temperatura_c is not None else 12.0
    viento_val = float(viento_velocidad_kmh) if viento_velocidad_kmh is not None else 8.0
    hum_val = float(humedad_relativa_pct) if humedad_relativa_pct is not None else 60.0

    if precip_val <= 0.0:
        reg_lluvia = "Seco"
    elif precip_val < 0.5:
        reg_lluvia = "Llovizna_Debil"
    elif precip_val < 2.0:
        reg_lluvia = "Lluvia_Moderada"
    else:
        reg_lluvia = "Lluvia_Intensa"

    if temp_val < 5.0:
        reg_term = "Frio_Intenso"
    elif temp_val < 12.0:
        reg_term = "Fresco"
    elif temp_val <= 26.0:
        reg_term = "Confort"
    else:
        reg_term = "Calor"

    fila: dict[str, Any] = {
        "hora_decimal_madrid": float(hora_decimal_madrid),
        "hora_seno": hora_seno,
        "hora_coseno": hora_coseno,
        "emt_headway_teorico_seg": float(headway_teorico_seg),
        "emt_orden_arribo_linea": float(orden_arribo_linea),
        "distance_bus_m": float(distance_bus_m),
        "gtfs_distancia_centro_km0_m": float(distancia_centro_km0_m),
        "gtfs_saturacion_marquesina_15min": float(saturacion_marquesina_15min),
        "gtfs_friccion_acumulada_m30": float(friccion_acumulada_m30),
        "gtfs_indice_sinuosidad": float(indice_sinuosidad),
        "gtfs_hub_conectividad_parada": float(hub_conectividad_parada),
        "gtfs_velocidad_teorica_kmh": float(velocidad_teorica_kmh),
        "es_fin_de_semana": es_finde,
        "gtfs_en_alta_densidad_m30": 1.0 if en_alta_densidad_m30 else 0.0,
        "gtfs_es_cabecera_terminal": 1.0 if es_cabecera_terminal else 0.0,
        "line": line_norm,
        "tipo_jornada": tipo_jornada,
        "trafico_n_sensores_radio": float(trafico_n_sensores_radio),
        "trafico_dist_sensor_cercano_m": float(trafico_dist_sensor_cercano_m) if trafico_dist_sensor_cercano_m is not None else np.nan,
        "trafico_carga_entorno": carga_val,
        "trafico_ocupacion_entorno": carga_val * 0.55 if not np.isnan(carga_val) else np.nan,
        "trafico_intensidad_entorno": carga_val * 14.0 if not np.isnan(carga_val) else np.nan,
        "trafico_friccion_entorno": friccion_traf,
        "trafico_presion_entorno": presion_traf,
        "trafico_nivel_servicio_max": nivel_serv,
        "temperatura_c": temp_val,
        "sensacion_termica_c": temp_val - 0.5,
        "humedad_relativa_pct": hum_val,
        "precipitacion_mm": precip_val,
        "lluvia_mm": precip_val,
        "nevadas_cm": 0.0,
        "visibilidad_m": 10000.0 if precip_val == 0.0 else 4500.0,
        "viento_velocidad_kmh": viento_val,
        "viento_rachas_kmh": viento_val * 1.6,
        "meteo_precip_acum_1h_mm": precip_val,
        "meteo_delta_temp_1h": 0.0,
        "meteo_indice_adversidad": round(precip_val * 3.0 + max(0.0, viento_val - 15.0) / 15.0, 3),
        "meteo_es_lluvia": es_lluvia,
        "meteo_baja_visibilidad": 1.0 if precip_val >= 2.0 else 0.0,
        "meteo_alerta_viento": 1.0 if viento_val >= 20.0 else 0.0,
        "meteo_calzada_mojada": calzada_mojada,
        "meteo_regimen_lluvia": reg_lluvia,
        "meteo_regimen_termico": reg_term,
    }

    cols_num = artefacto["columnas_num"]
    cols_cat = artefacto["columnas_cat"]
    X_punto = pd.DataFrame([{c: fila.get(c, np.nan) for c in cols_num + cols_cat}])
    for c in cols_num:
        X_punto[c] = pd.to_numeric(X_punto[c], errors="coerce").astype(np.float32)

    modelo = artefacto["modelo"]
    # Alinear categorías exactas con el modelo entrenado si es LightGBM / XGBoost
    cats_modelo = getattr(modelo, "_Booster", None)
    if cats_modelo is not None and hasattr(cats_modelo, "pandas_categorical") and cats_modelo.pandas_categorical:
        for idx_c, col_c in enumerate(cols_cat):
            cats_entrenadas = cats_modelo.pandas_categorical[idx_c]
            X_punto[col_c] = pd.Categorical(X_punto[col_c], categories=cats_entrenadas)
    else:
        for col_c in cols_cat:
            X_punto[col_c] = X_punto[col_c].astype("category")

    exceso_pred_seg = float(modelo.predict(X_punto)[0])
    espera_teorica_seg = float(headway_teorico_seg) / 2.0
    espera_total_pred_seg = max(0.0, espera_teorica_seg + exceso_pred_seg)

    explicacion_shap = _explicar_contribucion_local(modelo, X_punto, cols_num + cols_cat)

    if exceso_pred_seg >= 240.0:
        estado = "🔴 Retraso elevado previsto"
    elif exceso_pred_seg >= 90.0:
        estado = "🟠 Demora moderada prevista"
    else:
        estado = "🟢 Puntualidad dentro de lo habitual"

    return {
        "exceso_espera_seg": round(exceso_pred_seg, 1),
        "exceso_espera_min": round(exceso_pred_seg / 60.0, 2),
        "espera_teorica_min": round(espera_teorica_seg / 60.0, 2),
        "espera_total_pred_min": round(espera_total_pred_seg / 60.0, 2),
        "estado_operativo": estado,
        "explicacion_shap": explicacion_shap,
    }


def _explicar_contribucion_local(
    modelo: Any,
    X_punto: pd.DataFrame,
    nombres_cols: list[str],
    factor_escala_llegada: float = 0.35,
) -> str:
    """
    Extrae los valores SHAP locales mediante LightGBM (pred_contrib=True)
    y los traduce a lenguaje cotidiano inmediato para el viajero.
    """
    try:
        contrib = modelo.predict(X_punto, pred_contrib=True)[0]
    except Exception:
        return "Tráfico actual y distancia del autobús en recorrido"

    grupos_seg: dict[str, float] = {
        "tráfico denso en la zona": 0.0,
        "autobús aún lejos en recorrido": 0.0,
        "intervalo largo entre autobuses": 0.0,
        "alta demanda en esta franja": 0.0,
    }
    for idx_f, col in enumerate(nombres_cols):
        if idx_f >= len(contrib) - 1:
            break
        val_s = float(contrib[idx_f]) * factor_escala_llegada
        if col.startswith("trafico_"):
            grupos_seg["tráfico denso en la zona"] += val_s
        elif col in ("distance_bus_m", "emt_orden_arribo_linea"):
            grupos_seg["autobús aún lejos en recorrido"] += val_s
        elif col.startswith("gtfs_") or col in ("emt_headway_teorico_seg", "line"):
            grupos_seg["intervalo largo entre autobuses"] += val_s
        else:
            grupos_seg["alta demanda en esta franja"] += val_s

    relevantes = sorted(
        [(k, v) for k, v in grupos_seg.items() if v >= 10.0],
        key=lambda item: item[1],
        reverse=True,
    )[:2]

    if not relevantes:
        return "Retraso acumulado en el recorrido"

    frases = [relevantes[0][0].capitalize()]
    if len(relevantes) == 2:
        conector = " e " if relevantes[1][0].startswith("i") else " y "
        frases.append(conector + relevantes[1][0])

    return "".join(frases)

def buscar_alternativas_en_vivo(
    *,
    stop_origen_id: str,
    stop_dest_id: str | None,
    df_paradas: pd.DataFrame,
    df_lineas_paradas: pd.DataFrame,
    df_llegadas_vivas: pd.DataFrame,
    es_horario_nocturno: bool,
    radio_caminata_m: float = 800.0,
    max_opciones: int = 5,
) -> tuple[str, pd.DataFrame]:
    """
    Busca paradas alternativas con autobuses reales en aproximación en D1 cuando
    la parada de origen seleccionada no dispone de lecturas activas en ese instante.

    - Si se indica stop_dest_id, busca paradas a <= radio_caminata_m del origen con
      buses activos en D1 cuya línea pase posteriormente (stop_sequence_subida < stop_sequence_bajada)
      a <= radio_caminata_m del destino, indicando parada de subida y parada de bajada.
    - Si no hay destino seleccionado (o sin coincidencia directa), devuelve las
      paradas activas más cercanas respetando el régimen horario (diurno vs Búhos N*).
    """
    if df_llegadas_vivas.empty or df_paradas.empty:
        return "sin_datos", pd.DataFrame()

    df_vivas = df_llegadas_vivas.copy()
    df_vivas["stop_id"] = df_vivas["stop_id"].astype(str).str.strip().str.upper()
    df_vivas["line_norm"] = df_vivas["line"].astype(str).str.strip().str.upper()
    df_vivas["line_norm"] = df_vivas["line_norm"].apply(lambda x: x.zfill(3) if x.isdigit() else x)

    # Filtrar solo autobuses reales con estimación positiva (no parados en cabecera)
    if "estimate_arrive_sec" in df_vivas.columns:
        df_vivas = df_vivas[
            pd.to_numeric(df_vivas["estimate_arrive_sec"], errors="coerce").between(1, 7200)
        ]
    if df_vivas.empty:
        return "sin_datos", pd.DataFrame()

    # Coherencia de régimen horario: nocturno (Búhos N*/NC* + Aeropuerto 24h '203' + Especiales 'SE*') vs diurno
    es_nocturna_o_24h = (
        df_vivas["line_norm"].str.startswith("N")
        | df_vivas["line_norm"].str.startswith("SE")
        | (df_vivas["line_norm"] == "203")
    )
    es_solo_buho = df_vivas["line_norm"].str.startswith("N")
    df_regimen = df_vivas[es_nocturna_o_24h] if es_horario_nocturno else df_vivas[~es_solo_buho]
    if not df_regimen.empty:
        df_vivas = df_regimen


    paradas_idx = df_paradas.copy()
    paradas_idx["stop_id"] = paradas_idx["stop_id"].astype(str).str.strip().str.upper()
    paradas_idx = paradas_idx.drop_duplicates(subset=["stop_id"]).set_index("stop_id")

    if stop_origen_id not in paradas_idx.index:
        return "sin_datos", pd.DataFrame()

    lat_orig = float(paradas_idx.loc[stop_origen_id, "stop_lat"])
    lon_orig = float(paradas_idx.loc[stop_origen_id, "stop_lon"])

    # Calcular distancia a pie desde origen a todas las paradas con buses vivos
    stops_vivos = [s for s in df_vivas["stop_id"].unique() if s in paradas_idx.index and s != stop_origen_id]
    if not stops_vivos:
        return "sin_datos", pd.DataFrame()

    lats_v = paradas_idx.loc[stops_vivos, "stop_lat"].to_numpy(dtype=float)
    lons_v = paradas_idx.loc[stops_vivos, "stop_lon"].to_numpy(dtype=float)
    dlat = np.radians(lats_v - lat_orig)
    dlon = np.radians(lons_v - lon_orig)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat_orig)) * np.cos(np.radians(lats_v)) * np.sin(dlon / 2.0) ** 2
    dists_orig = 6_371_000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    mapa_dist_orig = dict(zip(stops_vivos, dists_orig))

    # MODO 1: Con destino seleccionado -> Buscar corredor alternativo origen -> destino
    if stop_dest_id and stop_dest_id in paradas_idx.index and not df_lineas_paradas.empty:
        lat_dest = float(paradas_idx.loc[stop_dest_id, "stop_lat"])
        lon_dest = float(paradas_idx.loc[stop_dest_id, "stop_lon"])

        # Paradas cercanas al destino (<= radio_caminata_m)
        todas_stops = paradas_idx.index.to_numpy()
        lats_all = paradas_idx["stop_lat"].to_numpy(dtype=float)
        lons_all = paradas_idx["stop_lon"].to_numpy(dtype=float)
        dlat_d = np.radians(lats_all - lat_dest)
        dlon_d = np.radians(lons_all - lon_dest)
        a_d = np.sin(dlat_d / 2.0) ** 2 + np.cos(np.radians(lat_dest)) * np.cos(np.radians(lats_all)) * np.sin(dlon_d / 2.0) ** 2
        dists_dest_all = 6_371_000.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a_d, 0.0, 1.0)))
        mapa_dist_dest = {
            s: float(d) for s, d in zip(todas_stops, dists_dest_all) if d <= radio_caminata_m
        }

        stops_subida_cerca = {s for s, d in mapa_dist_orig.items() if d <= radio_caminata_m}

        if stops_subida_cerca and mapa_dist_dest:
            lp = df_lineas_paradas.copy()
            lp["stop_id"] = lp["stop_id"].astype(str).str.strip().str.upper()
            lp["line_norm"] = lp["line"].astype(str).str.strip().str.upper()
            lp["line_norm"] = lp["line_norm"].apply(lambda x: x.zfill(3) if x.isdigit() else x)

            lp_sub = lp[lp["stop_id"].isin(stops_subida_cerca)].rename(
                columns={"stop_id": "stop_subida", "stop_sequence": "seq_subida"}
            )
            lp_baj = lp[lp["stop_id"].isin(mapa_dist_dest.keys())].rename(
                columns={"stop_id": "stop_bajada", "stop_sequence": "seq_bajada"}
            )

            cruces = lp_sub.merge(lp_baj, on=["line_norm", "direction"], how="inner")
            cruces = cruces[cruces["seq_subida"] < cruces["seq_bajada"]]

            # Enlazar con buses reales en aproximación en D1 en stop_subida
            vivas_sub = df_vivas[df_vivas["stop_id"].isin(stops_subida_cerca)].copy()
            candidatos = vivas_sub.merge(
                cruces[["line_norm", "stop_subida", "stop_bajada"]].drop_duplicates(),
                left_on=["line_norm", "stop_id"],
                right_on=["line_norm", "stop_subida"],
                how="inner",
            )

            if not candidatos.empty:
                candidatos["dist_origen_m"] = candidatos["stop_id"].map(mapa_dist_orig).round(0).astype(int)
                candidatos["dist_destino_m"] = candidatos["stop_bajada"].map(mapa_dist_dest).round(0).astype(int)
                candidatos["caminata_total_m"] = candidatos["dist_origen_m"] + candidatos["dist_destino_m"]
                candidatos["nombre_subida"] = candidatos["stop_id"].map(
                    lambda s: str(paradas_idx.loc[s, "stop_name"]) if s in paradas_idx.index else s
                )
                candidatos["nombre_bajada"] = candidatos["stop_bajada"].map(
                    lambda s: str(paradas_idx.loc[s, "stop_name"]) if s in paradas_idx.index else s
                )
                candidatos = (
                    candidatos.sort_values(["caminata_total_m", "estimate_arrive_sec"])
                    .drop_duplicates(subset=["stop_id", "line_norm"])
                    .head(max_opciones)
                )
                return "con_destino", candidatos

    # MODO 2: Sin destino (o sin ruta directa en radio) -> Paradas activas más cercanas en el mismo régimen horario
    df_vivas_cerca = df_vivas[df_vivas["stop_id"].isin(mapa_dist_orig.keys())].copy()
    df_vivas_cerca["dist_origen_m"] = df_vivas_cerca["stop_id"].map(mapa_dist_orig).round(0).astype(int)
    df_vivas_cerca["nombre_subida"] = df_vivas_cerca["stop_id"].map(
        lambda s: str(paradas_idx.loc[s, "stop_name"]) if s in paradas_idx.index else s
    )
    df_vivas_cerca = (
        df_vivas_cerca.sort_values(["dist_origen_m", "estimate_arrive_sec"])
        .drop_duplicates(subset=["stop_id", "line_norm"])
        .head(max_opciones)
    )
    return "proximidad", df_vivas_cerca
