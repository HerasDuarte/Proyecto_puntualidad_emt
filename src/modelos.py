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
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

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
    if nivel not in ESQUEMA_NIVELES:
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


def _construir_preprocesador_sklearn(columnas_num: list[str], columnas_cat: list[str]) -> ColumnTransformer:
    """Preprocesador sin fuga de datos para modelos clásicos de scikit-learn (Ridge y Random Forest)."""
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
    modelo_lgb = lgb.LGBMRegressor(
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
    modelo_xgb = xgb.XGBRegressor(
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
