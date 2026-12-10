# 📘 Diccionario de Datos: Red de Sensores y Dinámica del Tráfico Urbano (`trafico_sensores_*.parquet`)

Este documento describe el esquema técnico, las reglas de saneamiento físico y las variables derivadas mediante ingeniería de características y proyección geodésica (*IDW*) empleadas en el cuaderno dinámico [`10_EDA_sensores_trafico.ipynb`](../notebooks/10_EDA_sensores_trafico.ipynb).

---

### 📋 Tabla Unificada de Variables (Ingesta + Feature Engineering)

| Columna | Tipo de Dato (Polars) | Descripción de Negocio | Rol en el Modelo / Importancia |
| :--- | :--- | :--- | :--- |
| **`timestamp_trafico`** | `String` a `pl.String` | Marca temporal oficial de publicación del boletín XML por el Centro de Gestión de la Movilidad (`informo.madrid.es` / `datos.madrid.es`). | **Metadato Temporal**. Sincronización cronológica de emisión en origen. |
| **`timestamp_captura_utc`** | `String` a `pl.String` | Marca temporal ISO-8601 en UTC de ingestión en el pipeline *serverless* (Cloudflare Worker / D1). | **Clave Primaria / Cruce**. Eje de ordenación, deduplicación y enlace temporal (`join_asof`). |
| **`idelem`** | `String` a `pl.String` | Identificador único del punto de medida (espira electromagnética o estación de aforo), normalizado en mayúsculas sin espacios residuales. | **Clave Primaria Espacial**. Vincula cada lectura con su emplazamiento físico. |
| **`descripcion`** | `String` a `pl.String` | Denominación vial o tramo asociado al punto de medida en el callejero de Madrid. | **Descriptor Cualitativo**. Referencia topológica para auditoría forense. |
| **`intensidad`** | `Float64` a `pl.Float32` | Flujo vehicular medido en el intervalo (`vehículos/hora`). Saneado anulando códigos centinela (`-1`) y rebotes electrónicos (`> 15.000 veh/h`). | **Variable Predictora**. Cuantifica el volumen absoluto de circulación. |
| **`ocupacion`** | `Float64` a `pl.Float32` | Porcentaje de tiempo (`0 %` – `100 %`) que el sensor permanece ocupado por vehículos. Saneado anulando `-1` y acotado a `[0, 100]`. | **Variable Predictora**. Mide la saturación física de la calzada. |
| **`carga`** | `Float64` a `pl.Float32` | Grado de congestión (`0 %` – `100 %`) ponderado por la capacidad teórica de la vía. Saneado anulando `-1` y acotado a `[0, 100]`. | **Variable Predictora Principal**. Indicador sintético municipal de congestión. |
| **`nivel_servicio`** | `Float64` a `pl.Float32` | Código discreto municipal de fluidez (`0`: Fluido, `1`: Lento, `2`: Retenciones, `3`: Congestión). | **Variable Operativa**. Estado categórico de circulación en el tramo. |
| **`velocidad_trafico`** | `Float64` a `pl.Float32` | Velocidad media registrada (`km/h`; cobertura parcial restringida a estaciones específicas de M-30 y túneles urbanos). | **Variable Auxiliar**. Descartada para modelado general por alta ausencia transversal (`> 99,9 %`). |
| **`lat`** | `Float64` a `pl.Float32` | Latitud geográfica en WGS84 (`EPSG:4326`), propagada por `idelem` desde los boletines geolocalizados dentro de `[40.30°, 40.65°]`. | **Coordenada Espacial**. Base para vecindad geodésica e interpolación *IDW*. |
| **`lon`** | `Float64` a `pl.Float32` | Longitud geográfica en WGS84 (`EPSG:4326`), propagada por `idelem` desde los boletines geolocalizados dentro de `[-3.90°, -3.50°]`. | **Coordenada Espacial**. Base para vecindad geodésica e interpolación *IDW*. |
| **`trafico_indice_friccion`** | `Nueva` a `pl.Float32` | Ratio sintético de resistencia vial calculado como `(ocupacion * carga) / max(intensidad, 1.0)`. | **Feature Engineering**. Discrimina flujo denso fluido frente a retención severa. |
| **`trafico_regimen`** | `Nueva` a `pl.String` | Clasificación operativa del estado vial (`"Libre"`, `"Fluido"`, `"Saturado_Con_Movimiento"`, `"Colapso_Estatico"`). | **Feature Engineering**. Segmentación categórico-operativa de no-linealidades. |
| **`trafico_ratio_carga_intensidad`** | `Nueva` a `pl.Float32` | Relación `carga / max(intensidad, 1.0)` que captura la saturación relativa respecto al flujo medido. | **Feature Engineering**. Normaliza el impacto del volumen según capacidad vial. |
| **`hora_decimal_madrid`** | `Nueva` a `pl.Float32` | Hora local oficial de Madrid (`Europe/Madrid`, gestionando cambios CET/CEST) expresada en escala continua (`0.0` – `24.0`). | **Feature Engineering**. Descriptor de estacionalidad intradiaria. |
| **`es_fin_de_semana`** | `Nueva` a `pl.Boolean` | Indicador binario que separa sábados y domingos frente a jornadas laborables. | **Feature Engineering**. Captura el cambio estructural de demanda entre días. |
| **`trafico_n_sensores_radio`** | `Nueva` a `pl.Int16` | Número de puntos de medida operativos dentro del radio de búsqueda geodésico (`<= 500 m`, con auditoría comparativa a `<= 1.000 m`). | **Feature Engineering Espacial**. Mide la densidad de instrumentación del entorno. |
| **`trafico_dist_sensor_cercano_m`** | `Nueva` a `pl.Float32` | Distancia geodésica mínima en metros desde la parada EMT hasta el punto de medida más próximo. | **Feature Engineering Espacial**. Pondera la fiabilidad espacial de la extrapolación. |
| **`trafico_carga_entorno`** | `Nueva` a `pl.Float32` | Grado de congestión (`carga`) interpolado mediante inversa de la distancia ($w_i = 1 / \max(d_i, 10)^2$) en el radio de `500 m`. | **Feature Engineering Espacial**. Predictor principal de congestión local en parada. |
| **`trafico_ocupacion_entorno`** | `Nueva` a `pl.Float32` | Porcentaje de ocupación medio registrado en los sensores situados dentro del radio de `500 m` alrededor de la parada. | **Feature Engineering Espacial**. Mide la saturación física del entorno vial. |
| **`trafico_intensidad_entorno`** | `Nueva` a `pl.Float32` | Intensidad vehicular media (`vehículos/hora`) registrada en los sensores dentro del radio de `500 m` de la parada. | **Feature Engineering Espacial**. Cuantifica la presión de flujo circundante. |
| **`trafico_friccion_entorno`** | `Nueva` a `pl.Float32` | Índice sintético de fricción vial medio en el entorno inmediato (`<= 500 m`) de la parada. | **Feature Engineering Espacial**. Resume la resistencia al avance en los accesos. |
| **`trafico_nivel_servicio_max`** | `Nueva` a `pl.Int8` | Peor código de nivel de servicio (`0` a `3`, o `-1` sin cobertura cercana) registrado entre los sensores del radio de `500 m`. | **Feature Engineering Espacial**. Detecta cuellos de botella críticos en el entorno. |
| **`trafico_presion_entorno`** | `Nueva` a `pl.Float32` | Métrica compuesta de estrés vial calculada como `trafico_carga_entorno * (1 + log1p(max(trafico_friccion_entorno, 0)))`. | **Feature Engineering Espacial**. Indicador global de estrés vial proyectado por parada. |

---

### 🔍 Reglas de Linaje, Continuidad y Saneamiento Aplicadas

1. **Continuidad Temporal sin Imputación:** Se evalúan los saltos entre boletines únicos consecutivos (`timestamp_captura_utc`) mediante `detectar_huecos_temporales(..., umbral_min=25.0)`. No se interpolan ni rellenan lecturas durante cortes perimetrales de origen.

2. **Propagación Geoespacial por Sensor (`idelem`):** Dado que las particiones iniciales previas a la ampliación del esquema carecen de coordenadas explícitas, se propagan `lat` y `lon` a partir de las lecturas geolocalizadas más recientes de cada sensor (`> 99,4 %` de cobertura). Los puntos publicados por el Ayuntamiento sin atributos espaciales en el XML (`st_x`, `st_y`) se conservan para agregaciones globales de ciudad y se excluyen únicamente del cálculo geodésico *IDW*.

3. **Saneamiento Determinista de Extremos:**
   - Conversión de códigos centinela municipales (`-1`) en `intensidad`, `ocupacion` y `carga` a valores nulos (`null`).
   - Filtrado de rebotes electrónicos en `intensidad > 15.000 veh/h` a `null`.
   - Acotación física (`clip [0.0, 100.0]`) sobre desbordamientos puntuales en `ocupacion` y `carga`.