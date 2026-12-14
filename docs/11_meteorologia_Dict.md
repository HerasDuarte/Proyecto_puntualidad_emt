# 📘 Diccionario de Datos: Serie Longitudinal Meteorológica de Madrid (`meteo_madrid_*.parquet`)

Este documento describe el esquema técnico, las reglas de saneamiento físico y las variables derivadas mediante ingeniería de características empleadas en el cuaderno dinámico [`11_EDA_meteorologia.ipynb`](../notebooks/11_EDA_meteorologia.ipynb).

---

### 📋 Tabla Unificada de Variables (Ingesta + Feature Engineering)

| Columna | Tipo de Dato (Polars) | Descripción de Negocio | Rol en el Modelo / Importancia |
| :--- | :--- | :--- | :--- |
| **`timestamp_captura_utc`** | `String` a `pl.String` | Marca temporal ISO-8601 en UTC de ingestión en el pipeline *serverless* (Cloudflare Worker / D1) o captura inicial local. | **Clave Primaria / Cruce**. Eje de ordenación, deduplicación y enlace temporal (`join_asof`). |
| **`timestamp_api_madrid`** | `String` a `pl.String` | Marca temporal local oficial de Madrid (`Europe/Madrid`) reportada por el proveedor meteorológico (`timestamp_meteo_local` en particiones iniciales). | **Metadato Temporal**. Sincronización cronológica de emisión y auditoría de latencia. |
| **`temperatura_c`** | `Float64` a `pl.Float32` | Temperatura seca del aire medida a 2 metros sobre el suelo en grados Celsius (`°C`). Acotada al dominio físico `[-25.0, 55.0] °C`. | **Variable Predictora Base**. Captura estrés térmico y extremos de frío o calor urbano. |
| **`sensacion_termica_c`** | `Float64` a `pl.Float32` | Temperatura aparente percibida en grados Celsius (`°C`) considerando temperatura, viento y humedad. Acotada a `[-35.0, 60.0] °C`. | **Variable Predictora Derivada**. Disponible en capturas con cálculo aparente del proveedor. |
| **`humedad_relativa_pct`** | `Float64` a `pl.Float32` | Porcentaje de saturación de vapor de agua en el aire (`0 %` – `100 %`). Acotado estrictamente a `[0.0, 100.0]`. | **Variable Predictora**. Indicador de condensación, empañamiento y confort en parada. |
| **`es_de_dia`** | `Int64` a `pl.Int8` | Indicador binario discretizado (`1` = periodo diurno solar, `0` = nocturno). Conserva `null` en boletines puramente instrumentales sin campo solar. | **Indicador Contextual**. Segmenta ciclo diurno natural frente a nocturnidad. |
| **`precipitacion_mm`** | `Float64` a `pl.Float32` | Precipitación total acumulada en el intervalo de medición (`mm`). Saneada anulando lecturas negativas (`< 0`) y preservando ceros secos (`0.0`). | **Variable Predictora Principal**. Factor crítico de pérdida de adherencia y congestión vial. |
| **`lluvia_mm`** | `Float64` a `pl.Float32` | Fracción líquida de la precipitación acumulada en el intervalo (`mm`). Saneada exigiendo no negatividad (`>= 0.0`). | **Desglose Hidrometeorológico**. Permite aislar episodios de lluvia frente a precipitación sólida. |
| **`nevadas_cm`** | `Float64` a `pl.Float32` | Espesor de nieve fresca acumulada en el intervalo (`cm`). Saneada exigiendo no negatividad (`>= 0.0`). | **Alerta Invernal**. Detecta episodios de nevada con disrupción severa en calzada. |
| **`visibilidad_m`** | `Float64` a `pl.Float32` | Alcance visual horizontal atmosférico en metros (`m`). Saneado exigiendo valores no negativos (`>= 0.0 m`). | **Variable Predictora Visual**. Captura episodios de niebla densa o calima que ralentizan la flota. |
| **`codigo_tiempo_wmo`** | `Int64` a `pl.Int16` | Código meteorológico estándar de la Organización Meteorológica Mundial (`0` – `99`). Validado en `[0, 99]` conservando `null` cuando no aplica. | **Clasificador Sinóptico**. Tipifica el estado presente del cielo y fenómenos atmosféricos. |
| **`viento_velocidad_kmh`** | `Float64` a `pl.Float32` | Velocidad media sostenida del viento en kilómetros por hora (`km/h`, `velocidad_viento_kmh` en ingesta inicial). Acotada a `[0.0, 250.0] km/h`. | **Variable Predictora Dinámica**. Refleja condiciones de temporal urbano que afectan la marcha. |
| **`viento_rachas_kmh`** | `Float64` a `pl.Float32` | Velocidad máxima de racha de viento registrada en el intervalo (`km/h`, `rachas_viento_kmh` en ingesta inicial). Acotada a `[0.0, 300.0] km/h`. | **Variable de Turbulencia**. Detecta picos extremos de viento y riesgo operacional. |
| **`hora_decimal_madrid`** | `Nueva` a `pl.Float32` | Hora local oficial de Madrid (`Europe/Madrid`, gestionando cambios CET/CEST) expresada en escala continua (`0.0` – `24.0`). | **Feature Engineering**. Descriptor de estacionalidad intradiaria. |
| **`es_fin_de_semana`** | `Nueva` a `pl.Boolean` | Indicador binario que separa sábados y domingos frente a jornadas laborables. | **Feature Engineering**. Captura el cambio estructural de demanda entre días. |
| **`meteo_es_lluvia`** | `Nueva` a `pl.Int8` | Indicador binario instantáneo de precipitación activa (`1` si `precipitacion_mm > 0.0`, `0` en caso contrario). | **Feature Engineering**. Detecta lluvia en curso en el momento del boletín. |
| **`meteo_regimen_lluvia`** | `Nueva` a `pl.String` | Clasificación operativa de intensidad pluviométrica (`"Seco"`, `"Llovizna_Debil"`, `"Lluvia_Moderada"`, `"Lluvia_Intensa"`). | **Feature Engineering**. Segmenta no-linealidades de fricción y velocidad vial. |
| **`meteo_precip_acum_1h_mm`** | `Nueva` a `pl.Float32` | Precipitación acumulada móvil en los últimos `4` boletines (~`60` minutos) en milímetros (`mm`). | **Feature Engineering Temporal**. Cuantifica la carga hídrica reciente en calzada. |
| **`meteo_delta_temp_1h`** | `Nueva` a `pl.Float32` | Variación térmica respecto a hace `60` minutos (`4` boletines) en grados Celsius (`°C`). | **Feature Engineering Temporal**. Captura caídas bruscas de temperatura y frentes. |
| **`meteo_regimen_termico`** | `Nueva` a `pl.String` | Clasificación operativa de confort térmico urbano (`"Frio_Intenso"`, `"Fresco"`, `"Confort"`, `"Calor"`). | **Feature Engineering**. Modela extremos térmicos sobre demanda y operación. |
| **`meteo_baja_visibilidad`** | `Nueva` a `pl.Int8` | Indicador binario de visibilidad reducida (`1` si `visibilidad_m < 5000.0 m`, `0` en caso contrario). | **Feature Engineering**. Detecta niebla o bruma densa que ralentiza la marcha. |
| **`meteo_alerta_viento`** | `Nueva` a `pl.Int8` | Indicador binario de viento adverso (`1` si `viento_velocidad_kmh >= 20.0 km/h` o `viento_rachas_kmh >= 35.0 km/h`). | **Feature Engineering**. Alerta de turbulencia y riesgo operacional en superficie. |
| **`meteo_calzada_mojada`** | `Nueva` a `pl.Int8` | Indicador binario de persistencia de calzada húmeda (`1` si `meteo_precip_acum_1h_mm >= 0.05 mm`). | **Feature Engineering Temporal**. Preserva el efecto de asfalto mojado tras cesar la lluvia. |
| **`meteo_indice_adversidad`** | `Nueva` a `pl.Float32` | Índice sintético continuo que pondera precipitación instantánea, acumulado horario, baja visibilidad, viento y frío extremo. | **Feature Engineering Compuesto**. Predictor global de severidad meteorológica. |


---

### 🔍 Reglas de Linaje, Continuidad y Saneamiento Aplicadas

1. **Continuidad Temporal sin Imputación:** Se evalúan los saltos entre boletines únicos consecutivos (`timestamp_captura_utc`) mediante `detectar_huecos_temporales(..., umbral_min=20.0)` respecto a la cadencia nominal de `15` minutos. No se interpolan ni rellenan lecturas durante cortes externos de origen.

2. **Conciliación Multi-Fuente y Evolución de Esquema:** El repositorio unifica tres etapas de captura: ingesta local inicial (`Open-Meteo`), extracción instrumental oficial en el borde (**AEMET OpenData `3195` Madrid-Retiro**) y respaldo automático europeo (**MET Norway**). Se reconcilian mediante `coalesce` los alias nominales históricos (`timestamp_meteo_local`, `velocidad_viento_kmh`, `rachas_viento_kmh`) y se preservan como nulos estructurales (`null`) los atributos exclusivos de modelos numéricos en los boletines puramente instrumentales.

3. **Saneamiento Determinista de Extremos Físicos:**
   - Conversión de valores térmicos fuera de dominio físico (`temperatura_c` fuera de `[-25.0, 55.0] °C` o `sensacion_termica_c` fuera de `[-35.0, 60.0] °C`) a `null`.
   - Acotación física (`clip [0.0, 100.0]`) sobre `humedad_relativa_pct`.
   - Anulación de valores negativos espurios (`< 0.0`) en variables acumulativas y de alcance (`precipitacion_mm`, `lluvia_mm`, `nevadas_cm`, `visibilidad_m`, `viento_velocidad_kmh`, `viento_rachas_kmh`), manteniendo intactos los ceros secos (`0.0`).
