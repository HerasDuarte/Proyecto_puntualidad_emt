# 📘 Diccionario de Datos: Capa Silver Unificada (`data/processed/capa_silver.parquet`)

Este documento describe el esquema consolidado de la matriz tabular de entrenamiento y evaluación generada por [`scripts/construir_capa_silver.py`](../scripts/construir_capa_silver.py), integrando las cuatro fuentes del proyecto sin fuga de datos (*data leakage*).

---

### 🎯 Variables Objetivo (*Targets*) y Partición Experimental

| Columna | Tipo Polars | Descripción de Negocio | Rol en Modelado |
| :--- | :--- | :--- | :--- |
| **`emt_desviacion_headway_seg`** | `pl.Float32` | Diferencia en segundos entre el intervalo real observado entre autobuses consecutivos de la misma línea y el intervalo teórico programado en GTFS (`emt_intervalo_entre_buses_seg - emt_headway_teorico_seg`). | **Variable Objetivo Principal (`target_1`)**. Mide irregularidad y efecto acordeón (*bus bunching*). |
| **`emt_exceso_espera_seg`** | `pl.Float32` | Diferencia en segundos entre el tiempo estimado de llegada del primer autobús (`emt_orden_arribo_linea == 1`) y la espera media teórica esperada (`emt_headway_teorico_seg / 2.0`). | **Variable Objetivo Secundaria (`target_2`)**. Mide la demora percibida por el viajero en parada (100 % cobertura). |
| **`emt_deficit_velocidad_kmh`** | `pl.Float32` | Diferencia en `km/h` entre la velocidad implícita de aproximación al poste y la velocidad comercial teórica programada en GTFS (`emt_velocidad_aprox_kmh - gtfs_velocidad_teorica_kmh`). | **Métrica Objetivo Cinemática (`target_3`)**. Mide pérdida de velocidad comercial por congestión. |
| **`emt_ratio_regularidad`** | `pl.Float32` | Cociente adimensional `emt_intervalo_entre_buses_seg / emt_headway_teorico_seg` (`> 1.25` hueco severo; `< 0.75` apelotonamiento). | **Métrica de Diagnóstico**. Evalúa regularidad relativa normalizada por frecuencia. |
| **`split_temporal`** | `pl.String` | Partición cronológica estricta asignada por días naturales completos en hora oficial de Madrid (`"train"`, `"val"`, `"test"`). | **Control Experimental**. Garantiza evaluación sin fuga temporal entre Modelos 1, 2 y 3. |

---

### 🚌 Bloque 1 — Identificadores, Telemetría EMT y Predictores Estructurales GTFS (Base Modelo 1)

| Columna | Tipo Polars | Descripción de Negocio |
| :--- | :--- | :--- |
| **`timestamp_captura_utc`** / **`ts_emt_utc`** | `pl.String` / `pl.Datetime(UTC)` | Marca temporal exacta de la consulta de llegada en poste. |
| **`stop_id`** | `pl.String` | Identificador único de parada EMT normalizado en mayúsculas. |
| **`line`** | `pl.String` | Código comercial de línea EMT normalizado con relleno `zfill(3)` en códigos numéricos (`001`, `027`, `C1`, `N12`). |
| **`destination`** | `pl.String` | Cabecera de destino reportada por el vehículo en servicio. |
| **`bus_id`** | `pl.String` | Identificador físico del autobús asignado (`null` si no hay coche asignado). |
| **`estimate_arrive_sec`** / **`emt_espera_min`** | `pl.Int32` / `pl.Float32` | Tiempo restante estimado hasta la llegada (`null` en centinelas `888888` y `999999`). |
| **`distance_bus_m`** | `pl.Int32` | Distancia geométrica restante en metros desde el autobús hasta la parada. |
| **`position_type_bus`** | `pl.Int8` | Tipo de posicionamiento SAE (`0`: GPS real en ruta, `1`: proyección). |
| **`is_head`** | `pl.Boolean` | Indicador de autobús estacionado en cabecera (incluye centinela `888888`). |
| **`emt_velocidad_aprox_kmh`** | `pl.Float32` | Velocidad efectiva implícita de aproximación al poste `(distance_bus_m / estimate_arrive_sec) * 3.6`, acotada a `[0, 80] km/h`. |
| **`emt_estado_operativo`** | `pl.String` | Categoría operativa del vehículo (`En_Cabecera`, `Inminente_<2min`, `Aproximacion_Media`, `Lejano_>15min`, `Sin_Estimacion`). |
| **`emt_orden_arribo_linea`** | `pl.Int8` | Orden secuencial (`1`, `2`, `3`...) de llegada dentro del mismo boletín de parada y línea. |
| **`emt_intervalo_entre_buses_seg`** | `pl.Float32` | Separación temporal real en segundos respecto al autobús precedente de la misma línea. |
| **`emt_headway_teorico_seg`** | `pl.Float32` | Intervalo medio oficial programado en `maestro_gtfs.parquet` para esa parada, línea, tipo de jornada y hora. |
| **`hora_decimal_madrid`** / **`hora_entera`** | `pl.Float32` / `pl.Int32` | Hora local oficial de Madrid (`Europe/Madrid`, gestionando CET/CEST). |
| **`hora_seno`** / **`hora_coseno`** | `pl.Float32` | Codificación cíclica continua de la hora local (`sin` / `cos` de `2π · hora / 24`). |
| **`es_fin_de_semana`** / **`tipo_jornada`** | `pl.Boolean` / `pl.String` | Régimen de calendario (`LABORABLE`, `VIERNES_VISPERA`, `FIN_DE_SEMANA`). |
| **`gtfs_en_alta_densidad_m30`** | `pl.Boolean` | Indica si la parada se ubica en el interior de la Almendra Central (M-30). |
| **`gtfs_distancia_centro_km0_m`** | `pl.Float32` | Distancia geodésica en metros respecto a la Puerta del Sol (Km 0). |
| **`gtfs_saturacion_marquesina_15min`** | `pl.Float32` | Volumen programado de expediciones concurrentes en esa parada en ventanas de 15 minutos. |
| **`gtfs_friccion_acumulada_m30`** | `pl.Float32` | Índice estructural de exposición de la línea a zonas densas dentro de M-30. |
| **`gtfs_indice_sinuosidad`** | `pl.Float32` | Cociente entre longitud real de trazado y distancia en línea recta entre cabeceras. |
| **`gtfs_hub_conectividad_parada`** | `pl.Int16` | Número de líneas distintas de EMT que confluyen en la parada. |
| **`gtfs_es_cabecera_terminal`** | `pl.Boolean` | Indica si la parada actúa como cabecera de inicio o fin de expedición. |
| **`gtfs_velocidad_teorica_kmh`** | `pl.Float32` | Velocidad comercial programada en GTFS para el tramo y franja horaria. |

---

### 🚦 Bloque 2 — Entorno de Tráfico Urbano IDW en Tiempo Real (Incorporado en Modelo 2)

Acoplado mediante interpolación espacial inversa a la distancia (`radio <= 500 m`) y `join_asof(..., strategy="backward", tolerance="15m")`:

| Columna | Tipo Polars | Descripción de Negocio |
| :--- | :--- | :--- |
| **`trafico_n_sensores_radio`** | `pl.Int16` | Número de espiras electromagnéticas municipales dentro de `500 m` de la parada. |
| **`trafico_dist_sensor_cercano_m`** | `pl.Float32` | Distancia en metros al sensor de tráfico más próximo. |
| **`trafico_carga_entorno`** | `pl.Float32` | Carga vial ponderada por IDW (`0`–`100 %`) en los 15 minutos previos a la llegada. |
| **`trafico_ocupacion_entorno`** | `pl.Float32` | Porcentaje medio de ocupación de las espiras del entorno (`0`–`100 %`). |
| **`trafico_intensidad_entorno`** | `pl.Float32` | Intensidad media de vehículos/hora en los sensores próximos. |
| **`trafico_friccion_entorno`** | `pl.Float32` | Índice medio de fricción vial del entorno de la parada. |
| **`trafico_presion_entorno`** | `pl.Float32` | Indicador compuesto de presión de tráfico (`carga_entorno * (1 + log1p(friccion_entorno))`). |
| **`trafico_nivel_servicio_max`** | `pl.Int8` | Peor nivel de servicio vial reportado en el entorno (`0` fluido a `3` congestionado). |

---

### 🌧️ Bloque 3 — Meteorología y Persistencia Hídrica en Tiempo Real (Incorporado en Modelo 3)

Acoplado desde Madrid-Retiro (AEMET + respaldo *MET Norway*) mediante `join_asof(..., strategy="backward", tolerance="60m")` (incluyendo **`ts_meteo_utc`** de trazabilidad):

| Columna | Tipo Polars | Descripción de Negocio |
| :--- | :--- | :--- |
| **`temperatura_c`** | `pl.Float32` | Temperatura ambiente en grados Celsius (`-25,0` a `55,0 °C`). |
| **`sensacion_termica_c`** | `pl.Float32` | Temperatura aparente percibida en grados Celsius (`-35,0` a `60,0 °C`). |
| **`humedad_relativa_pct`** | `pl.Float32` | Humedad relativa del aire (`0,0`–`100,0 %`). |
| **`precipitacion_mm`** | `pl.Float32` | Precipitación total registrada en el intervalo de observación (`mm`). |
| **`lluvia_mm`** | `pl.Float32` | Fracción líquida de precipitación registrada en el intervalo (`mm`). |
| **`nevadas_cm`** | `pl.Float32` | Espesor de nieve registrado en el intervalo (`cm`). |
| **`visibilidad_m`** | `pl.Float32` | Distancia de visibilidad horizontal en metros (`>= 0 m`). |
| **`viento_velocidad_kmh`** | `pl.Float32` | Velocidad media sostenida del viento en `km/h`. |
| **`viento_rachas_kmh`** | `pl.Float32` | Velocidad máxima de racha de viento registrada en `km/h`. |
| **`meteo_es_lluvia`** | `pl.Int8` | Indicador binario de precipitación activa (`1` si `precipitacion_mm > 0`, `0` en caso contrario). |
| **`meteo_regimen_lluvia`** | `pl.String` | Clasificación operativa de intensidad pluviométrica (`Seco`, `Llovizna_Debil`, `Lluvia_Moderada`, `Lluvia_Intensa`). |
| **`meteo_precip_acum_1h_mm`** | `pl.Float32` | Precipitación acumulada deslizante en la última hora (`4` intervalos de 15 min, `mm`). |
| **`meteo_delta_temp_1h`** | `pl.Float32` | Variación térmica experimentada respecto a `1` hora antes (`°C`). |
| **`meteo_regimen_termico`** | `pl.String` | Clasificación térmica operativa (`Frio_Intenso`, `Fresco`, `Confort`, `Calor`). |
| **`meteo_baja_visibilidad`** | `pl.Int8` | Indicador binario de visibilidad reducida (`1` si `visibilidad_m < 5000 m`). |
| **`meteo_alerta_viento`** | `pl.Int8` | Indicador binario de viento fuerte o rachas elevadas (`>= 20 km/h` o rachas `>= 35 km/h`). |
| **`meteo_calzada_mojada`** | `pl.Int8` | Indicador de pavimento húmedo por precipitación acumulada reciente (`meteo_precip_acum_1h_mm >= 0,05 mm`). |
| **`meteo_indice_adversidad`** | `pl.Float32` | Índice compuesto continuo de adversidad meteorológica sobre la conducción urbana. |