# 📘 Diccionario de Datos: Estimaciones de Llegada en Tiempo Real EMT Madrid (`emt_llegadas_*.parquet`)

Este documento describe el esquema técnico, las reglas de saneamiento físico y las variables derivadas mediante ingeniería de características y cruce relacional GTFS empleadas en el cuaderno dinámico [`12_EDA_llegadas_emt.ipynb`](../notebooks/12_EDA_llegadas_emt.ipynb).

---

### 📋 Tabla Unificada de Variables (Ingesta + Feature Engineering)

| Columna | Tipo de Dato (Polars) | Descripción de Negocio | Rol en el Modelo / Importancia |
| :--- | :--- | :--- | :--- |
| **`session_id`** | `String` a `pl.String` | Identificador de lote de captura manual previo a la automatización 24/7 en la nube (`null` en producción cloud). | **Metadato de Auditoría**. Descartado en la matriz de entrenamiento. |
| **`session_start_utc`** | `String` a `pl.String` | Marca temporal ISO-8601 en UTC de inicio de barrido local (`null` en producción cloud). | **Metadato Temporal**. Referencia histórica de sesiones iniciales. |
| **`session_end_utc`** | `String` a `pl.String` | Marca temporal ISO-8601 en UTC de cierre de barrido local (`null` en producción cloud). | **Metadato Temporal**. Referencia histórica de sesiones iniciales. |
| **`timestamp_captura_utc`** | `String` a `pl.String` | Marca temporal ISO-8601 en UTC del instante exacto de consulta de llegada en poste. | **Clave Primaria / Cruce**. Eje de ordenación, deduplicación y enlace `join_asof`. |
| **`stop_id`** | `String` a `pl.String` | Código identificador único de parada EMT normalizado en mayúsculas sin espacios residuales. | **Clave Primaria Espacial**. Vincula cada estimación con `stops` y `maestro_gtfs`. |
| **`line`** | `String` a `pl.String` | Código comercial de línea EMT (`001`, `027`, `C1`, `N12`), normalizado con relleno `zfill(3)` en códigos puramente numéricos. | **Clave Relacional**. Enlaza directamente con `route_id` en el catálogo GTFS. |
| **`destination`** | `String` a `pl.String` | Cabecera de destino reportada por la telemetría del vehículo en servicio, normalizada en mayúsculas. | **Descriptor Operativo**. Permite desambiguar el sentido de marcha (`direction_id`). |
| **`bus_id`** | `String` a `pl.String` | Identificador físico único de la unidad asignada al servicio (`null` en estimaciones teóricas sin vehículo asignado). | **Identificador de Vehículo**. Seguimiento individual de expediciones en ruta. |
| **`estimate_arrive_sec`** | `Int64` a `pl.Int32` | Tiempo restante estimado en segundos hasta la llegada del autobús al poste (`999999` = código centinela sin previsión). | **Variable Objetivo / Base**. Cuantifica el tiempo de espera real en parada. |
| **`distance_bus_m`** | `Int64` a `pl.Int32` | Distancia geométrica restante en metros desde la posición GPS del vehículo hasta la parada consultada (`>= 0`). | **Variable Predictora**. Mide la proximidad física en el corredor vial. |
| **`position_type_bus`** | `String` a `pl.Int8` | Tipo de posicionamiento reportado por el SAE de EMT (`0`: posición real GPS en ruta, `1`: estimación proyectada). | **Indicador de Fiabilidad**. Discrimina telemetría GPS directa frente a proyección. |
| **`is_head`** | `String` a `pl.Boolean` | Indicador booleano que señala si el autobús permanece estacionado en cabecera antes de iniciar servicio. | **Filtro / Predictor**. Aísla retenciones en terminal frente a vehículos en marcha. |
| **`hora_decimal_madrid`** | `Nueva` a `pl.Float32` | Hora local oficial de Madrid (`Europe/Madrid`, gestionando cambios CET/CEST) expresada en escala continua (`0.0` – `24.0`). | **Feature Engineering**. Descriptor de estacionalidad intradiaria. |
| **`es_fin_de_semana`** | `Nueva` a `pl.Boolean` | Indicador binario que separa sábados y domingos frente a jornadas laborables. | **Feature Engineering**. Captura el cambio estructural de oferta y demanda. |
| **`emt_espera_min`** | `Nueva` a `pl.Float32` | Tiempo estimado de llegada expresado en minutos (`estimate_arrive_sec / 60.0`) tras anular códigos centinela (`>= 999999`). | **Feature Engineering**. Métrica operativa de espera percibida en parada. |
| **`emt_velocidad_aprox_kmh`** | `Nueva` a `pl.Float32` | Velocidad efectiva implícita de aproximación `(distance_bus_m / estimate_arrive_sec) * 3.6`, acotada al dominio `[0.0, 80.0] km/h`. | **Feature Engineering Cinemático**. Refleja la velocidad real de avance hacia el poste. |
| **`emt_orden_arribo_linea`** | `Nueva` a `pl.Int8` | Orden secuencial de llegada (`1`, `2`, `3`...) de los vehículos de una misma línea dentro del mismo boletín de parada. | **Feature Engineering Operativo**. Distingue el primer autobús frente a los sucesivos. |
| **`emt_intervalo_entre_buses_seg`** | `Nueva` a `pl.Float32` | Diferencia temporal en segundos respecto al autobús precedente de la misma línea en el mismo boletín (*headway* real observado). | **Feature Engineering / Target**. Detecta irregularidad y apelotonamiento (*bus bunching*). |
| **`emt_estado_operativo`** | `Nueva` a `pl.String` | Segmentación operativa del estado del vehículo (`"En_Cabecera"`, `"Inminente_<2min"`, `"Aproximacion_Media"`, `"Lejano_>15min"`, `"Sin_Estimacion"`). | **Feature Engineering Categórico**. Tipifica la fase de aproximación del servicio. |
| **`emt_headway_teorico_seg`** | `Nueva` a `pl.Float32` | Intervalo medio oficial programado en `maestro_gtfs.parquet` para esa línea, parada, tipo de jornada y franja horaria. | **Referencia Programada**. Línea base contractual contra la que medir desviaciones. |
| **`emt_desviacion_headway_seg`** | `Nueva` a `pl.Float32` | Diferencia entre el intervalo real observado entre autobuses consecutivos y el intervalo teórico (`emt_intervalo_entre_buses_seg - emt_headway_teorico_seg`). | **Variable Objetivo (`target`)**. Cuantifica el exceso de espera o retraso acumulado. |
| **`emt_ratio_regularidad`** | `Nueva` a `pl.Float32` | Cociente adimensional `emt_intervalo_entre_buses_seg / emt_headway_teorico_seg` (`> 1.5` hueco severo; `< 0.5` apelotonamiento). | **Indicador Normalizado**. Evalúa la regularidad relativa independientemente de la frecuencia. |

---

### 🔍 Reglas de Linaje, Continuidad y Saneamiento Aplicadas

1. **Continuidad Temporal sin Imputación:** Se evalúan los saltos entre lotes únicos consecutivos (`timestamp_captura_utc` truncado a minuto) mediante `detectar_huecos_temporales(..., umbral_min=15.0)` respecto a la cadencia nominal de `3` minutos. No se interpolan ni rellenan estimaciones durante cortes externos de origen (como la indisponibilidad documentada de MobilityLabs del `07`–`08/12/2026`).

2. **Normalización de Identificadores y Deduplicación:** Se eliminan espacios marginales, se unifican cadenas a mayúsculas y se aplica relleno a tres dígitos (`zfill(3)`) sobre códigos numéricos de `line` para garantizar el enlace relacional exacto con `route_id` de `maestro_gtfs.parquet`. Se deduplican colisiones exactas sobre `(timestamp_captura_utc, stop_id, line, bus_id, estimate_arrive_sec)`.

3. **Saneamiento Determinista de Códigos Centinela y Extremos:**
   - Conversión de códigos centinela de horizonte saturado (`estimate_arrive_sec >= 999999` o valores negativos `< 0`) a `null` en las métricas continuas de espera (`emt_espera_min`) y velocidad (`emt_velocidad_aprox_kmh`), preservando su trazabilidad mediante la categoría `"Sin_Estimacion"` en `emt_estado_operativo`.
   - Anulación de distancias negativas espurias (`distance_bus_m < 0`) y acotación de velocidades implícitas de aproximación al rango urbano realista `[0.0, 80.0] km/h`.
