# 🚌 Predicción de Puntualidad en la Red de Autobuses de la EMT de Madrid
### Estudio Comparativo mediante Enriquecimiento Progresivo de Datos (*GTFS + Tráfico Urbano + Meteorología*)

[![Streamlit App](https://img.shields.io/badge/Streamlit-App_en_Vivo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://proyecto-emt-madrid-live.streamlit.app/)
[![CI Pipeline](https://img.shields.io/github/actions/workflow/status/HerasDuarte/Proyecto_puntualidad_emt/ci_tests.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI%20Pipeline)](https://https://github.com)

> 🌐 **Cuadro de Mando en Producción (Tiempo Real):** Explora la red, consulta paradas en vivo, monitoriza la congestión vial y audita el catálogo GTFS en directo en **[proyecto-emt-madrid-live.streamlit.app](https://proyecto-emt-madrid-live.streamlit.app/)**.

Sistema de ingeniería de datos y aprendizaje automático (*Machine Learning*) diseñado para auditar, modelar y predecir los retrasos en la red de transporte público de superficie de Madrid (**EMT Madrid**).

El proyecto sigue una **metodología experimental incremental en tres etapas**, entrenando y comparando **tres modelos predictivos progresivos** sobre un mismo conjunto de validación para medir con rigor el impacto real que aporta cada nueva fuente de información abierta:

1. **Modelo 1 — Baseline Estructural (`GTFS`):** Predicción basada exclusivamente en la oferta planificada, topología vial, saturación simultánea por marquesina en ventanas de 15 minutos, sinuosidad normalizada y contención espacial dentro de la **M-30**.
2. **Modelo 2 — Contexto Vial (`GTFS + Tráfico Ayuntamiento de Madrid`):** Incorporación del estado del tráfico urbano en tiempo real (intensidad, ocupación, carga vial y nivel de servicio ponderados mediante *Inverse Distance Weighting* alrededor de cada parada).
3. **Modelo 3 — Multimodal Completo (`GTFS + Tráfico + Meteorología`):** Integración de variables climáticas cada 15 minutos (precipitación, nieve, visibilidad, rachas de viento y temperatura) para capturar su efecto multiplicador sobre la velocidad comercial y los tiempos de embarque.

---

## 🏗️ Arquitectura del Proyecto

El repositorio sigue una estructura modular de ingeniería de software que separa el laboratorio exploratorio (`notebooks/`) del motor de producción (`src/`), los scripts ejecutables (`scripts/`), los artefactos cartográficos (`reports/`), los diccionarios de datos (`docs/`) y las pruebas automatizadas (`tests/`):

```text
Proyecto_puntualidad_emt/
├── .github/
│   └── workflows/
│       ├── ci_tests.yml                 # Integración continua automática (ruff + pytest)
│       ├── sincronizar_nube_hf.yml      # Archivado diario Cloudflare D1 -> Hugging Face
│       ├── auditar_gtfs.yml             # Auditoría diaria independiente del catálogo GTFS y Worker
│       ├── vigilar_salud.yml            # Vigilancia proactiva cada 3h de disponibilidad de APIs
│       ├── reentrenar_modelos.yml       # Ciclo semanal autónomo de reentrenamiento MLOps
│       └── sonda_evaluacion.yml         # Sonda sintética 24/7 disparada cada 15 min por Cloudflare Worker
├── app/
│   ├── dashboard.py                     # Cuadro de mando ciudadano en producción (2 pestañas en vivo)
│   └── monitor_sistema.py               # Panel técnico de observabilidad 24/7, auditoría y MLOps (Fail-Closed)
├── cloudflare_worker/
│   ├── src/index.ts                     # Orquestador serverless 24/7 (EMT + Tráfico + AEMET/MET Norway)
│   ├── src/paradas.ts                   # Catálogo estratificado vigente (4939 paradas autogenerado)
│   ├── schema.sql                       # Esquema relacional de Cloudflare D1
│   └── wrangler.toml                    # Configuración de Cron Triggers y bindings D1 + Browser Run
├── data/
│   ├── raw/
│   │   ├── gtfs/                        # 8 tablas originales GTFS vigentes de EMT Madrid
│   │   ├── gtfs_eda_snapshot/           # Instantánea congelada para reproducibilidad exacta de los EDA
│   │   ├── versiones_gtfs/              # Snapshots históricos crudos de versiones GTFS
│   │   ├── sensores_trafico/            # Instantánea estática de auditoría (sensores.csv)
│   │   └── realtime/                    # Capturas diarias en Parquet (emt/, trafico/, meteorologia/)
│   └── processed/
│       ├── *_limpio.csv                 # 8 tablas GTFS saneadas
│       ├── m30_oficial.geojson          # Polígono oficial de la circunvalación M-30
│       ├── maestro_gtfs.parquet         # Tabla Analítica Maestra consolidada (49 columnas)
│       ├── capa_silver.parquet          # Matriz tabular unificada lista para ML (63 columnas)
│       ├── catalogo_dashboard/          # Catálogo Parquet optimizado (846 KB) para el dashboard
│       ├── cuarentena/                  # Registros huérfanos aislados pendientes de reconciliación
│       └── versiones_gtfs/              # Historial JSON y copias versionadas de maestro_gtfs
├── docs/                                # Diccionarios de datos auditados (01 a 13)
├── models/                              # Artefactos .joblib, modelo_activo.json e historial_champions.json
├── notebooks/                           # EDAs estructurales y espaciales (01 a 15)
├── reports/                             # Mapas estáticos PNG e interactivos HTML
├── src/
│   ├── config.py                        # Configuración centralizada de rutas, URLs y constantes
│   ├── utils.py                         # Utilidades matemáticas (Haversine), Regex y Parquet DRY
│   ├── limpieza.py                      # Saneamiento GTFS, cuarentena y Feature Engineering
│   ├── consolidacion.py                 # Ensamblaje relacional en Polars Lazy -> Parquet ZSTD
│   ├── sensores_trafico.py              # Ingesta XML tráfico Madrid y cruce espacial IDW
│   ├── meteorologia.py                  # Ingesta meteorológica cada 15 min (AEMET / Open-Meteo)
│   ├── emt_realtime.py                  # Recolector rotativo EMT (catálogo dinámico de paradas)
│   ├── servicios_live.py                # Cliente compartido D1, tráfico XML, catálogo HF y salud de APIs
│   └── modelos.py                       # Pipeline ML progresivo, inferencia puntual y alternativas en vivo
├── scripts/
│   ├── pipeline_limpieza.py             # Ejecuta la limpieza completa de las 8 tablas GTFS
│   ├── construir_maestro_gtfs.py        # Genera la Tabla Analítica Maestra en Parquet
│   ├── construir_capa_silver.py         # Ensambla la Capa Silver unificada (GTFS + Tráfico + Meteo)
│   ├── entrenar_modelos.py              # Entrena y compara Modelos 1, 2 y 3 guardando artefactos en models/
│   ├── capturar_trafico_madrid.py       # Descarga instantánea de sensores del Ayuntamiento
│   ├── test_conexion_api.py             # Verifica credenciales y consulta en vivo MobilityLabs
│   ├── generar_catalogo_dashboard.py    # Genera y sincroniza catálogo Parquet con Hugging Face
│   ├── ejecutar_ingesta_realtime.py     # Orquestador continuo multi-fuente en local
│   ├── sincronizar_desde_cloudflare.py  # Sincronización D1 -> local, auditoría GTFS y cuarentenas
│   ├── archivar_nube_a_hf.py            # Volcado transaccional D1 -> Hugging Face + snapshots GTFS
│   ├── auditar_gtfs_nube.py             # Auditoría diaria independiente del GTFS oficial y regeneración de paradas.ts
│   ├── descargar_historico_hf.py        # Descarga incremental local desde Hugging Face a data/raw/realtime/
│   ├── vigilar_salud_nube.py            # Vigilante de latido D1 con notificaciones de alerta a Telegram
│   ├── reentrenar_ciclo_mlops.py        # Orquestador Champion vs Challenger con autorreparación
│   ├── sonda_evaluacion_live.py         # Sonda sintética 24/7 con cupo aislado para auditoría en vivo
│   └── empaquetar_backup_mensual.py     # Empaquetador mensual Parquet para backup en GitHub Releases
├── tests/
│   └── test_pipeline.py                 # Suite de 43 pruebas unitarias y de integración (pytest)
├── pyproject.toml                       # Empaquetado PEP 621 y configuración de pytest / ruff
├── requirements.txt                     # Dependencias de producción multiplataforma
├── requirements-dev.txt                 # Dependencias de testing, cartografía, notebooks y ML
├── .env.example                         # Plantilla pública de variables de entorno
├── TODO.md                              # Checklist operativo de desarrollo técnico
└── README.md
```
### 📱 Arquitectura Desacoplada en Tiempo Real (Streamlit)

El frontal interactivo se estructura en dos aplicaciones independientes sobre una capa compartida de servicios (`src/servicios_live.py`):

#### 1. 🌐 App Pública Ciudadana (`app/dashboard.py`)
Desplegada en [proyecto-emt-madrid-live.streamlit.app](https://proyecto-emt-madrid-live.streamlit.app/) con dos vistas enfocadas al viajero:
- **🚌 Tu Parada y Predicción en Vivo:** Selección encadenada de parada de subida, línea EMT y parada de bajada del recorrido; consulta bajo demanda (`/api/parada`) mostrando cara a cara la **Predicción EMT** y la **Predicción Modelo IA (LightGBM)** con hora estimada de paso, diagnóstico operativo, motivo explicativo local SHAP en lenguaje cotidiano (`pred_contrib=True`), indicador orientativo de ocupación (*Crowding Proxy* calculado por acumulación de intervalo, hora punta, lluvia y densidad M-30, dado que EMT OpenData no publica el aforo real a bordo) y mapa de ruta con congestión del corredor.

- **🚦 Tráfico en Vivo (Madrid):** Mapa de calor continuo de los sensores urbanos (`/api/trafico-live`) con filtros por nivel de carga vial (`>= 50 %`, `>= 25 %` y todos).

#### 2. 🛠️ Panel de Control Técnico y MLOps (`app/monitor_sistema.py`)
Acceso privado protegido mediante autenticación *Fail-Closed* (`ADMIN_PASSWORD` con validación `hmac.compare_digest`), organizado en tres vistas:
- **📡 Salud de Ingestas y Cuota API:** Latido del servidor Cloudflare D1, consumo diario del recolector 24/7 frente a consultas web (`X / 150`), pulso XML de tráfico, AEMET y disponibilidad de las 4 fuentes externas.

- **🗂️ Auditoría GTFS e Insights de Red:** Control de versiones oficiales GTFS con histórico de *snapshots* y cuarentenas, semáforo de líneas tensionadas del día, ranking histórico de reincidencia y Top 15 tramos con mayor carga vial.

- **🧠 Modelos ML en Producción (MLOps) y Ground Truth Loop:** Inspección del modelo *Champion* activo (`models/modelo_activo.json`), bitácora histórica de modelos ganadores con fechas de inicio y fin de vigencia (`historial_champions.json`), tabla comparativa completa resaltando el mejor candidato por objetivo, linaje completo (`gtfs_version_tag`, rango Silver y *commit SHA*) y auditoría real en vivo alimentada por las consultas ciudadanas y una sonda estratificada 24/7 (`96` llegadas/día), incluyendo el monitor de **Riesgo Operativo para el Viajero** (*Acierto ±1,5 min*, *Espera extra en parada* y *Riesgo de perder el bus*).

---

## 🔄 Flujo de Datos e Infraestructura End-to-End

El siguiente esquema resume el ciclo completo del dato desde su recolección autónoma en tiempo real hasta su validación, consolidación analítica y explotación:

![Arquitectura End-to-End del Sistema](docs/img/arquitectura_sistema.png)

---

## 📊 Inventario de Datos Procesados (Capa Base GTFS)

El pipeline de ingeniería procesa y valida **8 tablas relacionales** y las consolida en una única **Tabla Analítica Maestra** comprimida en formato columnar (`Parquet ZSTD`), que constituye la estructura base sobre la que se entrenará el **Modelo 1** y se acoplarán las fuentes dinámicas de los **Modelos 2 y 3**.

| Tabla / Archivo Procesado | Motor | Filas Base | Columnas | Características Clave y Predictores Inyectados |
| :--- | :--- | :---: | :---: | :--- |
| **`routes_limpio.csv`** | Pandas + PyArrow | 236 | 6 | Rescate de líneas circulares (`C1`, `C2`), `cabecera_ruta`, `destino_ruta`, `regimen_horario`. |
| **`stops_limpio.csv`** | Pandas + PyArrow | 4.939 | 8 | Coordenadas `WGS84`, `calle_principal` (Regex centralizado), contención espacial M-30 (`en_alta_densidad_real`). |
| **`shapes_limpio.csv`** | Pandas + PyArrow | 193.643 | 8 | Trazados geométricos, `delta_dist_metros`, `indice_sinuosidad` (Haversine), `puntos_por_km`. |
| **`calendar_limpio.csv`** | Pandas + PyArrow | 5 | 10 | Patrones operativos semanales (`LA`, `SA`, `FE`) y ventanas de vigencia. |
| **`calendar_dates_limpio.csv`** | Pandas + PyArrow | 19 | 3 | Excepciones de servicio, refuerzos especiales y días festivos. |
| **`trips_limpio.csv`** | Pandas + PyArrow | 86.871 | 8 | Expediciones activas, rotación de turnos físicos (`block_id`) y `volumen_viajes_bloque`. |
| **`stop_times_limpio.csv`** | **Polars Lazy** | 2.232.015 | 11 | Malla horaria masiva, `tiempo_tramo_teorico_seg`, `distancia_tramo_m`, `progreso_viaje_pct`, `densidad_paradas_acumuladas`. |
| **`frequencies_limpio.csv`** | Pandas + PyArrow | 86.871 | 9 | Cadencias dinámicas, `autobuses_por_hora`, `duracion_franja_secs`, `hora_central_franja`. |
| **`maestro_gtfs.parquet`** | **Polars + ZSTD** | **2.232.015** | **49** | **Golden Dataset estructural (69,30 MB)** enriquecido con `tipo_jornada`, `velocidad_teorica_kmh`, `saturacion_marquesina_15min`, `friccion_acumulada_m30`, `indice_sinuosidad_normalizado` y codificación cíclica `hora_seno`/`hora_coseno`. |

---

## 🧪 Estrategia Experimental: Comparativa de 3 Modelos

| **Iteración** | **Conjunto de Datos** | **Fuentes Integradas** | **Pregunta de Negocio que Responde** |
|---|---|---|---|
| **Modelo 1** | *Baseline Estructural* | `maestro_gtfs.parquet` + Llegadas reales EMT (target) | ¿Cuánto retraso se explica únicamente por la estructura de la red, la hora y la saturación planificada? |
| **Modelo 2** | *Contexto Vial* | Modelo 1 + **Tráfico Ayuntamiento de Madrid (`src/sensores_trafico.py`)** | ¿En qué porcentaje se reduce el error (`MAE` / `RMSE`) al incorporar la intensidad y carga real del tráfico cercano? |
| **Modelo 3** | *Multimodal Completo* | Modelo 2 + **Meteorología 15 min (`src/meteorologia.py`)** | ¿Cuál es la ganancia marginal adicional al añadir lluvia, visibilidad, viento y temperatura al modelo? |

> **Optimización de Coste Asimétrico (Regresión Cuantílica `0,38`):** En transporte público, sobrestimar el tiempo de llegada (*hacer que el viajero pierda el autobús*) es mucho más perjudicial que subestimarlo ligeramente (*esperar 1 minuto extra en la marquesina*). Por ello, **LightGBM** y **XGBoost** entrenan con función de pérdida cuantílica (`0,38`), penalizando ~1,6× más las sobreestimaciones frente a las subestimaciones.

## 🚀 Instalación y Ejecución del Pipeline

### 1. Preparación del Entorno Virtual y Credenciales

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # En Windows PowerShell
pip install -r requirements-dev.txt
```

*(Crea un entorno virtual aislado en Python, lo activa e instala todas las dependencias del proyecto junto con las herramientas de laboratorio y testing. Después, copia `.env.example` a `.env` e introduce tus credenciales de MobilityLabs EMT, Cloudflare y Hugging Face).*

### 2. Ejecución del Pipeline de Limpieza, Capa Silver y Entrenamiento ML

```powershell
python -m scripts.pipeline_limpieza
python -m scripts.construir_maestro_gtfs
python -m scripts.construir_capa_silver
python -m scripts.entrenar_modelos
```

*(Valida y sanea las 8 tablas relacionales GTFS, ensambla la matriz unificada `data/processed/capa_silver.parquet` acoplando sin fuga temporal tráfico IDW `15 min` y meteorología `60 min`, y ejecuta el entrenamiento comparativo de los Modelos 1, 2 y 3 serializando los ganadores en `models/`).*


### 3. Ejecución de la Ingesta en Tiempo Real y Sincronización Cloud

```powershell
python -m scripts.ejecutar_ingesta_realtime
python -m scripts.sincronizar_desde_cloudflare
```

*(Permite capturar en vivo llegadas EMT, tráfico y meteorología desde local o descargar los lotes acumulados por el orquestador serverless 24/7 de Cloudflare D1, auditando cambios diarios del catálogo GTFS y reconciliando cuarentenas).*

### 4. Descarga del Histórico Consolidado desde Hugging Face

```powershell
python -m scripts.descargar_historico_hf
```

*(Recupera de forma incremental todos los ficheros `.parquet` diarios consolidados en la nube y las instantáneas oficiales `gtfs_YYYYMMDD.zip` hacia `data/raw/` para reproducir el entrenamiento de los modelos).*

### 5. Ejecución de Tests Automatizados

```powershell
pytest
```

*(Lanza la suite completa de 43 pruebas unitarias y de integración definida en `tests/test_pipeline.py` aplicando la configuración estándar de `pyproject.toml`).*

---

## 📡 Arquitectura de Captura Continua 24/7 (Cloudflare Workers + D1 + Browser Rendering)

* **Inicio oficial de la campaña de recolección:** **`18/11/2026 a las 18:30 CET`**, operando de forma ininterrumpida **24/7 en la nube** desde el **`19/11/2026`** mediante **Cloudflare Workers (`TypeScript`) + Cloudflare D1 (`SQLite`)**.
* **Cadencia sincronizada y resiliente multi-fuente:**
  * **EMT Madrid (`*/3 * * * *`):** Barrido rotativo estratificado continuo las **24 horas** (`9` paradas/lote —`4.320` reqs/día— ejecutadas en micro-lotes con `AbortSignal.timeout(10000)`, renovación automática de `accessToken` y consumo de cuota/avance de índice exclusivamente sobre respuestas válidas; tope preventivo diario UTC de `4.800` reqs/día recorriendo el catálogo vigente de **4.939 paradas** sin pausas nocturnas por cuota).
  * **Tráfico Municipal (`*/5 * * * *` con conmutación adaptativa `5m / 15m`):** Sondeo ligero directo (`FETCH_5M`) cada 5 minutos del boletín en vivo del Ayuntamiento de Madrid comprimido en **GZIP**; ante bloqueos WAF `403` (Akamai), conmuta automáticamente a **Cloudflare Browser Rendering (`@cloudflare/puppeteer`, modo `BROWSER_15M`)** cada 15 minutos (`96` tomas/día) garantizando cobertura continua 24h dentro de la cuota gratuita diaria y retornando de forma autónoma al modo de 5 minutos en cuanto cesa el filtro.
  * **Meteorología Madrid (`*/15 * * * *`):** Observaciones instrumentales reales de la estación **AEMET OpenData (`3195` Madrid-Retiro)** con respaldo automático europeo mediante **MET Norway (`api.met.no`)** sobre Madrid centro.
* **Sincronización transaccional (`scripts/sincronizar_desde_cloudflare.py`):** Descarga los registros acumulados desde D1, los anexa deduplicados en `data/raw/realtime/*.parquet` y purga únicamente los IDs ya verificados en disco.
* **Estado actual — Sistema 100 % Autónomo en Producción (MLOps + XAI + Ground Truth Loop):** Captura continua 24/7 en Cloudflare Workers + D1, respaldo multi-nube sin tarjeta (Hugging Face + GitHub Releases), `43` pruebas automatizadas en verde (`pytest`), arquitectura dual en Streamlit con explicabilidad local SHAP (`pred_contrib=True`) en lenguaje ciudadano, auditoría de precisión real en vivo alimentada por consultas reales y sonda estratificada 24/7 (`96` llegadas/día) con monitor de riesgo operativo (*perder el bus*) y ciclo semanal desatendido sobre `analytics/capa_silver.parquet` incremental con protocolo *Champion vs. Challenger*, registro histórico de vigencia de ganadores (`models/historial_champions.json`), autorreparación ante *drift* y parte semanal en **Telegram**.
- **Archivado Autónomo Cloud-to-Cloud (`sincronizar_nube_hf.yml`):** Cada madrugada, un flujo programado en GitHub Actions ejecuta `scripts/archivar_nube_a_hf.py` para extraer de forma transaccional los registros acumulados en D1, optimizar enteros a `Int32` y anexarlos en **Apache Parquet comprimido con ZSTD (nivel 3)** en Hugging Face Datasets (`HerasDuarte/emt-madrid-realtime-data`). Solo tras confirmar la subida se purgan los registros archivados en D1.
- **Auditoría Independiente del Catálogo GTFS (`auditar_gtfs.yml`):** Un segundo *workflow* diario ejecuta `scripts/auditar_gtfs_nube.py` para verificar los *hashes* SHA-256 de las 8 tablas operativas frente a `datos.emtmadrid.es`, registrar el estado explícito del último intento (`'ok'` / `'error'`) y, si detecta novedades, actualizar los catálogos de Streamlit, regenerar `cloudflare_worker/src/paradas.ts` y redesplegar el Worker mediante `wrangler`.
- **Descarga Incremental Local:** El módulo `scripts/descargar_historico_hf.py` sincroniza localmente desde Hugging Face únicamente los archivos `.parquet` que aún no existen en `data/raw/realtime/`.
- **Observabilidad Proactiva y Alertas por Transición de Estado (ChatOps):** El Worker mantiene una máquina de estados persistente en D1 (`estado_alertas`) y envía notificaciones instantáneas vía **Telegram Bot API** únicamente cuando un servicio cambia de estado (`NORMAL`, `CONTINGENCIA` o `CAIDA`), complementado por un flujo de vigilancia cada 3 horas en GitHub Actions (`vigilar_salud.yml`), avisos inmediatos ante publicaciones de nuevas versiones oficiales GTFS (`auditar_gtfs.yml`) y un parte diario automatizado tras cada volcado transaccional hacia Hugging Face (`sincronizar_nube_hf.yml`).

---

## 🗺️ Hoja de Ruta (Roadmap)

* **Fase 1 — Auditoría Exploratoria (EDA GTFS):** Análisis forense, visualización corporativa, cartografía estática/interactiva (`reports/`) y diccionarios de datos de las 8 tablas GTFS (`notebooks/01` a `08`).
* **Fase 2 — Ingeniería de Datos Estructural y Tabla Maestra:** Pipeline híbrido (`PyArrow` + `Polars Lazy`), modularización DRY (`src/utils.py`), auditoría relacional (`09_EDA_maestro.ipynb`), generación de `maestro_gtfs.parquet` (49 columnas) y validación dinámica con `pytest`.
* **Fase 3A — Auditoría Espacial de Tráfico y Orquestación Serverless 24/7:** Ingesta XML del Ayuntamiento de Madrid (`10_EDA_sensores_trafico.ipynb`), motor espacial *IDW* (`src/sensores_trafico.py`), despliegue continuo en **Cloudflare Workers + D1 + Browser Rendering** (`cloudflare_worker/`) y sincronizador seguro a Parquet (`scripts/sincronizar_desde_cloudflare.py`).
* **Fase 3B — EDAs Dinámicos (`11` y `12`), Limpieza en Producción y Capa *Silver* Unificada:** Auditoría longitudinal de meteorología y llegadas EMT, contrato dual de cuarentena en `limpiar_llegadas_emt_realtime` (`src/limpieza.py`), acoplamientos espacio-temporales sin fuga (`src/utils.py`, `8` tests en verde) y ensamblaje de `data/processed/capa_silver.parquet` (`scripts/construir_capa_silver.py`, `docs/13_capa_silver_Dict.md`) con partición cronológica `train` / `val` / `test`.
* **Fase 4 — Entrenamiento Progresivo y Serialización (`Modelos 1, 2 y 3`):** Implementación de `src/modelos.py` y `scripts/entrenar_modelos.py` evaluando *Ridge*, *Random Forest*, *LightGBM* y *XGBoost* sobre la partición cronológica `train` / `val` / `test` de `capa_silver.parquet` (`R² = 0,8880` y `MAE = 94,24 s` en exceso de espera) con artefactos persistidos en `models/`.
* **Fase 5 — Cuadernos Narrativos (`13`–`15`), Despliegue Dual en Streamlit y Aprendizaje Continuo:** Documentación experimental completa (`13`–`15`), desacoplamiento de la capa de servicios (`src/servicios_live.py`) en dos aplicaciones independientes —la vista pública ciudadana con inferencia LightGBM en directo (`app/dashboard.py`) y el panel técnico privado de observabilidad y MLOps (`app/monitor_sistema.py`) protegido mediante autenticación *Fail-Closed* (`ADMIN_PASSWORD` + `hmac.compare_digest`)—, validación integral con `43` pruebas automatizadas (`pytest`) en verde y captura continua 24/7 preparada para ciclos periódicos de reentrenamiento.

---

## 📜 Atribución de Fuentes de Datos

* **Transporte Público y Tiempos de Llegada (GTFS y API Realtime):** *Powered by [EMT de Madrid](http://emtmadrid.es)* (Portal de Datos Abiertos MobilityLabs).
* **Tráfico Urbano:** Datos Abiertos del [Ayuntamiento de Madrid](https://madrid.es) (`informo.madrid.es`).
* **Meteorología:** AEMET OpenData (`3195` Madrid-Retiro) + Respaldo MET Norway (`api.met.no`) — Horaria (`*/15 * * * *`) · Nota Legal AEMET / CC BY 4.0.

---

## 📄 Licencia

Este proyecto (código fuente, notebooks exploratorios, arquitectura cloud y diccionarios de datos) se distribuye bajo la **Licencia MIT** — Copyright (c) 2026 **Mª Carmen Heras Duarte (`@HerasDuarte`)**. Consulta el archivo `LICENSE` para más detalles.
