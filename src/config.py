"""
Configuración Centralizada del Proyecto (Rutas, Constantes de Dominio y Esquemas).

Aplica el principio DRY (Don't Repeat Yourself) centralizando las rutas del Data Lake
local (arquitectura Medallion: Raw/Bronze -> Processed/Silver -> Models/Gold),
los endpoints oficiales de datos abiertos y las claves primarias compuestas de
deduplicación empleadas en la ingesta idempotente desde Cloudflare D1 a Hugging Face.
"""

from pathlib import Path

# ==============================================================================
# 1. ARQUITECTURA DE DIRECTORIOS DEL DATA LAKE LOCAL (CAPAS BRONZE Y SILVER)
# ==============================================================================
DIR_DATA = Path("data")
DIR_RAW = DIR_DATA / "raw"  # Capa Bronze: datos crudos inmutables tal cual llegan de fuente
DIR_PROCESSED = DIR_DATA / "processed"  # Capa Silver/Analítica: tablas saneadas y consolidadas

# Subcarpetas estructuradas en data/raw/ (Capa Bronze)
DIR_GTFS_ACTIVO = DIR_RAW / "gtfs"  # Descompresión vigente de las tablas GTFS de EMT
DIR_VERSIONES_GTFS_RAW = DIR_RAW / "versiones_gtfs"  # Histórico de archivos ZIP originales por versión
DIR_SENSORES_TRAFICO_RAW = DIR_RAW / "sensores_trafico"  # Maestro estático de espiras electromagnéticas
DIR_REALTIME = DIR_RAW / "realtime"  # Particiones diarias Parquet capturadas en tiempo real
DIR_REALTIME_EMT = DIR_REALTIME / "emt"  # Boletines de llegada de autobuses (cada 3 min)
DIR_REALTIME_TRAFICO = DIR_REALTIME / "trafico"  # Intensidad/ocupación de tráfico Madrid (cada 5 min)
DIR_REALTIME_METEO = DIR_REALTIME / "meteorologia"  # Observaciones AEMET / MET Norway (cada 15 min)

# Subcarpetas y artefactos maestros en data/processed/ (Capa Silver)
DIR_CUARENTENA = DIR_PROCESSED / "cuarentena"  # Registros huérfanos o anómalos aislados para auditoría
DIR_VERSIONES_GTFS_PROCESSED = DIR_PROCESSED / "versiones_gtfs"  # Versiones históricas de maestro_gtfs
RUTA_MAESTRO_PARQUET = DIR_PROCESSED / "maestro_gtfs.parquet"  # Tabla Maestra estática (48 columnas)
RUTA_HISTORIAL_GTFS_LOCAL = DIR_VERSIONES_GTFS_PROCESSED / "historial_versiones_gtfs.json"

# ==============================================================================
# 2. CATÁLOGO OFICIAL GTFS DE EMT MADRID (PORTAL CKAN)
# ==============================================================================
# Recurso permanente en datos.emtmadrid.es; su contenido se actualiza periódicamente
# por EMT Madrid y es auditado diariamente mediante hash SHA-256 en la nube.
URL_GTFS_OFICIAL_EMT = (
    "https://datos.emtmadrid.es/dataset/9b23259a-4491-494b-9695-36a7709b2c12"
    "/resource/3cba2058-9833-422c-a704-bf992d31d2ee/download/gtfs_emt.zip"
)

# Las 8 tablas operativas necesarias para reconstruir la topología, horarios y frecuencias
# de la red (auditadas en los EDAs 01-08). Se excluyen agency.txt y feed_info.txt por
# contener únicamente metadatos institucionales constantes sin valor predictivo.
TABLAS_GTFS_OPERATIVAS = (
    "routes.txt",
    "stops.txt",
    "calendar.txt",
    "calendar_dates.txt",
    "trips.txt",
    "frequencies.txt",
    "shapes.txt",
    "stop_times.txt",
)

# ==============================================================================
# 3. ALMACENAMIENTO PERSISTENTE EN LA NUBE (HUGGING FACE HUB DATASET)
# ==============================================================================
HF_DATASET_ID_DEFECTO = "HerasDuarte/emt-madrid-realtime-data"
RUTA_HISTORIAL_GTFS_HF = "gtfs_snapshots/historial_gtfs_nube.json"  # Trazabilidad de versiones GTFS
RUTA_TENSION_DIARIA_HF = "analytics/resumen_tension_diaria.parquet"  # Agregado histórico de congestión

# ==============================================================================
# 4. CONTRATOS DE PARTICIONADO E IDEMPOTENCIA PARA SERIES TEMPORALES EN VIVO
# ==============================================================================
# Define la clave primaria compuesta ("dedup") y el esquema mínimo exigible de cada
# tabla exportada desde Cloudflare D1. Garantiza que múltiples ejecuciones de
# sincronización sobre el mismo día nunca generen registros duplicados en Parquet.
CONFIG_TABLAS_REALTIME = {
    "emt_llegadas": {
        "subcarpeta": "emt",
        "prefijo": "emt_llegadas",
        # Clave compuesta: instante de captura + marquesina + línea + vehículo físico
        "dedup": ["timestamp_captura_utc", "stop_id", "line", "bus_id"],
        "columnas_obligatorias": [
            "timestamp_captura_utc",
            "stop_id",
            "line",
            "bus_id",
            "estimate_arrive_sec",
        ],
    },
    "trafico_xml_raw": {
        "subcarpeta": "trafico",
        "prefijo": "trafico_sensores",
        # Clave compuesta: instante de boletín + identificador único de punto de medida (idelem)
        "dedup": ["timestamp_captura_utc", "idelem"],
        "columnas_obligatorias": [
            "timestamp_captura_utc",
            "idelem",
            "intensidad",
            "ocupacion",
            "carga",
        ],
    },
    "meteo_madrid": {
        "subcarpeta": "meteorologia",
        "prefijo": "meteo_madrid",
        # Clave única por instante de observación meteorológica en Madrid
        "dedup": ["timestamp_captura_utc"],
        "columnas_obligatorias": [
            "timestamp_captura_utc",
            "temperatura_c",
        ],
    },
}

# ==============================================================================
# 5. SINCRONIZACIÓN AUTOMÁTICA CON EL WORKER DE CLOUDFLARE (EDGE COMPUTING)
# ==============================================================================
# Este fichero TypeScript se regenera automáticamente cada vez que el auditor diario
# detecta una nueva versión del catálogo GTFS, manteniendo sincronizadas las 4.939
# paradas estratificadas del recolector serverless sin intervención manual.
RUTA_PARADAS_WORKER_TS = Path("cloudflare_worker/src/paradas.ts")

