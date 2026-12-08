"""
Auditoría Diaria Independiente del Catálogo Oficial GTFS de EMT Madrid.
- Comprueba cambios SHA-256 en las 8 tablas operativas de gtfs_emt.zip.
- Archiva snapshots nuevos en Hugging Face y actualiza catalogo_dashboard.
- Regenera cloudflare_worker/src/paradas.ts si cambia stops.txt.
- Registra el estado explícito del último intento ('ok' / 'error') en historial_gtfs_nube.json.
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.archivar_nube_a_hf import respaldar_snapshot_gtfs_en_hf
from src.config import HF_DATASET_ID_DEFECTO
from src.utils import obtener_cliente_hf as _obtener_api_hf


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    hf_token = os.getenv("HF_TOKEN", "").strip()
    dataset_id = os.getenv("HF_DATASET_ID", HF_DATASET_ID_DEFECTO).strip()

    if not hf_token:
        raise RuntimeError("Falta la variable de entorno HF_TOKEN.")

    api, _ = _obtener_api_hf()
    hubo_cambio = respaldar_snapshot_gtfs_en_hf(api, dataset_id)
    logging.info(
        "[HF-GTFS] Auditoría independiente finalizada (cambio_detectado=%s).",
        hubo_cambio,
    )

if __name__ == "__main__":
    main()
