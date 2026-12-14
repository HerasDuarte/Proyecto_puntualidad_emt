"""
Auditoría Diaria Independiente del Catálogo Oficial GTFS de EMT Madrid.
- Comprueba cambios SHA-256 en las 8 tablas operativas de gtfs_emt.zip.
- Archiva snapshots nuevos en Hugging Face y actualiza catalogo_dashboard.
- Regenera cloudflare_worker/src/paradas.ts si cambia stops.txt.
- Notifica vía Telegram ante detección de nueva versión oficial o fallo de auditoría.
"""

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.archivar_nube_a_hf import respaldar_snapshot_gtfs_en_hf
from src.config import HF_DATASET_ID_DEFECTO
from src.utils import enviar_notificacion_telegram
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

    ahora_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    try:
        api, _ = _obtener_api_hf()
        hubo_cambio = respaldar_snapshot_gtfs_en_hf(api, dataset_id)
        logging.info(
            "[HF-GTFS] Auditoría independiente finalizada (cambio_detectado=%s).",
            hubo_cambio,
        )
        if hubo_cambio:
            enviar_notificacion_telegram(
                "🆕 *Nueva Versión GTFS Detectada — EMT Madrid*\n"
                "Se han detectado cambios SHA-256 en el catálogo oficial de EMT.\n"
                "• Snapshot archivado en Hugging Face.\n"
                "• Regenerado `paradas.ts` y activado redespliegue del Worker.\n"
                f"🕒 _Auditado:_ `{ahora_utc}`"
            )
    except Exception as exc:
        enviar_notificacion_telegram(
            "🚨 *Error en Auditoría Diaria GTFS — EMT Madrid*\n"
            f"Detalle: `{exc}`\n"
            f"🕒 _Verificado:_ `{ahora_utc}`"
        )
        raise


if __name__ == "__main__":
    main()

