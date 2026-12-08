"""
Vigilante Proactivo de Salud de APIs (Cloudflare D1 -> Telegram Bot).
Consulta el endpoint /api/live del Worker y envía una alerta al móvil
si EMT, Tráfico o Meteorología superan el umbral de inactividad (3 horas).
"""

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import HEADERS_HTTP_PROYECTO

UMBRAL_HORAS_CAIDA = 3.0


def _horas_desde(ts_iso: str | None, ahora_utc: datetime) -> float | None:
    if not ts_iso:
        return None
    try:
        dt = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
        return (ahora_utc - dt).total_seconds() / 3600.0
    except Exception:
        return None


def enviar_alerta_telegram(bot_token: str, chat_id: str, mensaje: str) -> None:
    """Envía una notificación limpia al chat configurado mediante Telegram Bot API."""
    dominio = "api.telegram.org"
    url = f"https://{dominio}/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": mensaje,
        "parse_mode": "Markdown",
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()


def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    worker_url = os.getenv("CLOUDFLARE_WORKER_URL", "").strip().rstrip("/")
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if not worker_url:
        raise RuntimeError("Falta la variable de entorno CLOUDFLARE_WORKER_URL.")

    resp = requests.get(
        f"{worker_url}/api/live",
        headers=HEADERS_HTTP_PROYECTO,
        timeout=20,
    )
    resp.raise_for_status()
    datos = resp.json()

    ahora_utc = datetime.now(timezone.utc)
    alertas: list[str] = []

    # 1. Comprobar EMT Realtime
    ult_llegadas = datos.get("ultimas_llegadas") or []
    ts_emt = ult_llegadas[0].get("timestamp_captura_utc") if ult_llegadas else None
    horas_emt = _horas_desde(ts_emt, ahora_utc)
    if horas_emt is None or horas_emt > UMBRAL_HORAS_CAIDA:
        detalle = f"hace {horas_emt:.1f} h" if horas_emt is not None else "sin registros en D1"
        alertas.append(f"🚌 *EMT MobilityLabs:* Sin capturas válidas ({detalle}).")

    # 2. Comprobar Tráfico Madrid
    trafico = datos.get("trafico_actual") or {}
    horas_traf = _horas_desde(trafico.get("timestamp_captura_utc"), ahora_utc)
    if horas_traf is None or horas_traf > UMBRAL_HORAS_CAIDA:
        detalle = f"hace {horas_traf:.1f} h" if horas_traf is not None else "sin registros en D1"
        alertas.append(f"🚦 *Tráfico Madrid (Informo):* Sin boletines válidos ({detalle}).")

    # 3. Comprobar Meteorología
    meteo = datos.get("meteo_actual") or {}
    horas_met = _horas_desde(meteo.get("timestamp_captura_utc"), ahora_utc)
    if horas_met is None or horas_met > UMBRAL_HORAS_CAIDA:
        detalle = f"hace {horas_met:.1f} h" if horas_met is not None else "sin registros en D1"
        alertas.append(f"🌦️ *Meteorología (AEMET / MET Norway):* Sin lecturas ({detalle}).")

    if not alertas:
        logging.info("[VIGILANTE] Todas las fuentes externas operativas (< 3h desde última captura).")
        return

    cuerpo = (
        "🚨 *Alerta de Ingesta 24/7 — Proyecto Puntualidad EMT Madrid*\n"
        + "\n".join(alertas)
        + f"\n🕒 _Verificado:_ `{ahora_utc.strftime('%Y-%m-%d %H:%M UTC')}`"
    )
    logging.warning("[VIGILANTE] Caída prolongada detectada:\n%s", cuerpo)

    if bot_token and chat_id:
        enviar_alerta_telegram(bot_token, chat_id, cuerpo)
        logging.info("[VIGILANTE] Notificación enviada a Telegram correctamente.")
    else:
        logging.warning("[VIGILANTE] Credenciales de Telegram no configuradas; aviso omitido.")


if __name__ == "__main__":
    main()
