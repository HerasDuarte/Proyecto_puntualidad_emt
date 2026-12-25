"""
Empaquetador mensual de respaldo para GitHub Releases.
Agrupa los ficheros .parquet de data/raw/realtime/ por mes (YYYYMM)
en archivos ZIP verificados (< 1,8 GB cada uno) listos para subir
mediante `gh release upload --clobber`.
"""

from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DIR_REALTIME  # noqa: E402

LIMITE_ASSET_BYTES = int(1.8 * 1024**3)  # Margen seguro bajo el tope de 2 GB de GitHub
DIR_BACKUPS_TMP = ROOT_DIR / "tmp_backups_release"

def construir_zips_mensuales(
    dir_realtime: Path = DIR_REALTIME,
    dir_salida: Path = DIR_BACKUPS_TMP,
) -> list[dict[str, object]]:
    """Empaqueta por mes (YYYYMM) los .parquet disponibles y calcula su SHA-256."""
    if not dir_realtime.exists():
        return []

    patron_mes = re.compile(r"_(\d{6})\d{0,2}\.parquet$")
    grupos: dict[str, list[Path]] = {}

    for fichero in sorted(dir_realtime.rglob("*.parquet")):
        m = patron_mes.search(fichero.name)
        mes = m.group(1) if m else "historico"
        grupos.setdefault(mes, []).append(fichero)

    dir_salida.mkdir(parents=True, exist_ok=True)
    resultados: list[dict[str, object]] = []

    for mes, lista_f in sorted(grupos.items()):
        ruta_zip = dir_salida / f"backup_datalake_{mes}.zip"
        with zipfile.ZipFile(ruta_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for f_pq in lista_f:
                arcname = f_pq.relative_to(dir_realtime).as_posix()
                zf.write(f_pq, arcname=arcname)

        tamano = ruta_zip.stat().st_size
        if tamano > LIMITE_ASSET_BYTES:
            ruta_zip.unlink(missing_ok=True)
            raise ValueError(
                f"El paquete {ruta_zip.name} ({tamano / 1024**3:.2f} GB) supera el límite seguro de 1,8 GB."
            )

        sha256 = hashlib.sha256(ruta_zip.read_bytes()).hexdigest()
        resultados.append(
            {
                "mes": mes,
                "ruta": str(ruta_zip),
                "ficheros_parquet": len(lista_f),
                "tamano_mb": round(tamano / (1024**2), 2),
                "sha256": sha256,
            }
        )

    return resultados

if __name__ == "__main__":
    paquetes = construir_zips_mensuales()
    for p in paquetes:
        print(
            f"[BACKUP-ZIP] {Path(str(p['ruta'])).name}: "
            f"{p['ficheros_parquet']} parquets · {p['tamano_mb']} MB · SHA256={str(p['sha256'])[:12]}..."
        )
