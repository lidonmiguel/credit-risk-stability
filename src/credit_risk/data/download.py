"""Descarga de los datos de la competición con la API de Python de ``kaggle``.

Multiplataforma (no depende de ``make``, ``unzip`` ni de la CLI de kaggle) e idempotente:
al terminar la extracción se escribe un marcador en el directorio destino y las
ejecuciones siguientes no repiten nada salvo que se pase ``force=True``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

COMPETITION = "home-credit-credit-risk-model-stability"
MARKER = ".download_complete"
# El zip trae las mismas tablas en CSV y en Parquet; el paquete solo lee Parquet.
CSV_PREFIX = "csv_files/"

RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"
CREDENTIALS_HELP = """\
No se encuentran credenciales de Kaggle.

  1. Entra en https://www.kaggle.com/settings  →  API  →  "Create New Token" (legacy API key).
     Se descarga un fichero kaggle.json.
  2. Muévelo a:
       Windows:      %USERPROFILE%\\.kaggle\\kaggle.json
       Linux/macOS:  ~/.kaggle/kaggle.json   (y después: chmod 600 ~/.kaggle/kaggle.json)
     o define KAGGLE_CONFIG_DIR apuntando a la carpeta que lo contiene.
  Alternativas: variables KAGGLE_USERNAME + KAGGLE_KEY, KAGGLE_API_TOKEN,
  ~/.kaggle/access_token, o `kaggle auth login` (OAuth, crea ~/.kaggle/credentials.json).
"""


class DownloadError(RuntimeError):
    """Error de descarga con un mensaje accionable para el usuario."""


@dataclass(frozen=True)
class RemoteSummary:
    n_files: int
    total_bytes: int
    csv_bytes: int

    @property
    def parquet_bytes(self) -> int:
        return self.total_bytes - self.csv_bytes


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def kaggle_config_dir() -> Path:
    """Misma regla que usa el paquete ``kaggle`` para localizar ``kaggle.json``."""
    env = os.environ.get("KAGGLE_CONFIG_DIR")
    if env:
        return Path(env)
    home_dir = Path.home() / ".kaggle"
    if sys.platform.startswith("linux") and not home_dir.exists():
        xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
        return Path(xdg) / "kaggle"
    return home_dir


def find_credentials() -> str | None:
    """Devuelve de dónde saldrían las credenciales, o ``None`` si no hay ninguna."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "variables KAGGLE_USERNAME/KAGGLE_KEY"
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "variable KAGGLE_API_TOKEN"
    cfg = kaggle_config_dir() / "kaggle.json"
    if cfg.is_file():
        return str(cfg)
    # access_token(.txt): token de API; credentials.json: OAuth de `kaggle auth login`
    for name in ("access_token", "access_token.txt", "credentials.json"):
        token = Path.home() / ".kaggle" / name
        if token.is_file():
            return str(token)
    return None


def explain_http_error(exc: Exception, competition: str = COMPETITION) -> DownloadError:
    """Traduce errores HTTP de la API de Kaggle a mensajes accionables."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 403:
        return DownloadError(
            "Kaggle ha respondido 403 (prohibido): no has aceptado las reglas de la competición.\n"
            f"Abre {RULES_URL} , pulsa 'I Understand and Accept' y vuelve a ejecutar."
        )
    if status == 401:
        return DownloadError(
            "Kaggle ha respondido 401 (no autorizado): la clave de kaggle.json no es válida "
            "o ha caducado. Genera un token nuevo en https://www.kaggle.com/settings ."
        )
    if status == 404:
        return DownloadError(f"Kaggle ha respondido 404: no existe la competición '{competition}'.")
    return DownloadError(f"Error al hablar con la API de Kaggle: {exc}")


def _api():
    """Cliente autenticado. Falla con un mensaje claro si no hay credenciales."""
    if find_credentials() is None:
        raise DownloadError(CREDENTIALS_HELP)
    from kaggle.api.kaggle_api_extended import KaggleApi  # dependencia opcional [dev]

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit as exc:  # la librería hace exit(1) si no puede autenticar
        raise DownloadError(CREDENTIALS_HELP) from exc
    return api


def remote_summary(api, competition: str = COMPETITION) -> RemoteSummary:
    """Tamaño (descomprimido) de los ficheros de la competición, paginando la API."""
    n, total, csv = 0, 0, 0
    token: str | None = None
    try:
        while True:
            resp = api.competition_list_files(competition, page_token=token, page_size=200)
            for f in resp.files:
                n += 1
                total += f.total_bytes or 0
                if f.name.startswith(CSV_PREFIX):
                    csv += f.total_bytes or 0
            token = resp.next_page_token
            if not token:
                break
    except Exception as exc:  # noqa: BLE001 - se re-lanza con mensaje accionable
        raise explain_http_error(exc, competition) from exc
    return RemoteSummary(n_files=n, total_bytes=total, csv_bytes=csv)


def extract(zip_path: Path, dest: Path, include_csv: bool = False) -> int:
    """Extrae el zip en ``dest`` (por defecto sin ``csv_files/``). Devuelve nº de ficheros.

    ``ZipFile.extract`` neutraliza rutas absolutas y ``..`` (protección *zip slip*).
    """
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir() or (not include_csv and member.filename.startswith(CSV_PREFIX)):
                continue
            zf.extract(member, dest)
            n += 1
    return n


def check(dest: str | Path = "data/raw", competition: str = COMPETITION) -> RemoteSummary:
    """Muestra tamaño remoto y espacio libre sin descargar nada."""
    dest = Path(dest)
    summary = remote_summary(_api(), competition)
    free = shutil.disk_usage(_existing_parent(dest)).free
    print(f"Ficheros en la competición: {summary.n_files}")
    print(f"  total descomprimido:  {human_bytes(summary.total_bytes)}")
    print(f"  de ellos csv_files/:  {human_bytes(summary.csv_bytes)} (no se extraen por defecto)")
    print(f"  parquet + resto:      {human_bytes(summary.parquet_bytes)}")
    print(f"Espacio libre en {dest.resolve().anchor or dest}: {human_bytes(free)}")
    return summary


def _existing_parent(p: Path) -> Path:
    p = p.resolve()
    while not p.exists():
        p = p.parent
    return p


def download(
    dest: str | Path = "data/raw",
    competition: str = COMPETITION,
    force: bool = False,
    include_csv: bool = False,
    keep_zip: bool = False,
) -> Path:
    """Descarga y extrae la competición en ``dest``. Idempotente salvo ``force=True``."""
    dest = Path(dest)
    marker = dest / MARKER
    if marker.exists() and not force:
        print(f"Datos ya presentes en {dest} (marcador {MARKER}). Usa --force para repetir.")
        return dest

    api = _api()
    summary = remote_summary(api, competition)
    needed = summary.total_bytes if include_csv else summary.parquet_bytes
    free = shutil.disk_usage(_existing_parent(dest)).free
    if free < needed:
        raise DownloadError(
            f"Espacio insuficiente: hacen falta al menos {human_bytes(needed)} para extraer "
            f"y hay {human_bytes(free)} libres (sin contar el zip)."
        )

    dest.mkdir(parents=True, exist_ok=True)
    marker.unlink(missing_ok=True)
    try:
        api.competition_download_files(competition, path=str(dest), force=force, quiet=False)
    except Exception as exc:  # noqa: BLE001
        raise explain_http_error(exc, competition) from exc

    zip_path = dest / f"{competition}.zip"
    if not zip_path.is_file():
        raise DownloadError(f"No se encontró el zip descargado en {zip_path}")
    _extract_and_mark(zip_path, dest, competition, include_csv, source="kaggle-api")
    if not keep_zip:
        zip_path.unlink()
    return dest


def from_zip(
    zip_path: str | Path,
    dest: str | Path = "data/raw",
    competition: str = COMPETITION,
    force: bool = False,
    include_csv: bool = False,
) -> Path:
    """Extrae un zip descargado a mano desde la web (no lo borra). Idempotente."""
    zip_path, dest = Path(zip_path), Path(dest)
    if (dest / MARKER).exists() and not force:
        print(f"Datos ya presentes en {dest} (marcador {MARKER}). Usa --force para repetir.")
        return dest
    if not zipfile.is_zipfile(zip_path):
        raise DownloadError(f"{zip_path} no existe o no es un zip válido")
    with zipfile.ZipFile(zip_path) as zf:
        needed = sum(
            i.file_size
            for i in zf.infolist()
            if include_csv or not i.filename.startswith(CSV_PREFIX)
        )
    free = shutil.disk_usage(_existing_parent(dest)).free
    if free < needed:
        raise DownloadError(f"Espacio insuficiente: {human_bytes(needed)} > {human_bytes(free)}")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / MARKER).unlink(missing_ok=True)
    _extract_and_mark(zip_path, dest, competition, include_csv, source=f"zip:{zip_path.name}")
    return dest


def _extract_and_mark(
    zip_path: Path, dest: Path, competition: str, include_csv: bool, source: str
) -> int:
    print(f"Extrayendo {zip_path.name} en {dest} ...")
    n = extract(zip_path, dest, include_csv=include_csv)
    (dest / MARKER).write_text(
        json.dumps(
            {
                "competition": competition,
                "source": source,
                "files_extracted": n,
                "include_csv": include_csv,
                "completed_at": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"OK: {n} ficheros extraídos en {dest}")
    return n
