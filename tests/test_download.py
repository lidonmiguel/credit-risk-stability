"""Tests de la descarga sin red: se simula la API de Kaggle."""

import zipfile
from types import SimpleNamespace

import pytest

from credit_risk.data import download as dl


@pytest.fixture
def no_credentials(tmp_path, monkeypatch):
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))


def _make_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("parquet_files/train/train_base.parquet", b"p")
        zf.writestr("csv_files/train/train_base.csv", b"c")
        zf.writestr("feature_definitions.csv", b"f")


def test_extract_skips_csv_files_by_default(tmp_path):
    z = tmp_path / "data.zip"
    _make_zip(z)
    n = dl.extract(z, tmp_path / "out")
    assert n == 2
    assert (tmp_path / "out/parquet_files/train/train_base.parquet").is_file()
    assert (tmp_path / "out/feature_definitions.csv").is_file()
    assert not (tmp_path / "out/csv_files").exists()
    assert dl.extract(z, tmp_path / "all", include_csv=True) == 3


def test_download_is_idempotent(tmp_path, monkeypatch):
    (tmp_path / dl.MARKER).write_text("{}")

    def _boom():
        raise AssertionError("no debe llamar a la API si ya está descargado")

    monkeypatch.setattr(dl, "_api", _boom)
    assert dl.download(tmp_path) == tmp_path


def test_download_end_to_end_with_fake_api(tmp_path, monkeypatch):
    class FakeApi:
        calls = 0

        def competition_list_files(self, competition, page_token=None, page_size=200):
            f = SimpleNamespace(name="parquet_files/train/train_base.parquet", total_bytes=1)
            return SimpleNamespace(files=[f], next_page_token="")

        def competition_download_files(self, competition, path, force, quiet):
            FakeApi.calls += 1
            _make_zip(tmp_path / f"{competition}.zip")

    monkeypatch.setattr(dl, "_api", FakeApi)
    dl.download(tmp_path)
    assert (tmp_path / dl.MARKER).is_file()
    assert not (tmp_path / f"{dl.COMPETITION}.zip").exists()  # zip borrado por defecto
    dl.download(tmp_path)  # segunda vez: no descarga
    assert FakeApi.calls == 1
    dl.download(tmp_path, force=True)
    assert FakeApi.calls == 2


def test_missing_credentials_gives_clear_message(no_credentials):
    assert dl.find_credentials() is None
    with pytest.raises(dl.DownloadError, match="kaggle.json"):
        dl._api()


def test_credentials_found_in_config_dir(no_credentials, tmp_path):
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "kaggle.json").write_text("{}")
    assert dl.find_credentials().endswith("kaggle.json")


def test_oauth_credentials_are_recognised(no_credentials, tmp_path):
    (tmp_path / ".kaggle").mkdir()
    (tmp_path / ".kaggle" / "credentials.json").write_text("{}")
    assert dl.find_credentials().endswith("credentials.json")


def test_403_points_to_competition_rules():
    exc = Exception("Forbidden")
    exc.response = SimpleNamespace(status_code=403)
    err = dl.explain_http_error(exc)
    assert "reglas" in str(err) and dl.RULES_URL in str(err)


def test_from_zip_extracts_without_deleting_source(tmp_path):
    z = tmp_path / "manual.zip"
    _make_zip(z)
    out = tmp_path / "raw"
    dl.from_zip(z, out)
    assert z.is_file()  # el zip del usuario no se borra
    assert (out / dl.MARKER).is_file()
    assert not (out / "csv_files").exists()
    (out / "feature_definitions.csv").unlink()
    dl.from_zip(z, out)  # idempotente: no re-extrae
    assert not (out / "feature_definitions.csv").exists()
