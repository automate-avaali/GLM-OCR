"""Settings layering and derived properties."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT, Settings


def test_relative_paths_resolve_against_the_repo_root():
    settings = Settings(uploads_dir=Path("data/uploads"))
    assert settings.uploads_dir.is_absolute()
    assert settings.uploads_dir == (PROJECT_ROOT / "data" / "uploads").resolve()


def test_absolute_paths_are_left_alone():
    settings = Settings(uploads_dir=Path("D:/somewhere/else"))
    assert settings.uploads_dir == Path("D:/somewhere/else")


def test_api_keys_split_on_commas_and_strip():
    settings = Settings(api_keys=" a , b ,, c ")
    assert settings.api_key_list == ["a", "b", "c"]
    assert settings.auth_enabled is True


def test_no_api_keys_disables_auth():
    assert Settings(api_keys="").auth_enabled is False


def test_zero_threads_means_every_core():
    assert Settings(torch_num_threads=0).effective_num_threads >= 1
    assert Settings(torch_num_threads=4).effective_num_threads == 4


def test_repo_id_is_not_treated_as_a_local_directory():
    assert Settings(model_path="zai-org/GLM-OCR").model_is_local is False


def test_environment_overrides_json_defaults(monkeypatch):
    monkeypatch.setenv("GLMOCR_PORT", "9999")
    assert Settings().port == 9999


def test_upload_limit_is_exposed_in_bytes():
    assert Settings(max_upload_mb=25).max_upload_bytes == 25 * 1024 * 1024


@pytest.mark.parametrize("value", [0, -1])
def test_nonsense_concurrency_is_rejected(value):
    with pytest.raises(ValueError):
        Settings(max_concurrency=value)
