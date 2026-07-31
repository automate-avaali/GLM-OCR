"""Device and dtype resolution.

The same codebase runs on a CPU-only Windows host and a GPU Linux host, so this
resolution logic is the seam between them. It is pure and cheap to test, unlike
the loading it feeds.
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.models.loader import _resolve_device, _resolve_dtype

# Device resolution asks torch what hardware exists, so these tests need it
# installed. The rest of the suite deliberately does not - inference is stubbed -
# which keeps it runnable in a lightweight environment.
torch = pytest.importorskip("torch", reason="device resolution requires torch")


# --------------------------------------------------------------------- device
def test_cpu_is_honoured_even_where_a_gpu_exists():
    assert _resolve_device("cpu") == "cpu"


def test_auto_falls_back_to_cpu_without_a_gpu(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _resolve_device("auto") == "cpu"


def test_auto_picks_cuda_when_available(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _resolve_device("auto") == "cuda"


def test_explicit_cuda_raises_rather_than_silently_using_cpu(monkeypatch):
    """The point of pinning cuda: a silent CPU fallback is a ~25x slowdown."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA device"):
        _resolve_device("cuda")


def test_the_cuda_error_says_how_to_diagnose_it(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError) as excinfo:
        _resolve_device("cuda")
    message = str(excinfo.value)
    assert "nvidia-smi" in message
    assert "torch.version.cuda" in message


# ---------------------------------------------------------------------- dtype
@pytest.mark.parametrize(
    ("device", "expected"),
    [("cuda", "bfloat16"), ("cpu", "float32")],
)
def test_auto_dtype_depends_on_the_device(device, expected):
    assert _resolve_dtype("auto", device) == expected


@pytest.mark.parametrize("explicit", ["float32", "bfloat16", "float16"])
def test_an_explicit_dtype_is_never_overridden(explicit):
    assert _resolve_dtype(explicit, "cuda") == explicit
    assert _resolve_dtype(explicit, "cpu") == explicit


def test_auto_never_leaks_through_to_from_pretrained():
    """Passing "auto" on would let transformers honour the checkpoint's own
    bfloat16 - catastrophically slow on a CPU without AMX."""
    for device in ("cpu", "cuda"):
        assert _resolve_dtype("auto", device) != "auto"


# --------------------------------------------------------------------- config
def test_device_defaults_to_auto():
    assert Settings().device == "auto"
    assert Settings().torch_dtype == "auto"


@pytest.mark.parametrize("value", ["auto", "cuda", "cpu"])
def test_valid_devices_are_accepted(value):
    assert Settings(device=value).device == value


def test_an_unknown_device_is_rejected():
    with pytest.raises(ValueError):
        Settings(device="tpu")


def test_device_is_settable_from_the_environment(monkeypatch):
    monkeypatch.setenv("GLMOCR_DEVICE", "cpu")
    assert Settings().device == "cpu"
