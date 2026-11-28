"""Studio must not infer a spherical capture from a file extension or aspect ratio."""
from types import SimpleNamespace

import numpy as np
import pytest

from xiyuan_mvp.gui import MainWindow, QFileDialog, _SPHERE_FILTER
from xiyuan_mvp.pano_postprocess import read_gpano_xmp_jpeg


@pytest.mark.parametrize("kind,shape,tagged", [
    (_SPHERE_FILTER, (32,64), True), ("JPEG (*.jpg)", (32,64), False),
])
def test_studio_export_is_explicit(monkeypatch, tmp_path, kind, shape, tagged):
    filename = tmp_path / "云台"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(filename),kind))
    stub = SimpleNamespace(log=SimpleNamespace(appendPlainText=lambda _: None), _on_error=pytest.fail)
    MainWindow._export_image(stub, np.full((*shape,3),123,np.uint8))
    fields = read_gpano_xmp_jpeg(filename.with_suffix(".jpg"))
    assert bool(fields) == tagged
    if tagged:
        assert fields["ProjectionType"] == "equirectangular"
        assert fields["CroppedAreaImageHeightPixels"] == 32


def test_studio_rejects_non_sphere_without_clobber(monkeypatch, tmp_path):
    path = tmp_path / "previous.jpg"
    path.write_bytes(b"previous")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), _SPHERE_FILTER))
    errors = []
    MainWindow._export_image(SimpleNamespace(_on_error=errors.append),np.ones((24,25,3),np.uint8))
    assert errors and "2:1" in errors[0] and path.read_bytes() == b"previous"
