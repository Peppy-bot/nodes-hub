"""Exercise the same OCI layout that buildx exports for one Isaac platform."""

import gzip
import hashlib
import io
import json
import subprocess
import sys
import tarfile

import pytest
from _base_images import IMAGES_DIR

sys.path.insert(0, str(IMAGES_DIR))
import isaac_layers as layers


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def store(layout, data):
    key = digest(data)
    layers.blob_path(layout, key).write_bytes(data)
    return {"digest": key, "size": len(data)}


def read(layout, descriptor):
    data = layers.blob_path(layout, descriptor["digest"]).read_bytes()
    assert digest(data) == descriptor["digest"]
    assert len(data) == descriptor["size"]
    return data


def make_tar(names):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in names:
            data = name.encode()
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return buffer.getvalue()


def export(layout, raw, diff_id=None):
    (layout / "blobs/sha256").mkdir(parents=True)
    layer = store(layout, gzip.compress(raw))
    layer["mediaType"] = "application/vnd.oci.image.layer.v1.tar+gzip"
    config = {
        "os": "linux",
        "architecture": "amd64",
        "rootfs": {"diff_ids": [diff_id or digest(raw)]},
        "history": [{"empty_layer": True}, {"created_by": "NVIDIA"}],
    }
    manifest = {"config": store(layout, json.dumps(config).encode()), "layers": [layer]}
    image = store(layout, json.dumps(manifest).encode())
    index = {"manifests": [image]}
    (layout / "index.json").write_text(json.dumps(index))


def test_split_keeps_tar_entries_and_updates_the_manifest(tmp_path, monkeypatch):
    names = [f"isaac-sim/file{i}" for i in range(90)]
    raw = make_tar(names)
    export(tmp_path, raw)
    monkeypatch.setattr(layers, "MAX_BLOB", 700)
    monkeypatch.setattr(layers, "PART_SIZE", 16384)
    result = layers.prepare(tmp_path)
    [image] = json.loads((tmp_path / "index.json").read_text())["manifests"]
    assert result == image["digest"]
    manifest = json.loads(read(tmp_path, image))
    config = json.loads(read(tmp_path, manifest["config"]))
    assert len(manifest["layers"]) > 1
    assert config["history"][0] == {"empty_layer": True}
    assert len(config["history"]) == len(manifest["layers"]) + 1
    found = []
    for part, diff_id in zip(
        manifest["layers"], config["rootfs"]["diff_ids"], strict=True
    ):
        assert part["size"] <= layers.MAX_BLOB
        assert part["mediaType"].endswith("+zstd")
        uncompressed = subprocess.check_output(
            ["zstd", "-dc"], input=read(tmp_path, part)
        )
        assert digest(uncompressed) == diff_id
        with tarfile.open(fileobj=io.BytesIO(uncompressed)) as archive:
            for entry in archive:
                found.append(entry.name)
                assert archive.extractfile(entry).read() == entry.name.encode()
    assert found == names


def test_a_small_layer_keeps_its_digest(tmp_path):
    raw = make_tar(["a"])
    export(tmp_path, raw)
    layers.prepare(tmp_path)
    [image] = json.loads((tmp_path / "index.json").read_text())["manifests"]
    [layer] = json.loads(read(tmp_path, image))["layers"]
    assert gzip.decompress(read(tmp_path, layer)) == raw


@pytest.mark.parametrize("names", [[".wh.deleted"], ["a", "./a"]])
def test_unsafe_layer_boundaries_are_refused(names):
    with pytest.raises(ValueError, match="Cannot split"):
        layers.boundaries(io.BytesIO(make_tar(names)))


def test_oversized_entry_is_refused(monkeypatch):
    monkeypatch.setattr(layers, "PART_SIZE", 512)
    with pytest.raises(ValueError, match="exceeds"):
        layers.boundaries(io.BytesIO(make_tar(["a"])))


def test_incorrect_original_digest_stops_publication(tmp_path, monkeypatch):
    export(tmp_path, make_tar(["a"]), digest(b"wrong"))
    monkeypatch.setattr(layers, "MAX_BLOB", 1)
    with pytest.raises(ValueError, match="does not match"):
        layers.prepare(tmp_path)
