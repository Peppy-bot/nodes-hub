"""Prepare a single-platform buildx OCI layout for the Isaac publisher."""

import gzip
import hashlib
import json
import posixpath
import re
import subprocess
import sys
import tarfile
import tempfile
from itertools import pairwise
from pathlib import Path

# Keep each upload well below GHCR's 10 GB and ten-minute limits.
MAX_BLOB = 1_000_000_000
PART_SIZE = 900 * 1024**2
BLOCK = 1024**2


def blob_path(layout, digest):
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise ValueError(f"Invalid OCI digest {digest}")
    return layout / "blobs" / "sha256" / digest[7:]


def update_json(layout, descriptor, document):
    data = json.dumps(document, separators=(",", ":")).encode()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    blob_path(layout, digest).write_bytes(data)
    descriptor.update(digest=digest, size=len(data))


def boundaries(raw):
    # Preserve the original tar headers, including PAX metadata. Whiteouts,
    # hard links and duplicate paths can change meaning across layer boundaries.
    offsets = [0]
    names = set()
    with tarfile.open(fileobj=raw, mode="r:") as archive:
        for entry in archive:
            name = posixpath.normpath(entry.name)
            if (
                not (entry.isfile() or entry.isdir() or entry.issym())
                or posixpath.basename(name).startswith(".wh.")
                or name in names
            ):
                raise ValueError(f"Cannot split layer safely at {entry.name}")
            names.add(name)
            if archive.offset - entry.offset > PART_SIZE:
                raise ValueError(f"Tar entry exceeds the Isaac part size: {name}")
            if archive.offset - offsets[-1] > PART_SIZE:
                offsets.append(entry.offset)
        offsets.append(archive.offset)
    raw.seek(offsets[-1])
    if any(chunk.strip(b"\0") for chunk in iter(lambda: raw.read(BLOCK), b"")):
        raise ValueError("Unexpected data after the tar entries")
    return offsets


def compress_part(layout, raw, start, end):
    raw.seek(start)
    digest = hashlib.sha256()
    with (
        tempfile.NamedTemporaryFile(dir=layout, delete=False) as output,
        subprocess.Popen(
            ["zstd", "-q", "-6", "-T0", "-c"], stdin=subprocess.PIPE, stdout=output
        ) as encoder,
    ):
        with encoder.stdin as stream:
            while raw.tell() < end:
                data = raw.read(min(BLOCK, end - raw.tell()))
                if not data:
                    raise ValueError("Truncated Isaac layer")
                stream.write(data)
                digest.update(data)
            footer = bytes(2 * tarfile.BLOCKSIZE)
            stream.write(footer)
            digest.update(footer)
        if encoder.wait() != 0:
            raise RuntimeError("zstd failed to compress the Isaac layer")
    path = Path(output.name)
    size = path.stat().st_size
    if size > MAX_BLOB:
        raise ValueError(f"Compressed Isaac part is too large ({size} bytes)")
    with path.open("rb") as compressed:
        key = "sha256:" + hashlib.file_digest(compressed, "sha256").hexdigest()
    path.replace(blob_path(layout, key))
    return {
        "mediaType": "application/vnd.oci.image.layer.v1.tar+zstd",
        "digest": key,
        "size": size,
    }, "sha256:" + digest.hexdigest()


def split_layer(layout, layer, diff_id):
    if layer["mediaType"] != "application/vnd.oci.image.layer.v1.tar+gzip":
        raise ValueError("Expected gzip for the oversized NVIDIA layer")
    source = blob_path(layout, layer["digest"])
    with tempfile.TemporaryFile(dir=layout) as raw:
        digest = hashlib.sha256()
        with gzip.open(source) as stream:
            while data := stream.read(BLOCK):
                raw.write(data)
                digest.update(data)
        if "sha256:" + digest.hexdigest() != diff_id:
            raise ValueError("NVIDIA layer does not match the image configuration")
        raw.seek(0)
        offsets = boundaries(raw)
        return [compress_part(layout, raw, a, b) for a, b in pairwise(offsets)]


def prepare(layout):
    index_path = layout / "index.json"
    index = json.loads(index_path.read_bytes())
    [image] = index["manifests"]
    manifest = json.loads(blob_path(layout, image["digest"]).read_bytes())
    config = json.loads(blob_path(layout, manifest["config"]["digest"]).read_bytes())
    if (config["os"], config["architecture"]) != ("linux", "amd64"):
        raise ValueError("Expected a linux/amd64 Isaac image")
    layers = manifest["layers"]
    diff_ids = config["rootfs"]["diff_ids"]
    history = config["history"]
    entries = [i for i, h in enumerate(history) if not h.get("empty_layer")]
    if not len(entries) == len(layers) == len(diff_ids):
        raise ValueError("Inconsistent Isaac layer history")

    # Work backwards so the original indices still identify earlier layers.
    for i in reversed(range(len(layers))):
        layer = layers[i]
        if blob_path(layout, layer["digest"]).stat().st_size != layer["size"]:
            raise ValueError(f"Incorrect size for {layer['digest']}")
        if layer["size"] <= MAX_BLOB:
            continue
        parts = split_layer(layout, layer, diff_ids[i])
        layers[i : i + 1] = [part for part, _ in parts]
        diff_ids[i : i + 1] = [digest for _, digest in parts]
        j = entries[i]
        history[j : j + 1] = [
            dict(history[j], comment=f"Part {number} of {len(parts)}")
            for number in range(1, len(parts) + 1)
        ]
    update_json(layout, manifest["config"], config)
    update_json(layout, image, manifest)
    index_path.write_text(json.dumps(index))
    return image["digest"]


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1])))
