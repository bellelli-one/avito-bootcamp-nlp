"""Read the public CSVs and the verified v5 release. Standard library only."""

import hashlib
import json
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import drive
from .io import ASSETS, ROOT

MANIFEST = json.loads((ASSETS / "manifest.json").read_bytes())
ZIP_NAME = "Данные_для_кандидатов.zip"
DATA_URL = "https://stepik.org/media/attachments/lesson/2756239/" + urllib.parse.quote(ZIP_NAME)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verified_copy(source, path, expected, limit):
    """No archive paths are extracted directly. Publish only a complete verified file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    digest = hashlib.sha256()
    out = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False)
    tmp = Path(out.name)
    try:
        with out:
            while data := source.read(2**20):
                total += len(data)
                if total > limit:
                    raise ValueError(f"{path.name} exceeds expected size.")
                digest.update(data)
                out.write(data)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}. Check the file and dataset version."
            )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def official_zip(cache):
    path = cache / ZIP_NAME
    if path.exists() and sha(path) == MANIFEST["archive"]:
        return path
    print("Downloading the original Stepik ZIP (4.8 MB)...", flush=True)
    try:
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            verified_copy(response, path, MANIFEST["archive"], 8_000_000)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Download failed ({exc}). Use --data PATH_TO_ORIGINAL_ZIP.") from exc
    return path


def data_dir(names, source=None):
    """An explicit file/folder always takes precedence. Never overwrite user CSVs."""
    cache = ROOT / ".cache" / "stepik"
    if source is None:
        local = ROOT / "data"
        if all((local / n).is_file() for n in names):
            return local
        source = next((p for p in (ROOT / ZIP_NAME, local / ZIP_NAME) if p.is_file()), None)
        if source is None:
            source = official_zip(cache)
    if source.is_dir():
        for name in names:
            if not (source / name).is_file():
                raise FileNotFoundError(source / name)
        return source
    if not source.is_file():
        raise FileNotFoundError(source)
    if len(names) == 1 and source.name == names[0]:
        return source.parent
    if not zipfile.is_zipfile(source):
        raise ValueError(f"Expected a ZIP or directory containing {', '.join(names)}.")
    with zipfile.ZipFile(source) as archive:
        for name in names:
            members = [x for x in archive.infolist() if x.filename.split("/")[-1] == name]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one {name} in the ZIP.")
            with archive.open(members[0]) as stream:
                verified_copy(stream, cache / name, MANIFEST["data"][name], 32_000_000)
    return cache


def verify_adapter(stage):
    file = ASSETS / "qwen" / stage / "adapter_model.safetensors"
    if not file.is_file() or sha(file) != MANIFEST["adapters"][stage]:
        raise ValueError(f"Missing or incomplete adapter {file}. Get the full project archive.")
    if not (file.parent / "adapter_config.json").is_file():
        raise FileNotFoundError(file.parent / "adapter_config.json")


def v5_weights(archive_path=None):
    """Resolve released weights independently of any locally trained checkpoints."""
    files = json.loads((ASSETS / "v5-weights.json").read_bytes())
    original = ROOT / "weights" / "v5-release"
    if archive_path is not None and not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    archive_path = archive_path or ROOT / "v5-weights.zip"
    print("Checking installed v5 weights...", flush=True)
    missing = [
        f
        for f, meta in files.items()
        if not (original / f).is_file()
        or (original / f).stat().st_size != meta["bytes"]
        or sha(original / f) != meta["sha256"]
    ]
    if not missing:
        return original
    unpack_bytes = sum(files[f]["bytes"] for f in missing)
    automatic = not archive_path.is_file()
    if automatic:
        release = json.loads((ASSETS / "v5-download.json").read_bytes())
        try:
            archive_path = drive.download(release, ROOT / ".cache" / "v5", unpack_bytes)
        except (OSError, ValueError, RuntimeError) as exc:
            raise RuntimeError(
                f"{exc} Retry or pass --v5-zip PATH_TO_V5_WEIGHTS_ZIP. Training requires --train."
            ) from exc
    if shutil.disk_usage(ROOT).free < unpack_bytes:
        raise RuntimeError("Not enough disk space for the v5 weights (12.65 GB unpacked).")
    with zipfile.ZipFile(archive_path) as z:
        for j, name in enumerate(missing, 1):
            print(f"Checking and unpacking v5 weights {j}/{len(missing)}", flush=True)
            meta = files[name]
            try:
                member = z.getinfo("weights/light/" + name)
            except KeyError as exc:
                raise ValueError(f"Missing v5 weight {name} in the ZIP.") from exc
            if member.file_size != meta["bytes"]:
                raise ValueError(f"Unexpected size of v5 weight {name}.")
            with z.open(member) as stream:
                verified_copy(stream, original / name, meta["sha256"], meta["bytes"])
    if automatic:
        archive_path.unlink(missing_ok=True)
    return original
