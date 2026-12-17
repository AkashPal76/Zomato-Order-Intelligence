"""Integrity checks for saved model files.

joblib and pickle execute code while loading, so a replaced model file could run
arbitrary code. Every training script records the SHA-256 of what it saves in
models/manifest.json, and every loader verifies the hash before deserialising.
"""

import hashlib
import json
from pathlib import Path

MANIFEST = Path("models/manifest.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(*paths):
    """Add or refresh the hashes of freshly saved artifacts."""
    entries = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for path in paths:
        entries[Path(path).as_posix()] = sha256(path)
    MANIFEST.write_text(json.dumps(dict(sorted(entries.items())), indent=2) + "\n")


def verify(path):
    """Raise unless the file's hash matches the manifest entry."""
    key = Path(path).as_posix()
    expected = json.loads(MANIFEST.read_text()).get(key) if MANIFEST.exists() else None
    if expected is None:
        raise ValueError(f"{key} is not listed in {MANIFEST}; refusing to load it")
    if sha256(path) != expected:
        raise ValueError(f"{key} does not match its recorded SHA-256; refusing to load it")
    return path


def load_pipeline(path):
    """Verified joblib.load for the trusted pipelines in models/."""
    import joblib

    return joblib.load(verify(path))
