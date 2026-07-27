from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import CACHE_VERSION


def stable_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class StageCache:
    """Small, versioned JSON cache with content-addressed stage keys."""

    def __init__(self, root: str | Path | None):
        self.root = Path(root).resolve() if root else None

    @property
    def enabled(self) -> bool:
        return self.root is not None

    def key(self, stage: str, identity: Any, parameters: Any) -> str:
        return stable_digest(
            {
                "cache_version": CACHE_VERSION,
                "stage": stage,
                "identity": identity,
                "parameters": parameters,
            }
        )

    def _path(self, stage: str, key: str, suffix: str = ".json") -> Path:
        if self.root is None:
            raise RuntimeError("Cache is disabled.")
        return self.root / stage / f"{key}{suffix}"

    def load_json(self, stage: str, key: str) -> Any | None:
        if self.root is None:
            return None
        path = self._path(stage, key)
        try:
            with path.open("r", encoding="utf-8") as stream:
                envelope = json.load(stream)
            if envelope.get("cache_version") != CACHE_VERSION or envelope.get("key") != key:
                return None
            return envelope.get("value")
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return None

    def save_json(self, stage: str, key: str, value: Any) -> None:
        if self.root is None:
            return
        path = self._path(stage, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(
                {"cache_version": CACHE_VERSION, "key": key, "value": value},
                stream,
                ensure_ascii=False,
                allow_nan=False,
            )
        temporary.replace(path)

    def binary_path(self, stage: str, key: str, suffix: str) -> Path | None:
        if self.root is None:
            return None
        path = self._path(stage, key, suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
