"""Lightweight JSON manifest cache for Prefect tasks and flows."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Self

from loguru import logger
from pydantic import BaseModel, Field


class CacheRecord(BaseModel):
    """Single cached item or step execution record."""

    key: str
    fingerprint: str
    code_version: str | None = None
    status: str = "ok"
    outputs: dict[str, Any] = Field(default_factory=dict)
    processed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ManifestCache(BaseModel):
    """Persistent fingerprint-keyed JSON manifest cache."""

    records: dict[str, CacheRecord] = Field(default_factory=dict)

    def is_fresh(
        self,
        key: str,
        *,
        fingerprint: str,
        force: bool = False,
        code_version: str | None = None,
    ) -> bool:
        """Return True when *key* has a matching fingerprint (and *code_version* if given)."""
        if force:
            return False
        rec = self.records.get(key)
        if rec is None or rec.fingerprint != fingerprint:
            return False
        if code_version is not None and rec.code_version != code_version:
            return False
        return True

    def record_success(
        self,
        key: str,
        fingerprint: str,
        *,
        code_version: str | None = None,
        outputs: dict[str, Any] | None = None,
    ) -> None:
        """Record a successful execution in the manifest."""
        self.records[key] = CacheRecord(
            key=key,
            fingerprint=fingerprint,
            code_version=code_version,
            status="ok",
            outputs=dict(outputs or {}),
        )

    def record_failure(
        self,
        key: str,
        fingerprint: str,
        *,
        error: str,
        code_version: str | None = None,
    ) -> None:
        """Record a failed execution in the manifest."""
        self.records[key] = CacheRecord(
            key=key,
            fingerprint=fingerprint,
            code_version=code_version,
            status="error",
            outputs={"error": error},
        )

    def get_output(self, key: str, field: str = "result") -> Any:
        """Return a stored output value for *key*, or ``None`` if absent."""
        rec = self.records.get(key)
        return rec.outputs.get(field) if rec is not None else None

    def save(self, path: str | Path) -> None:
        """Persist the manifest atomically to *path*."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, warn_on_error: bool = False) -> Self:
        """Load a manifest from *path*, returning an empty cache if missing or corrupt."""
        target = Path(path)
        if not target.exists():
            return cls()
        try:
            return cls.model_validate_json(target.read_text(encoding="utf-8"))
        except Exception as exc:
            if warn_on_error:
                logger.warning("Corrupt manifest cache at {} ({}), starting empty", target, exc)
            return cls()


def compute_step_fingerprint(step_id: str, inputs: dict[str, Any]) -> str:
    """Compute a deterministic 16-char SHA-256 hex digest for *(step_id, inputs)*."""
    payload = json.dumps({"step_id": step_id, "inputs": inputs}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "CacheRecord",
    "ManifestCache",
    "compute_step_fingerprint",
]
