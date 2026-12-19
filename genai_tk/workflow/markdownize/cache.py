"""Content-hash keyed Markdown cache for the markdownize flow.

A source file is reconverted only when its bytes or the converter that would
process it change. Each manifest record stores the file's content hash and a
*converter signature* (converter name plus a digest of its configuration), so:

- editing an unrelated profile rule no longer invalidates every file;
- a renamed/moved source (or the same opportunity reached through a differently
  cased path) reuses the Markdown already produced for identical bytes;
- a record whose Markdown output was deleted is reconverted.

Records written by older versions (whose code version is the whole profile
fingerprint) stay valid when the legacy profile routed the file to the same
converter.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from loguru import logger

from genai_tk.extra.markdownize.selector import ConverterRule, MarkdownizeProfile
from genai_tk.workflow.flow_cache.manifest import CacheRecord, ManifestCache

DEFAULT_PDF_CONVERTER = "mistral_ocr"
_CONVERTER_ALIASES = {"messy_xls_parser": "messy_xls", "mistral": "mistral_ocr", "lighton": "lighton_ocr"}


def canonical_converter(name: str) -> str:
    """Return the canonical name of a converter alias."""
    return _CONVERTER_ALIASES.get(name, name)


def pdf_converter(profile: MarkdownizeProfile) -> str:
    """Return the converter used for PDFs produced by the ``via_pdf`` route."""
    route = profile.select_route(Path("sample.pdf"))
    return canonical_converter(DEFAULT_PDF_CONVERTER if route == "via_pdf" else route)


def effective_converter(path: Path, profile: MarkdownizeProfile) -> str:
    """Return the conversion chain that processes *path* under *profile*.

    Example:
        ```python
        effective_converter(Path("deck.pptx"), profile)  # "via_pdf>mistral_ocr"
        effective_converter(Path("scan.pdf"), profile)  # "docling"
        ```
    """
    route = profile.select_route(path)
    if route == "copy":
        return "copy"
    if route == "via_pdf":
        return pdf_converter(profile) if path.suffix.lower() == ".pdf" else f"via_pdf>{pdf_converter(profile)}"
    return canonical_converter(route)


def _converter_config_digest(converter: str) -> str:
    """Digest of the converter's ``markdownize_converters`` definition (class + params)."""
    from genai_tk.extra.markdownize.factory import ConverterFactory
    from genai_tk.utils.hashing import buffer_digest

    try:
        definition = ConverterFactory._converters_section(converter).get(converter)
    except Exception:
        definition = None
    if not definition:
        return "default"
    payload = json.dumps(definition, sort_keys=True, default=str)
    return buffer_digest(payload.encode("utf-8"))[:8]


def converter_signature(converter: str) -> str:
    """Return the cache signature of a conversion chain (name plus config digest of the final converter)."""
    if converter == "copy":
        return "copy"
    final = converter.rsplit(">", 1)[-1]
    return f"{converter}@{_converter_config_digest(final)}"


def _legacy_profile(fingerprint: str) -> MarkdownizeProfile | None:
    """Rebuild a profile from a legacy ``pathspec->converter;...`` fingerprint."""
    rules: list[ConverterRule] = []
    for part in fingerprint.split(";"):
        pathspec, sep, converter = part.rpartition("->")
        if not sep:
            return None
        rules.append(ConverterRule(pathspec=pathspec, converter=converter))
    return MarkdownizeProfile(rules=rules) if rules else None


def signature_compatible(recorded: str | None, signature: str, path: Path) -> bool:
    """Return True when a recorded code version was produced by the converter behind *signature*."""
    if recorded is None:
        return False
    if recorded == signature:
        return True
    if "->" in recorded and "@" not in recorded:
        legacy = _legacy_profile(recorded)
        if legacy is None:
            return False
        return effective_converter(path, legacy) == signature.split("@", 1)[0]
    return False


def find_reusable_record(
    cache: ManifestCache,
    key: str,
    *,
    content_hash: str,
    signature: str,
    path: Path,
    output_dir: Path,
) -> CacheRecord | None:
    """Return a record whose Markdown output can be reused for this source file.

    The record stored under *key* is preferred; otherwise any record with the same
    content hash and a compatible converter signature is accepted (same bytes seen
    under another path). The record's Markdown output must still exist on disk.
    """
    own = cache.records.get(key)
    others = (rec for k, rec in cache.records.items() if k != key and rec.fingerprint == content_hash)
    for rec in (own, *others):
        if rec is None or rec.status != "ok" or rec.fingerprint != content_hash:
            continue
        if not signature_compatible(rec.code_version, signature, path):
            continue
        output = rec.outputs.get("output_path")
        if output and (output_dir / str(output)).is_file():
            return rec
    return None


def reuse_record(
    cache: ManifestCache,
    rec: CacheRecord,
    key: str,
    *,
    content_hash: str,
    signature: str,
    rel_out: Path,
    output_dir: Path,
) -> None:
    """Point *key* at a reusable record's Markdown, copying it to *rel_out* when it lives elsewhere."""
    cached_rel = str(rec.outputs["output_path"])
    if Path(cached_rel) != rel_out:
        target = output_dir / rel_out
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output_dir / cached_rel, target)
        logger.debug("Reused cached markdown {} -> {}", cached_rel, rel_out)
    if rec.key != key or rec.code_version != signature or Path(cached_rel) != rel_out:
        cache.record_success(
            key=key, fingerprint=content_hash, code_version=signature, outputs={"output_path": str(rel_out)}
        )
