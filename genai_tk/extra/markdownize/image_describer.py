"""Image description extraction, VLM analysis, and caching for uncaptioned document images."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
import threading
from pathlib import Path
from typing import TypeAlias

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

from genai_tk.core.factories.multimodal import (
    DEFAULT_UPSCALE_FACTOR,
    DEFAULT_UPSCALE_MAX_DIMENSION,
    ModelCapabilityError,
    upscale_small_image,
)
from genai_tk.utils.hashing import buffer_digest
from genai_tk.utils.pydantic_utils.kv_store import PydanticStore

CacheDict: TypeAlias = dict[str, dict[str, object]]

# Re-export upscale_small_image for backward compatibility
__all__ = [
    "DEFAULT_UPSCALE_FACTOR",
    "DEFAULT_UPSCALE_MAX_DIMENSION",
    "ImageDescriptionCache",
    "adescribe_image_with_vlm",
    "aload_cached_image_description",
    "asave_cached_image_description",
    "describe_image_with_vlm",
    "load_cached_image_description",
    "save_cached_image_description",
    "upscale_small_image",
]


class ImageDescriptionCache(BaseModel):
    """Cached description and keywords for an extracted document image."""

    model_config = ConfigDict(extra="forbid")

    image_hash: str = Field(..., description="Unique hash of the image content")
    description: str = Field(..., description="VLM or caption description of the image")
    keywords: list[str] = Field(default_factory=list, description="Extracted keywords for search")
    model: str | None = Field(default=None, description="VLM model identifier used")

    @field_validator("image_hash")
    @classmethod
    def _validate_image_hash(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned:
            raise ValueError("image_hash cannot be empty")
        return cleaned

    @field_validator("description", mode="before")
    @classmethod
    def _clean_description(cls, v: object) -> str:
        return str(v).strip()

    @field_validator("keywords", mode="before")
    @classmethod
    def _clean_keywords(cls, v: object) -> list[str]:
        if isinstance(v, str):
            return [k.strip() for k in re.split(r"[,;]", v) if k.strip()]
        if isinstance(v, (list, tuple, set)):
            return [str(k).strip() for k in v if str(k).strip()]
        return []

    def model_post_init(self, __context: object) -> None:
        """Deduplicate keywords preserving order."""
        seen: set[str] = set()
        deduped: list[str] = []
        for kw in self.keywords:
            if kw and kw not in seen:
                seen.add(kw)
                deduped.append(kw)
        object.__setattr__(self, "keywords", deduped)


_image_cache_lock = threading.Lock()


def _get_local_cache_file(images_dir: Path | str | None) -> Path | None:
    """Get the path to the sidecar JSON cache file in images_dir."""
    if not images_dir:
        return None
    dir_path = Path(images_dir)
    return dir_path / ".image_descriptions.json"


def load_cached_image_description(
    image_hash: str,
    images_dir: Path | str | None = None,
    kvstore_id: str | None = None,
) -> ImageDescriptionCache | None:
    """Load cached image description from KV store or fallback file cache."""
    # 1. Try KV store if available
    if kvstore_id:
        try:
            store: PydanticStore[ImageDescriptionCache] = PydanticStore(
                kvstore_id=kvstore_id, model=ImageDescriptionCache
            )
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                # Running loop: run in a dedicated thread to avoid blocking or skipping
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    result = pool.submit(asyncio.run, store.load_object(image_hash)).result()
                    if result:
                        return result
            else:
                result = asyncio.run(store.load_object(image_hash))
                if result:
                    return result
        except Exception as exc:
            logger.debug(f"KV store cache lookup skipped for {image_hash}: {exc}")

    # 2. File-based cache fallback
    cache_file = _get_local_cache_file(images_dir)
    if cache_file and cache_file.exists():
        with _image_cache_lock:
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and image_hash in data:
                    return ImageDescriptionCache.model_validate(data[image_hash])
            except Exception as exc:
                logger.warning(f"Error reading local image cache {cache_file}: {exc}")

    return None


async def aload_cached_image_description(
    image_hash: str,
    images_dir: Path | str | None = None,
    kvstore_id: str | None = None,
) -> ImageDescriptionCache | None:
    """Asynchronously load cached image description from KV store or fallback file cache."""
    if kvstore_id:
        try:
            store: PydanticStore[ImageDescriptionCache] = PydanticStore(
                kvstore_id=kvstore_id, model=ImageDescriptionCache
            )
            result = await store.load_object(image_hash)
            if result:
                return result
        except Exception as exc:
            logger.debug(f"KV store cache lookup skipped for {image_hash}: {exc}")

    cache_file = _get_local_cache_file(images_dir)
    if cache_file and cache_file.exists():

        def _read_file() -> ImageDescriptionCache | None:
            with _image_cache_lock:
                try:
                    data = json.loads(cache_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict) and image_hash in data:
                        return ImageDescriptionCache.model_validate(data[image_hash])
                except Exception as exc:
                    logger.warning(f"Error reading local image cache {cache_file}: {exc}")
                return None

        return await asyncio.to_thread(_read_file)

    return None


def save_cached_image_description(
    desc: ImageDescriptionCache,
    images_dir: Path | str | None = None,
    kvstore_id: str | None = None,
) -> None:
    """Save image description to KV store and local sidecar cache."""
    # 1. Try KV store
    if kvstore_id:
        try:
            store: PydanticStore[ImageDescriptionCache] = PydanticStore(
                kvstore_id=kvstore_id, model=ImageDescriptionCache
            )
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    pool.submit(asyncio.run, store.save_obj(desc.image_hash, desc)).result()
            else:
                asyncio.run(store.save_obj(desc.image_hash, desc))
        except Exception as exc:
            logger.debug(f"KV store save skipped for {desc.image_hash}: {exc}")

    # 2. Local file cache
    cache_file = _get_local_cache_file(images_dir)
    if cache_file:
        with _image_cache_lock:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_data: CacheDict = {}
                if cache_file.exists():
                    try:
                        raw_data = json.loads(cache_file.read_text(encoding="utf-8"))
                        if isinstance(raw_data, dict):
                            cache_data = raw_data
                    except Exception:
                        cache_data = {}
                cache_data[desc.image_hash] = desc.model_dump()
                tmp_file = cache_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
                tmp_file.replace(cache_file)
            except Exception as exc:
                logger.warning(f"Error writing local image cache {cache_file}: {exc}")


async def asave_cached_image_description(
    desc: ImageDescriptionCache,
    images_dir: Path | str | None = None,
    kvstore_id: str | None = None,
) -> None:
    """Asynchronously save image description to KV store and local sidecar cache."""
    if kvstore_id:
        try:
            store: PydanticStore[ImageDescriptionCache] = PydanticStore(
                kvstore_id=kvstore_id, model=ImageDescriptionCache
            )
            await store.save_obj(desc.image_hash, desc)
        except Exception as exc:
            logger.debug(f"KV store save skipped for {desc.image_hash}: {exc}")

    cache_file = _get_local_cache_file(images_dir)
    if cache_file:

        def _write_file() -> None:
            with _image_cache_lock:
                try:
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    cache_data: CacheDict = {}
                    if cache_file.exists():
                        try:
                            raw_data = json.loads(cache_file.read_text(encoding="utf-8"))
                            if isinstance(raw_data, dict):
                                cache_data = raw_data
                        except Exception:
                            cache_data = {}
                    cache_data[desc.image_hash] = desc.model_dump()
                    tmp_file = cache_file.with_suffix(".tmp")
                    tmp_file.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
                    tmp_file.replace(cache_file)
                except Exception as exc:
                    logger.warning(f"Error writing local image cache {cache_file}: {exc}")

        await asyncio.to_thread(_write_file)


def _parse_vlm_response(content: str) -> tuple[str, list[str]]:
    """Parse VLM output into (description, keywords) handling plain text, lists, and JSON."""
    raw = content.strip()
    if not raw:
        return "", []

    # Check for JSON block
    if (raw.startswith("{") and raw.endswith("}")) or (raw.startswith("```json") and raw.endswith("```")):
        clean_json = raw
        if clean_json.startswith("```json"):
            clean_json = clean_json.removeprefix("```json").removesuffix("```").strip()
        elif clean_json.startswith("```"):
            clean_json = clean_json.removeprefix("```").removesuffix("```").strip()
        try:
            parsed = json.loads(clean_json)
            if isinstance(parsed, dict):
                desc = str(parsed.get("description", "")).strip()
                kws_raw = parsed.get("keywords", [])
                if isinstance(kws_raw, list):
                    kws = [str(k).strip() for k in kws_raw if str(k).strip()]
                elif isinstance(kws_raw, str):
                    kws = [k.strip() for k in re.split(r"[,;]", kws_raw) if k.strip()]
                else:
                    kws = []
                if desc:
                    return desc, kws
        except Exception:
            pass

    # Regex search for Keywords: ... (including markdown **Keywords:**, - Keywords:, etc.)
    kw_match = re.search(r"(?:^|\n)\s*(?:[-*]\s*)?\*{0,2}Keywords?\*{0,2}\s*:\s*(.*)", raw, re.IGNORECASE)
    if kw_match:
        desc_text = raw[: kw_match.start()].strip()
        kw_remainder = raw[kw_match.end() :].strip()
        kw_line = kw_match.group(1).strip()

        keywords: list[str] = []
        if kw_line:
            keywords.extend(k.strip() for k in re.split(r"[,;]", kw_line) if k.strip())

        # If keywords are on bullet lines following "Keywords:"
        if kw_remainder:
            for line in kw_remainder.splitlines():
                line = line.strip()
                if line.startswith(("-", "*", "•")):
                    item = line.lstrip("-*• ").strip()
                    if item:
                        keywords.append(item)
                elif not line:
                    continue
                else:
                    break

        return desc_text, keywords

    return raw, []


def _build_vlm_prompt(doc_title: str = "", section_title: str = "") -> str:
    """Build the system prompt for image analysis."""
    prompt_lines = [
        "You are an expert visual document and image analyst.",
        "Analyze the provided image and produce a concise 1-3 sentence description.",
        "If the image is a chart, diagram, line plot, bar graph, or technical schematic, extract and summarize the axes, legends, trends, and key data points.",
        "At the end, provide a comma-separated list of keywords on a line starting with 'Keywords:'.",
    ]
    if doc_title:
        prompt_lines.append(f"Document context: {doc_title}")
    if section_title:
        prompt_lines.append(f"Section context: {section_title}")
    return "\n".join(prompt_lines)


def describe_image_with_vlm(
    image_path: Path | str | bytes,
    doc_title: str = "",
    section_title: str = "",
    vlm_model: str = "default_vlm",
    min_size_bytes: int = 10 * 1024,
    images_dir: Path | str | None = None,
    kvstore_id: str | None = None,
    detail: str = "auto",
) -> ImageDescriptionCache | None:
    """Describe an uncaptioned image using a VLM via LlmFactory multimodal methods and cache the result.

    Args:
        image_path: Path to the image file, raw bytes, or path string.
        doc_title: Contextual document title or filename.
        section_title: Contextual section heading.
        vlm_model: VLM model ID or alias for analysis (default: "default_vlm").
        min_size_bytes: Minimum image size in bytes to trigger description (default 10KB).
        images_dir: Optional directory for sidecar cache file.
        kvstore_id: Optional KV store ID.
        detail: Vision detail level ("auto", "low", "high").

    Returns:
        ImageDescriptionCache instance or None if skipped/failed.
    """
    raw_bytes: bytes = b""
    if isinstance(image_path, (str, Path)):
        p = Path(image_path)
        if not p.exists() or not p.is_file():
            return None
        try:
            raw_bytes = p.read_bytes()
        except OSError as exc:
            logger.warning(f"Could not read image file {p}: {exc}")
            return None
    elif isinstance(image_path, bytes):
        raw_bytes = image_path
    else:
        return None

    if len(raw_bytes) < min_size_bytes:
        logger.debug(f"Skipping VLM description for small image ({len(raw_bytes)} < {min_size_bytes} bytes)")
        return None

    img_hash = buffer_digest(raw_bytes, algorithm="xxh32")

    # Check cache first
    cached = load_cached_image_description(img_hash, images_dir=images_dir, kvstore_id=kvstore_id)
    if cached:
        logger.debug(f"Reusing cached description for image {img_hash}")
        return cached

    system_prompt = _build_vlm_prompt(doc_title=doc_title, section_title=section_title)

    try:
        from genai_tk.core.factories.llm_factory import LlmFactory

        factory = LlmFactory(llm=vlm_model)
        try:
            factory.validate_capabilities(requires_vision=True)
        except ModelCapabilityError as exc:
            logger.warning(f"VLM model capability check for '{vlm_model}': {exc}")

        messages = factory.create_image_prompt_messages(
            prompt="Describe this image and provide relevant keywords.",
            image=raw_bytes if isinstance(image_path, bytes) else image_path,
            system_prompt=system_prompt,
            detail=detail,
        )

        llm = factory.get()
        resp = llm.invoke(messages)
        content = str(resp.content).strip()

        desc_text, keywords = _parse_vlm_response(content)

        result = ImageDescriptionCache(
            image_hash=img_hash,
            description=desc_text or content,
            keywords=keywords,
            model=factory.llm_id or vlm_model,
        )

        save_cached_image_description(result, images_dir=images_dir, kvstore_id=kvstore_id)
        return result

    except Exception as exc:
        img_name = str(image_path) if not isinstance(image_path, bytes) else f"bytes({len(raw_bytes)})"
        logger.warning(f"Failed to generate VLM description for {img_name}: {exc}")
        return None


async def adescribe_image_with_vlm(
    image_path: Path | str | bytes,
    doc_title: str = "",
    section_title: str = "",
    vlm_model: str = "default_vlm",
    min_size_bytes: int = 10 * 1024,
    images_dir: Path | str | None = None,
    kvstore_id: str | None = None,
    detail: str = "auto",
) -> ImageDescriptionCache | None:
    """Asynchronously describe an uncaptioned image using a VLM via LlmFactory and cache the result.

    Args:
        image_path: Path to the image file, raw bytes, or path string.
        doc_title: Contextual document title or filename.
        section_title: Contextual section heading.
        vlm_model: VLM model ID or alias for analysis (default: "default_vlm").
        min_size_bytes: Minimum image size in bytes to trigger description (default 10KB).
        images_dir: Optional directory for sidecar cache file.
        kvstore_id: Optional KV store ID.
        detail: Vision detail level ("auto", "low", "high").

    Returns:
        ImageDescriptionCache instance or None if skipped/failed.
    """
    raw_bytes: bytes = b""
    if isinstance(image_path, (str, Path)):
        p = Path(image_path)
        if not p.exists() or not p.is_file():
            return None
        try:
            raw_bytes = await asyncio.to_thread(p.read_bytes)
        except OSError as exc:
            logger.warning(f"Could not read image file {p}: {exc}")
            return None
    elif isinstance(image_path, bytes):
        raw_bytes = image_path
    else:
        return None

    if len(raw_bytes) < min_size_bytes:
        logger.debug(f"Skipping VLM description for small image ({len(raw_bytes)} < {min_size_bytes} bytes)")
        return None

    img_hash = buffer_digest(raw_bytes, algorithm="xxh32")

    # Check cache first
    cached = await aload_cached_image_description(img_hash, images_dir=images_dir, kvstore_id=kvstore_id)
    if cached:
        logger.debug(f"Reusing cached description for image {img_hash}")
        return cached

    system_prompt = _build_vlm_prompt(doc_title=doc_title, section_title=section_title)

    try:
        from genai_tk.core.factories.llm_factory import LlmFactory

        factory = LlmFactory(llm=vlm_model)
        try:
            factory.validate_capabilities(requires_vision=True)
        except ModelCapabilityError as exc:
            logger.warning(f"VLM model capability check for '{vlm_model}': {exc}")

        messages = factory.create_image_prompt_messages(
            prompt="Describe this image and provide relevant keywords.",
            image=raw_bytes if isinstance(image_path, bytes) else image_path,
            system_prompt=system_prompt,
            detail=detail,
        )

        llm = factory.get()
        resp = await llm.ainvoke(messages)
        content = str(resp.content).strip()

        desc_text, keywords = _parse_vlm_response(content)

        result = ImageDescriptionCache(
            image_hash=img_hash,
            description=desc_text or content,
            keywords=keywords,
            model=factory.llm_id or vlm_model,
        )

        await asave_cached_image_description(result, images_dir=images_dir, kvstore_id=kvstore_id)
        return result

    except Exception as exc:
        img_name = str(image_path) if not isinstance(image_path, bytes) else f"bytes({len(raw_bytes)})"
        logger.warning(f"Failed to generate VLM description for {img_name}: {exc}")
        return None
