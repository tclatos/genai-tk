"""Generic multimodal input processing and message construction for LLMs.

Supports constructing multimodal LangChain messages containing PDF documents,
images, and files tailored for OpenRouter, EdenAI, OpenAI, Anthropic, Google,
and LangChain standard formats, as well as verifying model capabilities.
"""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from loguru import logger

try:
    from genai_tk.extra.structured.exceptions import StructuredOutputError
except ImportError:

    class StructuredOutputError(Exception):  # type: ignore[no-redef]
        """Base exception for structured output errors."""


class ModelCapabilityError(StructuredOutputError):
    """Selected model lacks required capability (e.g. PDF/vision/structured output)."""

    def __init__(self, model_id: str, required_capability: str, details: str = "") -> None:
        self.model_id = model_id
        self.required_capability = required_capability
        msg = f"Model '{model_id}' lacks required capability '{required_capability}'."
        if details:
            msg += f" {details}"
        super().__init__(msg)


def validate_llm_capabilities(
    target: Any,
    requires_pdf: bool = False,
    requires_vision: bool = False,
) -> None:
    """Verify that the model supports required modalities (PDF, image/vision).

    Accepts an LLM identifier string, LlmInfo, or LlmFactory instance.
    """
    profile = None
    provider = ""
    model_id = str(target)

    try:
        from genai_tk.core.factories.llm_factory import LlmFactory

        if isinstance(target, str):
            factory = LlmFactory(llm=target)
        else:
            factory = target

        if hasattr(factory, "info") and factory.info is not None:
            profile = factory.info.profile
            provider = factory.info.provider
            model_id = factory.info.id
        elif hasattr(factory, "profile"):
            profile = factory.profile
            provider = getattr(factory, "provider", "")
            model_id = getattr(factory, "id", str(target))
    except Exception as exc:
        logger.debug("Could not inspect models.dev profile for '{}': {}", target, exc)
        return

    if profile is None:
        return

    # OpenRouter handles PDF processing for any model via OCR/PDFText/native engines
    if requires_pdf and provider != "openrouter" and not profile.has_pdf:
        raise ModelCapabilityError(
            model_id=model_id,
            required_capability="pdf",
            details=(
                f"Model '{model_id}' does not declare PDF input capability. "
                f"Declared input modalities: {profile.modalities_input}. "
                "Consider converting documents to Markdown first or selecting a vision/pdf model."
            ),
        )

    if requires_vision and not profile.has_vision:
        raise ModelCapabilityError(
            model_id=model_id,
            required_capability="vision",
            details=(
                f"Model '{model_id}' does not declare image/vision input capability. "
                f"Declared input modalities: {profile.modalities_input}."
            ),
        )


def normalize_pdf_orientation(pdf_bytes: bytes) -> bytes:
    """Detect rotated CAD/schematic PDF pages via text baseline direction and auto-orient upright.

    Technical drawings (e.g. railway schematics exported in portrait with 90-degree vertical text)
    cause severe OCR/VLM misreads unless page rotation metadata is set upright.
    """
    try:
        import io

        import pypdfium2 as pdfium
    except ImportError:
        return pdf_bytes

    try:
        doc = pdfium.PdfDocument(pdf_bytes)
        modified = False
        for page in doc:
            tp = page.get_textpage()
            n_chars = min(tp.count_chars(), 400)
            dx_sum = 0.0
            dy_sum = 0.0
            prev_center: tuple[float, float] | None = None
            for idx in range(n_chars):
                ch = tp.get_text_range(idx, 1)
                if ch.isalnum():
                    box = tp.get_charbox(idx)
                    cx = (box[0] + box[2]) / 2.0
                    cy = (box[1] + box[3]) / 2.0
                    if prev_center is not None:
                        dx = cx - prev_center[0]
                        dy = cy - prev_center[1]
                        if abs(dx) < 30 and abs(dy) < 30:
                            dx_sum += dx
                            dy_sum += dy
                    prev_center = (cx, cy)
                else:
                    prev_center = None

            current_rot = page.get_rotation()
            if abs(dy_sum) > abs(dx_sum) * 2 and abs(dy_sum) > 50:
                delta = 90 if dy_sum > 0 else 270
                new_rot = (current_rot + delta) % 360
                page.set_rotation(new_rot)
                modified = True
                logger.info("Auto-oriented rotated PDF page ({}° -> {}°)", current_rot, new_rot)
            elif dx_sum < -50 and abs(dx_sum) > abs(dy_sum) * 2:
                new_rot = (current_rot + 180) % 360
                page.set_rotation(new_rot)
                modified = True
                logger.info("Auto-oriented upside-down PDF page ({}° -> {}°)", current_rot, new_rot)

        if not modified:
            return pdf_bytes

        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
    except Exception as exc:
        logger.debug("PDF orientation check skipped: {}", exc)
        return pdf_bytes


def _prepare_payload(
    content: Path | bytes | str,
    default_filename: str = "document.pdf",
    default_mime_type: str = "application/pdf",
) -> dict[str, Any]:
    """Normalize file or image content into payload metadata (b64, data_url, url, or file_id)."""
    filename = default_filename
    mime_type = default_mime_type

    if isinstance(content, Path):
        filename = content.name
        guessed, _ = mimetypes.guess_type(str(content))
        if guessed:
            mime_type = guessed
        raw_bytes = content.read_bytes()
        if mime_type == "application/pdf":
            raw_bytes = normalize_pdf_orientation(raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{b64}"
        return {"filename": filename, "mime_type": mime_type, "b64": b64, "data_url": data_url}

    if isinstance(content, bytes):
        if mime_type == "application/pdf":
            content = normalize_pdf_orientation(content)
        b64 = base64.b64encode(content).decode("ascii")
        data_url = f"data:{mime_type};base64,{b64}"
        return {"filename": filename, "mime_type": mime_type, "b64": b64, "data_url": data_url}

    if isinstance(content, str):
        content_str = content.strip()
        if content_str.startswith(("http://", "https://")):
            url_filename = content_str.split("?")[0].rstrip("/").split("/")[-1]
            if url_filename:
                filename = url_filename
            return {"filename": filename, "mime_type": mime_type, "url": content_str}

        if content_str.startswith("data:"):
            # Data URI: data:application/pdf;base64,...
            header, _, b64_part = content_str.partition(",")
            extracted_mime = header.replace("data:", "").partition(";")[0]
            if extracted_mime:
                mime_type = extracted_mime
            return {"filename": filename, "mime_type": mime_type, "b64": b64_part, "data_url": content_str}

        # Check if local path exists
        try:
            path_obj = Path(content_str)
            if path_obj.exists() and path_obj.is_file():
                filename = path_obj.name
                guessed, _ = mimetypes.guess_type(str(path_obj))
                if guessed:
                    mime_type = guessed
                raw_bytes = path_obj.read_bytes()
                if mime_type == "application/pdf":
                    raw_bytes = normalize_pdf_orientation(raw_bytes)
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                data_url = f"data:{mime_type};base64,{b64}"
                return {"filename": filename, "mime_type": mime_type, "b64": b64, "data_url": data_url}
        except (OSError, ValueError):
            pass

        # Check for provider-managed file_id (e.g. file-abc123 or uuid)
        if content_str.startswith("file-") or (len(content_str) == 36 and content_str.count("-") == 4):
            return {"filename": filename, "mime_type": mime_type, "file_id": content_str}

        # Assume raw base64 string
        data_url = f"data:{mime_type};base64,{content_str}"
        return {"filename": filename, "mime_type": mime_type, "b64": content_str, "data_url": data_url}

    raise TypeError(f"Unsupported content type for multimodal input: {type(content).__name__}")


def format_file_content_block(
    file: Path | bytes | str,
    filename: str | None = None,
    mime_type: str = "application/pdf",
    provider: str | None = None,
    chat_model: Any = None,
) -> dict[str, Any]:
    """Format a file (such as a PDF) into a model-compatible content block dictionary.

    Supports OpenAI, OpenRouter, EdenAI, Anthropic, Google, and standard LangChain formats.
    """
    payload = _prepare_payload(file, default_filename=filename or "document.pdf", default_mime_type=mime_type)
    resolved_filename = filename or payload.get("filename") or "document.pdf"
    resolved_mime = payload.get("mime_type") or mime_type

    # Determine provider hints
    prov = (provider or "").lower()
    model_cls_name = chat_model.__class__.__name__ if chat_model is not None else ""

    is_openai_family = (
        prov in ("openai", "openrouter", "edenai", "edenai-eur", "azure")
        or "OpenAI" in model_cls_name
        or not prov  # default fallback
    )
    is_anthropic = prov == "anthropic" or "Anthropic" in model_cls_name
    is_google = prov in ("google", "google-genai", "vertex-ai") or "Google" in model_cls_name

    # 1. EdenAI / OpenAI / OpenRouter format
    if is_openai_family:
        if payload.get("file_id"):
            return {
                "type": "file",
                "file": {
                    "file_id": payload["file_id"],
                },
            }
        if payload.get("url"):
            return {
                "type": "file",
                "file": {
                    "filename": resolved_filename,
                    "file_url": payload["url"],
                },
            }
        return {
            "type": "file",
            "file": {
                "filename": resolved_filename,
                "file_data": payload.get("data_url") or f"data:{resolved_mime};base64,{payload.get('b64', '')}",
            },
        }

    # 2. Anthropic document block format
    if is_anthropic:
        if payload.get("url"):
            return {
                "type": "document",
                "source": {
                    "type": "url",
                    "url": payload["url"],
                },
            }
        return {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": resolved_mime,
                "data": payload.get("b64", ""),
            },
        }

    # 3. Google Gemini media format
    if is_google:
        return {
            "type": "media",
            "mime_type": resolved_mime,
            "data": payload.get("b64", ""),
        }

    # 4. Standard LangChain content block format (fallback)
    if payload.get("url"):
        return {"type": "file", "url": payload["url"], "mime_type": resolved_mime}
    if payload.get("file_id"):
        return {"type": "file", "file_id": payload["file_id"]}
    return {
        "type": "file",
        "base64": payload.get("b64", ""),
        "mime_type": resolved_mime,
    }


def format_image_content_block(
    image: Path | bytes | str,
    detail: str = "auto",
) -> dict[str, Any]:
    """Format an image into a LangChain standard image_url content block."""
    payload = _prepare_payload(image, default_filename="image.jpg", default_mime_type="image/jpeg")
    if payload.get("url"):
        url = payload["url"]
    else:
        url = (
            payload.get("data_url") or f"data:{payload.get('mime_type', 'image/jpeg')};base64,{payload.get('b64', '')}"
        )
    return {
        "type": "image_url",
        "image_url": {
            "url": url,
            "detail": detail,
        },
    }


def create_pdf_message(
    prompt: str,
    pdf: Path | bytes | str,
    filename: str | None = None,
    provider: str | None = None,
    chat_model: Any = None,
) -> HumanMessage:
    """Create a multimodal HumanMessage with a prompt and a PDF document attachment."""
    file_block = format_file_content_block(
        file=pdf,
        filename=filename,
        mime_type="application/pdf",
        provider=provider,
        chat_model=chat_model,
    )
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            file_block,
        ]
    )


def create_multimodal_message(
    prompt: str,
    files: list[Any] | None = None,
    images: list[Any] | None = None,
    provider: str | None = None,
    chat_model: Any = None,
) -> HumanMessage:
    """Create a multimodal HumanMessage with text and optional files and images."""
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

    for f in files or []:
        content.append(format_file_content_block(f, provider=provider, chat_model=chat_model))

    for img in images or []:
        content.append(format_image_content_block(img))

    return HumanMessage(content=content)
