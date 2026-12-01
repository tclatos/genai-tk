"""Generic multimodal input processing and message construction for LLMs.

Supports constructing multimodal LangChain messages containing PDF documents,
images, and files tailored for OpenRouter, EdenAI, OpenAI, Anthropic, Google,
and LangChain standard formats, as well as verifying model capabilities.
"""

from __future__ import annotations

import base64
import mimetypes
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from genai_tk.core.factories.llm_factory import LlmFactory

try:
    from genai_tk.extra.structured.exceptions import StructuredOutputError
except ImportError:

    class StructuredOutputError(Exception):  # type: ignore[no-redef]
        """Base exception for structured output errors."""


class ModelCapabilityError(StructuredOutputError):  # ty: ignore[unsupported-base]
    """Selected model lacks required capability (e.g. PDF/vision/structured output)."""

    def __init__(self, model_id: str, required_capability: str, details: str = "") -> None:
        self.model_id = model_id
        self.required_capability = required_capability
        msg = f"Model '{model_id}' lacks required capability '{required_capability}'."
        if details:
            msg += f" {details}"
        super().__init__(msg)


# ---------------------------------------------------------------------------
# Multimodal Domain Models (Pydantic v2)
# ---------------------------------------------------------------------------


class ContentPayload(BaseModel):
    """Normalized metadata and raw/encoded representation of multimodal content."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    filename: str = Field(..., description="File name including extension")
    mime_type: str = Field(..., description="MIME type of the media")
    b64: str | None = Field(default=None, description="Base64-encoded file payload")
    data_url: str | None = Field(default=None, description="RFC 2397 Data URI")
    url: str | None = Field(default=None, description="Remote HTTP/HTTPS URL")
    file_id: str | None = Field(default=None, description="Provider-managed file identifier")

    @field_validator("mime_type")
    @classmethod
    def _normalize_mime(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("filename")
    @classmethod
    def _normalize_filename(cls, v: str) -> str:
        return v.strip() or "document.pdf"


class OpenAIFileRef(BaseModel):
    """File reference payload within an OpenAI / OpenRouter / EdenAI file content block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_id: str | None = Field(default=None, description="Provider-managed file ID")
    filename: str | None = Field(default=None, description="Filename of the file")
    file_url: str | None = Field(default=None, description="Remote URL of the file")
    file_data: str | None = Field(default=None, description="Data URI of the file content")


class OpenAIFileBlock(BaseModel):
    """File content block formatted for OpenAI / OpenRouter / EdenAI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["file"] = "file"
    file: OpenAIFileRef


class AnthropicSource(BaseModel):
    """Source payload for an Anthropic document block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["base64", "url"]
    media_type: str | None = None
    data: str | None = None
    url: str | None = None


class AnthropicDocumentBlock(BaseModel):
    """Document content block formatted for Anthropic Claude."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["document"] = "document"
    source: AnthropicSource


class GoogleMediaBlock(BaseModel):
    """Media content block formatted for Google Gemini."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["media"] = "media"
    mime_type: str
    data: str


class LangChainFileBlock(BaseModel):
    """Standard fallback file content block for LangChain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["file"] = "file"
    url: str | None = None
    file_id: str | None = None
    base64: str | None = None
    mime_type: str | None = None


class ImageUrlRef(BaseModel):
    """Image URL payload for standard image_url content block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    detail: str = "auto"


class ImageContentBlock(BaseModel):
    """Image content block formatted for LangChain / OpenAI vision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["image_url"] = "image_url"
    image_url: ImageUrlRef


class TextContentBlock(BaseModel):
    """Text content block for LangChain messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["text"] = "text"
    text: str


MultimodalBlock: TypeAlias = (
    OpenAIFileBlock
    | AnthropicDocumentBlock
    | GoogleMediaBlock
    | LangChainFileBlock
    | ImageContentBlock
    | TextContentBlock
)

ContentBlockDict: TypeAlias = dict[str, object]
ContentSource: TypeAlias = Path | bytes | str | ContentPayload
LlmCapabilityTarget: TypeAlias = str | object


def validate_llm_capabilities(
    target: LlmCapabilityTarget,
    requires_pdf: bool = False,
    requires_vision: bool = False,
) -> None:
    """Verify that the model supports required modalities (PDF, image/vision).

    Accepts an LLM identifier string, LlmInfo, or LlmFactory instance.
    """
    # The models.dev profile shape is external metadata; attribute access is
    # duck-typed and guarded, so ``profile`` is intentionally ``Any``.
    profile: Any = None
    provider: str = ""
    model_id: str = str(target)

    try:
        from genai_tk.core.factories.llm_factory import LlmFactory

        factory: LlmFactory | object
        if isinstance(target, str):
            factory = LlmFactory(llm=target)
        else:
            factory = target

        info: Any = getattr(factory, "info", None)
        if info is not None:
            profile = info.profile
            provider = info.provider
            model_id = info.id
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
    if requires_pdf and provider != "openrouter" and not profile.has_pdf:  # ty: ignore[missing-attribute]
        raise ModelCapabilityError(
            model_id=model_id,
            required_capability="pdf",
            details=(
                f"Model '{model_id}' does not declare PDF input capability. "
                f"Declared input modalities: {profile.modalities_input}. "  # ty: ignore[missing-attribute]
                "Consider converting documents to Markdown first or selecting a vision/pdf model."
            ),
        )

    if requires_vision and not profile.has_vision:  # ty: ignore[missing-attribute]
        raise ModelCapabilityError(
            model_id=model_id,
            required_capability="vision",
            details=(
                f"Model '{model_id}' does not declare image/vision input capability. "
                f"Declared input modalities: {profile.modalities_input}."  # ty: ignore[missing-attribute]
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


# ---------------------------------------------------------------------------
# Image Upscaling and Enhancement
# ---------------------------------------------------------------------------

DEFAULT_UPSCALE_MAX_DIMENSION: int = 2000
DEFAULT_UPSCALE_FACTOR: int = 3


def upscale_small_image(
    image: ContentSource,
    upscale_factor: int = DEFAULT_UPSCALE_FACTOR,
    max_dimension: int = DEFAULT_UPSCALE_MAX_DIMENSION,
    mime_type: str | None = None,
) -> bytes:
    """Return image bytes, Lanczos-upscaled when dimensions are below max_dimension.

    Chart data labels, technical diagrams, and small crops are often illegible to VLMs
    at native resolution; high-quality Lanczos upscaling restores label and axis readability.

    Accepts a Path, raw bytes, data URL, base64 string, or ContentPayload.
    If the image is already large (max(width, height) >= max_dimension), returns raw bytes.
    Preserves aspect ratio, color profiles, and transparent alpha channels.
    Falls back gracefully to raw bytes if Pillow is missing or data cannot be decoded as an image.
    """
    raw_bytes: bytes = b""
    detected_mime: str | None = mime_type

    if isinstance(image, Path):
        try:
            raw_bytes = image.read_bytes()
            guessed, _ = mimetypes.guess_type(str(image))
            if guessed:
                detected_mime = guessed
        except Exception as exc:
            logger.debug("Failed to read image path {}: {}", image, exc)
            return b""
    elif isinstance(image, bytes):
        raw_bytes = image
    elif isinstance(image, ContentPayload):
        if image.b64:
            try:
                raw_bytes = base64.b64decode(image.b64)
            except Exception:
                pass
        elif image.data_url and "," in image.data_url:
            try:
                raw_bytes = base64.b64decode(image.data_url.split(",", 1)[1])
            except Exception:
                pass
        detected_mime = image.mime_type
    elif isinstance(image, str):
        content_str = image.strip()
        if content_str.startswith("data:"):
            header, _, b64_part = content_str.partition(",")
            extracted_mime = header.replace("data:", "").partition(";")[0]
            if extracted_mime:
                detected_mime = extracted_mime
            try:
                raw_bytes = base64.b64decode(b64_part)
            except Exception:
                return b""
        else:
            try:
                p = Path(content_str)
                if p.exists() and p.is_file():
                    raw_bytes = p.read_bytes()
                    guessed, _ = mimetypes.guess_type(str(p))
                    if guessed:
                        detected_mime = guessed
                else:
                    raw_bytes = base64.b64decode(content_str)
            except Exception:
                try:
                    raw_bytes = base64.b64decode(content_str)
                except Exception:
                    return b""
    else:
        return b""

    if not raw_bytes:
        return raw_bytes

    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            orig_w, orig_h = img.size
            if max(orig_w, orig_h) >= max_dimension or orig_w <= 0 or orig_h <= 0:
                return raw_bytes

            # Compute target dimensions capped at max_dimension
            target_w = orig_w * upscale_factor
            target_h = orig_h * upscale_factor
            if max(target_w, target_h) > max_dimension:
                scale = max_dimension / max(target_w, target_h)
                target_w = max(1, int(target_w * scale))
                target_h = max(1, int(target_h * scale))

            resampling = Image.Resampling.LANCZOS
            resized = img.resize((target_w, target_h), resampling)

            fmt = ""
            if detected_mime and detected_mime.startswith("image/"):
                sub = detected_mime.split("/")[-1].upper()
                fmt = "JPEG" if sub in ("JPEG", "JPG") else sub
            if not fmt:
                fmt = (img.format or "PNG").upper()

            buf = io.BytesIO()
            if fmt in ("JPEG", "JPG"):
                if resized.mode in ("RGBA", "LA") or (resized.mode == "P" and "transparency" in resized.info):
                    bg = Image.new("RGB", resized.size, (255, 255, 255))
                    alpha_mask = resized.convert("RGBA").split()[-1]
                    bg.paste(resized.convert("RGB"), mask=alpha_mask)
                    bg.save(buf, format="JPEG", quality=95)
                else:
                    resized.convert("RGB").save(buf, format="JPEG", quality=95)
            elif fmt == "PNG":
                resized.save(buf, format="PNG", optimize=True)
            elif fmt == "WEBP":
                resized.save(buf, format="WEBP", quality=95)
            else:
                resized.save(buf, format=fmt if fmt in ("GIF", "BMP", "TIFF") else "PNG")

            return buf.getvalue()
    except Exception as exc:
        logger.debug("Image upscale skipped: {}", exc)
        return raw_bytes


def _prepare_payload(
    content: ContentSource,
    default_filename: str = "document.pdf",
    default_mime_type: str = "application/pdf",
    upscale_images: bool = True,
) -> ContentPayload:
    """Normalize file or image content into payload metadata (b64, data_url, url, or file_id)."""
    if isinstance(content, ContentPayload):
        return content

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
        elif mime_type.startswith("image/") and upscale_images:
            raw_bytes = upscale_small_image(raw_bytes, mime_type=mime_type)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{b64}"
        return ContentPayload(filename=filename, mime_type=mime_type, b64=b64, data_url=data_url)

    if isinstance(content, bytes):
        if mime_type == "application/pdf":
            content = normalize_pdf_orientation(content)
        elif mime_type.startswith("image/") and upscale_images:
            content = upscale_small_image(content, mime_type=mime_type)
        b64 = base64.b64encode(content).decode("ascii")
        data_url = f"data:{mime_type};base64,{b64}"
        return ContentPayload(filename=filename, mime_type=mime_type, b64=b64, data_url=data_url)

    if isinstance(content, str):
        content_str = content.strip()
        if content_str.startswith(("http://", "https://")):
            url_filename = content_str.split("?")[0].rstrip("/").split("/")[-1]
            if url_filename:
                filename = url_filename
            return ContentPayload(filename=filename, mime_type=mime_type, url=content_str)

        if content_str.startswith("data:"):
            # Data URI: data:application/pdf;base64,...
            header, _, b64_part = content_str.partition(",")
            extracted_mime = header.replace("data:", "").partition(";")[0]
            if extracted_mime:
                mime_type = extracted_mime
            if mime_type.startswith("image/") and upscale_images:
                try:
                    decoded = base64.b64decode(b64_part)
                    upscaled = upscale_small_image(decoded, mime_type=mime_type)
                    if upscaled != decoded:
                        b64_part = base64.b64encode(upscaled).decode("ascii")
                        content_str = f"data:{mime_type};base64,{b64_part}"
                except Exception:
                    pass
            return ContentPayload(filename=filename, mime_type=mime_type, b64=b64_part, data_url=content_str)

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
                elif mime_type.startswith("image/") and upscale_images:
                    raw_bytes = upscale_small_image(raw_bytes, mime_type=mime_type)
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                data_url = f"data:{mime_type};base64,{b64}"
                return ContentPayload(filename=filename, mime_type=mime_type, b64=b64, data_url=data_url)
        except (OSError, ValueError):
            pass

        # Check for provider-managed file_id (e.g. file-abc123 or uuid)
        if content_str.startswith("file-") or (len(content_str) == 36 and content_str.count("-") == 4):
            return ContentPayload(filename=filename, mime_type=mime_type, file_id=content_str)

        # Assume raw base64 string
        if mime_type.startswith("image/") and upscale_images:
            try:
                decoded = base64.b64decode(content_str)
                upscaled = upscale_small_image(decoded, mime_type=mime_type)
                if upscaled != decoded:
                    content_str = base64.b64encode(upscaled).decode("ascii")
            except Exception:
                pass
        data_url = f"data:{mime_type};base64,{content_str}"
        return ContentPayload(filename=filename, mime_type=mime_type, b64=content_str, data_url=data_url)

    raise TypeError(f"Unsupported content type for multimodal input: {type(content).__name__}")


def format_file_content_block(
    file: ContentSource,
    filename: str | None = None,
    mime_type: str = "application/pdf",
    provider: str | None = None,
    chat_model: BaseChatModel | object | None = None,
) -> dict[str, Any]:
    """Format a file (such as a PDF) into a model-compatible content block dictionary.

    Supports OpenAI, OpenRouter, EdenAI, Anthropic, Google, and standard LangChain formats.
    """
    payload = _prepare_payload(file, default_filename=filename or "document.pdf", default_mime_type=mime_type)
    resolved_filename = filename or payload.filename or "document.pdf"
    resolved_mime = payload.mime_type or mime_type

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
        if payload.file_id:
            block = OpenAIFileBlock(file=OpenAIFileRef(file_id=payload.file_id))
            return block.model_dump(exclude_none=True)
        if payload.url:
            block = OpenAIFileBlock(file=OpenAIFileRef(filename=resolved_filename, file_url=payload.url))
            return block.model_dump(exclude_none=True)
        file_data = payload.data_url or f"data:{resolved_mime};base64,{payload.b64 or ''}"
        block = OpenAIFileBlock(file=OpenAIFileRef(filename=resolved_filename, file_data=file_data))
        return block.model_dump(exclude_none=True)

    # 2. Anthropic document block format
    if is_anthropic:
        if payload.url:
            ant_block = AnthropicDocumentBlock(source=AnthropicSource(type="url", url=payload.url))
            return ant_block.model_dump(exclude_none=True)
        ant_block = AnthropicDocumentBlock(
            source=AnthropicSource(type="base64", media_type=resolved_mime, data=payload.b64 or "")
        )
        return ant_block.model_dump(exclude_none=True)

    # 3. Google Gemini media format
    if is_google:
        goo_block = GoogleMediaBlock(mime_type=resolved_mime, data=payload.b64 or "")
        return goo_block.model_dump(exclude_none=True)

    # 4. Standard LangChain content block format (fallback)
    if payload.url:
        lc_block = LangChainFileBlock(url=payload.url, mime_type=resolved_mime)
        return lc_block.model_dump(exclude_none=True)
    if payload.file_id:
        lc_block = LangChainFileBlock(file_id=payload.file_id)
        return lc_block.model_dump(exclude_none=True)
    lc_block = LangChainFileBlock(base64=payload.b64 or "", mime_type=resolved_mime)
    return lc_block.model_dump(exclude_none=True)


def format_image_content_block(
    image: ContentSource,
    detail: str = "auto",
    upscale: bool = True,
) -> dict[str, Any]:
    """Format an image into a LangChain standard image_url content block.

    Automatically upscales small images with Lanczos filtering by default.
    """
    payload = _prepare_payload(
        image,
        default_filename="image.jpg",
        default_mime_type="image/jpeg",
        upscale_images=upscale,
    )
    if payload.url:
        url = payload.url
    else:
        url = payload.data_url or f"data:{payload.mime_type or 'image/jpeg'};base64,{payload.b64 or ''}"
    block = ImageContentBlock(image_url=ImageUrlRef(url=url, detail=detail))
    return block.model_dump(exclude_none=True)


def create_image_message(
    prompt: str,
    image: ContentSource,
    detail: str = "auto",
    upscale: bool = True,
) -> HumanMessage:
    """Create a multimodal HumanMessage with a prompt and an image attachment."""
    img_block = format_image_content_block(image, detail=detail, upscale=upscale)
    return HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            img_block,
        ]
    )


def create_image_prompt_messages(
    prompt: str,
    image: ContentSource,
    system_prompt: str | None = None,
    detail: str = "auto",
    upscale: bool = True,
) -> list[BaseMessage]:
    """Create a list of messages containing an optional SystemMessage and an image HumanMessage."""
    messages: list[BaseMessage] = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(create_image_message(prompt=prompt, image=image, detail=detail, upscale=upscale))
    return messages


def create_pdf_message(
    prompt: str,
    pdf: ContentSource,
    filename: str | None = None,
    provider: str | None = None,
    chat_model: BaseChatModel | object | None = None,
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
    files: Sequence[ContentSource] | None = None,
    images: Sequence[ContentSource] | None = None,
    provider: str | None = None,
    chat_model: BaseChatModel | object | None = None,
    upscale_images: bool = True,
) -> HumanMessage:
    """Create a multimodal HumanMessage with text and optional files and images."""
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

    for f in files or []:
        content.append(format_file_content_block(f, provider=provider, chat_model=chat_model))

    for img in images or []:
        content.append(format_image_content_block(img, upscale=upscale_images))

    return HumanMessage(content=cast("Any", content))
