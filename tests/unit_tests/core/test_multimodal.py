"""Unit tests for generic multimodal / PDF processing in llm_factory."""

import base64
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from genai_tk.core.factories.llm_factory import (
    LlmFactory,
    ModelCapabilityError,
    create_image_message,
    create_image_prompt_messages,
    create_multimodal_message,
    create_pdf_message,
    format_file_content_block,
    format_image_content_block,
    upscale_small_image,
    validate_llm_capabilities,
)


def _block(value: Any) -> dict[str, Any]:
    """Return a message-content element typed as a block dict (helpers build dicts)."""
    return cast("dict[str, Any]", value)



def test_format_file_content_block_with_bytes() -> None:
    raw_data = b"%PDF-1.4 dummy content"
    block = format_file_content_block(raw_data, filename="sample.pdf", provider="openrouter")

    assert block["type"] == "file"
    assert "file" in block
    assert block["file"]["filename"] == "sample.pdf"
    assert block["file"]["file_data"].startswith("data:application/pdf;base64,")
    expected_b64 = base64.b64encode(raw_data).decode("ascii")
    assert expected_b64 in block["file"]["file_data"]


def test_format_file_content_block_with_path(tmp_path: Path) -> None:
    pdf_file = tmp_path / "test_doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 test")

    block = format_file_content_block(pdf_file, provider="openai")
    assert block["type"] == "file"
    assert block["file"]["filename"] == "test_doc.pdf"
    assert block["file"]["file_data"].startswith("data:application/pdf;base64,")


def test_format_file_content_block_with_url() -> None:
    url = "https://example.com/reports/financial.pdf"
    block = format_file_content_block(url, provider="openrouter")

    assert block["type"] == "file"
    assert block["file"]["filename"] == "financial.pdf"
    assert block["file"]["file_url"] == url


def test_format_file_content_block_with_edenai_file_id() -> None:
    file_id = "550e8400-e29b-41d4-a716-446655440000"
    block = format_file_content_block(file_id, provider="edenai")

    assert block["type"] == "file"
    assert block["file"]["file_id"] == file_id


def test_format_file_content_block_anthropic() -> None:
    raw_data = b"%PDF-1.4 dummy"
    block = format_file_content_block(raw_data, provider="anthropic")

    assert block["type"] == "document"
    assert block["source"]["type"] == "base64"
    assert block["source"]["media_type"] == "application/pdf"
    assert block["source"]["data"] == base64.b64encode(raw_data).decode("ascii")


def test_format_file_content_block_google() -> None:
    raw_data = b"%PDF-1.4 dummy"
    block = format_file_content_block(raw_data, provider="google")

    assert block["type"] == "media"
    assert block["mime_type"] == "application/pdf"
    assert block["data"] == base64.b64encode(raw_data).decode("ascii")


def test_format_image_content_block() -> None:
    img_data = b"\x89PNG\r\n\x1a\nfakeimage"
    block = format_image_content_block(img_data)

    assert block["type"] == "image_url"
    assert block["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_create_pdf_message() -> None:
    raw_data = b"%PDF-1.4 dummy"
    msg = create_pdf_message(prompt="Extract data", pdf=raw_data, filename="my_doc.pdf", provider="openrouter")

    assert isinstance(msg, HumanMessage)
    assert isinstance(msg.content, list)
    assert len(msg.content) == 2
    assert msg.content[0] == {"type": "text", "text": "Extract data"}
    assert _block(msg.content[1])["type"] == "file"
    assert _block(msg.content[1])["file"]["filename"] == "my_doc.pdf"


def test_create_multimodal_message_mixed() -> None:
    raw_pdf = b"%PDF-1.4 pdf"
    raw_img = b"img bytes"

    msg = create_multimodal_message(
        prompt="Analyze these",
        files=[raw_pdf],
        images=[raw_img],
        provider="openrouter",
    )

    assert isinstance(msg, HumanMessage)
    assert len(msg.content) == 3
    assert _block(msg.content[0])["type"] == "text"
    assert _block(msg.content[1])["type"] == "file"
    assert _block(msg.content[2])["type"] == "image_url"


def test_llm_factory_multimodal_methods(fake_llm_id: str) -> None:
    factory = LlmFactory(llm=fake_llm_id)

    raw_pdf = b"%PDF-1.4 dummy"
    msg = factory.create_pdf_message(prompt="Summarize", pdf=raw_pdf, filename="contract.pdf")
    assert isinstance(msg, HumanMessage)
    assert _block(msg.content[0])["text"] == "Summarize"

    block = factory.format_file_block(raw_pdf, filename="doc.pdf")
    assert block["type"] == "file"


def test_openrouter_supports_pdf_on_all_models() -> None:
    # OpenRouter handles PDFs via its OCR/PDFText engines for any model
    factory = LlmFactory(llm="gpt_oss120@openrouter")
    assert factory.supports_pdf is True
    # Should not raise
    factory.validate_capabilities(requires_pdf=True)
    validate_llm_capabilities("gpt_oss120@openrouter", requires_pdf=True)


def test_validate_capabilities_rejects_non_pdf_model() -> None:
    factory = LlmFactory(llm="gpt-3.5-turbo@openai")
    with pytest.raises(ModelCapabilityError) as exc_info:
        factory.validate_capabilities(requires_pdf=True)
    assert "lacks required capability 'pdf'" in str(exc_info.value)


def _create_test_image_bytes(width: int, height: int, format: str = "PNG", mode: str = "RGB") -> bytes:
    import io

    from PIL import Image

    img = Image.new(mode, (width, height), color=(200, 100, 50) if mode == "RGB" else (200, 100, 50, 128))
    buf = io.BytesIO()
    img.save(buf, format=format)
    return buf.getvalue()


def test_upscale_small_image_upscales_small_png() -> None:
    import io

    from PIL import Image

    small_bytes = _create_test_image_bytes(50, 40, format="PNG")
    upscaled = upscale_small_image(small_bytes)

    with Image.open(io.BytesIO(upscaled)) as img:
        assert img.width == 150
        assert img.height == 120
        assert img.format == "PNG"


def test_upscale_small_image_leaves_large_image_untouched() -> None:
    large_bytes = _create_test_image_bytes(2100, 1500, format="JPEG")
    res = upscale_small_image(large_bytes)
    assert res == large_bytes


def test_upscale_small_image_handles_rgba_to_jpeg_without_error() -> None:
    import io

    from PIL import Image

    rgba_bytes = _create_test_image_bytes(60, 60, format="PNG", mode="RGBA")
    # Upscaling with JPEG mime type converts transparency cleanly onto white background
    upscaled_jpeg = upscale_small_image(rgba_bytes, mime_type="image/jpeg")
    with Image.open(io.BytesIO(upscaled_jpeg)) as img:
        assert img.width == 180
        assert img.height == 180
        assert img.format == "JPEG"


def test_upscale_small_image_from_path(tmp_path: Path) -> None:
    import io

    from PIL import Image

    img_path = tmp_path / "chart.png"
    img_path.write_bytes(_create_test_image_bytes(80, 60, format="PNG"))

    upscaled = upscale_small_image(img_path)
    with Image.open(io.BytesIO(upscaled)) as img:
        assert img.width == 240
        assert img.height == 180


def test_format_image_content_block_systematically_upscales_small_image() -> None:
    small_png = _create_test_image_bytes(40, 30, format="PNG")
    block = format_image_content_block(small_png)

    assert block["type"] == "image_url"
    url = str(block["image_url"]["url"])
    assert url.startswith("data:image/jpeg;base64,")
    # Decode base64 to check that upscaling took place
    b64_data = url.split(",", 1)[1]
    decoded = base64.b64decode(b64_data)

    import io

    from PIL import Image

    with Image.open(io.BytesIO(decoded)) as img:
        assert img.width == 120
        assert img.height == 90


def test_create_image_message() -> None:
    small_png = _create_test_image_bytes(50, 50, format="PNG")
    msg = create_image_message(prompt="Inspect this chart", image=small_png, detail="high")

    assert isinstance(msg, HumanMessage)
    assert len(msg.content) == 2
    assert msg.content[0] == {"type": "text", "text": "Inspect this chart"}
    assert _block(msg.content[1])["type"] == "image_url"
    assert _block(msg.content[1])["image_url"]["detail"] == "high"


def test_create_image_prompt_messages() -> None:
    small_png = _create_test_image_bytes(50, 50, format="PNG")
    messages = create_image_prompt_messages(
        prompt="Describe image",
        image=small_png,
        system_prompt="You are a vision assistant.",
    )

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "You are a vision assistant."
    assert isinstance(messages[1], HumanMessage)
    assert _block(messages[1].content[0])["text"] == "Describe image"


def test_llm_factory_image_methods(fake_llm_id: str) -> None:
    factory = LlmFactory(llm=fake_llm_id)
    small_png = _create_test_image_bytes(60, 40, format="PNG")

    img_msg = factory.create_image_message("Check image", image=small_png)
    assert isinstance(img_msg, HumanMessage)

    prompt_msgs = factory.create_image_prompt_messages("Check image", image=small_png, system_prompt="Sys")
    assert len(prompt_msgs) == 2
    assert isinstance(prompt_msgs[0], SystemMessage)

    block = factory.format_image_block(small_png)
    assert block["type"] == "image_url"
