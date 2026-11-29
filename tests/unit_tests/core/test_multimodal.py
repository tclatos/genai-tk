"""Unit tests for generic multimodal / PDF processing in llm_factory."""

import base64
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage

from genai_tk.core.factories.llm_factory import (
    LlmFactory,
    ModelCapabilityError,
    create_multimodal_message,
    create_pdf_message,
    format_file_content_block,
    format_image_content_block,
    validate_llm_capabilities,
)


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
    assert msg.content[1]["type"] == "file"
    assert msg.content[1]["file"]["filename"] == "my_doc.pdf"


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
    assert msg.content[0]["type"] == "text"
    assert msg.content[1]["type"] == "file"
    assert msg.content[2]["type"] == "image_url"


def test_llm_factory_multimodal_methods(fake_llm_id: str) -> None:
    factory = LlmFactory(llm=fake_llm_id)

    raw_pdf = b"%PDF-1.4 dummy"
    msg = factory.create_pdf_message(prompt="Summarize", pdf=raw_pdf, filename="contract.pdf")
    assert isinstance(msg, HumanMessage)
    assert msg.content[0]["text"] == "Summarize"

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
