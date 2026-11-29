"""Unit tests for image description caching, VLM parsing, and VLM invocation."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage

from genai_tk.extra.markdownize.image_describer import (
    ImageDescriptionCache,
    _parse_vlm_response,
    adescribe_image_with_vlm,
    aload_cached_image_description,
    asave_cached_image_description,
    describe_image_with_vlm,
    load_cached_image_description,
    save_cached_image_description,
    upscale_small_image,
)


@pytest.mark.unit
def test_image_description_cache_serialization():
    desc = ImageDescriptionCache(
        image_hash="abc12345",
        description="A bar chart comparing revenue in 2023 vs 2024.",
        keywords=["revenue", "bar chart", "financials"],
        model="test-vlm",
    )
    assert desc.image_hash == "abc12345"
    assert "revenue" in desc.keywords
    assert desc.model_dump()["description"] == "A bar chart comparing revenue in 2023 vs 2024."


@pytest.mark.unit
def test_local_file_cache_roundtrip(tmp_path: Path):
    desc = ImageDescriptionCache(
        image_hash="deadbeef",
        description="Diagram of neural network architecture.",
        keywords=["transformer", "attention", "layers"],
        model="glm-5.3-flash",
    )
    save_cached_image_description(desc, images_dir=tmp_path)
    loaded = load_cached_image_description("deadbeef", images_dir=tmp_path)
    assert loaded is not None
    assert loaded.image_hash == "deadbeef"
    assert loaded.description == "Diagram of neural network architecture."
    assert loaded.keywords == ["transformer", "attention", "layers"]

    # Missing hash returns None
    assert load_cached_image_description("nonexistent", images_dir=tmp_path) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_async_file_cache_roundtrip(tmp_path: Path):
    desc = ImageDescriptionCache(
        image_hash="cafe1234",
        description="Line plot of temperature anomaly.",
        keywords=["temperature", "climate", "anomaly"],
        model="glm-5.6-flash",
    )
    await asave_cached_image_description(desc, images_dir=tmp_path)
    loaded = await aload_cached_image_description("cafe1234", images_dir=tmp_path)
    assert loaded is not None
    assert loaded.image_hash == "cafe1234"
    assert loaded.description == "Line plot of temperature anomaly."
    assert loaded.keywords == ["temperature", "climate", "anomaly"]


@pytest.mark.unit
def test_reexported_upscale_small_image():
    import io

    from PIL import Image

    img = Image.new("RGB", (40, 40), color=(10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()

    upscaled = upscale_small_image(raw)
    with Image.open(io.BytesIO(upscaled)) as res:
        assert res.width == 120
        assert res.height == 120


@pytest.mark.unit
def test_parse_vlm_response_standard():
    text = (
        "This is a bar chart showing quarterly sales performance across four regions.\n\n"
        "Keywords: sales, quarterly, regions, performance"
    )
    desc, kws = _parse_vlm_response(text)
    assert desc == "This is a bar chart showing quarterly sales performance across four regions."
    assert kws == ["sales", "quarterly", "regions", "performance"]


@pytest.mark.unit
def test_parse_vlm_response_markdown_and_bullets():
    text = (
        "A schematic wiring diagram of the interlocking signaling relay system.\n\n"
        "**Keywords:**\n"
        "- relay\n"
        "- interlocking\n"
        "- schematic\n"
        "- signaling"
    )
    desc, kws = _parse_vlm_response(text)
    assert "schematic wiring diagram" in desc
    assert "relay" in kws
    assert "interlocking" in kws
    assert "signaling" in kws


@pytest.mark.unit
def test_parse_vlm_response_json():
    json_text = '{"description": "A high-speed train on a track.", "keywords": ["train", "railway", "transit"]}'
    desc, kws = _parse_vlm_response(json_text)
    assert desc == "A high-speed train on a track."
    assert kws == ["train", "railway", "transit"]


@pytest.mark.unit
def test_describe_image_with_vlm_skips_undersized_image(tmp_path: Path):
    small_file = tmp_path / "tiny.png"
    small_file.write_bytes(b"small")

    result = describe_image_with_vlm(small_file, min_size_bytes=100)
    assert result is None


@pytest.mark.unit
def test_describe_image_with_vlm_success(tmp_path: Path):
    img_file = tmp_path / "plot.png"
    # Create valid image bytes >= 100 bytes
    import io

    from PIL import Image

    img = Image.new("RGB", (100, 100), color=(50, 100, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()
    img_file.write_bytes(img_bytes)

    fake_resp = AIMessage(content="A diagram of train route topology.\n\nKeywords: train, route, topology, network")

    with patch("genai_tk.core.factories.llm_factory.LlmFactory.get") as mock_get:
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = fake_resp
        mock_get.return_value = mock_llm

        res = describe_image_with_vlm(
            image_path=img_file,
            doc_title="Network Guide",
            section_title="Route Overview",
            vlm_model="fake",
            min_size_bytes=50,
            images_dir=tmp_path,
        )

        assert res is not None
        assert "diagram of train route topology" in res.description
        assert "train" in res.keywords
        assert "network" in res.keywords

        # Test cached call reuses the cached file
        cached_res = describe_image_with_vlm(
            image_path=img_file,
            vlm_model="fake",
            min_size_bytes=50,
            images_dir=tmp_path,
        )
        assert cached_res is not None
        assert cached_res.image_hash == res.image_hash
        # LLM should only have been invoked once
        mock_llm.invoke.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_adescribe_image_with_vlm_success(tmp_path: Path):
    img_file = tmp_path / "diagram.png"
    import io

    from PIL import Image

    img = Image.new("RGB", (80, 80), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_file.write_bytes(buf.getvalue())

    fake_resp = AIMessage(content="Flowchart of authentication lifecycle.\n\nKeywords: auth, token, session")

    with patch("genai_tk.core.factories.llm_factory.LlmFactory.get") as mock_get:
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(return_value=fake_resp)
        mock_get.return_value = mock_llm

        res = await adescribe_image_with_vlm(
            image_path=img_file,
            vlm_model="fake",
            min_size_bytes=50,
            images_dir=tmp_path,
        )

        assert res is not None
        assert "authentication lifecycle" in res.description
        assert "auth" in res.keywords
        assert "token" in res.keywords
