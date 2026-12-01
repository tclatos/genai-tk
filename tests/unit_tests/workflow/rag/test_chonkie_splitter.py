"""Unit tests for ChonkieTextSplitter."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from genai_tk.workflow.rag.chonkie_splitter import ChonkieTextSplitter


class TestChonkieTextSplitterInitialization:
    """Test ChonkieTextSplitter initialization."""

    def test_init_with_chunker_type_markdown(self) -> None:
        """Test initialization with chunker_type='markdown'."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        assert splitter is not None
        assert splitter.chunker_type == "markdown"
        assert splitter.merge_small_chunks is True  # Should be enabled for markdown

    def test_init_with_chunker_type_recursive(self) -> None:
        """Test initialization with chunker_type='recursive'."""
        splitter = ChonkieTextSplitter(chunker_type="recursive", max_tokens=256)
        assert splitter is not None
        assert splitter.max_tokens == 256

    def test_init_raises_on_missing_chunker(self) -> None:
        """Test that initialization fails without chunker or chunker_type."""
        with pytest.raises(ValueError, match="chunker_type must be"):
            ChonkieTextSplitter()

    def test_init_raises_on_both_chunker_and_type(self) -> None:
        """Test that providing both chunker and chunker_type raises error."""
        from chonkie import MarkdownChef

        chef = MarkdownChef()
        with pytest.raises(ValueError, match="Cannot specify both"):
            ChonkieTextSplitter(chunker=chef, chunker_type="markdown")  # ty: ignore[invalid-argument-type]

    def test_init_with_custom_encoding(self) -> None:
        """Test initialization with custom encoding name."""
        splitter = ChonkieTextSplitter(chunker_type="markdown", encoding_name="cl100k_base")
        assert splitter.encoding_name == "cl100k_base"


class TestChonkieTextSplitterSplitText:
    """Test split_text method."""

    def test_split_text_markdown(self) -> None:
        """Test split_text with markdown content."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = "# Title\n\nSome content."
        chunks = splitter.split_text(text)
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        assert all(isinstance(chunk, str) for chunk in chunks)

    def test_split_text_empty(self) -> None:
        """Test split_text with empty content."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        chunks = splitter.split_text("")
        assert isinstance(chunks, list)

    def test_split_text_recursive(self) -> None:
        """Test split_text with recursive chunker."""
        splitter = ChonkieTextSplitter(chunker_type="recursive", max_tokens=100)
        text = "First paragraph with some content.\n\nSecond paragraph with more content."
        chunks = splitter.split_text(text)
        assert isinstance(chunks, list)
        assert len(chunks) > 0


class TestChonkieTextSplitterCreateDocuments:
    """Test create_documents method."""

    def test_create_documents_basic(self) -> None:
        """Test create_documents returns Document objects."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = "# Title\n\nContent here."
        docs = splitter.create_documents([text])

        assert isinstance(docs, list)
        assert len(docs) > 0
        assert all(isinstance(doc, Document) for doc in docs)

    def test_create_documents_has_metadata(self) -> None:
        """Test that created documents have required metadata."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = "# Title\n\nContent here."
        docs = splitter.create_documents([text])

        doc = docs[0]
        assert "start_index" in doc.metadata
        assert "token_count" in doc.metadata
        assert "chunk_type" in doc.metadata
        assert isinstance(doc.metadata["token_count"], int)
        assert doc.metadata["token_count"] > 0

    def test_create_documents_with_base_metadata(self) -> None:
        """Test create_documents merges base metadata."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = "# Title\n\nContent here."
        base_metadata = {"source": "test.md", "file_hash": "abc123"}

        docs = splitter.create_documents([text], metadatas=[base_metadata])

        doc = docs[0]
        assert doc.metadata["source"] == "test.md"
        assert doc.metadata["file_hash"] == "abc123"
        assert "token_count" in doc.metadata
        assert "chunk_type" in doc.metadata

    def test_create_documents_chunk_type_text(self) -> None:
        """Test that chunk_type is correctly identified as text."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = "# Title\n\nThis is regular paragraph text without special formatting."
        docs = splitter.create_documents([text])

        doc = docs[0]
        assert doc.metadata["chunk_type"] in ["text", "mixed"]

    def test_create_documents_multiple_texts(self) -> None:
        """Test create_documents with multiple input texts."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        texts = [
            "# Title 1\n\nContent 1.",
            "# Title 2\n\nContent 2.",
        ]
        metadatas = [
            {"source": "file1.md"},
            {"source": "file2.md"},
        ]

        docs = splitter.create_documents(texts, metadatas=metadatas)

        assert len(docs) >= 2
        # Check that sources are preserved
        sources = [doc.metadata.get("source") for doc in docs]
        assert "file1.md" in sources
        assert "file2.md" in sources

    def test_create_documents_token_count_reasonable(self) -> None:
        """Test that token_count is reasonable for content."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = "Hello world"
        docs = splitter.create_documents([text])

        doc = docs[0]
        # "Hello world" should be 2-3 tokens
        assert doc.metadata["token_count"] >= 2
        assert doc.metadata["token_count"] <= 5


class TestChonkieTextSplitterMerging:
    """Test small chunk merging logic."""

    def test_merge_small_chunks_enabled_markdown(self) -> None:
        """Test that merging is enabled by default for markdown."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        assert splitter.merge_small_chunks is True

    def test_merge_small_chunks_disabled_recursive(self) -> None:
        """Test that merging can be controlled for other chunkers."""
        splitter = ChonkieTextSplitter(chunker_type="recursive", merge_small_chunks=False)
        assert splitter.merge_small_chunks is False

    def test_merge_preserves_content(self) -> None:
        """Test that merging doesn't lose content."""
        splitter = ChonkieTextSplitter(chunker_type="markdown", max_tokens=500, min_tokens=10)
        text = "# Title\n\nSmall\n\nMedium content that is longer\n\nAnother part"
        docs = splitter.create_documents([text])

        # Reconstruct content
        reconstructed = "\n\n".join(doc.page_content for doc in docs)
        assert "Title" in reconstructed


class TestChonkieTextSplitterInferChunkType:
    """Test chunk type inference."""

    def test_infer_chunk_type_code(self) -> None:
        """Test that code blocks are identified."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")

        # Code blocks use backticks
        chunk_type = splitter._infer_chunk_type(type("Chunk", (), {"text": "```python\ncode\n```"})())
        assert chunk_type == "code"

    def test_infer_chunk_type_text(self) -> None:
        """Test that regular text is identified as text."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")

        chunk_type = splitter._infer_chunk_type(type("Chunk", (), {"text": "Regular text content"})())
        assert chunk_type == "text"

    def test_infer_chunk_type_preserves_chonkie_type(self) -> None:
        """Test that chunk_type from chunker is preserved."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")

        # Mock a chunk with chunk_type attribute
        chunk = type("Chunk", (), {"text": "Content", "chunk_type": "table"})()
        chunk_type = splitter._infer_chunk_type(chunk)
        assert chunk_type == "table"


class TestChonkieTextSplitterIntegration:
    """Integration tests."""

    def test_markdown_with_tables_and_code(self) -> None:
        """Test markdown parsing with multiple content types."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        text = """# Main Title

This is an introduction.

| Column 1 | Column 2 |
|----------|----------|
| Data 1   | Data 2   |

```python
def hello():
    return "world"
```

Some final text.
"""
        docs = splitter.create_documents([text])

        assert len(docs) > 0
        # All docs should have required metadata
        for doc in docs:
            assert "token_count" in doc.metadata
            assert "chunk_type" in doc.metadata
            assert "start_index" in doc.metadata

    def test_split_documents_compatibility(self) -> None:
        """Test that split_documents (LangChain API) works."""
        splitter = ChonkieTextSplitter(chunker_type="markdown")
        doc = Document(page_content="# Title\n\nContent here.")

        split_docs = splitter.split_documents([doc])

        assert isinstance(split_docs, list)
        assert len(split_docs) > 0
        assert all(isinstance(d, Document) for d in split_docs)


class TestMarkdownTableSplitting:
    """Test Markdown table splitting and repeated headers."""

    def test_is_markdown_table(self) -> None:
        from genai_tk.workflow.rag.chonkie_splitter import is_markdown_table

        table = "| Col A | Col B |\n| --- | --- |\n| 1 | 2 |"
        assert is_markdown_table(table) is True

        prose = "This is regular text without pipes."
        assert is_markdown_table(prose) is False

    def test_split_markdown_table_repeats_headers(self) -> None:
        from genai_tk.workflow.rag.chonkie_splitter import split_markdown_table

        rows = [f"| Item {i} | Value {i} | Category {i} |" for i in range(1, 41)]
        table_text = "| Item | Value | Category |\n| --- | --- | --- |\n" + "\n".join(rows)

        chunks = split_markdown_table(table_text, max_tokens=100)
        assert len(chunks) > 1

        for chunk in chunks:
            assert "| Item | Value | Category |" in chunk
            assert "| --- | --- | --- |" in chunk

    def test_chonkie_splitter_table_chunking_integration(self) -> None:
        from genai_tk.workflow.rag.chonkie_splitter import ChonkieTextSplitter

        rows = [f"| Country {i} | {1000 + i} | {2000 + i} |" for i in range(1, 60)]
        table_text = "# Economic Statistics\n\n| Country | 2010 | 2011 |\n| --- | --- | --- |\n" + "\n".join(rows)

        splitter = ChonkieTextSplitter(chunker_type="markdown", max_tokens=150, repeat_table_headers=True)
        docs = splitter.create_documents([table_text])

        table_docs = [d for d in docs if d.metadata.get("chunk_type") == "table"]
        assert len(table_docs) >= 2
        for td in table_docs:
            assert "| Country | 2010 | 2011 |" in td.page_content
            assert "| --- | --- | --- |" in td.page_content


class TestHtmlTableSplitting:
    """Test splitting of large retained HTML tables."""

    def _big_html_table(self, n_rows: int = 40) -> str:
        rows = "".join(f"<tr><td>item {i}</td><td>{'lorem ipsum dolor sit amet ' * 5}</td></tr>" for i in range(n_rows))
        return f"<table><tr><th>Item</th><th>Desc</th></tr>{rows}</table>"

    def test_split_markdown_table_handles_html_with_repeated_headers(self) -> None:
        from genai_tk.workflow.rag.chonkie_splitter import split_markdown_table

        chunks = split_markdown_table(self._big_html_table(), max_tokens=200)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.startswith("<table>")
            assert "<th>Item</th>" in chunk

    def test_split_markdown_table_thead_variant(self) -> None:
        from genai_tk.workflow.rag.chonkie_splitter import split_markdown_table

        table = self._big_html_table().replace(
            "<tr><th>Item</th><th>Desc</th></tr>",
            "<thead><tr><th>Item</th><th>Desc</th></tr></thead>",
        )
        chunks = split_markdown_table(table, max_tokens=200)
        assert len(chunks) > 1
        for chunk in chunks:
            assert "<th>Item</th>" in chunk

    def test_chonkie_splitter_html_table_chunking(self) -> None:
        text = f"# Report\n\nIntro.\n\n{self._big_html_table()}\n\nFooter."
        splitter = ChonkieTextSplitter(chunker_type="markdown", max_tokens=300, repeat_table_headers=True)
        docs = splitter.create_documents([text])

        table_docs = [d for d in docs if d.metadata.get("chunk_type") == "table"]
        assert len(table_docs) > 1
        for td in table_docs:
            # The first table chunk may carry preceding intro text merged in
            assert "<table>" in td.page_content
            assert "<th>Item</th>" in td.page_content
        # Surrounding text is preserved as its own chunks
        assert any("Intro." in d.page_content for d in docs)
        assert any("Footer." in d.page_content for d in docs)
