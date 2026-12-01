"""Generic LangChain TextSplitter adapter for Chonkie chunkers.

This module provides a bridge between Chonkie chunkers and LangChain's TextSplitter interface,
allowing Chonkie's intelligent document parsing (markdown, tables, code blocks) to be used
in LangChain RAG pipelines.

The ChonkieTextSplitter wraps any Chonkie BaseChunker and produces LangChain Document objects
with rich metadata:
- start_index: Character offset in the original document
- token_count: Token count (uses tiktoken o200k_base encoding by default)
- chunk_type: "text", "table", "code", or "mixed" (for merged chunks)

Forward-merge logic (enabled by default for markdown) merges small chunks with the next
substantial chunk to keep headers and introductory text with their content.
"""

from __future__ import annotations

import re
import warnings
from types import SimpleNamespace
from typing import Any, cast

from chonkie import BaseChunker, MarkdownChef, RecursiveChunker, TableChunker
from langchain_core.documents import Document
from langchain_text_splitters import TextSplitter

from genai_tk.extra.markdownize.table_processor import find_html_table_spans
from genai_tk.utils.tokens import count_tokens as _count_tokens
from genai_tk.utils.tokens import get_tiktoken_encoding as _get_tiktoken_encoding

# Suppress expected chonkie warning about falling back to tiktoken for o200k_base
warnings.filterwarnings(
    "ignore",
    message="Could not load tokenizer with 'tokenizers'",
    category=UserWarning,
    module="chonkie.tokenizer",
)


def is_markdown_table(text: str) -> bool:
    """Check if a text block contains or is a Markdown pipe table."""
    stripped = text.strip()
    if "|" not in stripped:
        return False
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    for line in lines[:5]:
        if "-|-" in line or "|---" in line or line.startswith(("|:-", "| -")):
            return True
    return False


def _find_html_header_row(table_text: str) -> str | None:
    """Extract the header row of an HTML table as a `<tr>...</tr>` string.

    Args:
        table_text: Full HTML table text (Markdown tables yield None).

    Returns:
        The first `<tr>` containing `<th>` cells (preferring `<thead>`), or None.
    """
    thead_match = re.search(r"<thead\b[^>]*>(.*?)</thead>", table_text, re.DOTALL | re.IGNORECASE)
    scope = thead_match.group(1) if thead_match else table_text
    row_match = re.search(r"<tr\b[^>]*>.*?</tr>", scope, re.DOTALL | re.IGNORECASE)
    if row_match is None:
        return None
    row = row_match.group(0)
    return row if re.search(r"<th[\s>]", row, re.IGNORECASE) else None


def _ensure_html_header_row(table_html: str, header_row: str) -> str:
    """Prepend a header row to an HTML sub-table that lacks one."""
    if re.search(r"<th[\s>]", table_html, re.IGNORECASE):
        return table_html
    open_match = re.search(r"<table\b[^>]*>", table_html, re.IGNORECASE)
    if open_match is None:
        return table_html
    pos = open_match.end()
    return table_html[:pos] + "<thead>" + header_row + "</thead>" + table_html[pos:]


def split_markdown_table(
    table_text: str,
    *,
    max_tokens: int = 512,
    encoding_name: str = "o200k_base",
) -> list[str]:
    """Split a Markdown or HTML table into multiple sub-tables using Chonkie's TableChunker.

    Repeats table header rows on every continuation chunk to preserve column context.

    Args:
        table_text: Full Markdown or HTML table text.
        max_tokens: Maximum target token count per sub-table chunk.
        encoding_name: Tiktoken encoding name (default: "o200k_base").

    Returns:
        List of valid Markdown/HTML table chunks, each starting with the table header.
    """
    if not table_text or not table_text.strip():
        return []
    tokenizer = _get_tiktoken_encoding(encoding_name)
    chunker = TableChunker(tokenizer=cast("Any", tokenizer), chunk_size=max_tokens)
    chunks = chunker.chunk(table_text)
    chunk_texts = [c.text for c in chunks if c.text and c.text.strip()]
    header_row = _find_html_header_row(table_text)
    if header_row is not None:
        chunk_texts = [_ensure_html_header_row(c, header_row) for c in chunk_texts]
    return chunk_texts


class ChonkieTextSplitter(TextSplitter):
    """LangChain TextSplitter wrapping a Chonkie chunker.

    Produces Document objects with metadata:
    - start_index: Character offset in source
    - token_count: Token count using specified encoding
    - chunk_type: "text", "table", "code", or "mixed"

    Supports forward-merge logic (enabled by default for markdown) to keep
    small chunks with substantial content that follows.

    Example:
        ```python
        # Markdown chunker with forward-merge
        splitter = ChonkieTextSplitter(chunker_type="markdown", max_tokens=300, min_tokens=50, merge_small_chunks=True)
        docs = splitter.split_documents([Document(page_content=content)])

        # Or wrap a custom Chonkie chunker
        from chonkie import RecursiveChunker

        chunker = RecursiveChunker(chunk_size=512, tokenizer="o200k_base")
        splitter = ChonkieTextSplitter(chunker=chunker)
        docs = splitter.split_documents([Document(page_content=content)])
        ```
    """

    def __init__(
        self,
        *,
        chunker: BaseChunker | None = None,
        chunker_type: str | None = None,
        max_tokens: int = 512,
        min_tokens: int = 50,
        merge_small_chunks: bool = False,
        repeat_table_headers: bool = True,
        encoding_name: str = "o200k_base",
        **kwargs: Any,
    ):
        """Initialize ChonkieTextSplitter.

        Args:
            chunker: Pre-configured Chonkie BaseChunker instance.
                If provided, other chunker_* params are ignored.
            chunker_type: Type of chunker to create: "markdown" or "recursive".
                Only used if `chunker` is None.
            max_tokens: Max token count per chunk (soft limit for merging).
            min_tokens: Min token count before merging with next chunk.
            merge_small_chunks: If True, merge chunks smaller than min_tokens
                forward with the next substantial chunk. Enabled by default for markdown.
            repeat_table_headers: If True, large Markdown tables are split with repeated
                column headers on each sub-table piece.
            encoding_name: Tiktoken encoding name (default: "o200k_base" for GPT-4o).
            **kwargs: Additional arguments passed to TextSplitter.

        Raises:
            ValueError: If both chunker and chunker_type are provided, or neither.
        """
        super().__init__(**kwargs)

        self.encoding_name = encoding_name
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.merge_small_chunks = merge_small_chunks
        self.repeat_table_headers = repeat_table_headers
        self.chunker_type = chunker_type

        if chunker is not None and chunker_type is not None:
            raise ValueError("Cannot specify both 'chunker' and 'chunker_type'")

        tokenizer = _get_tiktoken_encoding(encoding_name)
        self.table_chunker = TableChunker(tokenizer=cast("Any", tokenizer), chunk_size=max_tokens)

        if chunker is not None:
            self.chunker: Any = chunker
        elif chunker_type == "markdown":
            self.chunker = MarkdownChef(tokenizer=cast("Any", tokenizer))
            # Markdown uses forward-merge by default
            self.merge_small_chunks = True
        elif chunker_type == "recursive":
            self.chunker = RecursiveChunker(
                chunk_size=max_tokens,
                tokenizer=cast("Any", tokenizer),
            )
        else:
            raise ValueError(
                f"chunker_type must be 'markdown' or 'recursive', got {chunker_type!r}. "
                "Alternatively, provide a pre-configured 'chunker' instance."
            )

    def split_text(self, text: str) -> list[str]:
        """Split text and return list of chunk strings (no metadata).

        Args:
            text: Input text to split.

        Returns:
            List of chunk text strings.
        """
        chunks = self._chunk_text(text)
        return [chunk.text if hasattr(chunk, "text") else chunk.content for chunk in chunks]

    def _chunk_text(self, text: str) -> list[Any]:
        """Internal method to chunk text using the configured chunker.

        Handles both MarkdownChef (parse) and other chunkers (chunk).
        Returns raw chunk objects from the chunker.
        """
        if isinstance(self.chunker, MarkdownChef):
            # MarkdownChef uses parse() to return a document
            doc = self.chunker.parse(text)
            # Flatten all elements from the parsed document, preserving chronological source order
            raw_elements: list[Any] = []
            if hasattr(doc, "chunks"):
                raw_elements.extend(doc.chunks)
            if hasattr(doc, "tables"):
                raw_elements.extend(doc.tables)
            if hasattr(doc, "code"):
                raw_elements.extend(doc.code)
            raw_elements.sort(key=lambda x: getattr(x, "start_index", 0))

            chunks: list[Any] = []
            for elem in raw_elements:
                elem_text = getattr(elem, "text", None) or getattr(elem, "content", None) or ""
                elem_type = self._infer_chunk_type(elem)
                if self.repeat_table_headers and elem_type != "code":
                    if (elem_type == "table" or is_markdown_table(elem_text)) and _count_tokens(
                        elem_text, self.encoding_name
                    ) > self.max_tokens:
                        chunks.extend(self._chunk_large_table(elem_text))
                        continue
                    segments = self._split_out_html_tables(elem, elem_text)
                    if segments is not None:
                        chunks.extend(segments)
                        continue
                chunks.append(elem)
            return chunks
        else:
            # Other chunkers use chunk()
            raw_chunks = self.chunker.chunk(text)
            if not self.repeat_table_headers:
                return raw_chunks
            chunks = []
            for chunk in raw_chunks:
                chunk_text = getattr(chunk, "text", None) or getattr(chunk, "content", None) or ""
                if is_markdown_table(chunk_text) and _count_tokens(chunk_text, self.encoding_name) > self.max_tokens:
                    chunks.extend(self._chunk_large_table(chunk_text))
                    continue
                segments = self._split_out_html_tables(chunk, chunk_text)
                if segments is not None:
                    chunks.extend(segments)
                else:
                    chunks.append(chunk)
            return chunks

    def _chunk_large_table(self, table_text: str) -> list[Any]:
        """Split a large Markdown or HTML table into sub-table chunks with repeated headers."""
        table_chunks = self.table_chunker.chunk(table_text)
        header_row = _find_html_header_row(table_text)
        for tc in table_chunks:
            if header_row is not None and tc.text:
                tc.text = _ensure_html_header_row(tc.text, header_row)
            # Chonkie's Chunk model accepts extra attributes; ``chunk_type`` is
            # read back via getattr() in _infer_chunk_type.
            tc.chunk_type = "table"  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]  # paired: mypy ignores this line too
        return table_chunks

    def _split_out_html_tables(self, elem: Any, elem_text: str) -> list[Any] | None:
        """Split an element containing complete HTML table blocks into text and table chunks.

        Large tables are re-chunked with the table chunker; small ones are emitted as
        table chunks untouched.

        Args:
            elem: Original chunk object the text came from.
            elem_text: Text of the chunk.

        Returns:
            New chunk segments, or None when the element should be kept intact
            (no HTML table block, or the whole element fits within max_tokens).
        """
        if "<table" not in elem_text.lower():
            return None
        spans = find_html_table_spans(elem_text)
        if not spans or _count_tokens(elem_text, self.encoding_name) <= self.max_tokens:
            return None

        elem_start = getattr(elem, "start_index", 0)
        segments: list[Any] = []
        last_end = 0
        for start, end in spans:
            if start > last_end:
                segments.append(
                    SimpleNamespace(
                        text=elem_text[last_end:start], start_index=elem_start + last_end, chunk_type="text"
                    )
                )
            table_text = elem_text[start:end]
            if _count_tokens(table_text, self.encoding_name) > self.max_tokens:
                segments.extend(self._chunk_large_table(table_text))
            else:
                segments.append(SimpleNamespace(text=table_text, start_index=elem_start + start, chunk_type="table"))
            last_end = end
        if last_end < len(elem_text):
            segments.append(
                SimpleNamespace(text=elem_text[last_end:], start_index=elem_start + last_end, chunk_type="text")
            )
        return segments

    def create_documents(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Create Document objects with rich metadata from chunks.

        Args:
            texts: List of input texts to split.
            metadatas: List of base metadata dicts (one per text).
                Will be merged with chunk-specific metadata.
            **kwargs: Additional arguments (ignored; for API compatibility).

        Returns:
            List of Document objects with metadata:
            - start_index: Character offset in source
            - token_count: Token count of chunk
            - chunk_type: "text", "table", "code", or "mixed"
        """
        _metadatas = metadatas or [{}] * len(texts)
        documents = []

        for text, metadata in zip(texts, _metadatas, strict=False):
            chunks = self._chunk_text(text)

            if self.merge_small_chunks and chunks:
                chunks = self._merge_small_chunks(chunks)

            for _i, chunk in enumerate(chunks):
                # Extract text content (different chunkers store it differently)
                chunk_text = getattr(chunk, "text", None) or getattr(chunk, "content", None)
                if not chunk_text:
                    continue

                # Extract metadata from chunk
                chunk_metadata = {
                    **metadata,
                    "start_index": getattr(chunk, "start_index", 0),
                    "token_count": _count_tokens(chunk_text, self.encoding_name),
                    "chunk_type": self._infer_chunk_type(chunk),
                }

                doc = Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata,
                )
                documents.append(doc)

        return documents

    def _merge_small_chunks(self, chunks: list[Any]) -> list[Any]:
        """Merge chunks smaller than min_tokens with subsequent chunks.

        Keeps section headers and introductory text with the content they describe.
        This is a no-op for very small lists.

        Args:
            chunks: List of Chonkie chunk objects.

        Returns:
            List of merged chunk objects.
        """
        if len(chunks) <= 1:
            return chunks

        merged: list[Any] = []
        small_chunk_buffer = None
        small_chunk_buffer_text = None

        for chunk in chunks:
            # Safely extract text from chunk (different chunk types may have different attributes)
            chunk_text = getattr(chunk, "text", None) or getattr(chunk, "content", None)

            # Skip chunks that don't have text content
            if not chunk_text:
                merged.append(chunk)
                continue

            token_count = _count_tokens(chunk_text, self.encoding_name)

            if token_count < self.min_tokens:
                # Accumulate small chunks
                if small_chunk_buffer is None:
                    small_chunk_buffer = chunk
                    small_chunk_buffer_text = chunk_text
                else:
                    # Concatenate small chunks
                    small_chunk_buffer_text += "\n\n" + chunk_text
                continue

            # We have a substantial chunk
            if small_chunk_buffer is not None and small_chunk_buffer_text is not None:
                # Prepend accumulated small chunks to this chunk
                chunk_text = small_chunk_buffer_text + "\n\n" + chunk_text
                # Update the text attribute if it exists
                if hasattr(chunk, "text"):
                    chunk.text = chunk_text
                elif hasattr(chunk, "content"):
                    chunk.content = chunk_text
                small_chunk_buffer = None
                small_chunk_buffer_text = None

            merged.append(chunk)

        # Don't lose trailing small chunks (merge into last text chunk, or emit as-is)
        if small_chunk_buffer is not None:
            flushed = False
            if merged:
                # Try to find the last chunk with text content
                for last_chunk in reversed(merged):
                    last_chunk_text = getattr(last_chunk, "text", None) or getattr(last_chunk, "content", None)
                    if last_chunk_text:
                        merged_text = last_chunk_text + "\n\n" + small_chunk_buffer_text
                        if hasattr(last_chunk, "text"):
                            last_chunk.text = merged_text
                        elif hasattr(last_chunk, "content"):
                            last_chunk.content = merged_text
                        flushed = True
                        break
            if not flushed:
                # No text chunk to merge into — emit the buffer as its own chunk
                merged.append(small_chunk_buffer)

        return merged

    def _infer_chunk_type(self, chunk: Any) -> str:
        """Infer chunk type from Chonkie chunk object.

        Args:
            chunk: A Chonkie chunk object.

        Returns:
            Chunk type: "text", "table", "code", or "mixed".
        """
        # Chonkie chunks have a `chunk_type` attribute (for MarkdownChef output)
        chunk_type = getattr(chunk, "chunk_type", None)
        if chunk_type:
            return chunk_type

        # Fallback: inspect content for markers
        text = getattr(chunk, "text", None) or getattr(chunk, "content", None) or ""
        if "```" in text or "    " in text.split("\n")[0]:  # Code block indicators
            return "code"
        elif "|" in text and "\n" in text:  # Table-like structure
            return "table"
        return "text"
