# Markdownization

`markdownize_flow` converts a directory of mixed documents — PDF, Word, PowerPoint,
Excel, images, and text — into clean Markdown with a **single call**. You pick one **profile**
(`fast` / `medium` / `best` / `lighton` / `anydoc` / `llm` or a custom profile); the profile
routes files to specific converters via an ordered list of pathspecs. Low-level converter wiring
and the LibreOffice → PDF → OCR path are implementation details managed automatically.

## Quick start

```bash
# Run the built-in workflow (uses the `medium` profile by default)
uv run cli workflow run markdownize --set sources=./docs --set md_output_dir=./md

# Choose a profile
uv run cli workflow run markdownize --set profile=fast --set sources=./docs --set md_output_dir=./md
uv run cli workflow run markdownize --set profile=best --set sources=./docs --set md_output_dir=./md
uv run cli workflow run markdownize --set profile=lighton --set sources=./docs --set md_output_dir=./md
uv run cli workflow run markdownize --set profile=anydoc --set sources=./docs --set md_output_dir=./md
uv run cli workflow run markdownize --set profile=llm --set sources=./docs --set md_output_dir=./md
uv run cli workflow run markdownize --set profile=docling --set sources=./docs --set md_output_dir=./md
```

```python
from genai_tk.workflow.markdownize import markdownize_flow

markdownize_flow(sources="./docs", md_output_dir="./md", profile="medium")
```

**Supported inputs:** `.pdf`, `.doc`/`.docx`/`.docm`/`.odt`/`.rtf`, `.ppt`/`.pptx`/`.odp`/`.pps`/`.pot`,
`.xls`/`.xlsx`/`.xlsm`/`.xlsb`/`.ods`, images (`.png`/`.jpg`/`.jpeg`/`.gif`/`.bmp`/`.webp`), and
`.html`/`.htm`/`.csv`/`.json`/`.txt`/`.epub`.

## Supported Converters

The toolkit provides 8 document converter engines in `genai_tk.extra.markdownize`:

| Converter | Description | Supported Formats | Requirements |
|---|---|---|---|
| `markitdown` | Microsoft MarkItDown local parser | Office, PDF, HTML, CSV, JSON, images | Built-in |
| `messy_xls` | Deterministic spreadsheet parser handling merged headers & multi-table sheets | `.xlsx`, `.xls`, `.ods` | Built-in (`openpyxl`) |
| `edgeparse` | Local edgeparse PDF parser | `.pdf` | `edgeparse` |
| `mistral_ocr` | Mistral AI Document OCR (single & batch API, base64 image extraction) | `.pdf`, Word, PPT, OpenDocument, images | `MISTRAL_API_KEY` |
| `lighton_ocr` | LightOn AI Parse REST API (sync & async polling modes) | `.pdf`, Office, images, HTML | `LIGHTON_API_KEY` |
| `anydoc` | Firecrawl anydoc Rust parser | Word, PPT, Excel, OpenDoc, RTF, EPUB, PDF | `firecrawl-anydoc` |
| `llm` | LangChain LLM factory async batch multimodal transcription | Images, PDFs, text, code, HTML | Provider API key |
| `docling` | IBM Docling fully local parser (layout analysis, TableFormer tables, EasyOCR/Tesseract) | PDF, Word, PPT, Excel, OpenDoc, HTML, EPUB, images, CSV | `genai-tk[docling]` (local, no API key) |

## Web Page Fetchers (`genai_tk.extra.markdownize.web_fetcher`)

For converting live web pages or URLs into Markdown, the toolkit provides `WebPageFetcher` implementations:

| Fetcher | Engine | Requirements | Best For |
|---|---|---|---|
| `bs` / `beautifulsoup` | `httpx` + BeautifulSoup + `markdownify` | Built-in | Fast, local scraping of static HTML pages |
| `tavily` | Tavily Extract API | `TAVILY_API_KEY` | JavaScript-heavy or single-page applications |

```python
from genai_tk.extra.markdownize import get_web_page_fetcher

fetcher = get_web_page_fetcher("bs")
markdown = fetcher.fetch("https://example.com/article")
```

Used by the `web_page_flow` Prefect flow for automated ingestion of URL route rules.

### Converter Registry (config-driven)

`ConverterFactory.create(name)` instantiates converters **only** from the `markdownize_converters`
section of `config/markdownize.yaml` — there is no hard-coded built-in mapping. Short aliases
(`mistral`, `lighton`, `messy_xls_parser`) are defined in the YAML as anchors of their canonical
entries. An unknown name raises a `KeyError` listing the available converters; a missing or
unloadable configuration file raises a `KeyError` explaining what could not be loaded.

### Mistral OCR Image Extraction & Description

`MistralOCRConverter` supports extracting embedded images from documents via Mistral's OCR API:
- `include_image_base64: true` requests base64 encoded images from Mistral OCR.
- `image_min_size: 100` filters out small logos, icons, and decorative elements (default: `100` pixels minimum height and width).
- Images are decoded and hashed with **xxhash32** (`xxh32`), and saved to `images_dir` (e.g. `images/{hash}{ext}`).
- In the generated Markdown, an HTML commentary `<!-- Image: {filename} (hash: {hash}) -->` is added adjacent to the image reference, and the link target is updated to the saved file path.
- **Uncaptioned Image Description (`genai_tk.extra.markdownize.image_describer`)**: Uncaptioned images ($>10\text{ KB}$) can be automatically described with a VLM (extracting chart legends, axes, and numerical values). Descriptions are cached content-addressed in a KV-store / sidecar cache (`ImageDescriptionCache`) so re-runs never repeat expensive VLM calls.

### Lossless HTML Table Processing & Matrix Expansion

`genai_tk.extra.markdownize.table_processor` processes HTML tables produced by OCR engines (e.g. Mistral OCR `table_format: html`) or Web conversions:
- **`is_markdown_table(html)`**: Checks whether an HTML table can be converted to standard Markdown without loss of layout or semantic information (i.e. no `colspan`, `rowspan`, or nested tables).
- **`expand_html_table_to_grid(table_tag)`**: Expands `colspan` and `rowspan` into a rectangular 2D matrix of Markdown cells, preserving hierarchical headers and repeating categorical row labels for optimal LLM readability.
- **`convert_html_table(html, table_expanded=True)`**: Converts simple and merged HTML tables to standard Markdown pipe tables, formatting multi-line cells into single-line Markdown rows and escaping pipe characters.
- **Conservative Nested Handling**: Tables containing nested `<table>` blocks or unflattenable layouts retain structured HTML annotated with dimensional comments `<!-- Table: {rows}x{cols} -->`.
- **`process_markdown_tables(text, table_expanded=True)`**: Scans entire Markdown documents and processes all embedded HTML `<table>...</table>` blocks automatically.

### Docling Local Conversion

`DoclingConverter` runs IBM's Docling toolkit **fully locally, without any API key** — an offline
alternative to API-based OCR engines like Mistral:

- **Tables**: TableFormer reconstructs table structure from the page layout. Tables are exported as
  HTML and converted to lossless Markdown pipe tables by `table_processor` (with colspan/rowspan
  expansion); complex nested tables keep structured HTML. `table_format: html` keeps all tables in HTML.
- **Figures**: pictures are rendered (`images_scale`, default 2.0 ~ 144 DPI), filtered by
  `image_min_size`, saved to `images_dir` with **xxhash32** names, and referenced in Markdown with
  `<!-- Image: ... -->` comments — the same convention as Mistral OCR.
- **Uncaptioned image description**: optional VLM descriptions via `describe_uncaptioned_images: true`
  (same `image_describer` as Mistral OCR).
- **Page markers**: `page_markers: true` emits `## Page N` markers from per-element provenance.
- **OCR engines**: `ocr_engine: easyocr` (default), `tesseract`, or `none` for digital PDFs.
- **Heading recovery**: `recover_heading_levels: true` infers heading levels from PDF bookmarks,
  outline numbering and font styling.

Requires the optional extra (`uv add "genai-tk[docling]"`). Models are downloaded on first use to
`~/.cache/docling` and can be pre-provisioned for air-gapped hosts via `DOCLING_ARTIFACTS_PATH`;
GPU inference can be selected with `DOCLING_DEVICE=cuda`. Legacy binary `.doc`/`.ppt` files are
routed through `via_pdf` (LibreOffice) in the `docling` profile.

Example configuration in `config/markdownize.yaml`:

```yaml
markdownize_converters:
  mistral_ocr:
    class: genai_tk.extra.markdownize.mistral_ocr_converter.MistralOCRConverter
    params:
      model: mistral-ocr-latest
      batch_size: 100
      use_batch_api: true
      include_image_base64: true
      image_min_size: 100
      images_dir: data/extracted_images
      table_format: html
      table_expanded: true
```

## Profiles

Built-in profiles are defined in `config/markdownize.yaml`:

| Profile | Speed | Network | What it does |
|---|---|---|---|
| `fast` | fastest | none | Everything converted locally (`markitdown`; spreadsheets via `messy_xls`). No LibreOffice, no API keys. |
| `medium` *(default)* | balanced | Mistral OCR | Office docs rendered through LibreOffice to PDF then OCR'd with Mistral; spreadsheets use `messy_xls`. |
| `best` | slowest | Mistral OCR | Everything (including spreadsheets) rendered to PDF then OCR'd for highest fidelity. |
| `lighton` | fast | LightOn API | Converted via LightOn OCR API (`LIGHTON_API_KEY`). |
| `anydoc` | fast | none | Converted locally with Firecrawl anydoc Rust engine. |
| `llm` | dynamic | LLM provider | Converted with the configured LangChain LLM model (`llm: default`). |
| `docling` | slow (local GPU/CPU) | none | Fully local conversion with Docling (layout analysis + TableFormer + EasyOCR); spreadsheets via `messy_xls`. Requires `genai-tk[docling]`. |

`default` is an alias for `medium`.

```python
from genai_tk.workflow.markdownize import get_markdownize_profile

profile = get_markdownize_profile("lighton")
markdownize_flow(sources="./docs", md_output_dir="./md", profile=profile)
```

## Customising Profiles & Selectors

You can define custom converter instances and ordered pathspec rules in your YAML config:

```yaml
markdownize_converters:
  custom_llm:
    class: genai_tk.extra.markdownize.llm_converter.LLMConverter
    params:
      llm: claude_sonnet_37@anthropic
      max_concurrency: 8

markdownize_profiles:
  my_custom_profile:
    rules:
      - pathspec: "**/*.{xlsx,xls,ods}"
        converter: messy_xls
      - pathspec: "**/scanned_*.pdf"
        converter: lighton_ocr
      - pathspec: "**/*.pdf"
        converter: custom_llm
      - pathspec: "**/*"
        converter: markitdown
```

The `via_pdf` route can be assigned to any Office format rule to convert the document to PDF via LibreOffice first, then process it through the matching PDF converter.

## Incremental Processing

A `manifest.json` in `<output_dir>/.cache/` records, per source file, its content hash, the produced Markdown path and a **converter signature** — the converter chain that file actually uses (e.g. `docling`, `via_pdf>docling`, `copy`) plus a short digest of that converter's definition. A file is reconverted only when its bytes change, its own converter (or that converter's settings) changes, or its Markdown output is missing. Consequences:

- Editing a profile rule for *other* file types (e.g. adding `xlsb` to a spreadsheet rule) no longer invalidates PDFs or Word files.
- Moving/renaming a file, or reaching the same folder through a different path, reuses the existing Markdown when a record with the same content hash exists (the output is copied to the new name).
- Manifests written by older versions (profile fingerprint `pattern->converter;...`) stay valid as long as the old profile routed the file to the same converter.
- The manifest is saved after every converted batch (atomic write, merged with concurrent writers), so an interrupted run keeps its progress.

Force stages keep their meaning: `force_stage="md"` (or `pdf`/`unzip`/`all`) reconverts everything; `force_stage="graph"` or later only re-runs downstream stages and reuses cached Markdown.
