# Document Processing Guide

## PDF Processing

### PyMuPDF (Recommended for speed)
```python
import fitz  # PyMuPDF

def load_pdf_pymupdf(filepath: str) -> list[dict]:
    """Load PDF with page-level metadata."""
    doc = fitz.open(filepath)
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text()
        pages.append({
            "text": text,
            "metadata": {
                "source": filepath,
                "page": page_num + 1,
                "total_pages": len(doc),
            }
        })
    return pages
```

### pdfplumber (Best for tables)
```python
import pdfplumber

def load_pdf_with_tables(filepath: str) -> list[dict]:
    """Load PDF extracting both text and tables."""
    pages = []
    with pdfplumber.open(filepath) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            tables = page.extract_tables()

            table_text = ""
            for table in tables:
                if table:
                    headers = table[0]
                    for row in table[1:]:
                        row_text = " | ".join([
                            f"{h}: {v}" for h, v in zip(headers, row) if v
                        ])
                        table_text += row_text + "\n"

            pages.append({
                "text": text + ("\n\nTables:\n" + table_text if table_text else ""),
                "metadata": {
                    "source": filepath,
                    "page": page_num + 1,
                    "has_tables": len(tables) > 0,
                }
            })
    return pages
```

## HTML Processing

### trafilatura (Best for web content)
```python
import trafilatura

def load_html(filepath_or_url: str) -> str:
    """Extract main content from HTML, ignoring nav/footer/ads."""
    if filepath_or_url.startswith("http"):
        downloaded = trafilatura.fetch_url(filepath_or_url)
        text = trafilatura.extract(downloaded, include_comments=False)
    else:
        with open(filepath_or_url) as f:
            text = trafilatura.extract(f.read(), include_comments=False)
    return text or ""
```

### BeautifulSoup (More control)
```python
from bs4 import BeautifulSoup

def load_html_bs4(filepath: str) -> str:
    """Load HTML with BeautifulSoup, removing scripts and styles."""
    with open(filepath) as f:
        soup = BeautifulSoup(f.read(), "html.parser")

    # Remove unwanted elements
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    return soup.get_text(separator="\n", strip=True)
```

## Markdown Processing

```python
import re

def load_markdown(filepath: str) -> list[dict]:
    """Load markdown and split by headers, preserving hierarchy."""
    with open(filepath) as f:
        content = f.read()

    sections = []
    current_section = {"header": "", "level": 0, "text": ""}

    for line in content.split("\n"):
        header_match = re.match(r'^(#{1,6})\s+(.*)', line)
        if header_match:
            if current_section["text"].strip():
                sections.append(current_section.copy())
            level = len(header_match.group(1))
            current_section = {
                "header": header_match.group(2),
                "level": level,
                "text": "",
            }
        else:
            current_section["text"] += line + "\n"

    if current_section["text"].strip():
        sections.append(current_section)

    return [{
        "text": f"{'#' * s['level']} {s['header']}\n{s['text']}",
        "metadata": {
            "source": filepath,
            "section": s["header"],
            "heading_level": s["level"],
        }
    } for s in sections]
```

## Structured Data (CSV/JSON)

```python
import pandas as pd

def csv_to_documents(filepath: str, text_columns: list[str] = None) -> list[dict]:
    """Convert CSV rows into searchable text documents."""
    df = pd.read_csv(filepath)

    if text_columns is None:
        text_columns = df.columns.tolist()

    documents = []
    for idx, row in df.iterrows():
        # Create a natural text representation of the row
        text_parts = []
        for col in text_columns:
            if pd.notna(row[col]):
                text_parts.append(f"{col}: {row[col]}")
        text = "\n".join(text_parts)

        documents.append({
            "text": text,
            "metadata": {
                "source": filepath,
                "row_index": idx,
                **{col: str(row[col]) for col in df.columns if pd.notna(row[col])}
            }
        })
    return documents
```

## Preprocessing Best Practices

```python
import re
import unicodedata

def clean_text(text: str) -> str:
    """Clean extracted text for better chunking and embedding."""
    # Normalize unicode characters
    text = unicodedata.normalize("NFKD", text)

    # Replace multiple newlines with double newline
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Replace multiple spaces with single space
    text = re.sub(r' {2,}', ' ', text)

    # Remove null bytes and control characters (except newline/tab)
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f]', '', text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)

    return text.strip()

def enrich_metadata(doc: dict) -> dict:
    """Add computed metadata to a document."""
    text = doc["text"]
    doc["metadata"]["char_count"] = len(text)
    doc["metadata"]["word_count"] = len(text.split())
    doc["metadata"]["line_count"] = text.count("\n") + 1
    return doc
```
