"""
PDF Extraction Module for Odisha Tourism Chatbot.

Features:
- Extracts text page-by-page using pdfplumber.
- Automatically detects two-column vs single-column layout per page.
- Reads two-column pages in natural order: Left column top-to-bottom, then Right column top-to-bottom.
- Full-width elements (titles, headings, section headers, author bylines) are preserved above the columns.
- Automatically cleans watermarks, footer/header noise.
- Detects tables and formats them cleanly into Markdown tables.
- Tags each page with [Page X] for accurate context and citations.
"""

from pathlib import Path
from typing import Union, BinaryIO, List, Optional
import re
from collections import defaultdict
import pdfplumber

# Common watermarks or repetitive noise to remove
KNOWN_NOISE_PATTERNS = [
    re.compile(r"Please purchase PDFcamp Printer on .*? to remove this watermark\.", re.IGNORECASE),
    re.compile(r"PDFcamp Printer", re.IGNORECASE),
    re.compile(r"www\.verypdf\.com", re.IGNORECASE),
]


def clean_text_line(line: str) -> str:
    """Removes known noise/watermarks from a single line."""
    cleaned = line
    for pattern in KNOWN_NOISE_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def detect_column_split(page, min_col_ratio: float = 0.20) -> Optional[float]:
    """
    Detects whether a PDF page uses a two-column layout by finding a continuous
    vertical gutter (empty channel) down the body area.

    Robust to:
    - Centered titles / banners spanning across the top (which are ignored during gutter scan)
    - Vertically misaligned lines or differing font sizes between left and right columns
    - Footer or page number markers

    Returns:
        float: The x-coordinate of the gutter center if two columns are detected.
        None: If the layout is single-column.
    """
    words = page.extract_words()
    if not words or len(words) < 20:
        return None

    page_width = float(page.width)
    page_height = float(page.height)

    # First, locate the body area by ignoring rows where text spans across the middle.
    # In articles/papers, centered titles or wide headers sit near the top.
    # We test multiple candidate top cutoffs (from 0% up to 35% of page height)
    # to find the cleanest vertical gutter in the body.
    best_x = None
    max_clearance = 0.0

    min_x = int(0.35 * page_width)
    max_x = int(0.65 * page_width)

    # Try body starting at 5%, 15%, 25%, 35% of page height.
    # Exclude the bottom 12% (<= 0.88 * page_height) to prevent centered page number footers
    # (e.g. "37", "38") from artificially shrinking the measured column clearance.
    for top_pct in [0.05, 0.15, 0.25, 0.35]:
        body_words = [
            w for w in words
            if w["top"] >= top_pct * page_height and w["bottom"] <= 0.88 * page_height
        ]
        if len(body_words) < 25:
            continue

        for x in range(min_x, max_x, 2):
            # Words in the body straddling candidate gutter
            straddling = sum(1 for w in body_words if w["x0"] < x < w["x1"])
            if straddling > 0:
                continue

            left_words = [w for w in body_words if w["x1"] <= x]
            right_words = [w for w in body_words if w["x0"] >= x]

            if len(left_words) < min_col_ratio * len(body_words) or len(right_words) < min_col_ratio * len(body_words):
                continue

            left_bound = max(w["x1"] for w in left_words)
            right_bound = min(w["x0"] for w in right_words)
            clearance = right_bound - left_bound

            if clearance >= 12.0 and clearance > max_clearance:
                max_clearance = clearance
                best_x = (left_bound + right_bound) / 2.0

        if best_x is not None:
            break

    return best_x


def find_body_start_y(words: list, gutter_x: float, page_height: float) -> float:
    """
    Finds the vertical y-coordinate where the two-column body starts.
    Anything above this y-coordinate is treated as page-level header/title.
    """
    # Exclude footer page numbers
    filtered_words = [w for w in words if w["bottom"] <= 0.88 * page_height]
    sorted_words = sorted(filtered_words, key=lambda w: w["top"])

    # Look for the first point where words on BOTH the left and right sides
    # appear within a small vertical window (18pt) without straddling the gutter
    for i, w in enumerate(sorted_words):
        top_y = w["top"]
        # Look ahead 18pt window
        window = [other for other in sorted_words if top_y <= other["top"] <= top_y + 18.0]
        has_left = any(item["x1"] < gutter_x for item in window)
        has_right = any(item["x0"] > gutter_x for item in window)
        has_cross = any(item["x0"] < gutter_x and item["x1"] > gutter_x for item in window)

        if has_left and has_right and not has_cross:
            return top_y

    return 0.0


def format_bold_headings_as_markdown(
    page,
    text: str,
    min_top: float = 60.0,
    max_top: Optional[float] = None
) -> str:
    """
    Scans page characters for standalone bold text lines and formats them
    as clean markdown headers (### Heading) with double newlines.
    Works universally across both single-column and multi-column documents.
    """
    if not text or not page.chars:
        return text

    page_height = float(page.height)
    if max_top is None:
        max_top = page_height * 0.90

    bold_chars = [
        c for c in page.chars
        if "Bold" in c.get("fontname", "") and min_top <= c.get("top", 0) <= max_top
    ]
    if not bold_chars:
        return text

    b_lines = defaultdict(list)
    for c in bold_chars:
        b_lines[round(c["top"] / 5) * 5].append(c["text"])

    for text_list in b_lines.values():
        h_text = "".join(text_list).strip()
        # Heading criteria: 3 to 80 chars, 1 to 10 words, not recurring journal/date banners
        if 3 <= len(h_text) <= 80 and 1 <= len(h_text.split()) <= 10:
            if not re.search(r"ISSN|www\.|http|doi:|volume:\s*\d+|review\s*[\*•·-]?\s*\d{4}", h_text, re.IGNORECASE):
                pattern = r"(\n|^)\s*" + re.escape(h_text) + r"\s*(\n|$)"
                text = re.sub(pattern, r"\n\n### " + h_text + r"\n\n", text)

    return text


def extract_page_text_column_aware(page) -> str:
    """
    Extracts text from a single pdfplumber page in natural reading order.

    For single-column pages: extracts standard text top-to-bottom and detects bold headings.
    For two-column pages:
      1. Top banner / header elements (titles, bylines, top banners) extracted first.
      2. Left column extracted top-to-bottom.
      3. Right column extracted top-to-bottom.
      4. Centered bottom page numbers (e.g. '37', '38') are excluded.
      5. Bold section headings are automatically converted to markdown headers (### Heading).
    """
    gutter_x = detect_column_split(page)

    if gutter_x is None:
        raw_text = page.extract_text(layout=False) or ""
        return format_bold_headings_as_markdown(page, raw_text)

    # Two-column layout detected
    words = page.extract_words()
    page_width = float(page.width)
    page_height = float(page.height)

    # Clean boundaries:
    # 1. Top banner cutoff (e.g. recurring magazine header bar)
    top_banner_cutoff = 88.0
    # 2. Bottom footer cutoff (to omit bottom-centered page number digits like '37')
    bottom_footer_cutoff = page_height * 0.88

    # Determine body start y:
    # On pages with centered titles (words between y=88 and y=250 spanning across gutter_x):
    # body starts below the centered title area (~250pt).
    # On subsequent body-only pages, body starts right below the top banner (88pt).
    centered_title_words = [
        w for w in words
        if top_banner_cutoff <= w["top"] <= 250.0 and w["x0"] < gutter_x < w["x1"]
    ]
    body_start_y = 250.0 if centered_title_words else top_banner_cutoff

    # Header text (top banner and title/byline if present)
    header_bbox = (0, 0, page_width, body_start_y)
    header_raw = (page.crop(header_bbox).extract_text(layout=False) or "").strip()

    # Left column: from body_start_y down to bottom_footer_cutoff, left of gutter
    left_bbox = (0, body_start_y, gutter_x, bottom_footer_cutoff)
    left_raw = (page.crop(left_bbox).extract_text(layout=False) or "").strip()

    # Right column: from body_start_y down to bottom_footer_cutoff, right of gutter
    right_bbox = (gutter_x, body_start_y, page_width, bottom_footer_cutoff)
    right_raw = (page.crop(right_bbox).extract_text(layout=False) or "").strip()

    parts = [p for p in [header_raw, left_raw, right_raw] if p]
    combined_page_text = "\n\n".join(parts)

    return format_bold_headings_as_markdown(page, combined_page_text, max_top=bottom_footer_cutoff)


def format_table_as_markdown(table: List[List[str]]) -> str:
    """Converts a raw 2D list of table cells into a clean Markdown table."""
    clean_rows = []
    for row in table:
        cleaned_cells = [
            " ".join(str(cell).split()) if cell is not None else ""
            for cell in row
        ]
        # Skip empty rows
        if any(cleaned_cells):
            clean_rows.append(cleaned_cells)

    if not clean_rows:
        return ""

    num_cols = max(len(r) for r in clean_rows)
    # Pad rows so all rows have equal columns
    padded_rows = [r + [""] * (num_cols - len(r)) for r in clean_rows]

    headers = padded_rows[0]
    separator = ["---"] * num_cols

    markdown_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in padded_rows[1:]:
        markdown_lines.append("| " + " | ".join(row) + " |")

    return "\n".join(markdown_lines)


def extract_text_from_pdf(
    pdf_source: Union[str, Path, BinaryIO],
    max_pages: Optional[int] = None
) -> str:
    """
    Extracts cleaned text and markdown tables from a PDF file.

    Automatically handles both single-column and two-column page layouts.
    For two-column pages, reads in correct natural order:
    full-width header first, then left column top-to-bottom, then right column top-to-bottom.

    Parameters:
        pdf_source: File path (str or Path) or binary stream (e.g., uploaded file).
        max_pages: Optional limit on the number of pages to process.

    Returns:
        Cleaned text string annotated with [Page X] markers.
    """
    text_pages = []

    with pdfplumber.open(pdf_source) as pdf:
        pages_to_process = pdf.pages[:max_pages] if max_pages else pdf.pages
        for page_num, page in enumerate(pages_to_process, 1):
            page_blocks = []

            # 1. Extract text with automatic column-layout detection
            raw_text = extract_page_text_column_aware(page)
            if raw_text:
                cleaned_lines = []
                for line in raw_text.splitlines():
                    cleaned = clean_text_line(line)
                    cleaned_lines.append(cleaned)

                page_content = "\n".join(cleaned_lines)
                page_content = re.sub(r"\n{3,}", "\n\n", page_content).strip()
                if page_content:
                    page_blocks.append(page_content)

            # 2. Extract and format tables (if any)
            tables = page.extract_tables()
            if tables:
                for table in tables:
                    md_table = format_table_as_markdown(table)
                    if md_table:
                        page_blocks.append(f"\n[Table Data]\n{md_table}\n")

            if page_blocks:
                combined_page = f"[Page {page_num}]\n" + "\n\n".join(page_blocks)
                text_pages.append(combined_page)

    return "\n\n".join(text_pages)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/Chapter-II.pdf"
    print(f"Extracting from: {path} ...")
    result = extract_text_from_pdf(path)
    print(f"Total extracted characters: {len(result)}")
    print("\n--- Preview of first 600 characters ---")
    print(result[:600])
