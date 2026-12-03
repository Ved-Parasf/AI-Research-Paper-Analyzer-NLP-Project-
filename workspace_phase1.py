"""Original Phase 1.4 PDF extraction functions, adapted as an importable module.

The extraction and JSON schemas below are copied unchanged from the supplied
Phase 1 app. The standalone Streamlit UI was intentionally omitted.
"""
import re
import json
import hashlib
import statistics
from pathlib import Path
from datetime import datetime, timezone
import streamlit as st
import pymupdf

ARXIV_PATTERN = re.compile(
    r"^\s*arxiv:\s*\d{4}\.\d{4,5}"
    r"(?:v\d+)?",
    flags=re.IGNORECASE
)


def clean_text(text):

    # Normalize special characters
    text = text.replace("\u00a0", " ")
    text = text.replace("\u00ad", "")

    # Remove standalone arXiv metadata
    text = re.sub(
        r"(?im)^[ \t]*arxiv:\s*\d{4}\.\d{4,5}"
        r"(?:v\d+)?[^\n]*\n?",
        "",
        text
    )

    # Join words broken across lines
    text = re.sub(
        r"(?<=[A-Za-z])-[ \t]*\n+"
        r"[ \t]*(?=[a-z])",
        "",
        text
    )

    # Join ordinary lines within paragraphs
    text = re.sub(
        r"(?<!\n)\n(?!\n)",
        " ",
        text
    )

    # Remove unnecessary spaces
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # Preserve paragraph separation
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# ---------------------------------------
# EXTRACT TEXT LINES WITH POSITIONS
# ---------------------------------------

def get_page_lines(page):

    page_data = page.get_text("dict")

    extracted_lines = []

    for block_index, block in enumerate(
        page_data["blocks"]
    ):

        # Ignore non-text blocks
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):

            spans = line.get("spans", [])

            text = "".join(
                span["text"]
                for span in spans
            ).strip()

            if not text:
                continue

            # Remove arXiv metadata lines
            if ARXIV_PATTERN.match(text):
                continue

            x0, y0, x1, y1 = line["bbox"]

            font_sizes = [
                span["size"]
                for span in spans
                if span["text"].strip()
            ]

            font_size = (
                statistics.median(font_sizes)
                if font_sizes else 0
            )

            extracted_lines.append({
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "text": text,
                "block": block_index,
                "font_size": font_size
            })

    return extracted_lines


# ---------------------------------------
# FOOTNOTE DETECTION
# ---------------------------------------

def separate_footnotes(lines, page):

    if not lines:
        return [], []

    valid_sizes = [
        line["font_size"]
        for line in lines
        if line["font_size"] > 0
    ]

    if not valid_sizes:
        return lines, []

    normal_font = statistics.median(
        valid_sizes
    )

    page_height = page.rect.height
    page_top = page.rect.y0

    bottom_threshold = (
        page_top + page_height * 0.72
    )

    small_font_limit = normal_font * 0.85

    # Identify small-font blocks near
    # the bottom of the page
    candidate_blocks = set()

    for line in lines:

        if (
            line["y0"] >= bottom_threshold
            and line["font_size"] > 0
            and line["font_size"] < small_font_limit
        ):

            candidate_blocks.add(
                line["block"]
            )

    main_lines = []
    footnote_lines = []

    for line in lines:

        is_footnote = (
            line["block"] in candidate_blocks
            and line["y0"] >= bottom_threshold
            and line["font_size"] > 0
            and line["font_size"] < small_font_limit
        )

        if is_footnote:
            footnote_lines.append(line)

        else:
            main_lines.append(line)

    return main_lines, footnote_lines


# ---------------------------------------
# COMBINE LINES INTO PARAGRAPHS
# ---------------------------------------

def combine_lines(lines):

    if not lines:
        return ""

    paragraphs = []
    current_lines = []
    previous_block = None

    for line in lines:

        if (
            previous_block is not None
            and line["block"] != previous_block
        ):

            paragraphs.append(
                "\n".join(current_lines)
            )

            current_lines = []

        current_lines.append(
            line["text"]
        )

        previous_block = line["block"]

    if current_lines:

        paragraphs.append(
            "\n".join(current_lines)
        )

    combined_text = "\n\n".join(
        paragraphs
    )

    return clean_text(combined_text)


# ---------------------------------------
# COLUMN-AWARE TEXT EXTRACTION
# ---------------------------------------

def extract_ordered_text(lines, page):

    if not lines:
        return "", "No text detected"

    width = page.rect.width

    midpoint = (
        page.rect.x0 + width / 2
    )

    left = []
    right = []
    shared = []

    for line in lines:

        x0 = line["x0"]
        x1 = line["x1"]

        center = (x0 + x1) / 2

        # Full-width text detection
        crosses_middle = (
            x0 < midpoint - width * 0.08
            and x1 > midpoint + width * 0.08
        )

        centrally_aligned = (
            abs(center - midpoint) < width * 0.06
            and (x1 - x0) > width * 0.10
        )

        if crosses_middle or centrally_aligned:
            shared.append(line)

        elif center < midpoint:
            left.append(line)

        else:
            right.append(line)

    # -----------------------------------
    # DETECT TWO-COLUMN LAYOUT
    # -----------------------------------

    two_columns = False

    if len(left) >= 6 and len(right) >= 6:

        left_top = min(
            x["y0"] for x in left
        )

        left_bottom = max(
            x["y1"] for x in left
        )

        right_top = min(
            x["y0"] for x in right
        )

        right_bottom = max(
            x["y1"] for x in right
        )

        overlap = max(
            0,
            min(left_bottom, right_bottom)
            - max(left_top, right_top)
        )

        if overlap > page.rect.height * 0.12:
            two_columns = True

    # -----------------------------------
    # SINGLE-COLUMN EXTRACTION
    # -----------------------------------

    if not two_columns:

        ordered = sorted(
            lines,
            key=lambda x: (
                round(x["y0"] / 3),
                x["x0"]
            )
        )

        extracted = combine_lines(
            ordered
        )

        return (
            clean_text(extracted),
            "Single-column layout"
        )

    # -----------------------------------
    # TWO-COLUMN EXTRACTION
    # -----------------------------------

    output = []

    shared.sort(
        key=lambda x: x["y0"]
    )

    previous_y = float("-inf")

    def add_region(start_y, end_y):

        region_left = sorted(
            [
                x for x in left
                if start_y <= x["y0"] < end_y
            ],
            key=lambda x: (
                x["y0"],
                x["x0"]
            )
        )

        region_right = sorted(
            [
                x for x in right
                if start_y <= x["y0"] < end_y
            ],
            key=lambda x: (
                x["y0"],
                x["x0"]
            )
        )

        # Read left column first
        left_text = combine_lines(
            region_left
        )

        # Read right column second
        right_text = combine_lines(
            region_right
        )

        if left_text:
            output.append(left_text)

        if right_text:
            output.append(right_text)

    # Process full-width headings
    for line in shared:

        add_region(
            previous_y,
            line["y0"]
        )

        output.append(
            clean_text(line["text"])
        )

        previous_y = line["y0"]

    # Process remaining text
    add_region(
        previous_y,
        float("inf")
    )

    final_text = "\n\n".join(
        part for part in output if part
    )

    return (
        clean_text(final_text),
        "Two-column layout"
    )


# ---------------------------------------
# EXTRACT MAIN TEXT AND FOOTNOTES
# ---------------------------------------

def extract_page_text(page):

    lines = get_page_lines(page)

    if not lines:
        return (
            "",
            "No text detected",
            ""
        )

    main_lines, footnote_lines = (
        separate_footnotes(lines, page)
    )

    main_text, layout = (
        extract_ordered_text(
            main_lines,
            page
        )
    )

    footnote_text = ""

    if footnote_lines:

        footnote_text, _ = (
            extract_ordered_text(
                footnote_lines,
                page
            )
        )

    return (
        main_text,
        layout,
        footnote_text
    )


# ---------------------------------------
# PROCESS COMPLETE PDF
# ---------------------------------------

@st.cache_data(show_spinner=False)
def process_pdf(pdf_bytes):

    pages = []
    layouts = []
    footnotes = []
    raw_pages = []

    with pymupdf.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        if document.needs_pass:
            raise ValueError(
                "Password-protected PDF is not supported."
            )

        for page in document:

            # Original text before custom cleaning
            raw_text = page.get_text(
                "text",
                sort=True
            )

            # Existing column-aware extraction
            text, layout, notes = (
                extract_page_text(page)
            )

            raw_pages.append(raw_text)
            pages.append(text)
            layouts.append(layout)
            footnotes.append(notes)

    return (
        pages,
        layouts,
        footnotes,
        raw_pages
    )


# ---------------------------------------
# CREATE STRUCTURED JSON
# ---------------------------------------

def create_paper_json(
    filename,
    pdf_bytes,
    pages,
    raw_pages,
    layouts,
    footnotes
):

    paper_id = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    paper_data = {
        "schema_version": "1.0",
        "extraction_version": "phase_1_4",
        "paper_id": paper_id,
        "filename": filename,
        "total_pages": len(pages),
        "total_main_text_words": sum(
            len(text.split())
            for text in pages
        ),
        "processed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "pages": []
    }

    for i in range(len(pages)):

        page_data = {
            "page_number": i + 1,
            "layout": layouts[i],
            "raw_text": raw_pages[i],
            "cleaned_text": pages[i],
            "footnotes": footnotes[i],
            "word_count": len(
                pages[i].split()
            )
        }

        paper_data["pages"].append(
            page_data
        )

    return paper_data


# ---------------------------------------
# UPLOAD RESEARCH PAPERS
# ---------------------------------------
