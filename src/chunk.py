"""
Text Chunking Module for Odisha Tourism Chatbot.

Provides sentence-, paragraph-, and section-aware chunking to preserve complete ideas,
headings, historical facts, and markdown tables without cutting sentences in half
or awkwardly blending different major document sections across chunk boundaries.
"""

from typing import List, Union
import re


def is_major_heading(line: str) -> bool:
    """
    Identifies if a text line represents a distinct major section or topic heading.
    Prevents false positives on normal prose or small sub-bullet lists.
    Works universally across single-column and multi-column document formats.
    """
    clean = line.strip()
    if not clean or len(clean) > 100:
        return False

    # Already formatted as markdown heading
    if clean.startswith("### ") or clean.startswith("## "):
        return True

    # Punctuation check: headings don't end in sentence-ending punctuation
    if clean.endswith(",") or clean.endswith(";") or clean.endswith(".") or clean.endswith("?"):
        return False

    # Strip numbered prefix (e.g. "7. ", "1.2 ", "III. ") for internal checks
    clean_no_prefix = re.sub(r"^(\d+(\.\d+)*|[I|V|X]+)\.\s*", "", clean).strip()

    # Must contain at least two letters
    if not re.search(r"[A-Za-z]{2,}", clean_no_prefix):
        return False

    # Headings do not contain internal sentence boundaries or parens/quotes
    if ". " in clean_no_prefix or '"' in clean_no_prefix or " - " in clean_no_prefix or ")" in clean_no_prefix:
        return False

    # Ignore recurring journal banners and metadata
    if re.search(r"ISSN|www\.|http|doi:|volume:\s*\d+|review\s*[\*•·-]?\s*\d{4}", clean, re.IGNORECASE):
        return False

    # Explicit markers (e.g. Chapter, Section, Roman numerals, or numbered headers)
    if re.match(r"^(CHAPTER|SECTION|PART)\b", clean, re.IGNORECASE):
        return True
    if re.match(r"^[I|V|X]+\.\s+[A-Z\s]{3,}", clean):
        return True
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", clean):
        return True

    words = clean_no_prefix.split()
    if len(words) > 10:
        return False

    # Reject common sentence starters
    first_word = words[0].lower() if words else ""
    if first_word in {"though", "and", "or", "in", "it", "they", "this", "these", "that", "at", "as", "from", "on", "with", "the"}:
        if first_word == "the":
            if not any(kw in clean.lower() for kw in {"heritage", "centre", "center", "museum", "temple", "dynasty"}):
                return False
            if any(adj in clean.lower() for adj in {"famous", "other", "largest", "known", "following"}):
                return False
        else:
            return False

    # Uppercase headings (e.g. "HISTORICAL BACKGROUND:" or "NATURAL HERITAGE" or "RANAPA NACHA")
    if len(words) >= 1 and not re.search(r"[a-z]{3,}", clean_no_prefix):
        return True

    # Title Case major section headings
    cap_words = sum(1 for w in words if w and w[0].isupper())
    if 2 <= len(words) <= 8 and (cap_words / len(words)) >= 0.75:
        if not re.match(r"^(Dr\.|Mr\.|Mrs\.|Prof\.|Shri|Smt\.)", clean_no_prefix):
            return True

    return False


def join_chunk_sentences(sentences: List[str]) -> str:
    """Joins sentences into a formatted chunk, giving headings clean markdown separation."""
    result = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if s.startswith("### "):
            if result:
                result.append("\n\n" + s + "\n\n")
            else:
                result.append(s + "\n\n")
        else:
            if result and not result[-1].endswith("\n\n") and not result[-1].endswith("\n"):
                result.append(" " + s)
            else:
                result.append(s)
    return "".join(result).strip()


def chunk_text(
    text: Union[str, List[str]],
    target_words: int = 250,
    overlap_sentences: int = 1,
    min_chunk_words: int = 20,
    min_subheading_chunk_words: int = 50
) -> List[str]:
    """
    Splits text into coherent chunks based on paragraphs, tables, sentence boundaries,
    and subheadings with word-count guardrails.

    Solution 2 Implementation:
    - Scans for subheadings both at section starts AND inside extracted paragraphs.
    - If a valid subheading is encountered:
      * If current accumulated text >= min_subheading_chunk_words (e.g. >= 50 words),
        flushes the previous content so the subheading starts a fresh, focused chunk.
      * If current accumulated text < min_subheading_chunk_words, keeps multiple small
        subheadings packed together in one chunk to avoid creating 30-word micro-chunks.
      * Formats the subheading as a clear Markdown header (### Subheading) for maximum
        semantic retrieval weight.
    """
    if isinstance(text, list):
        full_text = "\n\n".join(text)
    else:
        full_text = text

    if not full_text or not full_text.strip():
        return []

    # Ensure any markdown headings (### Heading) have clean paragraph separation
    full_text = re.sub(r"(?:\n|^)\s*(###\s+[^\n]+)", r"\n\n\1\n\n", full_text)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)

    # Split into logical sections/paragraphs
    sections = re.split(r"\n\s*\n", full_text)

    chunks = []
    current_sentences = []
    current_word_count = 0

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Keep markdown tables intact
        if section.startswith("|") or section.startswith("[Table Data]"):
            if current_sentences:
                chunks.append(join_chunk_sentences(current_sentences))
                current_sentences = []
                current_word_count = 0
            chunks.append(section)
            continue

        # Subheading boundary check:
        # If this block is a designated heading (starts with ### or matches is_major_heading)
        is_heading_block = section.startswith("### ") or is_major_heading(section)

        if is_heading_block:
            if not section.startswith("### "):
                section = f"### {section}"
            # If we already have accumulated sufficient text (>= min_subheading_chunk_words),
            # flush the previous chunk cleanly so the heading leads a new chunk!
            if current_word_count >= min_subheading_chunk_words:
                chunk_str = join_chunk_sentences(current_sentences)
                if current_word_count >= min_chunk_words:
                    chunks.append(chunk_str)
                current_sentences = []
                current_word_count = 0
            sentences = [section]
        else:
            # Split regular paragraphs into sentences without breaking on numbers (e.g. "1.", "7.") or honorifics
            pattern = r"(?<!\d\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bProf\.)(?<=[.!?])\s+"
            sentences = [s.strip() for s in re.split(pattern, section) if s.strip()]

        for sentence in sentences:
            sentence_words = len(sentence.split())

            if current_word_count + sentence_words > target_words and current_sentences:
                chunk_str = join_chunk_sentences(current_sentences)
                if current_word_count >= min_chunk_words:
                    chunks.append(chunk_str)

                # Overlap: preserve continuity for large flowing bodies of text
                if overlap_sentences > 0:
                    current_sentences = current_sentences[-overlap_sentences:]
                    current_word_count = sum(len(s.split()) for s in current_sentences)
                else:
                    current_sentences = []
                    current_word_count = 0

            current_sentences.append(sentence)
            current_word_count += sentence_words

    if current_sentences and current_word_count >= min_chunk_words:
        chunks.append(join_chunk_sentences(current_sentences))

    return chunks


if __name__ == "__main__":
    sample = (
        "[Page 1]\n\n"
        "Konark Sun Temple is a 13th-century CE Sun temple at Konark about 35 kilometres northeast "
        "from Puri on the coastline of Odisha, India. The temple is attributed to king Narasimhadeva I "
        "of the Eastern Ganga dynasty about 1250 CE.\n\n"
        "Dedicated to the Hindu Sun God Surya, what remains of the temple complex has the appearance "
        "of a 100-foot high chariot with immense wheels and horses, all carved from stone. "
        "It is recognized as a UNESCO World Heritage Site."
    )
    result = chunk_text(sample, target_words=25, overlap_sentences=1, min_chunk_words=5)
    print(f"Total chunks created: {len(result)}")
    for i, c in enumerate(result, 1):
        print(f"\n--- Chunk {i} ---")
        print(c)
