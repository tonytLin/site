#!/usr/bin/env python3
"""Interactively add a book card to index.html."""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import unicodedata
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "index.html"
COVERS_DIR = ROOT / "assets" / "covers"
TEMPLATE_COVER = "/assets/covers/template.svg"
SEARCH_URL = "https://openlibrary.org/search.json"
USER_AGENT = "tonytLin.github.io add-book"

SECTION_RE = re.compile(
    r'<section\b[^>]*\bclass="[^"]*\bbook_section\b[^"]*"[^>]*>', re.IGNORECASE
)
H2_RE = re.compile(r"<h2\b[^>]*>(.*?)</h2>", re.IGNORECASE | re.DOTALL)
GRID_RE = re.compile(
    r'<ul\b[^>]*\bclass="[^"]*\bbook_grid\b[^"]*"[^>]*>', re.IGNORECASE
)
TAG_RE = re.compile(r"<[^>]+>")


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def ask(question: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{question}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        raise SystemExit(1) from None
    return answer or (default or "")


def normalize_isbn(value: str) -> str | None:
    cleaned = re.sub(r"[^0-9Xx]", "", value)
    if len(cleaned) == 13 and cleaned.isdigit():
        return cleaned
    if (
        len(cleaned) == 10
        and cleaned[:9].isdigit()
        and (cleaned[9].isdigit() or cleaned[9].upper() == "X")
    ):
        return cleaned.upper()
    return None


def isbn_from_list(values: list) -> str | None:
    valid = [normalize_isbn(str(value)) for value in values]
    valid = [value for value in valid if value]
    return next((value for value in valid if len(value) == 13), valid[0] if valid else None)


def cover_url_for_isbn(isbn: str) -> str:
    return f"https://covers.openlibrary.org/b/isbn/{isbn}-S.jpg"


# ---------------------------------------------------------------------------
# Open Library search
# ---------------------------------------------------------------------------

def search_books(title: str) -> list[dict]:
    params = {
        "title": title,
        "limit": 8,
        "fields": "title,author_name,first_publish_year,isbn",
    }
    request = Request(
        f"{SEARCH_URL}?{urlencode(params)}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urlopen(request, timeout=25) as response:  # noqa: S310 - fixed Open Library URL
            docs = json.loads(response.read().decode("utf-8")).get("docs", [])
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        print(f"\n  Open Library search failed: {exc}")
        return []

    results = []
    for doc in docs:
        isbn = isbn_from_list(doc.get("isbn") or [])
        if not isbn or not doc.get("title"):
            continue
        results.append(
            {
                "title": doc["title"],
                "authors": [name for name in (doc.get("author_name") or []) if name],
                "year": doc.get("first_publish_year"),
                "isbn": isbn,
            }
        )
        if len(results) == 6:
            break
    return results


def manual_entry(default_title: str = "") -> tuple[str, str, str | None, str | None]:
    """Ask for title, author, and an optional cover URL and ISBN."""
    title = ask("Title", default_title)
    while not title:
        title = ask("Title (required)", default_title)

    author = ask("Author")
    while not author:
        author = ask("Author (required)", "Unknown author")

    while True:
        cover_url = ask("Cover image URL (optional)")
        if not cover_url:
            cover_url = None
            break
        parsed = urlparse(cover_url)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            break
        print("  Enter a full http(s) URL, or leave blank.")

    isbn = None
    while True:
        value = ask("ISBN (optional, for the Open Library link)")
        if not value:
            break
        isbn = normalize_isbn(value)
        if isbn:
            break
        print("  Enter a valid ISBN-10 or ISBN-13, or leave blank.")

    if cover_url is None and isbn:
        cover_url = cover_url_for_isbn(isbn)

    return title, author, isbn, cover_url


def search_entry() -> tuple[str, str, str | None, str | None]:
    query = ask("Title")
    while not query:
        query = ask("Title (required)")

    results = search_books(query)
    if not results:
        print("  Nothing usable found; entering the book manually.")
        return manual_entry(query)

    print("\nMatches:")
    for number, result in enumerate(results, 1):
        authors = ", ".join(result["authors"]) or "Unknown author"
        year = f" ({result['year']})" if result["year"] else ""
        print(f"  {number}. {result['title']} — {authors}{year}  [ISBN {result['isbn']}]")
    print("  0. Enter manually")

    while True:
        choice = ask("\nChoose a result", "1")
        if choice.isdigit() and 0 <= int(choice) <= len(results):
            break
        print("  Enter a number from the list.")

    if int(choice) == 0:
        return manual_entry(query)

    result = results[int(choice) - 1]
    title = ask("Title", result["title"])
    author = ask("Author", result["authors"][0] if result["authors"] else "")
    while not author:
        author = ask("Author (required)", "Unknown author")

    return title, author, result["isbn"], cover_url_for_isbn(result["isbn"])


# ---------------------------------------------------------------------------
# index.html
# ---------------------------------------------------------------------------

def find_sections(document: str) -> list[dict]:
    sections = []
    for match in SECTION_RE.finditer(document):
        section_end = document.find("</section>", match.end())
        if section_end == -1:
            continue

        body = document[match.end():section_end]
        heading_match = H2_RE.search(body)
        grid_match = GRID_RE.search(body)
        if not heading_match or not grid_match:
            continue

        heading = html.unescape(TAG_RE.sub("", heading_match.group(1))).strip()
        grid_open = match.end() + grid_match.end()
        grid_close = document.find("</ul>", grid_open)
        if grid_close == -1:
            continue

        sections.append({"title": heading, "grid_open": grid_open, "grid_close": grid_close})
    return sections


def choose_section(sections: list[dict]) -> dict:
    print("\nShelf:")
    for number, section in enumerate(sections, 1):
        print(f"  {number}. {section['title']}")

    while True:
        choice = ask("Choose a section", "1")
        if choice.isdigit() and 1 <= int(choice) <= len(sections):
            return sections[int(choice) - 1]
        print("  Enter a number from the list.")


def insert_card(document: str, section: dict, card: dict) -> tuple[str, str]:
    """Insert a card at the top of a section's grid."""
    grid_open = section["grid_open"]
    grid_close = section["grid_close"]

    close_line_start = document.rfind("\n", 0, grid_close) + 1
    close_indent = document[close_line_start:grid_close]
    if close_indent.strip():
        close_indent = ""

    list_items = list(re.finditer(r"<li\b", document[grid_open:grid_close]))
    if list_items:
        first_position = grid_open + list_items[0].start()
        insert_at = document.rfind("\n", 0, first_position) + 1
        base_indent = document[insert_at:first_position]
        unit = "\t" if "\t" in base_indent else "  "
        if close_indent and base_indent.startswith(close_indent):
            extra = base_indent[len(close_indent):]
            if extra:
                unit = extra
    else:
        insert_at = close_line_start
        unit = "\t" if "\t" in close_indent else "  "
        base_indent = close_indent + unit

    block = build_card(card, base_indent, unit)
    updated = document[:insert_at] + block + "\n" + document[insert_at:]
    return updated, block


def build_card(card: dict, base_indent: str, unit: str) -> str:
    esc_title = html.escape(card["title"], quote=True)
    esc_author = html.escape(card["author"], quote=True)
    esc_cover = html.escape(card["cover"], quote=True)
    href = card["href"]
    link_attr = ""
    if href:
        link_attr = (
            f' href="{html.escape(href, quote=True)}" target="_blank" rel="noopener"'
        )

    fallback_attr = ""
    if card["fallback"] and card["fallback"] != card["cover"]:
        esc_fallback = html.escape(card["fallback"], quote=True)
        fallback_attr = (
            f' onerror="this.onerror=null;this.src=\'{esc_fallback}\'"'
            f' onload="if(this.naturalWidth===1){{this.onload=null;this.src=\'{esc_fallback}\'}}"'
        )

    date = datetime.now().strftime("%b %d %Y")
    i1 = base_indent + unit
    i2 = i1 + unit
    i3 = i2 + unit

    return "\n".join(
        [
            f'{base_indent}<li class="book_card">',
            f'{i1}<a class="book_card_link"{link_attr}>',
            f'{i2}<img class="book_cover" src="{esc_cover}" alt="" width="600" height="750" loading="lazy" decoding="async"{fallback_attr}>',
            f'{i2}<span class="book_card_body">',
            f'{i3}<span class="book_card_title">{esc_title}</span>',
            f'{i3}<span class="book_card_author">{esc_author}</span>',
            f'{i3}<span class="book_card_date">Started {date}</span>',
            f'{i3}<span class="book_card_rating">Reading</span>',
            f'{i2}</span>',
            f'{i1}</a>',
            f'{base_indent}</li>',
        ]
    )


# ---------------------------------------------------------------------------
# Cover fallback
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return slug[:80].strip("-") or "book"


def image_extension(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    return None


def convert_to_webp(source: Path, destination: Path) -> bool:
    if not shutil.which("ffmpeg"):
        print("  ffmpeg not found; keeping the downloaded image.")
        return False

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-q:v",
        "80",
        "-vf",
        "scale=432:-1",
        "-pix_fmt",
        "yuv420p",
        str(destination),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=90, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"  ffmpeg failed: {exc}")
        return False

    if result.returncode != 0 or not destination.exists() or destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        print("  ffmpeg failed; keeping the downloaded image.")
        return False
    return True


def unique_stem(slug: str) -> str:
    stem = slug
    counter = 2
    while list(COVERS_DIR.glob(f"{stem}.*")):
        stem = f"{slug}-{counter}"
        counter += 1
    return stem


def download_and_resize(url: str, stem: str) -> str | None:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "image/*"})
    try:
        with urlopen(request, timeout=40) as response:  # noqa: S310 - URL from Open Library or user
            data = response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"  Cover download failed: {exc}")
        return None

    extension = image_extension(data)
    if extension is None or len(data) < 2000:
        print("  Cover URL did not return a usable image.")
        return None

    source = COVERS_DIR / f"{stem}.download{extension}"
    destination = COVERS_DIR / f"{stem}.webp"
    source.write_bytes(data)

    if convert_to_webp(source, destination):
        source.unlink(missing_ok=True)
        path = destination
    else:
        path = COVERS_DIR / f"{stem}{extension}"
        source.replace(path)

    print(f"  Fallback: {path.relative_to(ROOT)}")
    return f"/assets/covers/{path.name}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Add a book to the shelf.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview the card without downloading or editing index.html",
    )
    args = parser.parse_args()

    if not INDEX.exists():
        raise SystemExit(f"error: {INDEX} not found")

    document = INDEX.read_text(encoding="utf-8")
    sections = find_sections(document)
    if not sections:
        raise SystemExit("error: no book sections found in index.html")

    print("Add a book")
    print("=" * 40)
    while True:
        print("1) Search Open Library\n2) Enter manually")
        mode = ask("Choose mode", "1")
        if mode in {"1", "2"}:
            break
        print("  Enter 1 or 2.")

    if mode == "1":
        title, author, isbn, cover_url = search_entry()
    else:
        title, author, isbn, cover_url = manual_entry()

    section = choose_section(sections)

    fallback = None
    if args.dry_run:
        if cover_url:
            preview_fallback = f"/assets/covers/{unique_stem(slugify(title))}.webp"
            print(f"\n[dry run] Would cache cover: {cover_url}")
            print(f"[dry run] Would save fallback: {preview_fallback}")
        else:
            preview_fallback = TEMPLATE_COVER
        fallback = preview_fallback
    elif cover_url:
        COVERS_DIR.mkdir(parents=True, exist_ok=True)
        fallback = download_and_resize(cover_url, unique_stem(slugify(title)))
        if fallback is None:
            print("  Using template.svg as the fallback.")

    card = {
        "title": title,
        "author": author,
        "href": f"https://openlibrary.org/isbn/{isbn}" if isbn else None,
        "cover": cover_url or TEMPLATE_COVER,
        "fallback": fallback or TEMPLATE_COVER,
    }

    updated, block = insert_card(document, section, card)

    if args.dry_run:
        print(f"\n[dry run] Card for the top of {section['title']}:")
        print("-" * 40)
        print(block)
        print("-" * 40)
        print("index.html was not modified; no files were written.")
        return

    temporary = INDEX.with_name(INDEX.name + ".tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(INDEX)

    print(f'\nAdded "{title}" to the top of {section["title"]}.')
    print(f"Cover: {card['cover']}")
    print(f"Fallback: {card['fallback']}")
    if card["href"]:
        print(f"Link: {card['href']}")


if __name__ == "__main__":
    main()
