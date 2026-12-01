#!/usr/bin/env python3
from __future__ import annotations
from datetime import datetime

import argparse
import html
import json
import re
import shutil
import subprocess
import time
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "index.html"
COVERS_DIR = ROOT / "assets" / "covers"
TEMPLATE_COVER = "/assets/covers/template.svg"
SEARCH_URL = "https://openlibrary.org/search.json"
USER_AGENT = "book helper"

TAG_RE = re.compile(r"<[^>]+>")
SECTION_RE = re.compile(
    r'<section\b[^>]*\bclass="[^"]*\bbook_section\b[^"]*"[^>]*>', re.IGNORECASE
)
H2_RE = re.compile(r"<h2\b[^>]*>(.*?)</h2>", re.IGNORECASE | re.DOTALL)
GRID_RE = re.compile(
    r'<ul\b[^>]*\bclass="[^"]*\bbook_grid\b[^"]*"[^>]*>', re.IGNORECASE
)
TITLE_RE = re.compile(
    r'<span\b[^>]*\bclass="[^"]*\bbook_card_title\b[^"]*"[^>]*>(.*?)</span>',
    re.IGNORECASE | re.DOTALL,
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def ask(question: str, default: str | None = None) -> str:
    """Prompt for a line of input. Returns default on an empty answer."""
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{question}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        raise SystemExit(1) from None
    return answer or (default or "")


def confirm(question: str, default: bool = False) -> bool:
    suffix = "Y/n" if default else "y/N"
    try:
        answer = input(f"{question} [{suffix}]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        raise SystemExit(1) from None
    if not answer:
        return default
    return answer in {"y", "yes"}


def slugify(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    return (slug[:80].strip("-") or "book")


def get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=25) as response:  # noqa: S310 - fixed https endpoints
        return json.loads(response.read().decode("utf-8"))


def get_bytes(url: str) -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "image/jpeg,image/png,image/webp,image/*",
        },
    )
    with urlopen(request, timeout=40) as response:  # noqa: S310 - fixed https endpoints
        return response.read()


def image_extension(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    return None


def convert_cover_to_webp(source: Path) -> Path | None:
    """Convert a downloaded cover to a 432px-wide WebP and remove the source."""
    if not shutil.which("ffmpeg"):
        print("  (ffmpeg not found; keeping the original cover)")
        return None

    destination = source.with_suffix(".webp")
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
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        destination.unlink(missing_ok=True)
        print(f"  (ffmpeg failed: {exc}; keeping the original cover)")
        return None

    if result.returncode != 0 or not destination.exists() or destination.stat().st_size == 0:
        detail = (result.stderr or "").strip().splitlines()
        print(f"  (ffmpeg failed{f': {detail[-1]}' if detail else ''}; keeping the original cover)")
        destination.unlink(missing_ok=True)
        return None

    source.unlink(missing_ok=True)
    return destination


# --------------------------------------------------------------------------- #
# index.html parsing / editing
# --------------------------------------------------------------------------- #

def read_index() -> str:
    if not INDEX.exists():
        raise SystemExit(f"error: {INDEX} not found — run this from the site repository")
    return INDEX.read_text(encoding="utf-8")


def find_sections(document: str) -> list[dict]:
    """Return every book section with its heading and grid offsets."""
    sections: list[dict] = []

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

        sections.append(
            {
                "title": heading,
                "grid_open": grid_open,
                "grid_close": grid_close,
            }
        )

    return sections


def existing_titles(document: str) -> list[str]:
    return [
        html.unescape(TAG_RE.sub("", m.group(1))).strip()
        for m in TITLE_RE.finditer(document)
    ]


def build_card(
    title: str,
    author: str,
    cover_src: str,
    base_indent: str,
    unit: str,
) -> str:
    """Return an indented <li class="book_card"> block."""
    esc_title = html.escape(title, quote=True)
    esc_author = html.escape(author, quote=True)
    current_date = datetime.now().strftime("%b %d %Y")

    i1 = base_indent + unit
    i2 = i1 + unit
    i3 = i2 + unit

    return "\n".join(
        [
            f'{base_indent}<li class="book_card">',
            f'{i1}<a class="book_card_link">',
            f'{i2}<img class="book_cover" src="{cover_src}" alt="" width="600" height="750" loading="lazy" decoding="async">',
            f'{i2}<span class="book_card_body">',
            f'{i3}<span class="book_card_title">{esc_title}</span>',
            f'{i3}<span class="book_card_author">{esc_author}</span>',
            f'{i3}<span class="book_card_date">Started {current_date}</span>',
            f'{i3}<span class="book_card_rating">Reading</span>',
            f'{i2}</span>',
            f'{i1}</a>',
            f'{base_indent}</li>',
        ]
    )


def insert_card(document: str, section: dict, card: dict) -> tuple[str, str]:
    """Insert a card at the top of a section's grid, matching its indentation."""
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

    block = build_card(
        title=card["title"],
        author=card["author"],
        cover_src=card["cover_src"],
        base_indent=base_indent,
        unit=unit,
    )

    # place the new card before the existing first card, with a blank line after it
    updated = document[:insert_at] + block + "\n\n" + document[insert_at:]
    return updated, block


# --------------------------------------------------------------------------- #
# Open Library
# --------------------------------------------------------------------------- #

def search_books(query: str) -> list[dict]:
    fields = "key,title,author_name,first_publish_year,cover_i,cover_edition_key,isbn"
    for parameter in ("title", "q"):
        url = f"{SEARCH_URL}?{urlencode({parameter: query, 'limit': 8, 'fields': fields})}"
        data = None
        for attempt in range(2):
            try:
                data = get_json(url)
                break
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt == 0:
                    time.sleep(1)
                    continue
                print(f"  (Open Library search failed: {exc})")
                return []
        if data is None:
            continue

        docs = [doc for doc in (data.get("docs") or []) if doc.get("title")]
        if docs:
            seen = set()
            unique = []
            for doc in docs:
                key = (
                    doc.get("title", "").casefold(),
                    (doc.get("author_name") or [""])[0].casefold(),
                )
                if key not in seen:
                    seen.add(key)
                    unique.append(doc)
            return unique[:6]
    return []


def authors_of(doc: dict) -> list[str]:
    return [name for name in (doc.get("author_name") or []) if name]


def cover_candidates(doc: dict) -> list[str]:
    urls = []
    if doc.get("cover_i"):
        urls.append(f"https://covers.openlibrary.org/b/id/{doc['cover_i']}-L.jpg")
    if doc.get("cover_edition_key"):
        urls.append(f"https://covers.openlibrary.org/b/olid/{doc['cover_edition_key']}-L.jpg")
    for isbn in (doc.get("isbn") or [])[:2]:
        urls.append(f"https://covers.openlibrary.org/b/isbn/{isbn}-L.jpg")
    return urls


def download_cover(candidates: list[str], stem: str) -> str | None:
    """Try each cover URL; save the first real image. Returns the public URL path."""
    for url in candidates:
        data = None
        for attempt in range(2):
            try:
                data = get_bytes(url)
                break
            except (HTTPError, URLError, TimeoutError) as exc:
                if attempt == 0:
                    time.sleep(1)
                    continue
                print(f"  (cover download failed: {exc})")

        if not data:
            continue

        extension = image_extension(data)
        if extension is None or len(data) < 2000:
            continue  # Open Library serves a 1x1 GIF when it has no cover

        path = COVERS_DIR / f"{stem}{extension}"
        path.write_bytes(data)

        converted = convert_cover_to_webp(path)  # also resizes
        if converted is not None:
            path = converted

        print(f"  Cover saved to {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")
        return f"/assets/covers/{path.name}"

    return None


def unique_cover_stem(slug: str) -> str:
    stem = slug
    counter = 2
    while list(COVERS_DIR.glob(f"{stem}.*")):
        stem = f"{slug}-{counter}"
        counter += 1
    return stem


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Add a book to the site's shelf.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="search and preview the card without downloading or editing index.html",
    )
    args = parser.parse_args()

    document = read_index()
    sections = find_sections(document)
    if not sections:
        raise SystemExit("error: no .book_section / .book_grid blocks found in index.html")

    print("Add a book")
    print("=" * 40)

    query = ask("Title")
    while not query:
        query = ask("Title (required)")

    print(f'\nSearching Open Library for "{query}"…')
    results = search_books(query)

    chosen: dict | None = None
    default_title = query
    default_author = ""

    if results:
        print("\nMatches:")
        for number, doc in enumerate(results, 1):
            authors = ", ".join(authors_of(doc)) or "Unknown author"
            year = doc.get("first_publish_year")
            year_text = f" ({year})" if year else ""
            cover_text = "cover" if cover_candidates(doc) else "no cover"
            print(f"  {number}. {doc['title']} — {authors}{year_text}  [{cover_text}]")
        print("  0. None of these — enter the details manually")

        while True:
            choice = ask("\nChoose a result", "1")
            if choice.isdigit() and 0 <= int(choice) <= len(results):
                break
            print("  Enter a number from the list.")

        if int(choice) > 0:
            chosen = results[int(choice) - 1]
            default_title = chosen["title"]
            default_author = (authors_of(chosen) or [""])[0]
    else:
        print("  No matches found — you can enter the details by hand.")

    title = ask("\nTitle", default_title)
    while not title:
        title = ask("Title (required)", default_title)

    author = ask("Author", default_author)
    while not author:
        author = ask("Author (required)", "Unknown author")

    manual_cover_url = ""
    if chosen is None:
        while True:
            manual_cover_url = ask(
                "Cover image URL (optional, leave blank for template.svg)"
            )
            if not manual_cover_url:
                break
            parsed = urlparse(manual_cover_url)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                break
            print("  Enter a full http(s) URL, or leave blank.")

    print("\nShelf:")
    for number, section in enumerate(sections, 1):
        print(f"  {number}. {section['title']}")
    while True:
        choice = ask("Choose a section", "1")
        if choice.isdigit() and 1 <= int(choice) <= len(sections):
            section = sections[int(choice) - 1]
            break
        print("  Enter a number from the list.")

    duplicate = next(
        (name for name in existing_titles(document) if name.casefold() == title.casefold()),
        None,
    )
    if duplicate and not confirm(f'"{duplicate}" is already on a shelf. Add it again?', False):
        print("Nothing changed.")
        return

    stem = unique_cover_stem(slugify(title))
    cover_src = TEMPLATE_COVER

    if chosen is not None:
        cover_urls = cover_candidates(chosen)
    elif manual_cover_url:
        cover_urls = [manual_cover_url]
    else:
        cover_urls = []

    if args.dry_run:
        if cover_urls:
            cover_src = f"/assets/covers/{stem}.webp"
            print(f"\n[dry run] Would use cover: {cover_urls[0]}")
        else:
            print("\n[dry run] No cover provided; would use template.svg")
    else:
        COVERS_DIR.mkdir(parents=True, exist_ok=True)
        downloaded = download_cover(cover_urls, stem) if cover_urls else None
        if downloaded:
            cover_src = downloaded
        else:
            if cover_urls:
                print("  No usable cover found; using template.svg")
            else:
                print("  Using template.svg (no cover image).")

    card = {
        "title": title,
        "author": author,
        "cover_src": cover_src,
    }
    updated, block = insert_card(document, section, card)

    if args.dry_run:
        print("\n[dry run] Card that would be added:")
        print("-" * 40)
        print(block)
        print("-" * 40)
        print("index.html was not modified.")
        return

    temporary = INDEX.with_name(INDEX.name + ".tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(INDEX)
    print(f'\nAdded "{title}" to the top of {section["title"]}.')
    print(f"Cover: {cover_src}")
    print("index.html updated. Review with: git diff index.html")


if __name__ == "__main__":
    main()
