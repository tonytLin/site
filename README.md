# tonytLin.github.io

## Preview locally

```sh
python3 -m http.server 8000
```

## Structure

| Path | Purpose |
| --- | --- |
| `index.html` | The site: sections (Math, Literature, …) of clickable book tiles |
| `404.html` | Custom not-found page |
| `books/` | Book specific page |
| `assets/css/theme.css` | All layout and colour decisions |
| `assets/css/fonts.css` | `@font-face` rules for the self-hosted fonts |
| `assets/fonts/` | Crimson Pro (body) + Merriweather (headings) woff2 files (SIL OFL 1.1, see `*-OFL.txt`) |
| `assets/covers/` | Book cover images (4:5 portrait; `template.svg` is a fallback) |
| `assets/favicon.*`, `assets/apple-touch-icon.png` | Favicons (ICO, PNG, Apple touch icon) |
| `.nojekyll` | Tells GitHub Pages to serve files as-is, without Jekyll |

## Editing the book grid

Each shelf is a `<section class="book_section">` with an `<h2 class="page_title">` followed by
a `<ul class="book_grid">`. Every book is an `<li class="book_card">` inside that list, and the
whole card is one link, so the `<a>` wraps the cover, title, and author.

The spacing is set by `.book_grid` (heading to grid) and `.book_section + .book_section`
(space between shelves) in `assets/css/theme.css`.

- **Cover** — point `src` at your image in `assets/covers/` (JPG, PNG, or SVG).
  Covers are displayed in a 4:5 frame; other ratios are center-cropped by `object-fit: cover`.
- **Link** — point `href` at `/books/*.html/`. Linked cards show a
  small arrow on the cover and lift on hover; a card with a bare `<a class="book_card_link">`
  (no `href`) stays unlinked and shows neither.
- **Text** — update `.book_card_title` and `.book_card_author`.
- **Rating** — add `<span class="book_card_rating">8 / 10</span>` after the author on
  books you have rated. It renders as a small badge at the bottom of the card; books without
  one keep the same card height.
- **Add or remove** — copy or delete a whole `<li>` block.
- **Add a section** — copy a whole `<section class="book_section">`, change its heading id and
  `aria-labelledby`, then fill in the cards.

