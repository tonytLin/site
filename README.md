# tonytLin.github.io

## Preview locally

```sh
python3 -m http.server 8000
```

## Add a book

```sh
python3 tools/add_book.py
```

Searches Open Library, downloads the cover (converted to 432px-wide WebP with `ffmpeg`), and
inserts the card at the top of the shelf you choose. When you enter a book manually, it also
asks for an optional cover image URL. Use `--dry-run` to preview without writing anything.

