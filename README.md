# tonytLin.github.io

## Preview locally

```sh
python3 -m http.server 8000
```

## Add a book

```sh
python3 tools/add_book.py
```

Searches Open Library, downloads the cover (converted to 432px-wide WebP with `ffmpeg`), and inserts the card
into the shelf you choose; covers are resized to 432px and saved as WebP with `ffmpeg`.
Use `--dry-run` to preview without writing anything.

