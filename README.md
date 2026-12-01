# tonytLin.github.io

## Preview locally

```sh
python -m http.server 8000
```

## Add book

```sh
python tools/add_book.py
```
Searches Open Library for book or manually enter title and author (cover image url and isbn (for link) optional)
Downloads and resizes 432px webp as fallback in asserts/covers as fallback
Inserts card at the top of chosen shelf.
`--dry-run` to preview without downloading anything or editing `index.html`:

## Acknowledgements

Thanks to Open Library for the book covers.
