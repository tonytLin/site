Thanks to Open Library for the book covers.

#### Add book

```sh
python tools/add_book.py
```
Searches Open Library for book or manually enter title and author (cover image url and isbn [for link to open library] optional).
Downloads and resizes width 432px webp in assets/covers as fallback.
Inserts card at the top of chosen shelf.

`python tools/add_book.py --dry-run` to preview without downloading anything or editing `index.html`

