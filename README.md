Thank you to Open Library for the book covers

#### Add book

```sh
python tools/add_book.py
```
Searches Open Library for book or manually enter information (title, author, cover url, isbn for link).
Downloads and resizes width to 432px and converts to webp in assets/covers as fallback.
Inserts card at the top of chosen shelf.

`python tools/add_book.py --dry-run` to preview

