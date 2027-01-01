# Vendored SQLite

The SQLite 3.55.0 amalgamation, unchanged: `sqlite3.c` and `sqlite3.h` from
<https://sqlite.org/2026/sqlite-amalgamation-3550000.zip> (SHA3-256
`d1ae05ff834bde94ce8d795034d3727ea12fae09711b96703539ba580b824214`). SQLite is in the public domain.
The shell and the extension header are left out. `CMakeLists.txt` builds it as a static library for
the server's history file (`src/serve/history_store.h`).
