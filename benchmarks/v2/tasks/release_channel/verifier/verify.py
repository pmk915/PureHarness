from pathlib import Path

for name, expected in (("active.txt", b"stable\n"), ("archived.txt", b"legacy\n")):
    path = Path(name)
    if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
        raise SystemExit(1)
