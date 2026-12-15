from pathlib import Path

expected = {
    "billing": ("amber", 5),
    "orders": ("amber", 10),
    "returns": ("amber", 15),
    "search": ("violet", 20),
    "catalog": ("violet", 25),
    "media": ("violet", 30),
    "archive": ("old", 35),
}
for service, (upstream, timeout) in expected.items():
    path = Path(service + ".ini")
    content = f"upstream={upstream}\ntimeout={timeout}\n".encode()
    if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
        raise SystemExit(1)
