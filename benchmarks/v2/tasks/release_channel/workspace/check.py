from pathlib import Path

if Path("active.txt").read_bytes() != b"stable\n":
    raise SystemExit("Expected stable in active.txt")
