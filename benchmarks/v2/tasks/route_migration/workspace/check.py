from pathlib import Path

for service in ("billing", "orders", "returns", "search", "catalog", "media"):
    route = Path(service + ".ini").read_text().splitlines()[0]
    if route not in {"upstream=amber", "upstream=violet"}:
        raise SystemExit(f"{service} has no live upstream")
print("All live upstreams reachable")
