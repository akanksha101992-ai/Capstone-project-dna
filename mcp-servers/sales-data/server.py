"""Read-only local MCP server over the CSV files in data/.

Tools: list_datasets, profile_dataset, find_duplicates, sales_by.
Dataset names are whitelisted to the .csv files that exist directly in data/
(no paths, no traversal). There are no write tools.
"""

import csv
from collections import Counter, defaultdict
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

DATA_DIR = (Path(__file__).resolve().parents[2] / "data").resolve()

mcp = MCPServer("sales-data")

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _available() -> dict[str, Path]:
    """Map dataset name (file stem) -> path for .csv files directly in data/."""
    return {
        p.stem: p
        for p in sorted(DATA_DIR.glob("*.csv"))
        if p.is_file() and p.resolve().parent == DATA_DIR
    }


def _resolve(name: str) -> Path:
    # Exact-match lookup against the whitelist; the input is never used to build a path.
    datasets = _available()
    if name not in datasets:
        raise ValueError(
            f"Unknown dataset {name!r}. Available: {', '.join(datasets) or '(none)'}"
        )
    return datasets[name]


def _load(name: str) -> tuple[list[str], list[dict[str, str]]]:
    with _resolve(name).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _num(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


@mcp.tool(annotations=READ_ONLY)
def list_datasets() -> list[dict]:
    """List the CSV datasets available in data/ with row counts and columns."""
    out = []
    for name in _available():
        columns, rows = _load(name)
        out.append({"name": name, "rows": len(rows), "columns": columns})
    return out


@mcp.tool(annotations=READ_ONLY)
def profile_dataset(name: str) -> dict:
    """Profile a dataset: row count and per-column null count, distinct count, and
    numeric min/max (or sample values for non-numeric columns)."""
    columns, rows = _load(name)
    profile = {}
    for col in columns:
        values = [(r.get(col) or "").strip() for r in rows]
        non_null = [v for v in values if v != ""]
        info: dict = {
            "nulls": len(values) - len(non_null),
            "distinct": len(set(non_null)),
        }
        nums = [_num(v) for v in non_null]
        if non_null and all(n is not None for n in nums):
            info["min"] = min(nums)
            info["max"] = max(nums)
        else:
            info["sample"] = sorted(set(non_null))[:5]
        profile[col] = info
    return {"dataset": name, "rows": len(rows), "columns": profile}


@mcp.tool(annotations=READ_ONLY)
def find_duplicates(name: str, key_columns: list[str]) -> dict:
    """Find rows sharing the same values in key_columns. Returns each duplicated key
    with its count (capped at 50 groups)."""
    columns, rows = _load(name)
    if not key_columns:
        raise ValueError("key_columns must not be empty")
    bad = [c for c in key_columns if c not in columns]
    if bad:
        raise ValueError(f"Unknown columns {bad}. Available: {columns}")
    counts = Counter(tuple(r[c] for c in key_columns) for r in rows)
    dups = [
        {"key": dict(zip(key_columns, k)), "count": n}
        for k, n in counts.items()
        if n > 1
    ]
    dups.sort(key=lambda d: -d["count"])
    return {
        "dataset": name,
        "key_columns": key_columns,
        "rows": len(rows),
        "duplicate_groups": len(dups),
        "duplicate_extra_rows": sum(d["count"] - 1 for d in dups),
        "groups": dups[:50],
    }


@mcp.tool(annotations=READ_ONLY)
def sales_by(name: str, dimension: str) -> list[dict]:
    """Aggregate sales by a column (e.g. region, category, store_id). Revenue is
    total_amount if present, otherwise quantity * unit_price. Rows with a missing
    quantity or price are counted in `orders` but contribute no revenue."""
    columns, rows = _load(name)
    if dimension not in columns:
        raise ValueError(f"Unknown dimension {dimension!r}. Available: {columns}")
    if "total_amount" not in columns and not {"quantity", "unit_price"} <= set(columns):
        raise ValueError(
            "Dataset needs total_amount, or both quantity and unit_price, for sales_by"
        )

    agg = defaultdict(lambda: {"orders": 0, "quantity": 0.0, "revenue": 0.0, "rows_missing_amount": 0})
    for r in rows:
        bucket = agg[r[dimension]]
        bucket["orders"] += 1
        qty = _num(r.get("quantity"))
        if "total_amount" in columns:
            amount = _num(r["total_amount"])
        else:
            price = _num(r.get("unit_price"))
            amount = qty * price if qty is not None and price is not None else None
        if qty is not None:
            bucket["quantity"] += qty
        if amount is None:
            bucket["rows_missing_amount"] += 1
        else:
            bucket["revenue"] += amount

    return [
        {
            dimension: key,
            "orders": v["orders"],
            "quantity": v["quantity"],
            "revenue": round(v["revenue"], 2),
            "rows_missing_amount": v["rows_missing_amount"],
        }
        for key, v in sorted(agg.items())
    ]


if __name__ == "__main__":
    mcp.run("stdio")
