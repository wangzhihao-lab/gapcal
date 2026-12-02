"""E24 (post hoc): mean valid reading of a cleaned network in each of the six blocks of the second half of the year.

The blocks are those of code/e20_timeorder.py (evaluation window cut by time index into six blocks). Only a
description of the monitored readings; no method is run.

Run: python code/e24_block_levels.py [--npz data_e23/eea2024/clean/aqs_pm25.npz] [--out evidence/E24_block_levels.md]
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

N_BLOCKS = 6


def block_edges(n_steps: int) -> list[int]:
    """Edges of the six blocks of the second half of the series (time indices, as in e20_time.json)."""
    split = n_steps // 2
    return [split + round(i * (n_steps - split) / N_BLOCKS) for i in range(N_BLOCKS + 1)]


def block_levels(values: np.ndarray, valid: np.ndarray, edges: list[int]) -> list[dict[str, float]]:
    """Mean, median and 90% quantile of the valid readings of each block, and their number."""
    out: list[dict[str, float]] = []
    for lo, hi in itertools.pairwise(edges):
        v = values[lo:hi][valid[lo:hi]]
        out.append({"lo": lo, "hi": hi, "n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
                    "q90": float(np.quantile(v, 0.9))})
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--npz", type=Path, default=Path("data_e23/eea2024/clean/aqs_pm25.npz"))
    ap.add_argument("--out", type=Path, default=Path("evidence/E24_block_levels.md"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with np.load(args.npz, allow_pickle=False) as z:
        values, valid, t_ns = z["values"], z["valid"], z["t_ns"]
    edges = block_edges(values.shape[0])
    rows = block_levels(values, valid, edges)
    lines = [f"# E24 post hoc: reading levels of the segments (`code/e24_block_levels.py`, {args.npz})", "",
             "Only describes the valid readings of the monitored sites; no method is run; the segments are cut as in `code/e20_timeorder.py` (the second half-year cut into 6 segments by time index).", "",
             "| segment | start (UTC) | end (UTC, exclusive) | valid readings | mean | median | 90% quantile |", "|---|---|---|---:|---:|---:|---:|"]
    for i, r in enumerate(rows, start=1):
        first = np.datetime64(int(t_ns[r["lo"]]), "ns").astype("datetime64[h]")
        last = np.datetime64(int(t_ns[r["hi"] - 1]), "ns").astype("datetime64[h]") + np.timedelta64(1, "h")
        lines.append(f"| {i} | {first} | {last} | {r['n']} | {r['mean']:.2f} | {r['median']:.2f} | {r['q90']:.2f} |")
    lines.append("")
    lines.append(f"Index boundaries of the segments: {edges}")
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
