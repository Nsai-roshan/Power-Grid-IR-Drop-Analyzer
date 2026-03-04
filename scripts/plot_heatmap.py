import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_grid(csv_path: Path, metric: str) -> np.ndarray:
    rows = []
    cols = []
    values = []

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for record in reader:
            rows.append(int(record["row"]))
            cols.append(int(record["col"]))
            values.append(float(record[metric]))

    if not rows or not cols:
        raise ValueError("CSV file is empty.")

    grid = np.zeros((max(rows) + 1, max(cols) + 1), dtype=float)
    for row, col, value in zip(rows, cols, values):
        grid[row, col] = value

    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot an IR-drop heatmap from voltages.csv.")
    parser.add_argument("--input", required=True, help="Path to voltages.csv")
    parser.add_argument("--output", default="heatmap.png", help="Output image path")
    parser.add_argument(
        "--metric",
        choices=["voltage_v", "ir_drop_v", "violation"],
        default="ir_drop_v",
        help="Which CSV column to visualize",
    )
    parser.add_argument("--title", default=None, help="Custom plot title")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    grid = load_grid(input_path, args.metric)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmap = "viridis" if args.metric == "voltage_v" else "hot"
    title = args.title or f"Power Grid {args.metric}"

    plt.figure(figsize=(8, 6))
    plt.imshow(grid, origin="lower", cmap=cmap, aspect="auto")
    plt.colorbar(label=args.metric)
    plt.xlabel("Column")
    plt.ylabel("Row")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
