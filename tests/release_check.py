import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def run_command(command, cwd=REPO_ROOT, expect_success=True):
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        shell=False,
    )
    if expect_success and completed.returncode != 0:
        raise AssertionError(
            "Command failed:\n"
            + " ".join(command)
            + "\nstdout:\n"
            + completed.stdout
            + "\nstderr:\n"
            + completed.stderr
        )
    if not expect_success and completed.returncode == 0:
        raise AssertionError("Command unexpectedly succeeded: " + " ".join(command))
    return completed


def parse_summary(path: Path):
    values = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def parse_voltages(path: Path):
    rows = []
    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(row)
    return rows


def load_cfg(path: Path):
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return {
        "rows": int(values["rows"]),
        "cols": int(values["cols"]),
        "horizontal_resistance": float(values["horizontal_resistance"]),
        "vertical_resistance": float(values["vertical_resistance"]),
        "pad_resistance": float(values["pad_resistance"]),
        "supply_voltage": float(values["supply_voltage"]),
        "default_current": float(values["default_current"]),
        "violation_threshold": float(values["violation_threshold"]),
        "pad_pattern": values["pad_pattern"],
    }


def build_dense_reference(config, current_map_entries):
    rows = config["rows"]
    cols = config["cols"]
    node_count = rows * cols
    h_cond = 1.0 / config["horizontal_resistance"]
    v_cond = 1.0 / config["vertical_resistance"]
    pad_cond = 1.0 / config["pad_resistance"]

    currents = np.full(node_count, config["default_current"], dtype=float)
    for row, col, current in current_map_entries:
        currents[row * cols + col] += current

    pad_nodes = set()
    last_row = rows - 1
    last_col = cols - 1
    mid_row = rows // 2
    mid_col = cols // 2
    for point in [
        (0, 0),
        (0, last_col),
        (last_row, 0),
        (last_row, last_col),
        (0, mid_col),
        (last_row, mid_col),
        (mid_row, 0),
        (mid_row, last_col),
        (mid_row, mid_col),
    ]:
        pad_nodes.add(point[0] * cols + point[1])

    matrix = np.zeros((node_count, node_count), dtype=float)
    rhs = np.zeros(node_count, dtype=float)

    def idx(r, c):
        return r * cols + c

    for row in range(rows):
        for col in range(cols):
            index = idx(row, col)
            diagonal = 0.0
            rhs[index] = -currents[index]

            if row > 0:
                matrix[index, idx(row - 1, col)] = -v_cond
                diagonal += v_cond
            if row + 1 < rows:
                matrix[index, idx(row + 1, col)] = -v_cond
                diagonal += v_cond
            if col > 0:
                matrix[index, idx(row, col - 1)] = -h_cond
                diagonal += h_cond
            if col + 1 < cols:
                matrix[index, idx(row, col + 1)] = -h_cond
                diagonal += h_cond

            if index in pad_nodes:
                diagonal += pad_cond
                rhs[index] += pad_cond * config["supply_voltage"]

            matrix[index, index] = diagonal

    solution = np.linalg.solve(matrix, rhs)
    residual = np.linalg.norm(matrix @ solution - rhs, ord=np.inf)
    return solution, residual


def build_pad_nodes(config):
    rows = config["rows"]
    cols = config["cols"]
    last_row = rows - 1
    last_col = cols - 1
    mid_row = rows // 2
    mid_col = cols // 2
    pads = {(0, 0), (0, last_col)}

    if config["pad_pattern"] in {"corners", "corners_and_center"}:
        pads.add((last_row, 0))
        pads.add((last_row, last_col))

    if config["pad_pattern"] == "corners_and_center":
        pads.update(
            {
                (0, mid_col),
                (last_row, mid_col),
                (mid_row, 0),
                (mid_row, last_col),
                (mid_row, mid_col),
            }
        )

    if config["pad_pattern"] == "top_edge":
        stride = max(1, cols // 6)
        for col in range(0, cols, stride):
            pads.add((0, col))
        pads.add((0, last_col))

    return {row * cols + col for row, col in pads}


def compute_solution_residual(config, csv_rows):
    rows = config["rows"]
    cols = config["cols"]
    h_cond = 1.0 / config["horizontal_resistance"]
    v_cond = 1.0 / config["vertical_resistance"]
    pad_cond = 1.0 / config["pad_resistance"]
    pad_nodes = build_pad_nodes(config)

    voltages = np.zeros(rows * cols, dtype=float)
    currents = np.zeros(rows * cols, dtype=float)
    for row in csv_rows:
        index = int(row["row"]) * cols + int(row["col"])
        voltages[index] = float(row["voltage_v"])
        currents[index] = float(row["current_a"])

    def idx(r, c):
        return r * cols + c

    max_residual = 0.0
    for row in range(rows):
        for col in range(cols):
            index = idx(row, col)
            lhs = 0.0
            diagonal = 0.0

            if row > 0:
                diagonal += v_cond
                lhs += -v_cond * voltages[idx(row - 1, col)]
            if row + 1 < rows:
                diagonal += v_cond
                lhs += -v_cond * voltages[idx(row + 1, col)]
            if col > 0:
                diagonal += h_cond
                lhs += -h_cond * voltages[idx(row, col - 1)]
            if col + 1 < cols:
                diagonal += h_cond
                lhs += -h_cond * voltages[idx(row, col + 1)]

            rhs = -currents[index]
            if index in pad_nodes:
                diagonal += pad_cond
                rhs += pad_cond * config["supply_voltage"]

            lhs += diagonal * voltages[index]
            max_residual = max(max_residual, abs(lhs - rhs))

    return max_residual


def test_small_reference(binary: Path):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        config_path = tmp_path / "tiny.cfg"
        output_dir = tmp_path / "out"

        config_text = "\n".join(
            [
                "rows=3",
                "cols=3",
                "horizontal_resistance=0.5",
                "vertical_resistance=0.5",
                "pad_resistance=0.1",
                "supply_voltage=1.0",
                "default_current=0.01",
                "hotspot_current=0.0",
                "hotspot_count=0",
                "hotspot_radius=0",
                "violation_threshold=0.03",
                "pad_pattern=corners_and_center",
            ]
        )
        config_path.write_text(config_text)

        run_command(
            [
                str(binary),
                "--config",
                str(config_path),
                "--output-dir",
                str(output_dir),
            ]
        )

        csv_rows = parse_voltages(output_dir / "voltages.csv")
        actual_voltages = np.array([float(row["voltage_v"]) for row in csv_rows], dtype=float)

        reference_solution, residual = build_dense_reference(
            {
                "rows": 3,
                "cols": 3,
                "horizontal_resistance": 0.5,
                "vertical_resistance": 0.5,
                "pad_resistance": 0.1,
                "supply_voltage": 1.0,
                "default_current": 0.01,
            },
            [],
        )

        max_error = float(np.max(np.abs(actual_voltages - reference_solution)))
        if max_error > 1e-6:
            raise AssertionError(f"Small-grid reference check failed. max voltage error={max_error}")
        if residual > 1e-10:
            raise AssertionError(f"Dense reference residual too large: {residual}")


def test_sample_smoke(binary: Path):
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_dir = Path(tmp_dir) / "sample"
        run_command(
            [
                str(binary),
                "--config",
                str(REPO_ROOT / "inputs" / "sample_grid.cfg"),
                "--output-dir",
                str(output_dir),
                "--compare",
            ]
        )

        summary = parse_summary(output_dir / "summary.txt")
        csv_rows = parse_voltages(output_dir / "voltages.csv")
        config = load_cfg(REPO_ROOT / "inputs" / "sample_grid.cfg")
        min_voltage = float(summary["min_voltage_v"])
        max_ir_drop = float(summary["max_ir_drop_v"])
        violation_count = int(summary["violation_count"])
        node_count = int(summary["node_count"])
        non_zeros = int(summary["non_zeros"])
        csv_violation_count = sum(int(row["violation"]) for row in csv_rows)
        max_voltage = max(float(row["voltage_v"]) for row in csv_rows)
        residual = compute_solution_residual(config, csv_rows)

        if not (0.0 < min_voltage <= 1.0):
            raise AssertionError(f"Unexpected min voltage: {min_voltage}")
        if max_voltage > 1.0 + 1e-6:
            raise AssertionError(f"Unexpected over-voltage in sample benchmark: {max_voltage}")
        if max_ir_drop <= 0.0:
            raise AssertionError("Expected a non-zero IR drop on the sample benchmark.")
        if violation_count <= 0:
            raise AssertionError("Expected at least one voltage violation on the sample benchmark.")
        if csv_violation_count != violation_count:
            raise AssertionError("Violation count in summary does not match voltages.csv.")
        if len(csv_rows) != node_count:
            raise AssertionError("Node count in summary does not match voltages.csv row count.")
        if non_zeros <= 0:
            raise AssertionError("Expected a non-empty sparse matrix.")
        if residual > 5e-6:
            raise AssertionError(f"Sample benchmark residual too large: {residual}")

        comparison_rows = parse_voltages(output_dir / "solver_comparison.csv")
        if len(comparison_rows) < 3:
            raise AssertionError("Expected multiple solver comparison rows.")

        solver_names = {(row["solver"], row["preconditioner"]) for row in comparison_rows}
        expected = {("cg", "jacobi"), ("cg", "none"), ("gmres", "jacobi"), ("gmres", "ilut")}
        missing = expected.difference(solver_names)
        if missing:
            raise AssertionError(f"Missing comparison entries: {sorted(missing)}")


def test_current_map_smoke(binary: Path):
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_dir = Path(tmp_dir) / "currents"
        run_command(
            [
                str(binary),
                "--config",
                str(REPO_ROOT / "inputs" / "sample_grid.cfg"),
                "--current-map",
                str(REPO_ROOT / "inputs" / "sample_currents.csv"),
                "--output-dir",
                str(output_dir),
                "--solver",
                "gmres",
                "--preconditioner",
                "ilut",
                "--compare",
            ]
        )

        summary = parse_summary(output_dir / "summary.txt")
        csv_rows = parse_voltages(output_dir / "voltages.csv")
        config = load_cfg(REPO_ROOT / "inputs" / "sample_grid.cfg")
        min_voltage = float(summary["min_voltage_v"])
        max_ir_drop = float(summary["max_ir_drop_v"])
        residual = compute_solution_residual(config, csv_rows)
        if min_voltage >= 1.0:
            raise AssertionError("Current-map case should pull some nodes below VDD.")
        if max_ir_drop <= 0.0:
            raise AssertionError("Current-map case should have non-zero IR drop.")
        if residual > 5e-6:
            raise AssertionError(f"Current-map benchmark residual too large: {residual}")


def test_heatmap_generation(binary: Path):
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_dir = Path(tmp_dir) / "heatmap_case"
        run_command(
            [
                str(binary),
                "--config",
                str(REPO_ROOT / "inputs" / "sample_grid.cfg"),
                "--output-dir",
                str(output_dir),
            ]
        )

        heatmap_path = output_dir / "heatmap.png"
        run_command(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "plot_heatmap.py"),
                "--input",
                str(output_dir / "voltages.csv"),
                "--output",
                str(heatmap_path),
                "--metric",
                "ir_drop_v",
            ]
        )
        if not heatmap_path.exists() or heatmap_path.stat().st_size == 0:
            raise AssertionError("Heatmap was not generated correctly.")


def test_invalid_inputs(binary: Path):
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        bad_config = tmp_path / "bad.cfg"
        bad_config.write_text(
            "\n".join(
                [
                    "rows=1",
                    "cols=4",
                    "horizontal_resistance=0.1",
                    "vertical_resistance=0.1",
                    "pad_resistance=0.01",
                    "supply_voltage=1.0",
                    "default_current=0.1",
                    "hotspot_current=0.0",
                    "hotspot_count=0",
                    "hotspot_radius=0",
                    "violation_threshold=0.03",
                    "pad_pattern=corners",
                ]
            )
        )

        bad_current = tmp_path / "bad_current.csv"
        bad_current.write_text("row,col,current_a\n99,99,1.0\n")

        result = run_command(
            [
                str(binary),
                "--config",
                str(bad_config),
                "--output-dir",
                str(tmp_path / "bad_out"),
            ],
            expect_success=False,
        )
        if "greater than 1" not in result.stderr:
            raise AssertionError("Invalid config did not report the expected validation error.")

        result = run_command(
            [
                str(binary),
                "--config",
                str(REPO_ROOT / "inputs" / "sample_grid.cfg"),
                "--current-map",
                str(bad_current),
                "--output-dir",
                str(tmp_path / "bad_current_out"),
            ],
            expect_success=False,
        )
        if "out of bounds" not in result.stderr:
            raise AssertionError("Invalid current map did not report the expected bounds error.")

        result = run_command(
            [
                str(binary),
                "--config",
                str(REPO_ROOT / "inputs" / "sample_grid.cfg"),
                "--solver",
                "cg",
                "--preconditioner",
                "ilut",
                "--output-dir",
                str(tmp_path / "bad_solver_out"),
            ],
            expect_success=False,
        )
        if "does not support the ilut preconditioner" not in result.stderr:
            raise AssertionError("Unsupported solver/preconditioner combo was not rejected cleanly.")

        result = run_command(
            [
                str(binary),
                "--config",
                str(REPO_ROOT / "inputs" / "sample_grid.cfg"),
                "--max-iterations",
                "abc",
                "--output-dir",
                str(tmp_path / "bad_arg_out"),
            ],
            expect_success=False,
        )
        if "Invalid integer for --max-iterations" not in result.stderr:
            raise AssertionError("Invalid CLI integer was not rejected cleanly.")


def compile_binary(binary_path: Path, eigen_root: Path):
    command = [
        "g++",
        "-std=gnu++17",
        "-Wall",
        "-Wextra",
        "-pedantic",
        "-I",
        str(eigen_root),
        "-I",
        str(REPO_ROOT / "src"),
        str(REPO_ROOT / "src" / "benchmark.cpp"),
        str(REPO_ROOT / "src" / "main.cpp"),
        str(REPO_ROOT / "src" / "output.cpp"),
        str(REPO_ROOT / "src" / "solver.cpp"),
        "-o",
        str(binary_path),
    ]
    run_command(command)


def main():
    parser = argparse.ArgumentParser(description="Release-readiness test suite for the IR-drop analyzer.")
    parser.add_argument("--binary", default=None, help="Existing solver binary to test.")
    parser.add_argument("--compile", action="store_true", help="Compile the solver with g++ before testing.")
    parser.add_argument("--eigen-root", default=None, help="Path to Eigen include root when using --compile.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_root = Path(tmp_dir)

        if args.binary:
            binary = Path(args.binary).resolve()
        else:
            binary = temp_root / ("power_grid_ir_drop.exe" if sys.platform.startswith("win") else "power_grid_ir_drop")

        if args.compile:
            if not args.eigen_root:
                raise SystemExit("--eigen-root is required with --compile.")
            compile_binary(binary, Path(args.eigen_root).resolve())

        if not binary.exists():
            raise SystemExit("Binary not found. Pass --binary or use --compile.")

        test_small_reference(binary)
        print("[PASS] small reference solve matches dense numpy solution")

        test_sample_smoke(binary)
        print("[PASS] sample benchmark smoke test")

        test_current_map_smoke(binary)
        print("[PASS] current-map benchmark smoke test")

        test_heatmap_generation(binary)
        print("[PASS] heatmap generation smoke test")

        test_invalid_inputs(binary)
        print("[PASS] invalid-input handling checks")

        print("\nRelease check completed successfully.")


if __name__ == "__main__":
    main()
