#include "output.h"

#include <fstream>
#include <iomanip>
#include <set>

namespace pg {

bool writeVoltageCsv(
    const std::string& path,
    const PowerGridBenchmark& benchmark,
    const AnalysisResult& result,
    std::string& errorMessage) {
    std::ofstream output(path);
    if (!output) {
        errorMessage = "Could not write voltage CSV: " + path;
        return false;
    }

    std::set<int> pads(benchmark.padNodes.begin(), benchmark.padNodes.end());

    output << "row,col,current_a,is_pad,voltage_v,ir_drop_v,violation\n";
    output << std::fixed << std::setprecision(8);

    for (int row = 0; row < benchmark.config.rows; ++row) {
        for (int col = 0; col < benchmark.config.cols; ++col) {
            const int index = flattenIndex(row, col, benchmark.config.cols);
            const bool violation = result.irDrops[static_cast<std::size_t>(index)] > benchmark.config.violationThreshold;
            output << row << ','
                   << col << ','
                   << benchmark.currents[static_cast<std::size_t>(index)] << ','
                   << (pads.count(index) > 0 ? 1 : 0) << ','
                   << result.voltages[index] << ','
                   << result.irDrops[static_cast<std::size_t>(index)] << ','
                   << (violation ? 1 : 0) << '\n';
        }
    }

    return true;
}

bool writeSummary(
    const std::string& path,
    const PowerGridBenchmark& benchmark,
    const SolveOptions& options,
    const AnalysisResult& result,
    std::string& errorMessage) {
    std::ofstream output(path);
    if (!output) {
        errorMessage = "Could not write summary file: " + path;
        return false;
    }

    output << std::fixed << std::setprecision(8);
    output << "benchmark_rows=" << benchmark.config.rows << '\n';
    output << "benchmark_cols=" << benchmark.config.cols << '\n';
    output << "node_count=" << benchmark.config.rows * benchmark.config.cols << '\n';
    output << "non_zeros=" << result.nonZeros << '\n';
    output << "selected_solver=" << options.solverName << '\n';
    output << "selected_preconditioner=" << options.preconditionerName << '\n';
    output << "iterations=" << result.selectedRun.iterations << '\n';
    output << "estimated_error=" << result.selectedRun.estimatedError << '\n';
    output << "solve_time_ms=" << result.selectedRun.timeMs << '\n';
    output << "min_voltage_v=" << result.minVoltage << '\n';
    output << "max_ir_drop_v=" << result.maxIrDrop << '\n';
    output << "violation_threshold_v=" << benchmark.config.violationThreshold << '\n';
    output << "violation_count=" << result.violationCount << '\n';
    output << "supply_voltage_v=" << benchmark.config.supplyVoltage << '\n';

    return true;
}

bool writeComparisonCsv(
    const std::string& path,
    const AnalysisResult& result,
    std::string& errorMessage) {
    std::ofstream output(path);
    if (!output) {
        errorMessage = "Could not write comparison CSV: " + path;
        return false;
    }

    output << "solver,preconditioner,iterations,estimated_error,time_ms,success\n";
    output << std::fixed << std::setprecision(8);
    for (const SolveMetrics& metrics : result.comparisonRuns) {
        output << metrics.solverName << ','
               << metrics.preconditionerName << ','
               << metrics.iterations << ','
               << metrics.estimatedError << ','
               << metrics.timeMs << ','
               << (metrics.success ? 1 : 0) << '\n';
    }

    return true;
}

}  // namespace pg
