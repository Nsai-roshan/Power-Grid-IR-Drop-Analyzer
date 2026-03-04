#pragma once

#include "benchmark.h"
#include "solver.h"

#include <string>

namespace pg {

bool writeVoltageCsv(
    const std::string& path,
    const PowerGridBenchmark& benchmark,
    const AnalysisResult& result,
    std::string& errorMessage);

bool writeSummary(
    const std::string& path,
    const PowerGridBenchmark& benchmark,
    const SolveOptions& options,
    const AnalysisResult& result,
    std::string& errorMessage);

bool writeComparisonCsv(
    const std::string& path,
    const AnalysisResult& result,
    std::string& errorMessage);

}  // namespace pg
