#pragma once

#include "benchmark.h"

#include <Eigen/Sparse>

#include <string>
#include <vector>

namespace pg {

struct SolveOptions {
    std::string solverName = "cg";
    std::string preconditionerName = "jacobi";
    int maxIterations = 2000;
    double tolerance = 1e-10;
    bool compareSolvers = false;
};

struct SolveMetrics {
    std::string solverName;
    std::string preconditionerName;
    int iterations = 0;
    double estimatedError = 0.0;
    double timeMs = 0.0;
    bool success = false;
};

struct AnalysisResult {
    Eigen::VectorXd voltages;
    std::vector<double> irDrops;
    double minVoltage = 0.0;
    double maxIrDrop = 0.0;
    int violationCount = 0;
    std::size_t nonZeros = 0;
    SolveMetrics selectedRun;
    std::vector<SolveMetrics> comparisonRuns;
};

bool runAnalysis(
    const PowerGridBenchmark& benchmark,
    const SolveOptions& options,
    AnalysisResult& result,
    std::string& errorMessage);

bool validateSolveOptions(const SolveOptions& options, std::string& errorMessage);

}  // namespace pg
