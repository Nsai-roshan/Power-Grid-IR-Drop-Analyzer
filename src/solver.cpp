#include "solver.h"

#include <iostream>
#include <unsupported/Eigen/IterativeSolvers>

#include <algorithm>
#include <chrono>
#include <set>

namespace pg {

namespace {

using SparseMatrixRowMajor = Eigen::SparseMatrix<double, Eigen::RowMajor, int>;
using Triplet = Eigen::Triplet<double>;

struct LinearSystem {
    SparseMatrixRowMajor matrix;
    Eigen::VectorXd rhs;
};

LinearSystem buildLinearSystem(const PowerGridBenchmark& benchmark) {
    const int rows = benchmark.config.rows;
    const int cols = benchmark.config.cols;
    const int nodeCount = rows * cols;
    const double horizontalConductance = 1.0 / benchmark.config.horizontalResistance;
    const double verticalConductance = 1.0 / benchmark.config.verticalResistance;
    const double padConductance = 1.0 / benchmark.config.padResistance;

    std::vector<bool> isPad(static_cast<std::size_t>(nodeCount), false);
    for (int node : benchmark.padNodes) {
        isPad[static_cast<std::size_t>(node)] = true;
    }

    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<std::size_t>(nodeCount) * 5);
    Eigen::VectorXd rhs(nodeCount);

    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int index = flattenIndex(row, col, cols);
            double diagonal = 0.0;
            rhs[index] = -benchmark.currents[static_cast<std::size_t>(index)];

            if (row > 0) {
                diagonal += verticalConductance;
                triplets.emplace_back(index, flattenIndex(row - 1, col, cols), -verticalConductance);
            }
            if (row + 1 < rows) {
                diagonal += verticalConductance;
                triplets.emplace_back(index, flattenIndex(row + 1, col, cols), -verticalConductance);
            }
            if (col > 0) {
                diagonal += horizontalConductance;
                triplets.emplace_back(index, flattenIndex(row, col - 1, cols), -horizontalConductance);
            }
            if (col + 1 < cols) {
                diagonal += horizontalConductance;
                triplets.emplace_back(index, flattenIndex(row, col + 1, cols), -horizontalConductance);
            }

            if (isPad[static_cast<std::size_t>(index)]) {
                diagonal += padConductance;
                rhs[index] += padConductance * benchmark.config.supplyVoltage;
            }

            triplets.emplace_back(index, index, diagonal);
        }
    }

    SparseMatrixRowMajor matrix(nodeCount, nodeCount);
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    matrix.makeCompressed();

    return {std::move(matrix), std::move(rhs)};
}

template <typename SolverType>
SolveMetrics solveWithEigen(
    const SparseMatrixRowMajor& matrix,
    const Eigen::VectorXd& rhs,
    int maxIterations,
    double tolerance,
    Eigen::VectorXd& solution) {
    SolverType solver;
    solver.setMaxIterations(maxIterations);
    solver.setTolerance(tolerance);

    const auto start = std::chrono::steady_clock::now();
    solver.compute(matrix);

    SolveMetrics metrics;
    if (solver.info() != Eigen::Success) {
        metrics.timeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        return metrics;
    }

    solution = solver.solve(rhs);
    metrics.success = solver.info() == Eigen::Success;
    metrics.iterations = solver.iterations();
    metrics.estimatedError = solver.error();
    metrics.timeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return metrics;
}

bool dispatchSolve(
    const SparseMatrixRowMajor& matrix,
    const Eigen::VectorXd& rhs,
    const SolveOptions& options,
    const std::string& solverName,
    const std::string& preconditionerName,
    Eigen::VectorXd& solution,
    SolveMetrics& metrics,
    std::string& errorMessage) {
    if (solverName == "cg" && preconditionerName == "none") {
        metrics = solveWithEigen<Eigen::ConjugateGradient<SparseMatrixRowMajor, Eigen::Lower | Eigen::Upper, Eigen::IdentityPreconditioner>>(
            matrix, rhs, options.maxIterations, options.tolerance, solution);
    } else if (solverName == "cg" && preconditionerName == "jacobi") {
        metrics = solveWithEigen<Eigen::ConjugateGradient<SparseMatrixRowMajor, Eigen::Lower | Eigen::Upper, Eigen::DiagonalPreconditioner<double>>>(
            matrix, rhs, options.maxIterations, options.tolerance, solution);
    } else if (solverName == "gmres" && preconditionerName == "none") {
        metrics = solveWithEigen<Eigen::GMRES<SparseMatrixRowMajor, Eigen::IdentityPreconditioner>>(
            matrix, rhs, options.maxIterations, options.tolerance, solution);
    } else if (solverName == "gmres" && preconditionerName == "jacobi") {
        metrics = solveWithEigen<Eigen::GMRES<SparseMatrixRowMajor, Eigen::DiagonalPreconditioner<double>>>(
            matrix, rhs, options.maxIterations, options.tolerance, solution);
    } else if (solverName == "gmres" && preconditionerName == "ilut") {
        metrics = solveWithEigen<Eigen::GMRES<SparseMatrixRowMajor, Eigen::IncompleteLUT<double>>>(
            matrix, rhs, options.maxIterations, options.tolerance, solution);
    } else {
        errorMessage = "Unsupported solver/preconditioner combination: " + solverName + " + " + preconditionerName + ".";
        return false;
    }

    metrics.solverName = solverName;
    metrics.preconditionerName = preconditionerName;

    if (!metrics.success) {
        errorMessage = "Solver failed for " + solverName + " with " + preconditionerName + " preconditioner.";
        return false;
    }

    return true;
}

std::vector<std::pair<std::string, std::string>> buildComparisonList(const SolveOptions& options) {
    std::vector<std::pair<std::string, std::string>> combinations = {
        {options.solverName, options.preconditionerName},
        {"cg", "none"},
        {"cg", "jacobi"},
        {"gmres", "jacobi"},
        {"gmres", "ilut"}
    };

    std::vector<std::pair<std::string, std::string>> unique;
    std::set<std::pair<std::string, std::string>> seen;
    for (const auto& combination : combinations) {
        if (seen.insert(combination).second) {
            unique.push_back(combination);
        }
    }

    return unique;
}

}  // namespace

bool validateSolveOptions(const SolveOptions& options, std::string& errorMessage) {
    const bool supportedSolver = options.solverName == "cg" || options.solverName == "gmres";
    if (!supportedSolver) {
        errorMessage = "Unsupported solver: " + options.solverName + ". Use cg or gmres.";
        return false;
    }

    const bool supportedPreconditioner =
        options.preconditionerName == "none" ||
        options.preconditionerName == "jacobi" ||
        options.preconditionerName == "ilut";
    if (!supportedPreconditioner) {
        errorMessage = "Unsupported preconditioner: " + options.preconditionerName + ". Use none, jacobi, or ilut.";
        return false;
    }

    if (options.solverName == "cg" && options.preconditionerName == "ilut") {
        errorMessage = "CG does not support the ilut preconditioner in this project. Use none or jacobi.";
        return false;
    }

    if (options.maxIterations <= 0) {
        errorMessage = "max_iterations must be positive.";
        return false;
    }

    if (options.tolerance <= 0.0) {
        errorMessage = "tolerance must be positive.";
        return false;
    }

    return true;
}

bool runAnalysis(
    const PowerGridBenchmark& benchmark,
    const SolveOptions& options,
    AnalysisResult& result,
    std::string& errorMessage) {
    if (!validateSolveOptions(options, errorMessage)) {
        return false;
    }

    const LinearSystem system = buildLinearSystem(benchmark);

    Eigen::VectorXd solution;
    if (!dispatchSolve(system.matrix, system.rhs, options, options.solverName, options.preconditionerName, solution, result.selectedRun, errorMessage)) {
        return false;
    }

    result.voltages = solution;
    result.irDrops.resize(static_cast<std::size_t>(solution.size()));
    result.minVoltage = benchmark.config.supplyVoltage;
    result.maxIrDrop = 0.0;
    result.violationCount = 0;
    result.nonZeros = static_cast<std::size_t>(system.matrix.nonZeros());

    for (int index = 0; index < solution.size(); ++index) {
        const double voltage = solution[index];
        const double irDrop = std::max(0.0, benchmark.config.supplyVoltage - voltage);
        result.irDrops[static_cast<std::size_t>(index)] = irDrop;
        result.minVoltage = std::min(result.minVoltage, voltage);
        result.maxIrDrop = std::max(result.maxIrDrop, irDrop);
        if (irDrop > benchmark.config.violationThreshold) {
            ++result.violationCount;
        }
    }

    if (options.compareSolvers) {
        result.comparisonRuns.clear();
        const std::vector<std::pair<std::string, std::string>> combinations = buildComparisonList(options);
        for (const auto& combination : combinations) {
            Eigen::VectorXd comparisonSolution;
            SolveMetrics metrics;
            std::string localError;
            const std::string& solverName = combination.first;
            const std::string& preconditionerName = combination.second;
            if (dispatchSolve(system.matrix, system.rhs, options, solverName, preconditionerName, comparisonSolution, metrics, localError)) {
                result.comparisonRuns.push_back(metrics);
            }
        }
    }

    return true;
}

}  // namespace pg
