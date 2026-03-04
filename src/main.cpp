#include "benchmark.h"
#include "output.h"
#include "solver.h"

#include <iostream>
#include <stdexcept>
#include <sstream>
#include <string>

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace {

std::string toLowerCopy(std::string value) {
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] >= 'A' && value[i] <= 'Z') {
            value[i] = static_cast<char>(value[i] - 'A' + 'a');
        }
    }
    return value;
}

void printUsage() {
    std::cout
        << "Usage: power_grid_ir_drop --config <file> [options]\n"
        << "Options:\n"
        << "  --current-map <file>         Optional CSV with row,col,current_a\n"
        << "  --output-dir <dir>           Directory for CSV/report outputs (default: outputs/run)\n"
        << "  --solver <cg|gmres>          Iterative solver to use (default: cg)\n"
        << "  --preconditioner <none|jacobi|ilut>\n"
        << "                               Preconditioner to use (default: jacobi)\n"
        << "  --max-iterations <int>       Iteration cap (default: 2000)\n"
        << "  --tolerance <float>          Solver tolerance (default: 1e-10)\n"
        << "  --compare                    Run a small solver comparison sweep\n"
        << "  --help                       Show this message\n";
}

bool readArgumentValue(int argc, char** argv, int& index, std::string& value) {
    if (index + 1 >= argc) {
        return false;
    }
    value = argv[++index];
    return true;
}

bool parseIntegerArgument(const std::string& text, int& value) {
    try {
        std::size_t parsed = 0;
        value = std::stoi(text, &parsed);
        return parsed == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool parseDoubleArgument(const std::string& text, double& value) {
    try {
        std::size_t parsed = 0;
        value = std::stod(text, &parsed);
        return parsed == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool createDirectoryIfMissing(const std::string& path) {
    if (path.empty()) {
        return false;
    }

    std::string normalized = path;
#ifdef _WIN32
    const char separator = '\\';
#else
    const char separator = '/';
#endif

    for (std::size_t i = 0; i < normalized.size(); ++i) {
        if (normalized[i] == '/' || normalized[i] == '\\') {
            normalized[i] = separator;
        }
    }

    std::stringstream builder(normalized);
    std::string segment;
    std::string current;

    while (std::getline(builder, segment, separator)) {
        if (segment.empty()) {
            continue;
        }

        if (!current.empty()) {
            current += separator;
        }
        current += segment;

#ifdef _WIN32
        _mkdir(current.c_str());
#else
        mkdir(current.c_str(), 0755);
#endif
    }

    return true;
}

std::string joinPath(const std::string& base, const std::string& leaf) {
    if (base.empty()) {
        return leaf;
    }

#ifdef _WIN32
    const char separator = '\\';
#else
    const char separator = '/';
#endif

    if (base.back() == '/' || base.back() == '\\') {
        return base + leaf;
    }

    return base + separator + leaf;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        printUsage();
        return 1;
    }

    std::string configPath;
    std::string currentMapPath;
    std::string outputDir =
#ifdef _WIN32
        "outputs\\run";
#else
        "outputs/run";
#endif
    pg::SolveOptions options;

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        std::string value;

        if (argument == "--help") {
            printUsage();
            return 0;
        }
        if (argument == "--config") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --config\n";
                return 1;
            }
            configPath = value;
            continue;
        }
        if (argument == "--current-map") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --current-map\n";
                return 1;
            }
            currentMapPath = value;
            continue;
        }
        if (argument == "--output-dir") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --output-dir\n";
                return 1;
            }
            outputDir = value;
            continue;
        }
        if (argument == "--solver") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --solver\n";
                return 1;
            }
            options.solverName = toLowerCopy(value);
            continue;
        }
        if (argument == "--preconditioner") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --preconditioner\n";
                return 1;
            }
            options.preconditionerName = toLowerCopy(value);
            continue;
        }
        if (argument == "--max-iterations") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --max-iterations\n";
                return 1;
            }
            if (!parseIntegerArgument(value, options.maxIterations)) {
                std::cerr << "Invalid integer for --max-iterations: " << value << '\n';
                return 1;
            }
            continue;
        }
        if (argument == "--tolerance") {
            if (!readArgumentValue(argc, argv, index, value)) {
                std::cerr << "Missing value for --tolerance\n";
                return 1;
            }
            if (!parseDoubleArgument(value, options.tolerance)) {
                std::cerr << "Invalid floating-point value for --tolerance: " << value << '\n';
                return 1;
            }
            continue;
        }
        if (argument == "--compare") {
            options.compareSolvers = true;
            continue;
        }

        std::cerr << "Unknown argument: " << argument << '\n';
        printUsage();
        return 1;
    }

    if (configPath.empty()) {
        std::cerr << "--config is required\n";
        return 1;
    }

    pg::BenchmarkConfig config;
    std::string errorMessage;
    if (!pg::loadBenchmarkConfig(configPath, config, errorMessage)) {
        std::cerr << errorMessage << '\n';
        return 1;
    }

    pg::PowerGridBenchmark benchmark;
    if (!pg::buildBenchmark(config, currentMapPath, benchmark, errorMessage)) {
        std::cerr << errorMessage << '\n';
        return 1;
    }

    if (!pg::validateSolveOptions(options, errorMessage)) {
        std::cerr << errorMessage << '\n';
        return 1;
    }

    pg::AnalysisResult result;
    if (!pg::runAnalysis(benchmark, options, result, errorMessage)) {
        std::cerr << errorMessage << '\n';
        return 1;
    }

    createDirectoryIfMissing(outputDir);

    if (!pg::writeVoltageCsv(joinPath(outputDir, "voltages.csv"), benchmark, result, errorMessage)) {
        std::cerr << errorMessage << '\n';
        return 1;
    }
    if (!pg::writeSummary(joinPath(outputDir, "summary.txt"), benchmark, options, result, errorMessage)) {
        std::cerr << errorMessage << '\n';
        return 1;
    }
    if (options.compareSolvers) {
        if (!pg::writeComparisonCsv(joinPath(outputDir, "solver_comparison.csv"), result, errorMessage)) {
            std::cerr << errorMessage << '\n';
            return 1;
        }
    }

    std::cout << "Solved " << benchmark.config.rows * benchmark.config.cols << " nodes\n";
    std::cout << "Minimum voltage: " << result.minVoltage << " V\n";
    std::cout << "Maximum IR drop: " << result.maxIrDrop << " V\n";
    std::cout << "Violations: " << result.violationCount << '\n';
    std::cout << "Iterations: " << result.selectedRun.iterations << '\n';
    std::cout << "Outputs written to: " << outputDir << '\n';

    return 0;
}
