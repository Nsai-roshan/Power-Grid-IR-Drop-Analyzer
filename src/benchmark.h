#pragma once

#include <string>
#include <vector>

namespace pg {

enum class PadPattern {
    Corners,
    CornersAndCenter,
    TopEdge
};

struct BenchmarkConfig {
    int rows = 40;
    int cols = 40;
    double horizontalResistance = 0.02;
    double verticalResistance = 0.02;
    double padResistance = 0.001;
    double supplyVoltage = 1.0;
    double defaultCurrent = 0.00005;
    double hotspotCurrent = 0.002;
    int hotspotCount = 3;
    int hotspotRadius = 4;
    double violationThreshold = 0.03;
    PadPattern padPattern = PadPattern::CornersAndCenter;
};

struct PowerGridBenchmark {
    BenchmarkConfig config;
    std::vector<double> currents;
    std::vector<int> padNodes;
};

int flattenIndex(int row, int col, int cols);
bool loadBenchmarkConfig(const std::string& path, BenchmarkConfig& config, std::string& errorMessage);
bool buildBenchmark(
    const BenchmarkConfig& config,
    const std::string& currentMapPath,
    PowerGridBenchmark& benchmark,
    std::string& errorMessage);

}  // namespace pg
