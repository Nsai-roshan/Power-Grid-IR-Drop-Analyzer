#include "benchmark.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace pg {

namespace {

std::string trim(const std::string& value) {
    const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    });
    const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char ch) {
        return std::isspace(ch) != 0;
    }).base();

    if (first >= last) {
        return "";
    }

    return std::string(first, last);
}

std::string toLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

bool parseDouble(const std::string& text, double& value) {
    try {
        size_t parsed = 0;
        value = std::stod(text, &parsed);
        return parsed == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool parseInt(const std::string& text, int& value) {
    try {
        size_t parsed = 0;
        value = std::stoi(text, &parsed);
        return parsed == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

int clampInt(int value, int low, int high) {
    return std::max(low, std::min(value, high));
}

bool assignConfigValue(BenchmarkConfig& config, const std::string& key, const std::string& rawValue) {
    double doubleValue = 0.0;
    int intValue = 0;
    const std::string lowerValue = toLower(rawValue);

    if (key == "rows" && parseInt(rawValue, intValue)) {
        config.rows = intValue;
        return true;
    }
    if (key == "cols" && parseInt(rawValue, intValue)) {
        config.cols = intValue;
        return true;
    }
    if (key == "horizontal_resistance" && parseDouble(rawValue, doubleValue)) {
        config.horizontalResistance = doubleValue;
        return true;
    }
    if (key == "vertical_resistance" && parseDouble(rawValue, doubleValue)) {
        config.verticalResistance = doubleValue;
        return true;
    }
    if (key == "pad_resistance" && parseDouble(rawValue, doubleValue)) {
        config.padResistance = doubleValue;
        return true;
    }
    if (key == "supply_voltage" && parseDouble(rawValue, doubleValue)) {
        config.supplyVoltage = doubleValue;
        return true;
    }
    if (key == "default_current" && parseDouble(rawValue, doubleValue)) {
        config.defaultCurrent = doubleValue;
        return true;
    }
    if (key == "hotspot_current" && parseDouble(rawValue, doubleValue)) {
        config.hotspotCurrent = doubleValue;
        return true;
    }
    if (key == "hotspot_count" && parseInt(rawValue, intValue)) {
        config.hotspotCount = intValue;
        return true;
    }
    if (key == "hotspot_radius" && parseInt(rawValue, intValue)) {
        config.hotspotRadius = intValue;
        return true;
    }
    if (key == "violation_threshold" && parseDouble(rawValue, doubleValue)) {
        config.violationThreshold = doubleValue;
        return true;
    }
    if (key == "pad_pattern") {
        if (lowerValue == "corners") {
            config.padPattern = PadPattern::Corners;
            return true;
        }
        if (lowerValue == "corners_and_center") {
            config.padPattern = PadPattern::CornersAndCenter;
            return true;
        }
        if (lowerValue == "top_edge") {
            config.padPattern = PadPattern::TopEdge;
            return true;
        }
    }

    return false;
}

bool validateConfig(const BenchmarkConfig& config, std::string& errorMessage) {
    if (config.rows <= 1 || config.cols <= 1) {
        errorMessage = "rows and cols must both be greater than 1.";
        return false;
    }
    if (config.horizontalResistance <= 0.0 || config.verticalResistance <= 0.0 || config.padResistance <= 0.0) {
        errorMessage = "All resistance values must be positive.";
        return false;
    }
    if (config.supplyVoltage <= 0.0) {
        errorMessage = "supply_voltage must be positive.";
        return false;
    }
    if (config.defaultCurrent < 0.0 || config.hotspotCurrent < 0.0) {
        errorMessage = "Current values cannot be negative.";
        return false;
    }
    if (config.hotspotCount < 0 || config.hotspotRadius < 0) {
        errorMessage = "hotspot_count and hotspot_radius cannot be negative.";
        return false;
    }
    if (config.violationThreshold < 0.0) {
        errorMessage = "violation_threshold cannot be negative.";
        return false;
    }
    return true;
}

std::vector<int> buildPadNodes(const BenchmarkConfig& config) {
    std::set<int> pads;
    const int lastRow = config.rows - 1;
    const int lastCol = config.cols - 1;
    const int midRow = config.rows / 2;
    const int midCol = config.cols / 2;

    auto addPad = [&](int row, int col) {
        pads.insert(flattenIndex(row, col, config.cols));
    };

    addPad(0, 0);
    addPad(0, lastCol);

    if (config.padPattern == PadPattern::Corners || config.padPattern == PadPattern::CornersAndCenter) {
        addPad(lastRow, 0);
        addPad(lastRow, lastCol);
    }

    if (config.padPattern == PadPattern::CornersAndCenter) {
        addPad(0, midCol);
        addPad(lastRow, midCol);
        addPad(midRow, 0);
        addPad(midRow, lastCol);
        addPad(midRow, midCol);
    }

    if (config.padPattern == PadPattern::TopEdge) {
        const int stride = std::max(1, config.cols / 6);
        for (int col = 0; col < config.cols; col += stride) {
            addPad(0, col);
        }
        addPad(0, lastCol);
    }

    return std::vector<int>(pads.begin(), pads.end());
}

void addSyntheticHotspots(const BenchmarkConfig& config, std::vector<double>& currents) {
    if (config.hotspotCount == 0 || config.hotspotCurrent == 0.0) {
        return;
    }

    const std::vector<std::pair<double, double>> anchors = {
        {0.25, 0.30},
        {0.70, 0.35},
        {0.50, 0.72},
        {0.20, 0.75},
        {0.80, 0.78}
    };

    for (int hotspot = 0; hotspot < config.hotspotCount; ++hotspot) {
        const auto anchor = anchors[hotspot % anchors.size()];
        const int centerRow = clampInt(static_cast<int>(anchor.second * static_cast<double>(config.rows)), 0, config.rows - 1);
        const int centerCol = clampInt(static_cast<int>(anchor.first * static_cast<double>(config.cols)), 0, config.cols - 1);

        for (int row = std::max(0, centerRow - config.hotspotRadius); row <= std::min(config.rows - 1, centerRow + config.hotspotRadius); ++row) {
            for (int col = std::max(0, centerCol - config.hotspotRadius); col <= std::min(config.cols - 1, centerCol + config.hotspotRadius); ++col) {
                const double distance = std::hypot(static_cast<double>(row - centerRow), static_cast<double>(col - centerCol));
                if (distance > static_cast<double>(config.hotspotRadius)) {
                    continue;
                }

                const double weight = 1.0 - (distance / static_cast<double>(config.hotspotRadius + 1));
                currents[flattenIndex(row, col, config.cols)] += config.hotspotCurrent * std::max(0.0, weight);
            }
        }
    }
}

bool loadCurrentMap(
    const std::string& path,
    int rows,
    int cols,
    std::vector<double>& currents,
    std::string& errorMessage) {
    std::ifstream input(path);
    if (!input) {
        errorMessage = "Could not open current map: " + path;
        return false;
    }

    std::string line;
    int lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;
        line = trim(line);
        if (line.empty() || line.front() == '#') {
            continue;
        }

        std::stringstream stream(line);
        std::string rowToken;
        std::string colToken;
        std::string currentToken;

        if (!std::getline(stream, rowToken, ',') || !std::getline(stream, colToken, ',') || !std::getline(stream, currentToken)) {
            errorMessage = "Invalid current map row at line " + std::to_string(lineNumber) + ".";
            return false;
        }

        rowToken = trim(rowToken);
        colToken = trim(colToken);
        currentToken = trim(currentToken);

        int row = 0;
        int col = 0;
        double current = 0.0;
        if (!parseInt(rowToken, row) || !parseInt(colToken, col) || !parseDouble(currentToken, current)) {
            const std::string rowLower = toLower(rowToken);
            if (rowLower == "row") {
                continue;
            }
            errorMessage = "Could not parse current map row at line " + std::to_string(lineNumber) + ".";
            return false;
        }

        if (row < 0 || row >= rows || col < 0 || col >= cols) {
            errorMessage = "Current map coordinate out of bounds at line " + std::to_string(lineNumber) + ".";
            return false;
        }
        if (current < 0.0) {
            errorMessage = "Current map values must be non-negative.";
            return false;
        }

        currents[flattenIndex(row, col, cols)] += current;
    }

    return true;
}

}  // namespace

int flattenIndex(int row, int col, int cols) {
    return row * cols + col;
}

bool loadBenchmarkConfig(const std::string& path, BenchmarkConfig& config, std::string& errorMessage) {
    std::ifstream input(path);
    if (!input) {
        errorMessage = "Could not open benchmark config: " + path;
        return false;
    }

    BenchmarkConfig parsedConfig;
    std::string line;
    int lineNumber = 0;

    while (std::getline(input, line)) {
        ++lineNumber;
        line = trim(line);
        if (line.empty() || line.front() == '#') {
            continue;
        }

        const std::size_t separator = line.find('=');
        if (separator == std::string::npos) {
            errorMessage = "Expected key=value on line " + std::to_string(lineNumber) + ".";
            return false;
        }

        const std::string key = toLower(trim(line.substr(0, separator)));
        const std::string value = trim(line.substr(separator + 1));
        if (!assignConfigValue(parsedConfig, key, value)) {
            errorMessage = "Unknown or invalid config entry '" + key + "' on line " + std::to_string(lineNumber) + ".";
            return false;
        }
    }

    if (!validateConfig(parsedConfig, errorMessage)) {
        return false;
    }

    config = parsedConfig;
    return true;
}

bool buildBenchmark(
    const BenchmarkConfig& config,
    const std::string& currentMapPath,
    PowerGridBenchmark& benchmark,
    std::string& errorMessage) {
    if (!validateConfig(config, errorMessage)) {
        return false;
    }

    benchmark.config = config;
    benchmark.currents.assign(static_cast<std::size_t>(config.rows * config.cols), config.defaultCurrent);
    benchmark.padNodes = buildPadNodes(config);

    addSyntheticHotspots(config, benchmark.currents);

    if (!currentMapPath.empty()) {
        if (!loadCurrentMap(currentMapPath, config.rows, config.cols, benchmark.currents, errorMessage)) {
            return false;
        }
    }

    return true;
}

}  // namespace pg
