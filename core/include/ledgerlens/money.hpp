#pragma once

#include <cstdint>
#include <string>

namespace ledgerlens {

// Money is stored as an integer count of minor units (e.g. cents, paise).
// Floating point cannot represent 0.10 exactly, so summing doubles drifts;
// payment systems therefore keep amounts as integers end to end.
using MinorUnits = std::int64_t;

// Parse a decimal string like "123.45" or "-0.5" into minor units (2 decimals).
// Throws std::invalid_argument on malformed input or more than 2 decimals.
MinorUnits parse_amount(const std::string& text);

// Format minor units back to a "123.45" style string.
std::string format_amount(MinorUnits amount);

// True if |a - b| <= tolerance. Used for fuzzy amount matching.
constexpr bool within_tolerance(MinorUnits a, MinorUnits b, MinorUnits tolerance) noexcept {
    const MinorUnits diff = a > b ? a - b : b - a;
    return diff <= tolerance;
}

}  // namespace ledgerlens
