#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "ledgerlens/recon.hpp"

namespace ledgerlens::csv {

// Split one CSV line into fields. Supports double-quoted fields ("a,b" and "" escapes).
std::vector<std::string> split_line(std::string_view line);

// Load a source file (merchant ledger / network log / bank settlement) by column name.
// `ref_column` is e.g. "merchant_ref". settle_ts is loaded only if the column exists;
// empty settle_ts cells become -1. Throws std::runtime_error on missing columns / bad ints.
recon::SourceTable load_source(const std::string& path, const std::string& ref_column);

}  // namespace ledgerlens::csv
