#pragma once

// Three-way reconciliation engine. Must produce exactly the same result as the pandas
// reference implementation in ledgerlens/recon/engine_py.py (see its docstring for the
// algorithm). Only integer arithmetic is used so both engines agree bit-for-bit.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ledgerlens::recon {

enum class BreakType : std::uint8_t {
    MissingInBank = 0,
    MissingInMerchant = 1,
    AmountMismatch = 2,
    Duplicate = 3,
    LateSettlement = 4,
    RefundUnsettled = 5,
    MissingInNetwork = 6,
};

enum class Source : std::uint8_t { Merchant = 0, Network = 1, Bank = 2 };

enum class Method : std::uint8_t { None = 0, Exact = 1, Fuzzy = 2 };

const char* to_string(BreakType t);
const char* to_string(Source s);

struct Config {
    std::int64_t time_window_s = 120;
    std::int64_t amount_tol_bps = 2000;
    std::int64_t amount_tol_abs = 100;
    std::int64_t sla_days = 2;
};

// Columnar table for one source file. settle_ts may be empty (merchant / network files).
struct SourceTable {
    std::vector<std::string> ref, txn_id, pan_token, merchant_id, txn_type;
    std::vector<std::int64_t> amount_minor, auth_ts, settle_ts;

    [[nodiscard]] std::size_t size() const { return ref.size(); }
    [[nodiscard]] bool has_settle() const { return !settle_ts.empty(); }
    // Throws std::invalid_argument if column lengths differ.
    void validate(const char* name) const;
};

struct Break {
    BreakType type;
    Source source;
    // Row indices into the original (unsorted) input tables, -1 when not applicable.
    std::int64_t network_row = -1;
    std::int64_t merchant_row = -1;
    std::int64_t bank_row = -1;
    std::int64_t amount_minor = 0;           // anchor amount
    std::int64_t observed_amount_minor = 0;  // amount in the flagged source
};

struct Result {
    // One entry per network row that survived dedupe, in network-ref order.
    std::vector<std::int64_t> network_row;
    std::vector<std::int64_t> merchant_row;  // matched merchant row or -1
    std::vector<std::int64_t> bank_row;      // matched bank row or -1
    std::vector<Method> merchant_method;
    std::vector<Method> bank_method;
    std::vector<Break> breaks;
    double elapsed_ms = 0.0;
};

Result reconcile(const SourceTable& merchant, const SourceTable& network, const SourceTable& bank,
                 const Config& cfg);

// Floor division that is correct for negative numerators too.
constexpr std::int64_t floor_div(std::int64_t a, std::int64_t b) {
    const std::int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

}  // namespace ledgerlens::recon
