#include "ledgerlens/recon.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace ledgerlens::recon {

const char* to_string(BreakType t) {
    switch (t) {
        case BreakType::MissingInBank:
            return "MISSING_IN_BANK";
        case BreakType::MissingInMerchant:
            return "MISSING_IN_MERCHANT";
        case BreakType::AmountMismatch:
            return "AMOUNT_MISMATCH";
        case BreakType::Duplicate:
            return "DUPLICATE";
        case BreakType::LateSettlement:
            return "LATE_SETTLEMENT";
        case BreakType::RefundUnsettled:
            return "REFUND_UNSETTLED";
        case BreakType::MissingInNetwork:
            return "MISSING_IN_NETWORK";
    }
    return "?";
}

const char* to_string(Source s) {
    switch (s) {
        case Source::Merchant:
            return "merchant";
        case Source::Network:
            return "network";
        case Source::Bank:
            return "bank";
    }
    return "?";
}

void SourceTable::validate(const char* name) const {
    const std::size_t n = ref.size();
    const bool ok = txn_id.size() == n && pan_token.size() == n && merchant_id.size() == n &&
                    txn_type.size() == n && amount_minor.size() == n && auth_ts.size() == n &&
                    (settle_ts.empty() || settle_ts.size() == n);
    if (!ok) {
        throw std::invalid_argument(std::string(name) + ": column lengths differ");
    }
}

namespace {

constexpr std::int64_t kDay = 86'400;
using Row = std::int64_t;

// Interns strings (card tokens, merchant ids) into dense integer ids, so composite keys
// can be hashed as plain integers. Views point into the input tables, which outlive us.
class Interner {
public:
    std::int32_t id(std::string_view s) {
        auto [it, inserted] = map_.try_emplace(s, static_cast<std::int32_t>(map_.size()));
        return it->second;
    }

private:
    std::unordered_map<std::string_view, std::int32_t> map_;
};

// Composite fuzzy key: (card, merchant, txn_type, time bucket).
struct FuzzyKey {
    std::int32_t pan;
    std::int32_t merchant;
    std::int32_t type;
    std::int64_t bucket;
    bool operator==(const FuzzyKey&) const = default;
};

struct FuzzyKeyHash {
    std::size_t operator()(const FuzzyKey& k) const noexcept {
        // 64-bit mix of the four fields (splitmix-style finalizer).
        std::uint64_t h = static_cast<std::uint64_t>(k.pan) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<std::uint64_t>(k.merchant) + 0x7F4A7C159E3779B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(k.type) + (h << 6) + (h >> 2);
        h ^= static_cast<std::uint64_t>(k.bucket) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        return static_cast<std::size_t>(h);
    }
};

// Row indices sorted by ref (the canonical processing order).
std::vector<Row> ref_order(const SourceTable& t) {
    std::vector<Row> order(t.size());
    std::iota(order.begin(), order.end(), Row{0});
    auto less = [&](Row a, Row b) { return t.ref[a] < t.ref[b]; };
    if (!std::is_sorted(order.begin(), order.end(), less)) {
        std::sort(order.begin(), order.end(), less);
    }
    return order;
}

struct Deduped {
    std::vector<Row> kept;  // in ref order
    std::vector<Row> dups;  // in ref order
};

Deduped dedupe(const SourceTable& t) {
    Deduped d;
    d.kept.reserve(t.size());
    std::unordered_set<std::string_view> seen;
    seen.reserve(t.size());
    for (Row r : ref_order(t)) {
        const std::string& id = t.txn_id[r];
        if (!id.empty() && !seen.insert(id).second) {
            d.dups.push_back(r);
        } else {
            d.kept.push_back(r);
        }
    }
    return d;
}

std::int64_t tolerance(std::int64_t amount, const Config& cfg) {
    return std::max(floor_div(amount * cfg.amount_tol_bps, 10'000), cfg.amount_tol_abs);
}

// Matches `left` rows (in ref order) to network rows. Returns, per network row index,
// the matched left row (or -1) and the method.
void match_side(const SourceTable& left, const std::vector<Row>& left_kept, const SourceTable& net,
                const std::vector<Row>& net_kept,
                const std::unordered_map<std::string_view, Row>& net_by_id, Interner& pans,
                Interner& merchants, Interner& types, const Config& cfg,
                std::vector<Row>& left_for_net, std::vector<Method>& method_for_net,
                std::vector<char>& left_matched) {
    left_for_net.assign(net.size(), -1);
    method_for_net.assign(net.size(), Method::None);
    left_matched.assign(left.size(), 0);

    // 1) exact on txn_id
    std::vector<Row> rest;
    for (Row r : left_kept) {
        const std::string& id = left.txn_id[r];
        if (!id.empty()) {
            if (auto it = net_by_id.find(id); it != net_by_id.end()) {
                left_for_net[it->second] = r;
                method_for_net[it->second] = Method::Exact;
                left_matched[r] = 1;
                continue;
            }
        }
        rest.push_back(r);
    }

    // 2) index unmatched network rows into (card, merchant, type, time-bucket) buckets
    const std::int64_t w = std::max<std::int64_t>(cfg.time_window_s, 1);
    std::unordered_map<FuzzyKey, std::vector<Row>, FuzzyKeyHash> buckets;
    for (Row n : net_kept) {
        if (method_for_net[n] != Method::None) continue;
        FuzzyKey k{pans.id(net.pan_token[n]), merchants.id(net.merchant_id[n]),
                   types.id(net.txn_type[n]), floor_div(net.auth_ts[n], w)};
        buckets[k].push_back(n);
    }
    if (buckets.empty()) return;

    // 3) greedy: each left row (ref order) takes its best free candidate.
    //    best = min (|amount diff|, |time diff|, network ref)
    std::vector<char> taken(net.size(), 0);
    for (Row l : rest) {
        FuzzyKey k{pans.id(left.pan_token[l]), merchants.id(left.merchant_id[l]),
                   types.id(left.txn_type[l]), floor_div(left.auth_ts[l], w)};
        Row best = -1;
        std::int64_t best_da = 0, best_dt = 0;
        for (std::int64_t db = -1; db <= 1; ++db) {
            FuzzyKey kk = k;
            kk.bucket += db;
            auto it = buckets.find(kk);
            if (it == buckets.end()) continue;
            for (Row n : it->second) {
                if (taken[n]) continue;
                const std::int64_t dt = std::llabs(left.auth_ts[l] - net.auth_ts[n]);
                const std::int64_t da = std::llabs(left.amount_minor[l] - net.amount_minor[n]);
                if (dt > cfg.time_window_s || da > tolerance(net.amount_minor[n], cfg)) continue;
                const bool better = best < 0 || da < best_da || (da == best_da && dt < best_dt) ||
                                    (da == best_da && dt == best_dt && net.ref[n] < net.ref[best]);
                if (better) {
                    best = n;
                    best_da = da;
                    best_dt = dt;
                }
            }
        }
        if (best >= 0) {
            taken[best] = 1;
            left_for_net[best] = l;
            method_for_net[best] = Method::Fuzzy;
            left_matched[l] = 1;
        }
    }
}

}  // namespace

Result reconcile(const SourceTable& merchant, const SourceTable& network, const SourceTable& bank,
                 const Config& cfg) {
    merchant.validate("merchant");
    network.validate("network");
    bank.validate("bank");
    if (!bank.has_settle() && bank.size() > 0) {
        throw std::invalid_argument("bank: settle_ts column required");
    }
    const auto t0 = std::chrono::steady_clock::now();

    const Deduped m = dedupe(merchant);
    const Deduped n = dedupe(network);
    const Deduped b = dedupe(bank);

    std::unordered_map<std::string_view, Row> net_by_id;
    net_by_id.reserve(n.kept.size());
    for (Row r : n.kept) {
        if (!network.txn_id[r].empty()) net_by_id.emplace(network.txn_id[r], r);
    }

    Interner pans, merchants, types;
    std::vector<Row> m_for_n, b_for_n;
    std::vector<Method> m_method, b_method;
    std::vector<char> m_matched, b_matched;
    match_side(merchant, m.kept, network, n.kept, net_by_id, pans, merchants, types, cfg, m_for_n,
               m_method, m_matched);
    match_side(bank, b.kept, network, n.kept, net_by_id, pans, merchants, types, cfg, b_for_n,
               b_method, b_matched);

    Result res;
    const std::size_t k = n.kept.size();
    res.network_row.reserve(k);
    res.merchant_row.reserve(k);
    res.bank_row.reserve(k);
    res.merchant_method.reserve(k);
    res.bank_method.reserve(k);

    auto add = [&res](BreakType t, Source s, Row nr, Row mr, Row br, std::int64_t amt,
                      std::int64_t observed) {
        res.breaks.push_back(Break{t, s, nr, mr, br, amt, observed});
    };

    for (Row nr : n.kept) {
        const Row mr = m_for_n[nr];
        const Row br = b_for_n[nr];
        res.network_row.push_back(nr);
        res.merchant_row.push_back(mr);
        res.bank_row.push_back(br);
        res.merchant_method.push_back(m_method[nr]);
        res.bank_method.push_back(b_method[nr]);

        const std::int64_t amt = network.amount_minor[nr];
        if (mr < 0) {
            add(BreakType::MissingInMerchant, Source::Merchant, nr, mr, br, amt, amt);
        } else if (merchant.amount_minor[mr] != amt) {
            add(BreakType::AmountMismatch, Source::Merchant, nr, mr, br, amt,
                merchant.amount_minor[mr]);
        }
        if (br < 0) {
            const bool refund = network.txn_type[nr] == "REFUND";
            add(refund ? BreakType::RefundUnsettled : BreakType::MissingInBank, Source::Bank, nr,
                mr, br, amt, amt);
        } else {
            if (bank.amount_minor[br] != amt) {
                add(BreakType::AmountMismatch, Source::Bank, nr, mr, br, amt,
                    bank.amount_minor[br]);
            }
            const std::int64_t lag =
                floor_div(bank.settle_ts[br], kDay) - floor_div(network.auth_ts[nr], kDay);
            if (lag > cfg.sla_days) {
                add(BreakType::LateSettlement, Source::Bank, nr, mr, br, amt, amt);
            }
        }
    }

    for (Row r : m.kept) {
        if (!m_matched[r]) {
            add(BreakType::MissingInNetwork, Source::Merchant, -1, r, -1, merchant.amount_minor[r],
                merchant.amount_minor[r]);
        }
    }
    for (Row r : b.kept) {
        if (!b_matched[r]) {
            add(BreakType::MissingInNetwork, Source::Bank, -1, -1, r, bank.amount_minor[r],
                bank.amount_minor[r]);
        }
    }
    for (Row r : m.dups) {
        add(BreakType::Duplicate, Source::Merchant, -1, r, -1, merchant.amount_minor[r],
            merchant.amount_minor[r]);
    }
    for (Row r : b.dups) {
        add(BreakType::Duplicate, Source::Bank, -1, -1, r, bank.amount_minor[r],
            bank.amount_minor[r]);
    }
    for (Row r : n.dups) {
        add(BreakType::Duplicate, Source::Network, r, -1, -1, network.amount_minor[r],
            network.amount_minor[r]);
    }

    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  // namespace ledgerlens::recon
