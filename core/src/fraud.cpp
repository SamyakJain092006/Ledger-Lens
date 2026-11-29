#include "ledgerlens/fraud.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>

namespace ledgerlens::fraud {

double haversine_km(double lat1, double lon1, double lat2, double lon2) {
    constexpr double kEarthRadiusKm = 6371.0088;
    constexpr double kRad = std::numbers::pi / 180.0;
    const double dlat = (lat2 - lat1) * kRad;
    const double dlon = (lon2 - lon1) * kRad;
    const double a =
        std::sin(dlat / 2) * std::sin(dlat / 2) +
        std::cos(lat1 * kRad) * std::cos(lat2 * kRad) * std::sin(dlon / 2) * std::sin(dlon / 2);
    return 2.0 * kEarthRadiusKm * std::asin(std::min(1.0, std::sqrt(a)));
}

const char* rule_name(int bit_index) {
    static constexpr const char* kNames[kNumRules] = {"VELOCITY", "IMPOSSIBLE_TRAVEL",
                                                      "AMOUNT_SPIKE", "NEW_MCC", "ODD_HOURS"};
    return (bit_index >= 0 && bit_index < kNumRules) ? kNames[bit_index] : "?";
}

FraudEngine::FraudEngine(RuleConfig cfg) : cfg_(cfg) {}

namespace {

std::string fmt(const char* format, double a, double b = 0, double c = 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), format, a, b, c);
    return buf;
}

void append(std::string& reasons, const std::string& r) {
    if (!reasons.empty()) reasons += "; ";
    reasons += r;
}

}  // namespace

Score FraudEngine::score(const Txn& t) {
    Score s;
    Features& f = s.features;
    CardState& c = cards_[t.pan_token];
    f.history_len = c.n_txns;
    f.hour = static_cast<std::int32_t>(((t.auth_ts % 86'400) + 86'400) % 86'400 / 3600);

    // --- velocity: sliding window of timestamps ---------------------------------
    while (!c.recent.empty() && c.recent.front() <= t.auth_ts - cfg_.velocity_window_s) {
        c.recent.pop_front();
    }
    f.velocity_count = static_cast<std::int32_t>(c.recent.size()) + 1;
    if (f.velocity_count >= cfg_.velocity_count) {
        s.flags |= kVelocity;
        append(s.reasons, fmt("VELOCITY: %.0f txns on this card in %.0f min", f.velocity_count,
                              static_cast<double>(cfg_.velocity_window_s) / 60.0));
    }

    // --- impossible travel vs the last location ---------------------------------------
    // Compared with the most recent location. Exception: if that location was itself an
    // impossible jump (likely fraud), a txn consistent with the location before it is the
    // genuine cardholder and is not flagged.
    bool travel_anomaly = false;
    if (c.n_locations > 0) {
        f.seconds_since_last = static_cast<double>(t.auth_ts - c.last[0].ts);
        auto check = [&](const Location& p, double& dist, double& minutes) {
            dist = haversine_km(p.lat, p.lon, t.lat, t.lon);
            // at least 1 minute, so near-simultaneous txns don't divide by ~0
            const double hours =
                std::max<double>(static_cast<double>(t.auth_ts - p.ts), 60.0) / 3600.0;
            minutes = hours * 60.0;
            return dist / hours;
        };
        double dist = 0, minutes = 0;
        double speed = check(c.last[0], dist, minutes);
        travel_anomaly = dist > cfg_.min_distance_km && speed > cfg_.max_speed_kmh;
        if (travel_anomaly && c.last[0].anomalous && c.n_locations == 2) {
            double d2 = 0, m2 = 0;
            const double v2 = check(c.last[1], d2, m2);
            if (!(d2 > cfg_.min_distance_km && v2 > cfg_.max_speed_kmh)) {
                travel_anomaly = false;  // back where the card really is
                speed = v2;
                dist = d2;
            }
        }
        f.distance_km = dist;
        f.speed_kmh = speed;
        if (travel_anomaly) {
            s.flags |= kImpossibleTravel;
            append(s.reasons,
                   fmt("IMPOSSIBLE_TRAVEL: %.0f km in %.0f min (%.0f km/h)", dist, minutes, speed));
        }
    }

    // --- amount spike: z-score vs rolling window (same currency) --------------------
    AmountStats* st = nullptr;
    for (auto& a : c.amounts) {
        if (a.currency == t.currency) st = &a;
    }
    if (st == nullptr) {
        c.amounts.push_back(AmountStats{t.currency, {}, 0.0, 0.0});
        st = &c.amounts.back();
    }
    const auto n = static_cast<double>(st->window.size());
    const auto x = static_cast<double>(t.amount_minor);
    if (n >= 1) {
        const double mean = st->sum / n;
        f.amount_ratio = mean > 0 ? x / mean : 1.0;
        if (static_cast<int>(n) >= cfg_.amount_min_history) {
            const double var = std::max(0.0, (st->sumsq - n * mean * mean) / (n - 1));
            // floor the std-dev so a card with near-constant spend can still be scored
            const double sd = std::max(std::sqrt(var), 0.1 * mean + 1.0);
            f.amount_z = (x - mean) / sd;
            if (f.amount_z >= cfg_.amount_z_threshold) {
                s.flags |= kAmountSpike;
                append(s.reasons, fmt("AMOUNT_SPIKE: %.1fx the card's average (z=%.1f)",
                                      f.amount_ratio, f.amount_z));
            }
        }
    }

    // --- new merchant category ------------------------------------------------------
    f.new_mcc = !c.mccs.contains(t.mcc);
    if (f.new_mcc && c.n_txns >= cfg_.mcc_min_history) {
        s.flags |= kNewMcc;
        append(s.reasons, fmt("NEW_MCC: first purchase in category %.0f after %.0f txns",
                              static_cast<double>(t.mcc), static_cast<double>(c.n_txns)));
    }

    // --- odd hours ---------------------------------------------------------------------
    if (f.hour >= cfg_.odd_hour_start && f.hour < cfg_.odd_hour_end) {
        s.flags |= kOddHours;
        append(s.reasons, fmt("ODD_HOURS: transaction at %02.0f:00", f.hour));
    }

    // --- combine -------------------------------------------------------------------------
    double keep = 1.0;
    for (int i = 0; i < kNumRules; ++i) {
        if (s.flags & (1u << i)) keep *= 1.0 - cfg_.weights[static_cast<std::size_t>(i)];
    }
    s.rule_score = 1.0 - keep;
    s.flagged = s.rule_score >= cfg_.flag_threshold;

    // --- update state (after scoring, so a txn is never compared with itself) ----------
    c.recent.push_back(t.auth_ts);
    c.last[1] = c.last[0];
    c.last[0] = Location{t.lat, t.lon, t.auth_ts, travel_anomaly};
    c.n_locations = std::min(c.n_locations + 1, 2);
    st->window.push_back(t.amount_minor);
    st->sum += x;
    st->sumsq += x * x;
    if (static_cast<int>(st->window.size()) > cfg_.amount_history) {
        const auto old = static_cast<double>(st->window.front());
        st->window.pop_front();
        st->sum -= old;
        st->sumsq -= old * old;
    }
    c.mccs.insert(t.mcc);
    ++c.n_txns;
    return s;
}

}  // namespace ledgerlens::fraud
