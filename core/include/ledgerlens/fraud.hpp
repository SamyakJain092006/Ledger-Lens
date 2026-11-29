#pragma once

// Streaming, rule-based fraud scoring. Transactions are fed in time order, one at a
// time; per-card state (recent timestamps, locations, amount history, seen MCCs) lives
// in memory. Each rule that fires adds a weight and a human-readable reason.

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ledgerlens::fraud {

double haversine_km(double lat1, double lon1, double lat2, double lon2);

enum Rule : std::uint32_t {
    kVelocity = 1u << 0,
    kImpossibleTravel = 1u << 1,
    kAmountSpike = 1u << 2,
    kNewMcc = 1u << 3,
    kOddHours = 1u << 4,
};
constexpr int kNumRules = 5;
const char* rule_name(int bit_index);

struct RuleConfig {
    // velocity: >= velocity_count transactions on one card within velocity_window_s
    std::int64_t velocity_window_s = 600;
    int velocity_count = 3;
    // impossible travel: implied speed above max_speed_kmh over more than min_distance_km
    double max_speed_kmh = 900.0;
    double min_distance_km = 300.0;
    // amount spike: z-score vs the card's last amount_history amounts (same currency)
    int amount_history = 50;
    int amount_min_history = 5;
    double amount_z_threshold = 4.0;
    // new merchant category: card has >= mcc_min_history txns and never used this MCC
    int mcc_min_history = 5;
    // odd hours: hour of day (UTC == local in the simulator) in [odd_hour_start, odd_hour_end)
    int odd_hour_start = 1;
    int odd_hour_end = 5;
    // weights per rule (score = 1 - prod(1 - w) over fired rules); flagged if >= threshold
    // AMOUNT_SPIKE is a weak signal alone: legit big tickets (flights, hotels) overlap with it.
    std::array<double, kNumRules> weights{0.6, 0.7, 0.35, 0.35, 0.3};
    double flag_threshold = 0.5;
};

struct Txn {
    std::string pan_token;
    std::int32_t mcc = 0;
    std::int64_t amount_minor = 0;
    std::string currency;
    std::int64_t auth_ts = 0;
    double lat = 0.0;
    double lon = 0.0;
};

// Numeric signals, also used as ML features.
struct Features {
    std::int32_t velocity_count = 0;   // txns on this card in the window, incl. this one
    double seconds_since_last = -1.0;  // -1 if first txn of the card
    double distance_km = 0.0;          // to the last location
    double speed_kmh = 0.0;            // implied speed from the last location
    double amount_z = 0.0;             // 0 if not enough history
    double amount_ratio = 1.0;         // amount / rolling mean (1 if no history)
    std::int32_t history_len = 0;      // txns previously seen on this card
    bool new_mcc = false;
    std::int32_t hour = 0;
};

struct Score {
    std::uint32_t flags = 0;  // bitmask of Rule
    double rule_score = 0.0;  // 0..1
    bool flagged = false;
    Features features;
    std::string reasons;  // "; "-separated, empty if no rule fired
};

class FraudEngine {
public:
    explicit FraudEngine(RuleConfig cfg = {});

    // Score a transaction, then fold it into the card's state.
    Score score(const Txn& t);

    [[nodiscard]] std::size_t cards() const { return cards_.size(); }
    [[nodiscard]] const RuleConfig& config() const { return cfg_; }
    void reset() { cards_.clear(); }

private:
    struct Location {
        double lat, lon;
        std::int64_t ts;
        bool anomalous;  // this location was an impossible jump
    };
    struct AmountStats {
        std::string currency;
        std::deque<std::int64_t> window;
        double sum = 0.0, sumsq = 0.0;
    };
    struct CardState {
        std::deque<std::int64_t> recent;  // timestamps within the velocity window
        std::array<Location, 2> last{};   // [0] = most recent
        int n_locations = 0;
        std::vector<AmountStats> amounts;  // per currency (cards rarely use more than 2)
        std::unordered_set<std::int32_t> mccs;
        std::int32_t n_txns = 0;
    };

    RuleConfig cfg_;
    std::unordered_map<std::string, CardState> cards_;
};

}  // namespace ledgerlens::fraud
