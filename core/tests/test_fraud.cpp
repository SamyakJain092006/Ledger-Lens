#include "ledgerlens/fraud.hpp"

#include <gtest/gtest.h>

#include <string>

using namespace ledgerlens::fraud;

namespace {

constexpr std::int64_t T = 1'793'491'200 + 12 * 3600;  // 2026-11-01 12:00 UTC
constexpr double kMumbai[2] = {19.0760, 72.8777};
constexpr double kDelhi[2] = {28.6139, 77.2090};
constexpr double kPune[2] = {18.5204, 73.8567};

Txn txn(std::int64_t ts, std::int64_t amount = 1000, int mcc = 5411, const double* where = kMumbai,
        std::string pan = "tok_a") {
    return Txn{std::move(pan), mcc, amount, "INR", ts, where[0], where[1]};
}

bool has(const Score& s, Rule r) { return (s.flags & r) != 0; }

// Feed n ordinary daytime purchases, one per day, so the card has a history.
void warm_up(FraudEngine& e, int n = 10, const std::string& pan = "tok_a") {
    for (int i = 0; i < n; ++i) {
        e.score(txn(T - (n - i) * 86'400, 1000 + 50 * (i % 3), 5411, kMumbai, pan));
    }
}

}  // namespace

TEST(Haversine, KnownDistances) {
    EXPECT_NEAR(haversine_km(kMumbai[0], kMumbai[1], kDelhi[0], kDelhi[1]), 1150, 10);
    EXPECT_NEAR(haversine_km(51.5074, -0.1278, 40.7128, -74.0060), 5570, 20);  // London-NYC
    EXPECT_DOUBLE_EQ(haversine_km(10, 20, 10, 20), 0.0);
}

TEST(Velocity, FiresOnThirdTxnInTenMinutes) {
    FraudEngine e;
    warm_up(e);
    EXPECT_FALSE(has(e.score(txn(T)), kVelocity));
    EXPECT_FALSE(has(e.score(txn(T + 60)), kVelocity));
    const auto s = e.score(txn(T + 120));
    EXPECT_TRUE(has(s, kVelocity));
    EXPECT_EQ(s.features.velocity_count, 3);
    EXPECT_TRUE(s.flagged);
    EXPECT_NE(s.reasons.find("VELOCITY: 3 txns on this card in 10 min"), std::string::npos);
}

TEST(Velocity, WindowSlides) {
    FraudEngine e;
    for (int i = 0; i < 2; ++i) e.score(txn(T + i * 60));
    // window is (t - 10 min, t]: 10.5 minutes after the first txn, it has left
    const auto s = e.score(txn(T + 630));
    EXPECT_EQ(s.features.velocity_count, 2);
    EXPECT_FALSE(has(s, kVelocity));
}

TEST(Velocity, CardsAreIndependent) {
    FraudEngine e;
    for (int i = 0; i < 2; ++i) e.score(txn(T + i, 1000, 5411, kMumbai, "tok_a"));
    EXPECT_FALSE(has(e.score(txn(T + 5, 1000, 5411, kMumbai, "tok_b")), kVelocity));
    EXPECT_EQ(e.cards(), 2u);
}

TEST(ImpossibleTravel, MumbaiToDelhiInThirtyMinutes) {
    FraudEngine e;
    warm_up(e);
    e.score(txn(T));
    const auto s = e.score(txn(T + 1800, 1000, 5411, kDelhi));
    EXPECT_TRUE(has(s, kImpossibleTravel));
    EXPECT_GT(s.features.speed_kmh, 2000);
    EXPECT_NEAR(s.features.distance_km, 1150, 10);
    EXPECT_EQ(s.reasons.rfind("IMPOSSIBLE_TRAVEL: ", 0), 0u) << s.reasons;
    EXPECT_NE(s.reasons.find(" km in 30 min ("), std::string::npos) << s.reasons;
}

TEST(ImpossibleTravel, PlausibleFlightIsFine) {
    FraudEngine e;
    e.score(txn(T));
    EXPECT_FALSE(has(e.score(txn(T + 3 * 3600, 1000, 5411, kDelhi)), kImpossibleTravel));
}

TEST(ImpossibleTravel, SecondJumpStillFlagged) {
    FraudEngine e;
    e.score(txn(T));
    EXPECT_TRUE(has(e.score(txn(T + 600, 1000, 5411, kDelhi)), kImpossibleTravel));
    const double kLondon[2] = {51.5074, -0.1278};
    EXPECT_TRUE(has(e.score(txn(T + 1200, 1000, 5411, kLondon)), kImpossibleTravel));
}

TEST(ImpossibleTravel, ShortHopsIgnored) {
    FraudEngine e;  // Mumbai->Pune is ~120 km: below min_distance_km even if fast
    e.score(txn(T));
    EXPECT_FALSE(has(e.score(txn(T + 300, 1000, 5411, kPune)), kImpossibleTravel));
}

TEST(ImpossibleTravel, ReturnAfterFraudIsNotFlagged) {
    FraudEngine e;
    e.score(txn(T));                                            // home
    e.score(txn(T + 600));                                      // home
    const auto f = e.score(txn(T + 1200, 1000, 5411, kDelhi));  // fraud far away
    EXPECT_TRUE(has(f, kImpossibleTravel));
    // genuine cardholder back home: consistent with the second-to-last location
    EXPECT_FALSE(has(e.score(txn(T + 1800)), kImpossibleTravel));
}

TEST(AmountSpike, FiresFarAboveHistory) {
    FraudEngine e;
    warm_up(e);
    const auto s = e.score(txn(T, 30'000));
    EXPECT_TRUE(has(s, kAmountSpike));
    EXPECT_GT(s.features.amount_z, 4.0);
    EXPECT_NEAR(s.features.amount_ratio, 29.0, 1.0);
    EXPECT_FALSE(has(e.score(txn(T + 86'400, 1200)), kAmountSpike));
}

TEST(AmountSpike, AloneIsAWeakSignal) {
    FraudEngine e;
    warm_up(e);
    const auto s = e.score(txn(T, 30'000));
    EXPECT_TRUE(has(s, kAmountSpike));
    EXPECT_FALSE(s.flagged);
    // ...but a spike in a category the card never used is flagged
    const auto s2 = e.score(txn(T + 86'400, 60'000, 5944));
    EXPECT_TRUE(has(s2, kAmountSpike) && has(s2, kNewMcc));
    EXPECT_TRUE(s2.flagged);
}

TEST(AmountSpike, NeedsMinimumHistory) {
    FraudEngine e;
    warm_up(e, 3);
    EXPECT_FALSE(has(e.score(txn(T, 1'000'000)), kAmountSpike));
}

TEST(AmountSpike, CurrenciesTrackedSeparately) {
    FraudEngine e;
    warm_up(e);  // INR history
    Txn usd = txn(T, 30'000);
    usd.currency = "USD";
    EXPECT_FALSE(has(e.score(usd), kAmountSpike));  // no USD history yet
}

TEST(NewMcc, FiresAfterHistoryOnly) {
    FraudEngine e;
    e.score(txn(T - 86'400, 1000, 5411));
    EXPECT_FALSE(has(e.score(txn(T, 1000, 7995)), kNewMcc));  // too little history
    FraudEngine e2;
    warm_up(e2);
    const auto s = e2.score(txn(T, 1000, 7995));
    EXPECT_TRUE(has(s, kNewMcc));
    EXPECT_FALSE(s.flagged);  // weak signal alone does not flag
    EXPECT_FALSE(has(e2.score(txn(T + 86'400, 1000, 7995)), kNewMcc));  // seen now
}

TEST(OddHours, CombinedWithNewMccFlags) {
    FraudEngine e;
    warm_up(e);
    const std::int64_t three_am = T - 9 * 3600;  // 03:00
    const auto s = e.score(txn(three_am, 1000, 4829));
    EXPECT_TRUE(has(s, kOddHours));
    EXPECT_TRUE(has(s, kNewMcc));
    EXPECT_NEAR(s.rule_score, 1 - 0.65 * 0.7, 1e-9);
    EXPECT_TRUE(s.flagged);
}

TEST(OddHours, AloneDoesNotFlag) {
    FraudEngine e;
    warm_up(e);
    const auto s = e.score(txn(T - 9 * 3600));
    EXPECT_TRUE(has(s, kOddHours));
    EXPECT_FALSE(s.flagged);
}

TEST(Score, CleanTxnHasNoReasons) {
    FraudEngine e;
    warm_up(e);
    const auto s = e.score(txn(T));
    EXPECT_EQ(s.flags, 0u);
    EXPECT_EQ(s.rule_score, 0.0);
    EXPECT_TRUE(s.reasons.empty());
    EXPECT_EQ(s.features.history_len, 10);
}
