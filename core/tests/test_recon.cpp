#include "ledgerlens/recon.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

using namespace ledgerlens::recon;

namespace {

constexpr std::int64_t T = 1'793'491'200;  // 2026-11-01 00:00 UTC
constexpr std::int64_t DAY = 86'400;

struct Row {
    std::string txn_id;
    std::int64_t amount = 1000;
    std::int64_t ts = T + 3600;
    std::string pan = "tok_a";
    std::string merchant = "MER000001";
    std::string type = "PURCHASE";
    std::int64_t settle = T + 3600 + DAY;
};

Row txn(int i) {
    Row r;
    r.txn_id = "TX" + std::string(10 - std::to_string(i).size(), '0') + std::to_string(i);
    return r;
}

SourceTable table(const std::vector<Row>& rows, const std::string& prefix, bool settle) {
    SourceTable t;
    int i = 0;
    for (const auto& r : rows) {
        t.ref.push_back(prefix + std::to_string(100 + i++));
        t.txn_id.push_back(r.txn_id);
        t.pan_token.push_back(r.pan);
        t.merchant_id.push_back(r.merchant);
        t.txn_type.push_back(r.type);
        t.amount_minor.push_back(r.amount);
        t.auth_ts.push_back(r.ts);
        if (settle) t.settle_ts.push_back(r.settle);
    }
    return t;
}

Result run(const std::vector<Row>& net, const std::vector<Row>& mer, const std::vector<Row>& bank,
           Config cfg = {}) {
    return reconcile(table(mer, "MR", false), table(net, "NW", false), table(bank, "BK", true),
                     cfg);
}

std::vector<std::pair<std::string, std::string>> kinds(const Result& r) {
    std::vector<std::pair<std::string, std::string>> out;
    for (const auto& b : r.breaks) out.emplace_back(to_string(b.type), to_string(b.source));
    std::sort(out.begin(), out.end());
    return out;
}

using Kinds = std::vector<std::pair<std::string, std::string>>;

}  // namespace

TEST(Recon, CleanThreeWayMatch) {
    const std::vector<Row> rows{txn(1), txn(2)};
    const auto r = run(rows, rows, rows);
    EXPECT_TRUE(r.breaks.empty());
    ASSERT_EQ(r.network_row.size(), 2u);
    for (std::size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(r.merchant_method[i], Method::Exact);
        EXPECT_EQ(r.bank_method[i], Method::Exact);
    }
}

TEST(Recon, FuzzyMatchWhenIdBlankOrGarbled) {
    Row m = txn(1);
    m.txn_id = "";
    m.ts += 60;
    Row b = txn(1);
    b.txn_id = "TX00000O0001";
    const auto r = run({txn(1)}, {m}, {b});
    EXPECT_TRUE(r.breaks.empty());
    EXPECT_EQ(r.merchant_method[0], Method::Fuzzy);
    EXPECT_EQ(r.bank_method[0], Method::Fuzzy);
}

TEST(Recon, FuzzyRespectsTimeWindow) {
    Row m = txn(1);
    m.txn_id = "";
    m.ts += 121;
    EXPECT_EQ(kinds(run({txn(1)}, {m}, {txn(1)})),
              (Kinds{{"MISSING_IN_MERCHANT", "merchant"}, {"MISSING_IN_NETWORK", "merchant"}}));
}

TEST(Recon, FuzzyWindowAcrossBucketBoundary) {
    // network at end of one 120 s bucket, merchant at start of the next one
    Row n = txn(1);
    n.ts = T + 119;
    Row m = n;
    m.txn_id = "";
    m.ts = T + 121;
    const auto r = run({n}, {m}, {n});
    EXPECT_TRUE(r.breaks.empty());
    EXPECT_EQ(r.merchant_method[0], Method::Fuzzy);
}

TEST(Recon, FuzzyRespectsAmountTolerance) {
    Row within = txn(1);
    within.txn_id = "";
    within.amount = 1150;  // 15% < 20%
    Row n2 = txn(2);
    n2.pan = "tok_b";
    Row beyond = n2;
    beyond.txn_id = "";
    beyond.amount = 1250;  // 25% > 20%
    const auto k = kinds(run({txn(1), n2}, {txn(1), n2}, {within, beyond}));
    EXPECT_EQ(k, (Kinds{{"AMOUNT_MISMATCH", "bank"},
                        {"MISSING_IN_BANK", "bank"},
                        {"MISSING_IN_NETWORK", "bank"}}));
}

TEST(Recon, GreedyPrefersClosestAmountThenTime) {
    Row n1 = txn(1), n2 = txn(2);
    n1.txn_id = n2.txn_id = "";
    n1.ts = T + 100;
    n2.ts = T + 110;
    n2.amount = 1010;
    Row m = txn(1);
    m.txn_id = "";
    m.ts = T + 100;
    m.amount = 1010;
    Row b1 = txn(1), b2 = txn(2);
    b1.ts = T + 100;
    b2.ts = T + 110;
    b2.amount = 1010;
    const auto r = run({n1, n2}, {m}, {b1, b2});
    EXPECT_EQ(r.merchant_row[0], -1);
    EXPECT_EQ(r.merchant_row[1], 0);
}

TEST(Recon, AmountMismatchAndLateSettlement) {
    Row b = txn(1);
    b.amount = 1080;
    b.settle = T + 3600 + 5 * DAY;
    const auto r = run({txn(1)}, {txn(1)}, {b});
    EXPECT_EQ(kinds(r), (Kinds{{"AMOUNT_MISMATCH", "bank"}, {"LATE_SETTLEMENT", "bank"}}));
    for (const auto& br : r.breaks) {
        if (br.type == BreakType::AmountMismatch) {
            EXPECT_EQ(br.amount_minor, 1000);
            EXPECT_EQ(br.observed_amount_minor, 1080);
        }
    }
}

TEST(Recon, SettlementOnTPlus2IsNotLate) {
    Row n = txn(1);
    n.ts = T + 23 * 3600;
    Row b = n;
    b.settle = T + 2 * DAY + 3 * 3600;
    EXPECT_TRUE(run({n}, {n}, {b}).breaks.empty());
}

TEST(Recon, MissingInBankVsRefundUnsettled) {
    Row r = txn(2);
    r.type = "REFUND";
    EXPECT_EQ(kinds(run({txn(1), r}, {txn(1), r}, {})),
              (Kinds{{"MISSING_IN_BANK", "bank"}, {"REFUND_UNSETTLED", "bank"}}));
}

TEST(Recon, MissingInMerchant) {
    EXPECT_EQ(kinds(run({txn(1), txn(2)}, {txn(1)}, {txn(1), txn(2)})),
              (Kinds{{"MISSING_IN_MERCHANT", "merchant"}}));
}

TEST(Recon, DuplicatesFlaggedAndFirstCopyKept) {
    const auto r = run({txn(1)}, {txn(1), txn(1)}, {txn(1), txn(1), txn(1)});
    EXPECT_EQ(kinds(r),
              (Kinds{{"DUPLICATE", "bank"}, {"DUPLICATE", "bank"}, {"DUPLICATE", "merchant"}}));
    EXPECT_EQ(r.merchant_row[0], 0);
    EXPECT_EQ(r.bank_row[0], 0);
}

TEST(Recon, RejectsMismatchedColumns) {
    auto n = table({txn(1)}, "NW", false);
    n.amount_minor.push_back(5);
    EXPECT_THROW(reconcile(table({}, "MR", false), n, table({}, "BK", true), {}),
                 std::invalid_argument);
}

TEST(Recon, FloorDiv) {
    EXPECT_EQ(floor_div(7, 2), 3);
    EXPECT_EQ(floor_div(-7, 2), -4);
    EXPECT_EQ(floor_div(-8, 2), -4);
}
