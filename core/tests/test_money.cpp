#include "ledgerlens/money.hpp"

#include <gtest/gtest.h>

#include <stdexcept>

using ledgerlens::format_amount;
using ledgerlens::parse_amount;
using ledgerlens::within_tolerance;

TEST(Money, ParsesWholeAndFractional) {
    EXPECT_EQ(parse_amount("123.45"), 12345);
    EXPECT_EQ(parse_amount("0.10"), 10);
    EXPECT_EQ(parse_amount("1.5"), 150);
    EXPECT_EQ(parse_amount("42"), 4200);
    EXPECT_EQ(parse_amount("-7.01"), -701);
}

TEST(Money, RejectsMalformed) {
    EXPECT_THROW(parse_amount(""), std::invalid_argument);
    EXPECT_THROW(parse_amount("abc"), std::invalid_argument);
    EXPECT_THROW(parse_amount("1.234"), std::invalid_argument);
    EXPECT_THROW(parse_amount("1,00"), std::invalid_argument);
    EXPECT_THROW(parse_amount("-"), std::invalid_argument);
}

TEST(Money, FormatRoundTrips) {
    for (const char* s : {"0.00", "0.05", "123.45", "-7.01", "1000000.99"}) {
        EXPECT_EQ(format_amount(parse_amount(s)), s);
    }
}

TEST(Money, Tolerance) {
    EXPECT_TRUE(within_tolerance(1000, 1001, 1));
    EXPECT_TRUE(within_tolerance(1001, 1000, 1));
    EXPECT_FALSE(within_tolerance(1000, 1002, 1));
    static_assert(within_tolerance(5, 5, 0));
}
