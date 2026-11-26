#include "ledgerlens/csv.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

using ledgerlens::csv::load_source;
using ledgerlens::csv::split_line;

TEST(Csv, SplitPlainAndQuoted) {
    EXPECT_EQ(split_line("a,b,,c"), (std::vector<std::string>{"a", "b", "", "c"}));
    EXPECT_EQ(split_line("\"x,y\",\"he said \"\"hi\"\"\",z\r"),
              (std::vector<std::string>{"x,y", "he said \"hi\"", "z"}));
}

TEST(Csv, LoadsBankFileWithEmptySettle) {
    const auto path = std::filesystem::temp_directory_path() / "ll_bank_test.csv";
    {
        std::ofstream f(path);
        f << "bank_ref,txn_id,pan_token,merchant_id,amount_minor,currency,txn_type,auth_ts,"
             "settle_ts\n"
          << "BK1,TX1,tok,MER,1234,USD,PURCHASE,100,200\n"
          << "BK2,,tok,MER,99,USD,REFUND,300,\n";
    }
    const auto t = load_source(path.string(), "bank_ref");
    ASSERT_EQ(t.size(), 2u);
    EXPECT_EQ(t.ref[1], "BK2");
    EXPECT_EQ(t.txn_id[1], "");
    EXPECT_EQ(t.amount_minor[0], 1234);
    EXPECT_EQ(t.settle_ts[0], 200);
    EXPECT_EQ(t.settle_ts[1], -1);
    std::filesystem::remove(path);
}

TEST(Csv, MissingColumnThrows) {
    const auto path = std::filesystem::temp_directory_path() / "ll_bad_test.csv";
    {
        std::ofstream f(path);
        f << "network_ref,txn_id\nNW1,TX1\n";
    }
    EXPECT_THROW(load_source(path.string(), "network_ref"), std::runtime_error);
    std::filesystem::remove(path);
}
