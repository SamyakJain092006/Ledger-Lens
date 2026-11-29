// Per-transaction latency of the streaming fraud engine.
// usage: ledgerlens_fraud_bench <network_log.csv>
// Loads the network log (already sorted by auth_ts), then times every score() call.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ledgerlens/csv.hpp"
#include "ledgerlens/fraud.hpp"

using namespace ledgerlens;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <network_log.csv>\n", argv[0]);
        return 2;
    }
    try {
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("cannot open ") + argv[1]);
        std::string line;
        std::getline(in, line);
        const auto header = csv::split_line(line);
        std::unordered_map<std::string, std::size_t> idx;
        for (std::size_t i = 0; i < header.size(); ++i) idx[header[i]] = i;
        for (const char* c :
             {"pan_token", "mcc", "amount_minor", "currency", "auth_ts", "lat", "lon"}) {
            if (!idx.count(c)) throw std::runtime_error(std::string("missing column ") + c);
        }
        std::vector<fraud::Txn> txns;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const auto f = csv::split_line(line);
            txns.push_back(fraud::Txn{f[idx["pan_token"]], std::stoi(f[idx["mcc"]]),
                                      std::stoll(f[idx["amount_minor"]]), f[idx["currency"]],
                                      std::stoll(f[idx["auth_ts"]]), std::stod(f[idx["lat"]]),
                                      std::stod(f[idx["lon"]])});
        }

        fraud::FraudEngine engine;
        std::vector<double> ns(txns.size());
        std::size_t flagged = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < txns.size(); ++i) {
            const auto a = std::chrono::steady_clock::now();
            const auto s = engine.score(txns[i]);
            const auto b = std::chrono::steady_clock::now();
            ns[i] = std::chrono::duration<double, std::nano>(b - a).count();
            flagged += s.flagged;
        }
        const double total_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::sort(ns.begin(), ns.end());
        auto pct = [&](double p) {
            const auto k = static_cast<std::size_t>(p / 100.0 * static_cast<double>(ns.size() - 1));
            return ns[k] / 1000.0;
        };
        std::printf("txns=%zu cards=%zu flagged=%zu\n", txns.size(), engine.cards(), flagged);
        std::printf("total_s=%.3f throughput_tps=%.0f\n", total_s,
                    static_cast<double>(txns.size()) / total_s);
        std::printf("p50_us=%.3f p90_us=%.3f p99_us=%.3f p999_us=%.3f max_us=%.3f\n", pct(50),
                    pct(90), pct(99), pct(99.9), ns.back() / 1000.0);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
