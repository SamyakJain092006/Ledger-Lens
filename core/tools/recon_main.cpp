// Standalone reconciler: ledgerlens_recon <data_dir> [breaks_out.csv]
// Reads merchant_ledger.csv, network_log.csv and bank_settlement.csv from data_dir,
// prints timing and break counts, and optionally writes the breaks.

#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <string>

#include "ledgerlens/csv.hpp"
#include "ledgerlens/recon.hpp"

using namespace ledgerlens;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <data_dir> [breaks_out.csv]\n", argv[0]);
        return 2;
    }
    try {
        const std::string dir = argv[1];
        const auto t0 = std::chrono::steady_clock::now();
        const auto m = csv::load_source(dir + "/merchant_ledger.csv", "merchant_ref");
        const auto n = csv::load_source(dir + "/network_log.csv", "network_ref");
        const auto b = csv::load_source(dir + "/bank_settlement.csv", "bank_ref");
        const auto t1 = std::chrono::steady_clock::now();
        const auto res = recon::reconcile(m, n, b, recon::Config{});

        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("rows: merchant=%zu network=%zu bank=%zu\n", m.size(), n.size(), b.size());
        std::printf("load_ms=%.1f reconcile_ms=%.1f\n", load_ms, res.elapsed_ms);

        std::array<std::size_t, 7> counts{};
        for (const auto& br : res.breaks) ++counts[static_cast<std::size_t>(br.type)];
        for (std::size_t i = 0; i < counts.size(); ++i) {
            std::printf("  %-20s %zu\n", recon::to_string(static_cast<recon::BreakType>(i)),
                        counts[i]);
        }

        if (argc >= 3) {
            std::ofstream out(argv[2]);
            out << "break_type,source,network_ref,merchant_ref,bank_ref,amount_minor,"
                   "observed_amount_minor\n";
            for (const auto& br : res.breaks) {
                out << recon::to_string(br.type) << ',' << recon::to_string(br.source) << ','
                    << (br.network_row >= 0 ? n.ref[br.network_row] : "") << ','
                    << (br.merchant_row >= 0 ? m.ref[br.merchant_row] : "") << ','
                    << (br.bank_row >= 0 ? b.ref[br.bank_row] : "") << ',' << br.amount_minor << ','
                    << br.observed_amount_minor << '\n';
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
