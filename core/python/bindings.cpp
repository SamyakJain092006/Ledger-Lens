// pybind11 bindings: exposes the C++ engines as the Python module `ledgerlens._core`.
//
// Data crosses the boundary as columns (lists of str, numpy int64 arrays) and results
// come back as numpy arrays of row indices, so no per-row Python objects are created.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <string>
#include <vector>

#include "ledgerlens/fraud.hpp"
#include "ledgerlens/money.hpp"
#include "ledgerlens/recon.hpp"

namespace py = pybind11;
using namespace ledgerlens;

namespace {

using I64Array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

std::vector<std::int64_t> to_vec(const I64Array& a) {
    auto r = a.unchecked<1>();
    std::vector<std::int64_t> v(static_cast<std::size_t>(r.shape(0)));
    for (py::ssize_t i = 0; i < r.shape(0); ++i) v[static_cast<std::size_t>(i)] = r(i);
    return v;
}

template <typename T>
py::array_t<T> to_numpy(const std::vector<T>& v) {
    py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

recon::SourceTable make_table(py::dict cols) {
    recon::SourceTable t;
    t.ref = cols["ref"].cast<std::vector<std::string>>();
    t.txn_id = cols["txn_id"].cast<std::vector<std::string>>();
    t.pan_token = cols["pan_token"].cast<std::vector<std::string>>();
    t.merchant_id = cols["merchant_id"].cast<std::vector<std::string>>();
    t.txn_type = cols["txn_type"].cast<std::vector<std::string>>();
    t.amount_minor = to_vec(cols["amount_minor"].cast<I64Array>());
    t.auth_ts = to_vec(cols["auth_ts"].cast<I64Array>());
    if (cols.contains("settle_ts")) t.settle_ts = to_vec(cols["settle_ts"].cast<I64Array>());
    return t;
}

py::dict reconcile_py(py::dict merchant, py::dict network, py::dict bank,
                      std::int64_t time_window_s, std::int64_t amount_tol_bps,
                      std::int64_t amount_tol_abs, std::int64_t sla_days) {
    const auto m = make_table(merchant);
    const auto n = make_table(network);
    const auto b = make_table(bank);
    const recon::Config cfg{time_window_s, amount_tol_bps, amount_tol_abs, sla_days};

    recon::Result res;
    {
        py::gil_scoped_release release;  // let other Python threads run meanwhile
        res = recon::reconcile(m, n, b, cfg);
    }

    auto as_u8 = [](const std::vector<recon::Method>& v) {
        std::vector<std::uint8_t> out(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<std::uint8_t>(v[i]);
        return out;
    };
    const std::size_t nb = res.breaks.size();
    std::vector<std::uint8_t> type(nb), source(nb);
    std::vector<std::int64_t> nr(nb), mr(nb), br(nb), amt(nb), obs(nb);
    for (std::size_t i = 0; i < nb; ++i) {
        const auto& x = res.breaks[i];
        type[i] = static_cast<std::uint8_t>(x.type);
        source[i] = static_cast<std::uint8_t>(x.source);
        nr[i] = x.network_row;
        mr[i] = x.merchant_row;
        br[i] = x.bank_row;
        amt[i] = x.amount_minor;
        obs[i] = x.observed_amount_minor;
    }

    py::dict breaks;
    breaks["type"] = to_numpy(type);
    breaks["source"] = to_numpy(source);
    breaks["network_row"] = to_numpy(nr);
    breaks["merchant_row"] = to_numpy(mr);
    breaks["bank_row"] = to_numpy(br);
    breaks["amount_minor"] = to_numpy(amt);
    breaks["observed_amount_minor"] = to_numpy(obs);

    py::dict out;
    out["network_row"] = to_numpy(res.network_row);
    out["merchant_row"] = to_numpy(res.merchant_row);
    out["bank_row"] = to_numpy(res.bank_row);
    out["merchant_method"] = to_numpy(as_u8(res.merchant_method));
    out["bank_method"] = to_numpy(as_u8(res.bank_method));
    out["breaks"] = breaks;
    out["elapsed_ms"] = res.elapsed_ms;
    return out;
}

fraud::RuleConfig rule_config(const py::kwargs& kw) {
    fraud::RuleConfig c;
    for (auto item : kw) {
        const auto key = item.first.cast<std::string>();
        const auto& v = item.second;
        if (key == "velocity_window_s")
            c.velocity_window_s = v.cast<std::int64_t>();
        else if (key == "velocity_count")
            c.velocity_count = v.cast<int>();
        else if (key == "max_speed_kmh")
            c.max_speed_kmh = v.cast<double>();
        else if (key == "min_distance_km")
            c.min_distance_km = v.cast<double>();
        else if (key == "amount_history")
            c.amount_history = v.cast<int>();
        else if (key == "amount_min_history")
            c.amount_min_history = v.cast<int>();
        else if (key == "amount_z_threshold")
            c.amount_z_threshold = v.cast<double>();
        else if (key == "mcc_min_history")
            c.mcc_min_history = v.cast<int>();
        else if (key == "odd_hour_start")
            c.odd_hour_start = v.cast<int>();
        else if (key == "odd_hour_end")
            c.odd_hour_end = v.cast<int>();
        else if (key == "flag_threshold")
            c.flag_threshold = v.cast<double>();
        else if (key == "weights") {
            const auto w = v.cast<std::vector<double>>();
            if (w.size() != fraud::kNumRules) throw py::value_error("weights must have 5 values");
            std::copy(w.begin(), w.end(), c.weights.begin());
        } else {
            throw py::value_error("unknown rule config key: " + key);
        }
    }
    return c;
}

py::dict score_to_dict(const fraud::Score& s) {
    py::dict d;
    d["flags"] = s.flags;
    d["rule_score"] = s.rule_score;
    d["flagged"] = s.flagged;
    d["reasons"] = s.reasons;
    const auto& f = s.features;
    d["velocity_count"] = f.velocity_count;
    d["seconds_since_last"] = f.seconds_since_last;
    d["distance_km"] = f.distance_km;
    d["speed_kmh"] = f.speed_kmh;
    d["amount_z"] = f.amount_z;
    d["amount_ratio"] = f.amount_ratio;
    d["history_len"] = f.history_len;
    d["new_mcc"] = f.new_mcc;
    d["hour"] = f.hour;
    return d;
}

// Score many transactions (in the given order) and return columns as numpy arrays.
py::dict score_batch(fraud::FraudEngine& eng, py::dict cols) {
    const auto pan = cols["pan_token"].cast<std::vector<std::string>>();
    const auto cur = cols["currency"].cast<std::vector<std::string>>();
    const auto mcc = to_vec(cols["mcc"].cast<I64Array>());
    const auto amt = to_vec(cols["amount_minor"].cast<I64Array>());
    const auto ts = to_vec(cols["auth_ts"].cast<I64Array>());
    auto lat_a = cols["lat"].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
    auto lon_a = cols["lon"].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
    const std::size_t n = pan.size();
    if (cur.size() != n || mcc.size() != n || amt.size() != n || ts.size() != n ||
        static_cast<std::size_t>(lat_a.size()) != n ||
        static_cast<std::size_t>(lon_a.size()) != n) {
        throw py::value_error("score_batch: column lengths differ");
    }
    const double* lat = lat_a.data();
    const double* lon = lon_a.data();

    std::vector<std::uint32_t> flags(n);
    std::vector<double> score(n), since(n), dist(n), speed(n), z(n), ratio(n);
    std::vector<std::int32_t> vel(n), hist(n), hour(n);
    std::vector<std::uint8_t> flagged(n), new_mcc(n);
    std::vector<std::string> reasons(n);
    {
        py::gil_scoped_release release;
        fraud::Txn t;
        for (std::size_t i = 0; i < n; ++i) {
            t.pan_token = pan[i];
            t.currency = cur[i];
            t.mcc = static_cast<std::int32_t>(mcc[i]);
            t.amount_minor = amt[i];
            t.auth_ts = ts[i];
            t.lat = lat[i];
            t.lon = lon[i];
            auto s = eng.score(t);
            flags[i] = s.flags;
            score[i] = s.rule_score;
            flagged[i] = s.flagged;
            reasons[i] = std::move(s.reasons);
            vel[i] = s.features.velocity_count;
            since[i] = s.features.seconds_since_last;
            dist[i] = s.features.distance_km;
            speed[i] = s.features.speed_kmh;
            z[i] = s.features.amount_z;
            ratio[i] = s.features.amount_ratio;
            hist[i] = s.features.history_len;
            new_mcc[i] = s.features.new_mcc;
            hour[i] = s.features.hour;
        }
    }
    py::dict out;
    out["flags"] = to_numpy(flags);
    out["rule_score"] = to_numpy(score);
    out["flagged"] = to_numpy(flagged);
    out["reasons"] = reasons;
    out["velocity_count"] = to_numpy(vel);
    out["seconds_since_last"] = to_numpy(since);
    out["distance_km"] = to_numpy(dist);
    out["speed_kmh"] = to_numpy(speed);
    out["amount_z"] = to_numpy(z);
    out["amount_ratio"] = to_numpy(ratio);
    out["history_len"] = to_numpy(hist);
    out["new_mcc"] = to_numpy(new_mcc);
    out["hour"] = to_numpy(hour);
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, mod) {
    mod.doc() = "Ledger Lens C++ core: reconciliation and fraud-rule engines";

    mod.def("parse_amount", &parse_amount, "Parse '123.45' into minor units");
    mod.def("format_amount", &format_amount, "Format minor units as '123.45'");

    mod.def("reconcile", &reconcile_py, py::arg("merchant"), py::arg("network"), py::arg("bank"),
            py::arg("time_window_s") = 120, py::arg("amount_tol_bps") = 2000,
            py::arg("amount_tol_abs") = 100, py::arg("sla_days") = 2,
            "Three-way reconciliation. Each source is a dict of columns.");

    py::class_<fraud::FraudEngine>(mod, "FraudEngine")
        .def(py::init([](const py::kwargs& kw) { return fraud::FraudEngine(rule_config(kw)); }),
             "FraudEngine(**config): streaming rule engine with per-card state")
        .def(
            "score",
            [](fraud::FraudEngine& e, const std::string& pan_token, std::int32_t mcc,
               std::int64_t amount_minor, const std::string& currency, std::int64_t auth_ts,
               double lat, double lon) {
                return score_to_dict(
                    e.score(fraud::Txn{pan_token, mcc, amount_minor, currency, auth_ts, lat, lon}));
            },
            py::arg("pan_token"), py::arg("mcc"), py::arg("amount_minor"), py::arg("currency"),
            py::arg("auth_ts"), py::arg("lat"), py::arg("lon"),
            "Score one transaction and update the card's state.")
        .def("score_batch", &score_batch, py::arg("columns"),
             "Score many transactions in order; returns numpy columns.")
        .def("reset", &fraud::FraudEngine::reset)
        .def_property_readonly("cards", &fraud::FraudEngine::cards);

    mod.def("haversine_km", &fraud::haversine_km);
    py::list rule_names;
    for (int i = 0; i < fraud::kNumRules; ++i) rule_names.append(fraud::rule_name(i));
    mod.attr("RULES") = rule_names;

    py::list break_names, source_names;
    for (int i = 0; i <= 6; ++i)
        break_names.append(recon::to_string(static_cast<recon::BreakType>(i)));
    for (int i = 0; i <= 2; ++i)
        source_names.append(recon::to_string(static_cast<recon::Source>(i)));
    mod.attr("BREAK_TYPES") = break_names;
    mod.attr("SOURCES") = source_names;
    mod.attr("METHODS") = py::make_tuple("", "exact", "fuzzy");
}
