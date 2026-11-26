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

}  // namespace

PYBIND11_MODULE(_core, mod) {
    mod.doc() = "Ledger Lens C++ core: reconciliation and fraud-rule engines";

    mod.def("parse_amount", &parse_amount, "Parse '123.45' into minor units");
    mod.def("format_amount", &format_amount, "Format minor units as '123.45'");

    mod.def("reconcile", &reconcile_py, py::arg("merchant"), py::arg("network"), py::arg("bank"),
            py::arg("time_window_s") = 120, py::arg("amount_tol_bps") = 2000,
            py::arg("amount_tol_abs") = 100, py::arg("sla_days") = 2,
            "Three-way reconciliation. Each source is a dict of columns.");

    py::list break_names, source_names;
    for (int i = 0; i <= 6; ++i)
        break_names.append(recon::to_string(static_cast<recon::BreakType>(i)));
    for (int i = 0; i <= 2; ++i)
        source_names.append(recon::to_string(static_cast<recon::Source>(i)));
    mod.attr("BREAK_TYPES") = break_names;
    mod.attr("SOURCES") = source_names;
    mod.attr("METHODS") = py::make_tuple("", "exact", "fuzzy");
}
