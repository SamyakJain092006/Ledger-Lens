#include "ledgerlens/csv.hpp"

#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ledgerlens::csv {

std::vector<std::string> split_line(std::string_view line) {
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    std::vector<std::string> out;
    std::string field;
    bool quoted = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"' && i + 1 < line.size() && line[i + 1] == '"') {
                field.push_back('"');
                ++i;
            } else if (c == '"') {
                quoted = false;
            } else {
                field.push_back(c);
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            out.push_back(std::move(field));
            field.clear();
        } else {
            field.push_back(c);
        }
    }
    out.push_back(std::move(field));
    return out;
}

namespace {

std::int64_t parse_int(const std::string& s, const char* col, std::size_t line_no) {
    if (s.empty()) return -1;
    std::int64_t v = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || ptr != s.data() + s.size()) {
        throw std::runtime_error("line " + std::to_string(line_no) + ": bad integer in " + col +
                                 ": '" + s + "'");
    }
    return v;
}

}  // namespace

recon::SourceTable load_source(const std::string& path, const std::string& ref_column) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string data = buf.str();

    std::size_t pos = 0;
    auto next_line = [&](std::string_view& line) {
        if (pos >= data.size()) return false;
        std::size_t end = data.find('\n', pos);
        if (end == std::string::npos) end = data.size();
        line = std::string_view(data).substr(pos, end - pos);
        pos = end + 1;
        return true;
    };

    std::string_view line;
    if (!next_line(line)) throw std::runtime_error(path + ": empty file");
    const auto header = split_line(line);
    std::unordered_map<std::string, std::size_t> idx;
    for (std::size_t i = 0; i < header.size(); ++i) idx[header[i]] = i;
    auto col = [&](const std::string& name) {
        auto it = idx.find(name);
        if (it == idx.end()) throw std::runtime_error(path + ": missing column " + name);
        return it->second;
    };
    const std::size_t c_ref = col(ref_column), c_id = col("txn_id"), c_pan = col("pan_token"),
                      c_mer = col("merchant_id"), c_type = col("txn_type"),
                      c_amt = col("amount_minor"), c_auth = col("auth_ts");
    const bool has_settle = idx.count("settle_ts") > 0;
    const std::size_t c_settle = has_settle ? idx["settle_ts"] : 0;

    recon::SourceTable t;
    std::size_t line_no = 1;
    while (next_line(line)) {
        ++line_no;
        if (line.empty() || line == "\r") continue;
        auto f = split_line(line);
        if (f.size() != header.size()) {
            throw std::runtime_error(path + " line " + std::to_string(line_no) +
                                     ": wrong number of fields");
        }
        t.ref.push_back(std::move(f[c_ref]));
        t.txn_id.push_back(std::move(f[c_id]));
        t.pan_token.push_back(std::move(f[c_pan]));
        t.merchant_id.push_back(std::move(f[c_mer]));
        t.txn_type.push_back(std::move(f[c_type]));
        t.amount_minor.push_back(parse_int(f[c_amt], "amount_minor", line_no));
        t.auth_ts.push_back(parse_int(f[c_auth], "auth_ts", line_no));
        if (has_settle) t.settle_ts.push_back(parse_int(f[c_settle], "settle_ts", line_no));
    }
    return t;
}

}  // namespace ledgerlens::csv
