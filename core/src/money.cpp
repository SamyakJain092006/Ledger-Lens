#include "ledgerlens/money.hpp"

#include <cctype>
#include <stdexcept>

namespace ledgerlens {

MinorUnits parse_amount(const std::string& text) {
    if (text.empty()) {
        throw std::invalid_argument("empty amount");
    }
    std::size_t i = 0;
    bool negative = false;
    if (text[0] == '-' || text[0] == '+') {
        negative = text[0] == '-';
        i = 1;
    }

    MinorUnits whole = 0;
    bool saw_digit = false;
    for (; i < text.size() && std::isdigit(static_cast<unsigned char>(text[i])); ++i) {
        whole = whole * 10 + (text[i] - '0');
        saw_digit = true;
    }

    MinorUnits frac = 0;
    int frac_digits = 0;
    if (i < text.size() && text[i] == '.') {
        ++i;
        for (; i < text.size() && std::isdigit(static_cast<unsigned char>(text[i])); ++i) {
            if (++frac_digits > 2) {
                throw std::invalid_argument("more than 2 decimal places: " + text);
            }
            frac = frac * 10 + (text[i] - '0');
            saw_digit = true;
        }
    }
    if (!saw_digit || i != text.size()) {
        throw std::invalid_argument("malformed amount: " + text);
    }
    if (frac_digits == 1) {
        frac *= 10;  // "1.5" means 1.50
    }

    const MinorUnits value = whole * 100 + frac;
    return negative ? -value : value;
}

std::string format_amount(MinorUnits amount) {
    const bool negative = amount < 0;
    const MinorUnits abs = negative ? -amount : amount;
    std::string cents = std::to_string(abs % 100);
    if (cents.size() == 1) {
        cents.insert(cents.begin(), '0');
    }
    return (negative ? "-" : "") + std::to_string(abs / 100) + "." + cents;
}

}  // namespace ledgerlens
