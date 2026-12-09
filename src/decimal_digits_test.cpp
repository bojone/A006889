#include "gpu/twozeros_decimal.cuh"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>

static bool expect(std::uint64_t exponent, std::uint64_t expected) {
    std::uint64_t actual = pow2_decimal_digits(exponent);
    if (actual == expected) return true;
    std::cerr << "exponent=" << exponent << " expected=" << expected
              << " actual=" << actual << "\n";
    return false;
}

int main(int argc, char **argv) {
    if (argc == 4) {
        const std::uint64_t start = std::stoull(argv[1]);
        const std::uint64_t end = std::stoull(argv[2]);
        const std::uint64_t stride = std::stoull(argv[3]);
        if (!stride || end < start) return 2;
        std::uint64_t checked = 0, different = 0;
        for (std::uint64_t exponent = start + stride; exponent <= end; exponent += stride) {
            std::uint64_t actual;
            try {
                actual = pow2_decimal_digits(exponent);
            } catch (const std::exception &error) {
                std::cerr << "exponent=" << exponent << " error=" << error.what() << "\n";
                return 1;
            }
            const std::uint64_t previous = static_cast<std::uint64_t>(
                std::floor(exponent * std::log10(2.0L))) + 1;
            if (actual != previous) {
                ++different;
                std::cout << "exponent=" << exponent << " old=" << previous
                          << " corrected=" << actual << "\n";
            }
            ++checked;
            if (exponent > end - stride) break;
        }
        std::cout << "range checked=" << checked
                  << " old_formula_mismatches=" << different << "\n";
        return 0;
    }
    if (argc != 1) return 2;
    for (std::uint64_t exponent = 0; exponent < 64; ++exponent)
        if (!expect(exponent, std::to_string(1ULL << exponent).size())) return 1;
    const std::pair<std::uint64_t, std::uint64_t> cases[] = {
        {100, 31},
        {4627233991, 1392936229},
        {48065419282, 14469132959},
        {48085008208, 14475029813},
        {48085008250, 14475029825},
        {48085008292, 14475029838},
        {48085008922, 14475030028},
        {57596816800, 17338369512},
        {58392131404, 17577783064},
        {58392131446, 17577783076},
        {58392131488, 17577783089},
        {66085732724, 19893787836},
        {66085732766, 19893787848},
        {66085732808, 19893787861},
    };
    for (auto [exponent, expected] : cases)
        if (!expect(exponent, expected)) return 1;
    std::cout << "decimal digits tests passed\n";
}
