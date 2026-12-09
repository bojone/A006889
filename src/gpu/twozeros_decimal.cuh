#pragma once
#include <cstdint>
#include <stdexcept>

static std::uint64_t pow2_decimal_digits(std::uint64_t exponent) {
    if (!exponent) return 1;
    static_assert(__SIZEOF_FLOAT128__ == 16, "binary128 is required for decimal lengths");
    const __float128 scaled = static_cast<__float128>(exponent) *
        0.301029995663981195213738894724493026768Q;
    const std::uint64_t integer = static_cast<std::uint64_t>(scaled);
    const __float128 fraction = scaled - static_cast<__float128>(integer);
    const __float128 tolerance = static_cast<__float128>(exponent) * 0x1p-112Q;
    if (fraction < tolerance || 1 - fraction < tolerance)
        throw std::runtime_error("power-of-two decimal length needs more precision");
    return integer + 1;
}
