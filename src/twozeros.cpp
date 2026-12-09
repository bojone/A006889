#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

extern "C" {
typedef unsigned long mp_limb_t;
typedef struct { int _mp_alloc; int _mp_size; mp_limb_t *_mp_d; } __mpz_struct;
typedef __mpz_struct mpz_t[1];
void __gmpz_init(mpz_t);
void __gmpz_clear(mpz_t);
void __gmpz_set_ui(mpz_t, unsigned long);
void __gmpz_setbit(mpz_t, unsigned long);
void __gmpz_pow_ui(mpz_t, const mpz_t, unsigned long);
void __gmpz_powm_ui(mpz_t, const mpz_t, unsigned long, const mpz_t);
void __gmpz_mul_2exp(mpz_t, const mpz_t, unsigned long);
unsigned long __gmpz_tdiv_q_ui(mpz_t, const mpz_t, unsigned long);
int __gmpz_cmp(const mpz_t, const mpz_t);
size_t __gmpz_sizeinbase(const mpz_t, int);
char *__gmpz_get_str(char *, int, const mpz_t);
}

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using u128 = unsigned __int128;
using Clock = std::chrono::steady_clock;

static constexpr u64 BASE = 1000000000ULL;
static constexpr int BASE_DIGITS = 9;
static constexpr char MAGIC[8] = {'A', '0', '0', '6', '8', '8', '9', '1'};

struct Parameters {
    int target;
    int stride;
    int backward;
    int forward;
    int filtered;
    u32 threshold;
};

struct Hit {
    u64 exponent;
    u64 position;
    int length;
};

static Parameters parameters(int target, int maximum_stride, int required_stride = 0) {
    if (target < 1 || target > 30) throw std::runtime_error("target must be in 1..30");
    for (int stride = maximum_stride; stride >= 1; --stride) {
        if (required_stride && stride != required_stride) continue;
        int best_r = 0, best_b = 0;
        for (int b = 0; b < stride; ++b) {
            int f = stride - 1 - b;
            int rb = target - b + static_cast<int>(std::floor(b * std::log10(2.0)));
            int rf = target - static_cast<int>(std::ceil(f * std::log10(2.0)));
            int r = std::min(rb, rf);
            if (r > best_r) {
                best_r = r;
                best_b = b;
            }
        }
        if (best_r >= 1) {
            u64 threshold = best_r >= 17 ? 1 : static_cast<u64>(std::pow(10.0, 17 - best_r));
            threshold = std::min<u64>(threshold, BASE);
            return {target, stride, best_b, stride - 1 - best_b, best_r,
                    static_cast<u32>(threshold)};
        }
    }
    throw std::runtime_error("invalid parameters");
}

static Parameters parameters(int target) {
    return parameters(target, 34);
}

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static void canonicalize(std::vector<u32> &a) {
    while (a.size() > 1 && a.back() == 0) a.pop_back();
}

static u64 modular_power(u64 exponent, u64 prime) {
    u128 result = 1, base = 2 % prime;
    while (exponent) {
        if (exponent & 1) result = result * base % prime;
        base = base * base % prime;
        exponent >>= 1;
    }
    return static_cast<u64>(result);
}

static u64 modular_value(const std::vector<u32> &a, u64 prime) {
    u128 value = 0;
    for (auto it = a.rbegin(); it != a.rend(); ++it)
        value = (value * BASE + *it) % prime;
    return static_cast<u64>(value);
}

#ifdef TWOZEROS_PARALLEL_VERIFY
static u64 modular_power_base(u64 base, u64 exponent, u64 prime) {
    u64 result = 1;
    base %= prime;
    while (exponent) {
        if (exponent & 1) result = result * base % prime;
        base = base * base % prime;
        exponent >>= 1;
    }
    return result;
}

#ifndef TWOZEROS_VERIFY_THREADS
#define TWOZEROS_VERIFY_THREADS 12
#endif

static u64 modular_value_parallel(const std::vector<u32> &a, u64 prime) {
    int workers = std::min(TWOZEROS_VERIFY_THREADS, omp_get_num_procs());
    if (a.size() < static_cast<size_t>(workers) * 1024) return modular_value(a, prime);
    std::vector<u64> chunks(workers);
#pragma omp parallel for num_threads(workers) schedule(static)
    for (int part = 0; part < workers; ++part) {
        u64 begin = a.size() * part / workers;
        u64 end = a.size() * (part + 1) / workers;
        u64 value = 0;
        for (u64 i = end; i-- > begin;) value = (value * BASE + a[i]) % prime;
        chunks[part] = value;
    }
    u64 result = 0;
    for (int part = workers; part-- > 0;) {
        u64 begin = a.size() * part / workers;
        u64 end = a.size() * (part + 1) / workers;
        result = (result * modular_power_base(BASE, end - begin, prime) + chunks[part]) % prime;
    }
    return result;
}
#endif

static void verify(const std::vector<u32> &a, u64 exponent) {
    if (a.empty() || a.back() >= BASE) throw std::runtime_error("invalid checkpoint digits");
    for (u32 digit : a)
        if (digit >= BASE) throw std::runtime_error("invalid checkpoint digit");
    constexpr std::array<u64, 2> primes = {1000000007ULL, 1000000009ULL};
    for (u64 prime : primes) {
#ifdef TWOZEROS_PARALLEL_VERIFY
        if (modular_value_parallel(a, prime) != modular_power(exponent, prime))
#else
        if (modular_value(a, prime) != modular_power(exponent, prime))
#endif
            throw std::runtime_error("checkpoint modular verification failed");
    }
}

static void save(const std::string &path, const std::vector<u32> &a, u64 exponent,
                 bool modular_verified = false) {
    if (modular_verified) {
        if (a.empty() || a.back() >= BASE) throw std::runtime_error("invalid checkpoint digits");
        for (u32 digit : a)
            if (digit >= BASE) throw std::runtime_error("invalid checkpoint digit");
    } else {
        verify(a, exponent);
    }
    std::string temporary = path + ".tmp";
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write " + temporary);
    u64 size = a.size();
    out.write(MAGIC, sizeof(MAGIC));
    out.write(reinterpret_cast<const char *>(&exponent), sizeof(exponent));
    out.write(reinterpret_cast<const char *>(&size), sizeof(size));
    out.write(reinterpret_cast<const char *>(a.data()), a.size() * sizeof(u32));
    out.close();
    if (!out) throw std::runtime_error("failed while writing " + temporary);
    if (std::rename(temporary.c_str(), path.c_str()) != 0) {
        std::perror("rename");
        throw std::runtime_error("cannot replace " + path);
    }
}

static std::pair<u64, std::vector<u32>> load(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    char magic[8];
    u64 exponent, size;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char *>(&exponent), sizeof(exponent));
    in.read(reinterpret_cast<char *>(&size), sizeof(size));
    if (!in || std::memcmp(magic, MAGIC, 8) != 0 || size == 0 || size > (1ULL << 34))
        throw std::runtime_error("invalid checkpoint header");
    std::vector<u32> a(size);
    in.read(reinterpret_cast<char *>(a.data()), a.size() * sizeof(u32));
    if (!in || in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid checkpoint length");
    verify(a, exponent);
    return {exponent, std::move(a)};
}

static void convert(u64 exponent, const std::string &path) {
    auto start = Clock::now();
    std::cerr << "constructing 2^" << exponent << " with GMP\n";
    mpz_t z;
    __gmpz_init(z);
    __gmpz_setbit(z, static_cast<unsigned long>(exponent));
    size_t digits = __gmpz_sizeinbase(z, 10);
    std::cerr << "converting up to " << digits << " decimal digits\n";
    std::vector<char> text(digits + 2);
    __gmpz_get_str(text.data(), 10, z);
    __gmpz_clear(z);
    size_t length = std::strlen(text.data());
    if (length == 0 || length > digits) throw std::runtime_error("GMP conversion length mismatch");
    std::cerr << "converted " << length << " decimal digits\n";
    std::vector<u32> a;
    a.reserve((length + 8) / 9);
    size_t end = length;
    while (end > 0) {
        size_t begin = end >= 9 ? end - 9 : 0;
        u32 value = 0;
        for (size_t i = begin; i < end; ++i) value = value * 10 + (text[i] - '0');
        a.push_back(value);
        end = begin;
    }
    text.clear();
    text.shrink_to_fit();
    save(path, a, exponent);
    std::cerr << "saved " << a.size() << " base-10^9 digits to " << path
              << " in " << seconds(start) << " s\n";
}

static bool certificate(u64 n, u64 j, u64 k) {
    auto start = Clock::now();
    if (k == 0 || j > std::numeric_limits<u64>::max() - k)
        throw std::runtime_error("invalid certificate range");
    u64 m = j + k;
    if (n < m) return false;
    u64 divisor = 1;
    for (u64 i = 0; i < k; ++i) {
        if (divisor > std::numeric_limits<u64>::max() / 5)
            throw std::runtime_error("certificate run is too long");
        divisor *= 5;
    }
    mpz_t modulus, base, residue, power2, threshold, left;
    __gmpz_init(modulus);
    __gmpz_init(base);
    __gmpz_init(residue);
    __gmpz_init(power2);
    __gmpz_init(threshold);
    __gmpz_init(left);
    __gmpz_set_ui(modulus, 5);
    __gmpz_pow_ui(modulus, modulus, m);
    __gmpz_setbit(power2, n - m);
    bool valid = __gmpz_cmp(power2, modulus) >= 0;
    if (valid) {
        __gmpz_set_ui(base, 2);
        __gmpz_powm_ui(residue, base, n - m, modulus);
        __gmpz_mul_2exp(left, residue, k);
        __gmpz_tdiv_q_ui(threshold, modulus, divisor);
        valid = __gmpz_cmp(left, threshold) < 0;
    }
    __gmpz_clear(modulus);
    __gmpz_clear(base);
    __gmpz_clear(residue);
    __gmpz_clear(power2);
    __gmpz_clear(threshold);
    __gmpz_clear(left);
    std::cerr << "certificate evaluated in " << seconds(start) << " s\n";
    return valid;
}

static int decimal_digit(const std::vector<u32> &a, u64 position) {
    u64 index = position / 9;
    if (index >= a.size()) return 0;
    static constexpr u32 powers[9] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
    return a[index] / powers[position % 9] % 10;
}

static bool near_hit(const std::vector<u32> &a, u64 index, int needed, u64 &position, int &length) {
    u64 center = index * 9;
    u64 begin = center > static_cast<u64>(needed + 9) ? center - needed - 9 : 0;
    u64 end = center + 18 + needed;
    int run = 0;
    u64 run_start = 0;
    for (u64 pos = begin; pos <= end; ++pos) {
        if (decimal_digit(a, pos) == 0) {
            if (run == 0) run_start = pos;
            ++run;
        } else {
            if (run >= needed) {
                position = run_start;
                length = run;
                return true;
            }
            run = 0;
        }
    }
    return run >= needed ? (position = run_start, length = run, true) : false;
}

static bool find_hit(const std::vector<u32> &a, const std::vector<u64> &candidates,
                     u64 exponent, int needed, Hit &hit) {
    for (u64 index : candidates) {
        u64 position;
        int length;
        if (index < a.size() && near_hit(a, index, needed, position, length)) {
            u64 digits = static_cast<u64>(a.size() - 1) * 9 + 1;
            u32 top = a.back();
            while (top >= 10) {
                ++digits;
                top /= 10;
            }
            if (position < digits) {
                hit = {exponent, position, length};
                return true;
            }
        }
    }
    return false;
}

static void multiply(std::vector<u32> &a, u64 multiplier, u32 threshold,
                     std::vector<u64> &candidates, int threads) {
    size_t old_size = a.size();
    size_t chunk_count = static_cast<size_t>(threads) * 4;
    size_t chunk_size = (old_size + chunk_count - 1) / chunk_count;
    chunk_count = (old_size + chunk_size - 1) / chunk_size;
    std::vector<u64> carries(chunk_count);
    std::vector<std::vector<u64>> local_candidates(chunk_count);
    a.resize(old_size + 3);
    size_t group_count = (chunk_count + 3) / 4;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t g = 0; g < group_count; ++g) {
        size_t c = g * 4;
        size_t begin = c * chunk_size;
        if (c + 3 < chunk_count && begin + 4 * chunk_size <= old_size) {
            size_t b0 = begin, b1 = b0 + chunk_size, b2 = b1 + chunk_size, b3 = b2 + chunk_size;
            u64 carry0 = 0, carry1 = 0, carry2 = 0, carry3 = 0;
            auto &found0 = local_candidates[c];
            auto &found1 = local_candidates[c + 1];
            auto &found2 = local_candidates[c + 2];
            auto &found3 = local_candidates[c + 3];
            found0.reserve(16);
            found1.reserve(16);
            found2.reserve(16);
            found3.reserve(16);
            for (size_t i = 0; i < chunk_size; ++i) {
                u64 product0 = static_cast<u64>(a[b0 + i]) * multiplier + carry0;
                u64 product1 = static_cast<u64>(a[b1 + i]) * multiplier + carry1;
                u64 product2 = static_cast<u64>(a[b2 + i]) * multiplier + carry2;
                u64 product3 = static_cast<u64>(a[b3 + i]) * multiplier + carry3;
                u32 digit0 = product0 % BASE;
                u32 digit1 = product1 % BASE;
                u32 digit2 = product2 % BASE;
                u32 digit3 = product3 % BASE;
                carry0 = product0 / BASE;
                carry1 = product1 / BASE;
                carry2 = product2 / BASE;
                carry3 = product3 / BASE;
                a[b0 + i] = digit0;
                a[b1 + i] = digit1;
                a[b2 + i] = digit2;
                a[b3 + i] = digit3;
                if (digit0 < threshold) found0.push_back(b0 + i);
                if (digit1 < threshold) found1.push_back(b1 + i);
                if (digit2 < threshold) found2.push_back(b2 + i);
                if (digit3 < threshold) found3.push_back(b3 + i);
            }
            carries[c] = carry0;
            carries[c + 1] = carry1;
            carries[c + 2] = carry2;
            carries[c + 3] = carry3;
        } else {
            for (size_t lane = 0; lane < 4 && c + lane < chunk_count; ++lane) {
                begin = (c + lane) * chunk_size;
                size_t end = std::min(old_size, begin + chunk_size);
                u64 carry = 0;
                auto &found = local_candidates[c + lane];
                found.reserve(16);
                for (size_t i = begin; i < end; ++i) {
                    u64 product = static_cast<u64>(a[i]) * multiplier + carry;
                    u32 digit = product % BASE;
                    carry = product / BASE;
                    a[i] = digit;
                    if (digit < threshold) found.push_back(i);
                }
                carries[c + lane] = carry;
            }
        }
    }
    candidates.clear();
    candidates.reserve(old_size / std::max<u32>(threshold, 1) + chunk_count * 2);
    u64 incoming = 0;
    for (size_t c = 0; c < chunk_count; ++c) {
        size_t begin = c * chunk_size;
        size_t end = std::min(old_size, begin + chunk_size);
        auto &found = local_candidates[c];
        candidates.insert(candidates.end(), found.begin(), found.end());
        candidates.push_back(begin);
        size_t i = begin;
        while (incoming && i < end) {
            candidates.push_back(i);
            u64 sum = static_cast<u64>(a[i]) + incoming;
            a[i] = sum % BASE;
            incoming = sum / BASE;
            ++i;
        }
        incoming += carries[c];
    }
    size_t used = old_size;
    while (incoming) {
        a[used] = incoming % BASE;
        candidates.push_back(used++);
        incoming /= BASE;
    }
    a.resize(used);
    if (a.back() == 0) throw std::runtime_error("internal multiplication error");
}

static void collect_all_candidates(const std::vector<u32> &a, u32 threshold,
                                   std::vector<u64> &candidates) {
    candidates.clear();
    for (u64 i = 0; i < a.size(); ++i)
        if (a[i] < threshold) candidates.push_back(i);
}

static void divide_small(std::vector<u32> &a, u64 divisor) {
    if (divisor > (1ULL << 34)) {
        u128 remainder = 0;
        for (size_t i = a.size(); i-- > 0;) {
            u128 current = static_cast<u128>(a[i]) + remainder * BASE;
            a[i] = static_cast<u32>(current / divisor);
            remainder = current % divisor;
        }
        if (remainder != 0) throw std::runtime_error("nonexact division");
        canonicalize(a);
        return;
    }
    u64 remainder = 0;
    for (size_t i = a.size(); i-- > 0;) {
        u64 current = a[i] + remainder * BASE;
        a[i] = current / divisor;
        remainder = current % divisor;
    }
    if (remainder != 0) throw std::runtime_error("nonexact division");
    canonicalize(a);
}

static u64 digits(const std::vector<u32> &a) {
    u64 result = (a.size() - 1) * 9 + 1;
    for (u32 top = a.back(); top >= 10; top /= 10) ++result;
    return result;
}

static void report(const Hit &hit, const std::vector<u32> &a) {
    u64 left = hit.position > 12 ? hit.position - 12 : 0;
    u64 right = std::min(hit.position + hit.length + 12, digits(a));
    std::string context;
    for (u64 pos = right; pos-- > left;) context.push_back('0' + decimal_digit(a, pos));
    std::cout << "FOUND exponent=" << hit.exponent << " zero_position=" << hit.position
              << " run_length=" << hit.length << " context_high_to_low=" << context << std::endl;
    std::cerr << "certificate: ./twozeros certificate " << hit.exponent << " "
              << hit.position << " " << hit.length << "\n";
}

static void scan(const std::string &path, int target, u64 end, int threads,
                 u64 checkpoint_interval, double time_limit) {
    Parameters p = parameters(target);
    auto [exponent, a] = load(path);
    std::cerr << "target=" << target << " stride=" << p.stride << " backward=" << p.backward
              << " forward=" << p.forward << " filtered=" << p.filtered
              << " threshold=" << p.threshold << " threads=" << threads << "\n";
    std::vector<u64> candidates;
    Hit hit;
    u64 backtracks = 0;
    auto check_neighborhood = [&](u64 sample_exponent, const std::vector<u32> &sample) {
        if (!find_hit(sample, candidates, sample_exponent, p.filtered, hit)) return false;
        ++backtracks;
        std::vector<u32> scratch = sample;
        divide_small(scratch, 1ULL << p.forward);
        u64 first = sample_exponent - p.forward;
        collect_all_candidates(scratch, p.threshold, candidates);
        for (u64 e = first; e <= sample_exponent + p.backward; ++e) {
            if (find_hit(scratch, candidates, e, target, hit)) {
                report(hit, scratch);
                save(path + ".found", scratch, e);
                return true;
            }
            if (e < sample_exponent + p.backward)
                multiply(scratch, 2, p.threshold, candidates, threads);
        }
        return false;
    };
    collect_all_candidates(a, p.threshold, candidates);
    if (check_neighborhood(exponent, a)) return;
    auto start = Clock::now();
    auto last_report = start;
    u64 iterations = 0;
    while (exponent < end) {
        multiply(a, 1ULL << p.stride, p.threshold, candidates, threads);
        exponent += p.stride;
        ++iterations;
        if (check_neighborhood(exponent, a)) return;
        auto now = Clock::now();
        if (seconds(last_report) >= 60) {
            double elapsed = seconds(start);
            std::cerr << "exponent=" << exponent << " covered_through=" << exponent + p.backward
                      << " digits=" << digits(a) << " iterations=" << iterations
                      << " backtracks=" << backtracks << " iter/s=" << iterations / elapsed
                      << " elapsed_s=" << static_cast<u64>(elapsed) << std::endl;
            last_report = now;
        }
        if (checkpoint_interval && iterations % checkpoint_interval == 0) {
            save(path, a, exponent);
            std::cerr << "checkpoint saved at exponent=" << exponent
                      << " covered_through=" << exponent + p.backward << std::endl;
        }
        if (time_limit > 0 && seconds(start) >= time_limit) break;
    }
    save(path, a, exponent);
    std::cerr << "stopped at exponent=" << exponent << " covered_through=" << exponent + p.backward
              << " after " << iterations << " iterations and " << seconds(start) << " s\n";
}

int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "convert") {
            convert(std::stoull(argv[2]), argv[3]);
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "certificate") {
            bool valid = certificate(std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]));
            std::cout << (valid ? "true" : "false") << std::endl;
            return valid ? 0 : 1;
        }
        if ((argc == 3 || argc == 4) && std::string(argv[1]) == "inspect") {
            auto [exponent, a] = load(argv[2]);
            int target = argc == 4 ? std::stoi(argv[3]) : 20;
            Parameters p = parameters(target);
            std::vector<u64> candidates;
            collect_all_candidates(a, p.threshold, candidates);
            Hit hit;
            std::cerr << "exponent=" << exponent << " limbs=" << a.size() << " digits=" << digits(a) << "\n";
            if (find_hit(a, candidates, exponent, target, hit)) report(hit, a);
            else std::cout << "no run of " << target << " zeros found\n";
            return 0;
        }
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage:\n"
                      << "  twozeros convert EXPONENT CHECKPOINT\n"
                      << "  twozeros certificate EXPONENT ZERO_POSITION RUN_LENGTH\n"
                      << "  twozeros inspect CHECKPOINT [TARGET]\n"
                      << "  twozeros scan CHECKPOINT [--target 21] [--end N] [--threads N]"
                      << " [--checkpoint-interval N] [--seconds N]\n";
            return 2;
        }
        std::string path = argv[2];
        int target = 21, threads = std::min(96, omp_get_num_procs());
        u64 end = std::numeric_limits<u64>::max() - 100;
        u64 checkpoint_interval = 100000;
        double time_limit = 0;
        for (int i = 3; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("missing option value");
            std::string option = argv[i], value = argv[i + 1];
            if (option == "--target") target = std::stoi(value);
            else if (option == "--end") end = std::stoull(value);
            else if (option == "--threads") threads = std::stoi(value);
            else if (option == "--checkpoint-interval") checkpoint_interval = std::stoull(value);
            else if (option == "--seconds") time_limit = std::stod(value);
            else throw std::runtime_error("unknown option " + option);
        }
        if (threads < 1 || threads > omp_get_num_procs()) throw std::runtime_error("invalid thread count");
        scan(path, target, end, threads, checkpoint_interval, time_limit);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
