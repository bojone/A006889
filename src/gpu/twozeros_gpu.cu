#define main twozeros_cpu_main
#include "twozeros.cpp"
#undef main

#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>

#define CUDA_CHECK(call) do { \
    cudaError_t error_ = (call); \
    if (error_ != cudaSuccess) \
        throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(error_)); \
} while (0)

#ifndef TWOZEROS_MULTIPLIER
#define TWOZEROS_MULTIPLIER (1ULL << 34)
#endif
#ifndef TWOZEROS_STRIDE
#define TWOZEROS_STRIDE 34
#endif
static constexpr u64 GPU_MULTIPLIER = TWOZEROS_MULTIPLIER;
static constexpr int GPU_CARRY_DIGITS = GPU_MULTIPLIER < BASE * BASE ? 2 : 3;
static constexpr u64 GPU_CARRY_RADIX = GPU_CARRY_DIGITS == 2 ? BASE * BASE : BASE * BASE * BASE;
#ifndef TWOZEROS_CHUNK
#define TWOZEROS_CHUNK 32
#endif
static constexpr int GPU_CHUNK = TWOZEROS_CHUNK;
static constexpr int GPU_GROUP = GPU_CHUNK * GPU_CHUNK;
#ifndef TWOZEROS_CANDIDATE_CAPACITY
#define TWOZEROS_CANDIDATE_CAPACITY (1ULL << 20)
#endif
static constexpr u32 CANDIDATE_CAPACITY = TWOZEROS_CANDIDATE_CAPACITY;

__host__ __device__ u64 physical_index(u64 index) {
    u64 group = index / GPU_GROUP;
    u64 remainder = index % GPU_GROUP;
    return group * GPU_GROUP + (remainder % GPU_CHUNK) * GPU_CHUNK + remainder / GPU_CHUNK;
}

struct CarryFunction {
    u64 carry;
    u64 threshold;
};

struct ComposeCarry {
    u64 multiplier = GPU_MULTIPLIER;
    __host__ __device__ CarryFunction operator()(const CarryFunction &previous,
                                                  const CarryFunction &next) const {
        if (next.threshold <= previous.carry)
            return {next.carry + 1, multiplier};
        if (next.threshold > previous.carry + 1 || next.threshold == multiplier)
            return {next.carry, multiplier};
        return {next.carry, previous.threshold};
    }
};

__device__ void multiply_digit(u32 value, u64 multiplier, u64 carry, u64 &next_carry,
                               u32 &digit) {
    if (multiplier > (1ULL << 34) && multiplier <= (1ULL << 63)) {
        u64 quotient = multiplier / BASE, remainder = multiplier % BASE;
        u64 product = static_cast<u64>(value) * remainder + carry;
        digit = product % BASE;
        next_carry = static_cast<u64>(value) * quotient + product / BASE;
    } else if (multiplier > (1ULL << 34)) {
        u128 product = static_cast<u128>(value) * multiplier + carry;
        u64 high = static_cast<u64>(product >> 64);
        u64 low = static_cast<u64>(product);
        constexpr u64 quotient2_64 = 18446744073ULL;
        constexpr u64 remainder2_64 = 709551616ULL;
        u64 quotient = high * quotient2_64 + low / BASE +
                       (high * remainder2_64 + low % BASE) / BASE;
        digit = static_cast<u32>(product - static_cast<u128>(quotient) * BASE);
        next_carry = quotient;
    } else {
        u64 product = static_cast<u64>(value) * multiplier + carry;
        digit = product % BASE;
        next_carry = product / BASE;
    }
}

__global__ void local_multiply(u32 *digits, u64 padded_size, CarryFunction *functions,
                               u64 multiplier) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded_size / GPU_CHUNK;
    if (chunk >= chunks) return;
    u64 group = chunk / GPU_CHUNK;
    u64 lane = chunk % GPU_CHUNK;
    u64 carry = 0;
    u64 low = 0;
    bool high_maximum = true;
    for (int i = 0; i < GPU_CHUNK; ++i) {
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        u32 digit;
        multiply_digit(digits[index], multiplier, carry, carry, digit);
        digits[index] = digit;
        if (i == 0) low = digit;
        if (i == 1) low += static_cast<u64>(digit) * BASE;
        if (i == 2 && GPU_CARRY_DIGITS == 3) low += static_cast<u64>(digit) * BASE * BASE;
        if (i >= GPU_CARRY_DIGITS && digit != BASE - 1) high_maximum = false;
    }
    u64 threshold = multiplier;
    if (high_maximum && low) {
        u64 complement = GPU_CARRY_RADIX - low;
        if (complement < multiplier) threshold = complement;
    }
    functions[chunk] = {carry, threshold};
}

__global__ void correct_chunks(u32 *digits, u64 padded_size, const CarryFunction *prefix,
                               u64 *candidates, u32 *candidate_count, u32 threshold) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded_size / GPU_CHUNK;
    if (chunk >= chunks) return;
    u64 group = chunk / GPU_CHUNK;
    u64 lane = chunk % GPU_CHUNK;
    u64 incoming = chunk == 0 ? 0 : prefix[chunk - 1].carry;
    for (int i = 0; i < GPU_CHUNK; ++i) {
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        if (incoming) {
            u64 sum = static_cast<u64>(digits[index]) + incoming;
            digits[index] = sum % BASE;
            incoming = sum / BASE;
        }
        if (digits[index] < threshold) {
            u32 slot = atomicAdd(candidate_count, 1);
            if (slot < CANDIDATE_CAPACITY) candidates[slot] = chunk * GPU_CHUNK + i;
        }
    }
}

__device__ int gpu_decimal_digit(const u32 *digits, u64 used, u64 position) {
    u64 index = position / 9;
    if (index >= used) return 0;
    const u32 powers[9] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
    return digits[physical_index(index)] / powers[position % 9] % 10;
}

__global__ void filter_candidates(const u32 *digits, u64 used, u64 decimal_digits,
                                  const u64 *candidates, u32 candidate_count, int *flag) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidate_count || *flag) return;
    u64 index = candidates[slot];
    if (index >= used) return;
    u64 center = index * 9;
    u64 begin = center > 23 ? center - 23 : 0;
    u64 end = center + 32;
    int run = 0;
    u64 run_start = 0;
    for (u64 position = begin; position <= end; ++position) {
        if (gpu_decimal_digit(digits, used, position) == 0) {
            if (run == 0) run_start = position;
            ++run;
        } else {
            if (run >= 14 && run_start < decimal_digits) {
                *flag = 1;
                return;
            }
            run = 0;
        }
    }
    if (run >= 14 && run_start < decimal_digits) *flag = 1;
}

static bool cpu_neighborhood(const std::vector<u32> &sample, u64 sample_exponent,
                             int threads, const std::string &path) {
    Parameters p = parameters(21);
    std::vector<u64> candidates;
    collect_all_candidates(sample, p.threshold, candidates);
    Hit hit;
    if (!find_hit(sample, candidates, sample_exponent, p.filtered, hit)) return false;
    std::vector<u32> scratch = sample;
    divide_small(scratch, 1ULL << p.forward);
    collect_all_candidates(scratch, p.threshold, candidates);
    for (u64 exponent = sample_exponent - p.forward; exponent <= sample_exponent + p.backward;
         ++exponent) {
        if (find_hit(scratch, candidates, exponent, 21, hit)) {
            report(hit, scratch);
            save(path + ".found", scratch, exponent);
            return true;
        }
        if (exponent < sample_exponent + p.backward)
            multiply(scratch, 2, p.threshold, candidates, threads);
    }
    return false;
}

static void gpu_scan(const std::string &path, u64 end, int threads, u64 checkpoint_interval,
                     double time_limit, int device) {
    Parameters p = parameters(21);
    auto [exponent, host_digits] = load(path);
    if (cpu_neighborhood(host_digits, exponent, threads, path)) return;
    CUDA_CHECK(cudaSetDevice(device));
    u64 maximum_digits = static_cast<u64>(std::floor(end * std::log10(2.0L))) + 2;
    u64 capacity = (maximum_digits / 9 + 2 * GPU_GROUP + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
    u64 maximum_chunks = capacity / GPU_CHUNK;
    u32 *device_digits;
    CarryFunction *functions, *prefix;
    u64 *candidates;
    u32 *candidate_count;
    int *filter_flag;
    CUDA_CHECK(cudaMalloc(&device_digits, capacity * sizeof(u32)));
    CUDA_CHECK(cudaMemset(device_digits, 0, capacity * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&functions, maximum_chunks * sizeof(CarryFunction)));
    CUDA_CHECK(cudaMalloc(&prefix, maximum_chunks * sizeof(CarryFunction)));
    CUDA_CHECK(cudaMalloc(&candidates, CANDIDATE_CAPACITY * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&candidate_count, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&filter_flag, sizeof(int)));
    u64 used = host_digits.size();
    u64 initial_padded = (used + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
    std::vector<u32> physical(initial_padded, 0);
    for (u64 i = 0; i < used; ++i) physical[physical_index(i)] = host_digits[i];
    CUDA_CHECK(cudaMemcpy(device_digits, physical.data(), initial_padded * sizeof(u32),
                          cudaMemcpyHostToDevice));
    auto download = [&](u64 padded, u64 size, std::vector<u32> &output) {
        std::vector<u32> raw(padded);
        CUDA_CHECK(cudaMemcpy(raw.data(), device_digits, padded * sizeof(u32), cudaMemcpyDeviceToHost));
        output.resize(size);
        for (u64 i = 0; i < size; ++i) output[i] = raw[physical_index(i)];
    };
    void *scan_storage = nullptr;
    size_t scan_bytes = 0;
    ComposeCarry compose;
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(scan_storage, scan_bytes, functions, prefix,
                                               compose, static_cast<int>(maximum_chunks)));
    CUDA_CHECK(cudaMalloc(&scan_storage, scan_bytes));
    std::cerr << "gpu=" << device << " capacity_limbs=" << capacity
              << " scan_storage_bytes=" << scan_bytes << " threads=" << threads << "\n";
    auto start = Clock::now();
    auto last_report = start;
    u64 iterations = 0, backtracks = 0;
    while (exponent < end) {
        u64 padded = (used + 2 + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
        u64 chunks = padded / GPU_CHUNK;
        u32 blocks = static_cast<u32>((chunks + 255) / 256);
        local_multiply<<<blocks, 256>>>(device_digits, padded, functions, GPU_MULTIPLIER);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cub::DeviceScan::InclusiveScan(scan_storage, scan_bytes, functions, prefix,
                                                   compose, static_cast<int>(chunks)));
        CUDA_CHECK(cudaMemset(candidate_count, 0, sizeof(u32)));
        correct_chunks<<<blocks, 256>>>(device_digits, padded, prefix, candidates,
                                        candidate_count, p.threshold);
        CUDA_CHECK(cudaGetLastError());
        u64 copy_start = (used - 1) / GPU_GROUP * GPU_GROUP;
        u64 copy_count = padded - copy_start;
        std::array<u32, 2 * GPU_GROUP> top{};
        CUDA_CHECK(cudaMemcpy(top.data(), device_digits + copy_start, copy_count * sizeof(u32),
                              cudaMemcpyDeviceToHost));
        u64 new_used = padded;
        while (new_used > 1 && top[physical_index(new_used - 1) - copy_start] == 0) --new_used;
        u32 top_digit = top[physical_index(new_used - 1) - copy_start];
        u64 decimal_digits = (new_used - 1) * 9 + 1;
        while (top_digit >= 10) {
            ++decimal_digits;
            top_digit /= 10;
        }
        u32 count;
        CUDA_CHECK(cudaMemcpy(&count, candidate_count, sizeof(u32), cudaMemcpyDeviceToHost));
        if (count > CANDIDATE_CAPACITY) throw std::runtime_error("GPU candidate buffer overflow");
        CUDA_CHECK(cudaMemset(filter_flag, 0, sizeof(int)));
        if (count) {
            filter_candidates<<<(count + 255) / 256, 256>>>(device_digits, new_used, decimal_digits,
                                                             candidates, count, filter_flag);
            CUDA_CHECK(cudaGetLastError());
        }
        int flagged;
        CUDA_CHECK(cudaMemcpy(&flagged, filter_flag, sizeof(int), cudaMemcpyDeviceToHost));
        used = new_used;
        exponent += p.stride;
        ++iterations;
        if (flagged) {
            ++backtracks;
            download(padded, used, host_digits);
            if (cpu_neighborhood(host_digits, exponent, threads, path)) return;
        }
        auto now = Clock::now();
        if (seconds(last_report) >= 60) {
            double elapsed = seconds(start);
            std::cerr << "exponent=" << exponent << " covered_through=" << exponent + p.backward
                      << " digits=" << decimal_digits << " iterations=" << iterations
                      << " backtracks=" << backtracks << " iter/s=" << iterations / elapsed
                      << " elapsed_s=" << static_cast<u64>(elapsed) << std::endl;
            last_report = now;
        }
        if (checkpoint_interval && iterations % checkpoint_interval == 0) {
            download(padded, used, host_digits);
            save(path, host_digits, exponent);
            std::cerr << "checkpoint saved at exponent=" << exponent
                      << " covered_through=" << exponent + p.backward << std::endl;
        }
        if (time_limit > 0 && seconds(start) >= time_limit) break;
    }
    u64 final_padded = (used + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
    download(final_padded, used, host_digits);
    save(path, host_digits, exponent);
    std::cerr << "stopped at exponent=" << exponent << " covered_through=" << exponent + p.backward
              << " after " << iterations << " iterations, " << backtracks << " backtracks and "
              << seconds(start) << " s\n";
    CUDA_CHECK(cudaFree(device_digits));
    CUDA_CHECK(cudaFree(functions));
    CUDA_CHECK(cudaFree(prefix));
    CUDA_CHECK(cudaFree(candidates));
    CUDA_CHECK(cudaFree(candidate_count));
    CUDA_CHECK(cudaFree(filter_flag));
    CUDA_CHECK(cudaFree(scan_storage));
}

#ifndef TWOZEROS_GPU_NO_MAIN
int main(int argc, char **argv) {
    try {
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_gpu scan CHECKPOINT [--end N] [--threads N]"
                      << " [--checkpoint-interval N] [--seconds N] [--device N]\n";
            return 2;
        }
        std::string path = argv[2];
        u64 end = std::numeric_limits<u64>::max() / 4;
        int threads = std::min(64, omp_get_num_procs()), device = 0;
        u64 checkpoint_interval = 100000;
        double time_limit = 0;
        for (int i = 3; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("missing option value");
            std::string option = argv[i], value = argv[i + 1];
            if (option == "--end") end = std::stoull(value);
            else if (option == "--threads") threads = std::stoi(value);
            else if (option == "--checkpoint-interval") checkpoint_interval = std::stoull(value);
            else if (option == "--seconds") time_limit = std::stod(value);
            else if (option == "--device") device = std::stoi(value);
            else throw std::runtime_error("unknown option " + option);
        }
        gpu_scan(path, end, threads, checkpoint_interval, time_limit, device);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
#endif
