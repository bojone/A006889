#define TWOZEROS_GPU_NO_MAIN
#include "twozeros_gpu.cu"
#include "twozeros_decimal.cuh"

#ifndef TWOZEROS_BATCH
#define TWOZEROS_BATCH 4
#endif

#ifndef REBALANCE_INTERVAL
#define REBALANCE_INTERVAL 300000
#endif

#ifndef TWOZEROS_TARGET
#define TWOZEROS_TARGET 21
#endif

static Parameters gpu_parameters() {
#ifdef TWOZEROS_REQUIRE_STRIDE
    return parameters(TWOZEROS_TARGET, TWOZEROS_STRIDE, TWOZEROS_STRIDE);
#else
    return parameters(TWOZEROS_TARGET, TWOZEROS_STRIDE);
#endif
}

#ifdef TWOZEROS_PAIR_FILTER
#include "twozeros_pair_filter.cuh"
#include "twozeros_pair_backtrack.cuh"
#endif

__global__ void mg_correct(u32 *digits, u64 padded_size, const CarryFunction *prefix,
                           u64 initial_carry, u64 digit_offset, u64 *candidates,
                           u32 *candidate_count, u32 threshold) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded_size / GPU_CHUNK;
    if (chunk >= chunks) return;
    u64 group = chunk / GPU_CHUNK;
    u64 lane = chunk % GPU_CHUNK;
    u64 incoming = chunk == 0 ? initial_carry : prefix[chunk - 1].carry;
    for (int i = 0; i < GPU_CHUNK; ++i) {
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        if (incoming) {
            u64 sum = static_cast<u64>(digits[index]) + incoming;
            digits[index] = sum % BASE;
            incoming = sum / BASE;
        }
        if (digits[index] < threshold) {
            u32 slot = atomicAdd(candidate_count, 1);
            if (slot < CANDIDATE_CAPACITY)
                candidates[slot] = digit_offset + chunk * GPU_CHUNK + i;
        }
    }
}

__device__ int mg_decimal_digit(const u32 *digits, u64 used, u64 digit_offset, u64 position) {
    u64 index = position / 9;
    if (index >= used) return 0;
    const u32 powers[9] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
    return digits[physical_index(index - digit_offset)] / powers[position % 9] % 10;
}

__global__ void mg_filter(const u32 *digits, u64 used, u64 digit_offset, u64 local_padded,
                          u64 decimal_digits, int needed, const u64 *candidates,
                          u32 candidate_count, int *flag) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= candidate_count || (*flag & 1)) return;
    u64 index = candidates[slot];
    if (index >= used) return;
    bool near_left_boundary = digit_offset && index < digit_offset + 4;
    bool near_right_boundary = digit_offset + local_padded < used &&
                               index + 4 >= digit_offset + local_padded;
    if (near_left_boundary || near_right_boundary) {
        atomicOr(flag, 2);
        return;
    }
    u64 center = index * 9;
    u64 begin = center > static_cast<u64>(needed + 9) ? center - needed - 9 : 0;
    u64 end = center + 18 + needed;
    int run = 0;
    u64 run_start = 0;
    for (u64 position = begin; position <= end; ++position) {
        if (mg_decimal_digit(digits, used, digit_offset, position) == 0) {
            if (run == 0) run_start = position;
            ++run;
        } else {
            if (run >= needed && run_start < decimal_digits) {
                atomicOr(flag, 1);
                return;
            }
            run = 0;
        }
    }
    if (run >= needed && run_start < decimal_digits) atomicOr(flag, 1);
}

#ifdef TWOZEROS_WINDOW_FILTER
struct BatchWindow {
    u64 index;
    u32 digits[18];
};

struct BatchOverlap {
    u32 first[8], last[8];
};
#endif

struct DeviceState {
    int id;
    u64 capacity, padded, offset;
    u32 *digits, *scratch;
#ifdef TWOZEROS_DEVICE_TRANSPOSE
    u32 *linear_digits;
#endif
#ifdef TWOZEROS_BATCH_HISTORY
    u32 *history_digits;
    u64 *history_candidates[TWOZEROS_BATCH - 1];
#if TWOZEROS_BATCH > 4
    u32 *extra_history[TWOZEROS_BATCH - 4];
#endif
#endif
#ifdef TWOZEROS_WINDOW_FILTER
    BatchWindow *candidate_windows;
    BatchOverlap *overlap_digits;
#endif
    CarryFunction *functions, *prefix;
    u64 *candidates, *division_remainders;
    u32 *candidate_count;
#ifdef TWOZEROS_EARLY_CARRY
    u32 *early_carry_safe;
#endif
#ifdef TWOZEROS_PAIR_FILTER
    u8 *pair_history[TWOZEROS_BATCH];
#endif
    int *filter_flag;
#ifdef TWOZEROS_DIRECT_CANDIDATES
    int *direct_flags;
#endif
    void *scan_storage;
    size_t scan_bytes;
    cudaStream_t stream;
    cudaEvent_t event;
    u32 *boundary_digits;
    cudaEvent_t boundary_event;
#ifdef TWOZEROS_SPARSE_BACKTRACK
    u32 *sparse_history;
    u32 *sparse_joined;
#endif
};

#ifdef TWOZEROS_THIRD_HISTORY
__device__ __noinline__ bool expanded_shifted_window(const u32 *digits, u64 used, u64 offset,
                                                     u64 padded, u64 start, int shift,
                                                     u32 *window, bool linear) {
    if (shift <= 62 || shift >= 127 || start < offset || start + 9 > offset + padded) return false;
    u64 width = start - offset < 8 ? start - offset : 8;
    u32 values[17]{};
    for (u64 i = 0; i < width + 9; ++i) {
        u64 position = start - width + i;
        if (position < used) {
            if (position >= offset + padded) return false;
            values[i] = linear ? digits[position - offset]
                               : digits[physical_index(position - offset)];
        }
    }
    u64 first_factor = 1ULL << (shift / 2);
    u64 second_factor = 1ULL << (shift - shift / 2);
    u64 low_carry = 0;
    u64 high_carry = 0;
    for (u64 i = 0; i < width + 9; ++i) {
        u32 low;
        multiply_digit(values[i], first_factor, low_carry, low_carry, low);
        multiply_digit(low, second_factor, high_carry, high_carry, values[i]);
    }
    if (start > width) {
        u128 uncertain = static_cast<u128>(first_factor) * second_factor;
        for (u64 i = 0; i < width && uncertain; ++i) {
            u128 sum = static_cast<u128>(values[i]) + uncertain % BASE;
            values[i] = static_cast<u32>(sum % BASE);
            uncertain = uncertain / BASE + sum / BASE;
        }
        if (uncertain) return false;
    }
    for (int i = 0; i < 9; ++i) window[i] = values[width + i];
    return true;
}
#endif

__device__ bool shifted_window(const u32 *digits, u64 used, u64 offset, u64 padded,
                               u64 start, int shift, u32 *window, bool linear = false) {
#ifdef TWOZEROS_THIRD_HISTORY
    if (shift <= -63 || shift >= 127 || start < offset || start + 9 > offset + padded) {
#else
    if (shift <= -63 || shift >= 63 || start < offset || start + 9 > offset + padded) {
#endif
#if (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)) && defined(TWOZEROS_DEBUG_FILTER)
        std::printf("odd_window_range start=%llu shift=%d offset=%llu padded=%llu used=%llu\n",
                    static_cast<unsigned long long>(start), shift,
                    static_cast<unsigned long long>(offset), static_cast<unsigned long long>(padded),
                    static_cast<unsigned long long>(used));
#endif
        return false;
    }
    for (int i = 0; i < 9; ++i) {
        u64 position = start + i;
        if (position < used) {
            if (position >= offset + padded) return false;
            window[i] = linear ? digits[position - offset]
                               : digits[physical_index(position - offset)];
        } else {
            window[i] = 0;
        }
    }
    if (shift < 0) {
        int right = -shift;
        u64 mask = (1ULL << right) - 1;
        u64 remainder = 0;
        int count = 9 + (right + 8) / 9;
        for (int i = count - 1; i >= 0; --i) {
            u64 position = start + i;
            u32 digit = 0;
            if (position < used) {
                if (position >= offset + padded) return false;
                digit = linear ? digits[position - offset]
                               : digits[physical_index(position - offset)];
            }
            u128 current = static_cast<u128>(remainder) * BASE + digit;
            if (i < 9) window[i] = static_cast<u32>(current >> right);
            remainder = static_cast<u64>(current) & mask;
        }
        return true;
    }
    if (!shift) return true;
    int width = start > 4 ? 4 : static_cast<int>(start);
    if (start - width < offset) return false;
    u32 prefix[4]{};
    for (int i = 0; i < width; ++i)
        prefix[i] = linear ? digits[start - width + i - offset]
                           : digits[physical_index(start - width + i - offset)];
#ifdef TWOZEROS_THIRD_HISTORY
    if (shift > 62) {
        u64 first_factor = 1ULL << (shift / 2);
        u64 second_factor = 1ULL << (shift - shift / 2);
        u64 low_carry = 0;
        u64 high_carry = 0;
        auto shift_digit = [&](u32 &digit) {
            u32 low;
            multiply_digit(digit, first_factor, low_carry, low_carry, low);
            multiply_digit(low, second_factor, high_carry, high_carry, digit);
        };
        for (int i = 0; i < width; ++i) shift_digit(prefix[i]);
        if (start > width) {
            u128 remainder = 0, modulus = 1;
            for (int i = 0; i < width; ++i) {
                remainder += static_cast<u128>(prefix[i]) * modulus;
                modulus *= BASE;
            }
            if (remainder + static_cast<u128>(first_factor) * second_factor >= modulus) {
#ifdef TWOZEROS_DEBUG_FILTER
                std::printf("wide_window_remainder start=%llu shift=%d high=%llu low=%llu prefix=%u,%u,%u,%u\n",
                            static_cast<unsigned long long>(start), shift,
                            static_cast<unsigned long long>(remainder >> 64),
                            static_cast<unsigned long long>(remainder),
                            prefix[0], prefix[1], prefix[2], prefix[3]);
#endif
                return expanded_shifted_window(digits, used, offset, padded, start, shift, window, linear);
            }
        }
        for (int i = 0; i < 9; ++i) shift_digit(window[i]);
        return true;
    }
#endif
    u64 factor = 1ULL << shift, carry = 0;
    for (int i = 0; i < width; ++i)
        multiply_digit(prefix[i], factor, carry, carry, prefix[i]);
    if (start > width) {
        u128 remainder = 0, modulus = 1;
        for (int i = 0; i < width; ++i) {
            remainder += static_cast<u128>(prefix[i]) * modulus;
            modulus *= BASE;
        }
        if (remainder + factor >= modulus) {
#if (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)) && defined(TWOZEROS_DEBUG_FILTER)
            std::printf("odd_window_remainder start=%llu factor=%llu remainder=%llu modulus=%llu\n",
                        static_cast<unsigned long long>(start), static_cast<unsigned long long>(factor),
                        static_cast<unsigned long long>(remainder), static_cast<unsigned long long>(modulus));
#endif
            return false;
        }
    }
    for (int i = 0; i < 9; ++i)
        multiply_digit(window[i], factor, carry, carry, window[i]);
    return true;
}

__device__ int shifted_hit(const u32 *digits, u64 used, u64 offset, u64 padded,
                           u64 index, int stride, int initial_shift,
                           const u64 *decimal_lengths, int needed, bool linear = false) {
    u64 start = index > 4 ? index - 4 : 0;
    const u32 powers[9] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
#ifdef TWOZEROS_SKIP_FILTER
    int longest = 0;
#endif
    for (int k = 0; k < stride; ++k) {
        u32 window[9];
        if (!shifted_window(digits, used, offset, padded, start, initial_shift + k, window, linear))
            return 2;
        u64 center = index * 9;
        u64 begin = center > static_cast<u64>(needed + 9) ? center - needed - 9 : 0;
        u64 end = center + 18 + needed;
        int run = 0;
        u64 run_start = 0;
        for (u64 position = begin; position <= end; ++position) {
            u64 limb = position / 9;
            u32 digit = 0;
            if (limb >= start && limb < start + 9)
                digit = window[limb - start] / powers[position % 9] % 10;
            if (digit == 0) {
                if (run == 0) run_start = position;
                ++run;
#ifdef TWOZEROS_SKIP_FILTER
                if (run > longest) longest = run;
#endif
            } else {
                if (run >= needed && run_start < decimal_lengths[k]) {
#ifdef TWOZEROS_DEBUG_FILTER
            std::printf("shift_detail k=%d zero_position=%llu run_length=%d\n", k,
                        static_cast<unsigned long long>(run_start), run);
#endif
            return 1;
        }
                run = 0;
            }
        }
        if (run >= needed && run_start < decimal_lengths[k]) {
#ifdef TWOZEROS_DEBUG_FILTER
            std::printf("shift_detail k=%d zero_position=%llu run_length=%d\n", k,
                        static_cast<unsigned long long>(run_start), run);
#endif
            return 1;
        }
#ifdef TWOZEROS_SKIP_FILTER
        if (longest < needed) {
            int skip = needed - longest - 1;
            if (skip > 9) skip = 9;
            k += skip;
        }
#endif
    }
    return 0;
}

static void allocate_device(DeviceState &state, u64 capacity) {
    state.capacity = capacity;
    u64 chunks = capacity / GPU_CHUNK;
    CUDA_CHECK(cudaSetDevice(state.id));
#ifdef TWOZEROS_EARLY_CARRY
    u64 early_capacity_tiles = (chunks + FUSED_THREADS - 1) / FUSED_THREADS;
    CUDA_CHECK(cudaMalloc(&state.early_carry_safe, early_capacity_tiles * sizeof(u32)));
    CUDA_CHECK(cudaMemset(state.early_carry_safe, 0, early_capacity_tiles * sizeof(u32)));
#endif
    CUDA_CHECK(cudaMalloc(&state.digits, capacity * sizeof(u32)));
    CUDA_CHECK(cudaMemset(state.digits, 0, capacity * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&state.scratch, capacity * sizeof(u32)));
#ifdef TWOZEROS_DEVICE_TRANSPOSE
    CUDA_CHECK(cudaMalloc(&state.linear_digits, capacity * sizeof(u32)));
#endif
#ifdef TWOZEROS_BATCH_HISTORY
#ifndef TWOZEROS_SPARSE_BACKTRACK
#ifdef TWOZEROS_THIRD_HISTORY
    state.history_digits = state.scratch;
#else
    CUDA_CHECK(cudaMalloc(&state.history_digits, capacity * sizeof(u32)));
#endif
#endif
    for (int step = 0; step < TWOZEROS_BATCH - 1; ++step)
        CUDA_CHECK(cudaMalloc(&state.history_candidates[step], CANDIDATE_CAPACITY * sizeof(u64)));
#if TWOZEROS_BATCH > 4 && !defined(TWOZEROS_SPARSE_BACKTRACK)
    for (int step = 0; step < TWOZEROS_BATCH - 4; ++step) {
#ifdef TWOZEROS_THIRD_HISTORY
        if (step % 3) {
            state.extra_history[step] = state.extra_history[step - step % 3];
            continue;
        }
#elif defined(TWOZEROS_ODD_HISTORY)
        if ((step + 3) & 1) {
            state.extra_history[step] = step ? state.extra_history[step - 1] : state.history_digits;
            continue;
        }
#endif
        CUDA_CHECK(cudaMalloc(&state.extra_history[step], capacity * sizeof(u32)));
    }
#endif
#endif
#ifdef TWOZEROS_PAIR_FILTER
    for (int step = 0; step < TWOZEROS_BATCH; ++step) {
        CUDA_CHECK(cudaMalloc(&state.pair_history[step], capacity));
        CUDA_CHECK(cudaMemset(state.pair_history[step], 0, capacity));
    }
#endif
#ifdef TWOZEROS_WINDOW_FILTER
    u64 capacity_tiles = (chunks + FUSED_THREADS - 1) / FUSED_THREADS;
    CUDA_CHECK(cudaMalloc(&state.candidate_windows, TWOZEROS_BATCH * CANDIDATE_CAPACITY * sizeof(BatchWindow)));
    CUDA_CHECK(cudaMalloc(&state.overlap_digits, TWOZEROS_BATCH * capacity_tiles * sizeof(BatchOverlap)));
#endif
#ifdef TWOZEROS_SPARSE_BACKTRACK
    CUDA_CHECK(cudaMalloc(&state.sparse_history, TWOZEROS_BATCH * 2 * GPU_GROUP * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&state.sparse_joined, TWOZEROS_BATCH * 2 * GPU_GROUP * sizeof(u32)));
#endif
    CUDA_CHECK(cudaMalloc(&state.functions, chunks * sizeof(CarryFunction)));
    CUDA_CHECK(cudaMalloc(&state.prefix, chunks * sizeof(CarryFunction)));
    CUDA_CHECK(cudaMalloc(&state.candidates, CANDIDATE_CAPACITY * sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&state.division_remainders, chunks * sizeof(u64)));
#ifdef TWOZEROS_BATCH_HISTORY
    CUDA_CHECK(cudaMalloc(&state.candidate_count, TWOZEROS_BATCH * sizeof(u32)));
#else
    CUDA_CHECK(cudaMalloc(&state.candidate_count, sizeof(u32)));
#endif
#ifdef TWOZEROS_BATCH_FLAGS
    CUDA_CHECK(cudaMalloc(&state.filter_flag, TWOZEROS_BATCH * sizeof(int)));
#else
    CUDA_CHECK(cudaMalloc(&state.filter_flag, sizeof(int)));
#endif
#ifdef TWOZEROS_DIRECT_CANDIDATES
    CUDA_CHECK(cudaMalloc(&state.direct_flags, TWOZEROS_BATCH * sizeof(int)));
#endif
    state.scan_storage = nullptr;
    state.scan_bytes = 0;
    ComposeCarry compose;
    CUDA_CHECK(cub::DeviceScan::InclusiveScan(state.scan_storage, state.scan_bytes,
                                               state.functions, state.prefix, compose,
                                               static_cast<int>(chunks)));
    CUDA_CHECK(cudaMalloc(&state.scan_storage, state.scan_bytes));
    CUDA_CHECK(cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&state.event, cudaEventDisableTiming));
#ifdef TWOZEROS_PEER_BOUNDARY
#if defined(TWOZEROS_BATCH_HISTORY) || defined(TWOZEROS_PACKED_HISTORY)
    CUDA_CHECK(cudaMalloc(&state.boundary_digits, TWOZEROS_BATCH * 2 * GPU_GROUP * sizeof(u32)));
#else
    CUDA_CHECK(cudaMalloc(&state.boundary_digits, 2 * GPU_GROUP * sizeof(u32)));
#endif
    CUDA_CHECK(cudaEventCreateWithFlags(&state.boundary_event, cudaEventDisableTiming));
#else
    state.boundary_digits = nullptr;
    state.boundary_event = nullptr;
#endif
}

#ifdef TWOZEROS_DEVICE_TRANSPOSE
__global__ void transpose_digits(const u32 *input, u32 *output, u64 limbs) {
    __shared__ u32 tile[GPU_CHUNK][GPU_CHUNK + 1];
    u64 base = static_cast<u64>(blockIdx.x) * GPU_GROUP;
    for (int row = threadIdx.y; row < GPU_CHUNK; row += blockDim.y) {
        u64 index = row * GPU_CHUNK + threadIdx.x;
        tile[row][threadIdx.x] = base + index < limbs ? input[base + index] : 0;
    }
    __syncthreads();
    for (int row = threadIdx.y; row < GPU_CHUNK; row += blockDim.y) {
        u64 index = row * GPU_CHUNK + threadIdx.x;
        if (base + index < limbs) output[base + index] = tile[threadIdx.x][row];
    }
}

static void transpose_device(DeviceState &state, const u32 *input, u32 *output, u64 limbs) {
    if (!limbs) return;
    u64 groups = (limbs + GPU_GROUP - 1) / GPU_GROUP;
    CUDA_CHECK(cudaSetDevice(state.id));
    transpose_digits<<<static_cast<u32>(groups), dim3(GPU_CHUNK, 256 / GPU_CHUNK)>>>(
        input, output, limbs);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
#endif

#ifdef TWOZEROS_GPU_REBALANCE
#ifndef TWOZEROS_DEVICE_TRANSPOSE
#error "GPU rebalance requires the transposed layout"
#endif

__global__ void rebalance_zero_tail(u32 *digits, u64 used, u64 padded) {
    for (u64 i = used + threadIdx.x; i < padded; i += blockDim.x)
        digits[physical_index(i)] = 0;
}

static void rebalance_direct(std::vector<DeviceState> &states, u64 used) {
    u64 count = states.size();
    u64 groups = (used + GPU_GROUP - 1) / GPU_GROUP;
    if (groups < count) throw std::runtime_error("too few groups for GPU rebalance");
    std::vector<u64> old_begin(count), old_end(count), new_begin(count), new_end(count);
    for (u64 d = 0; d < count; ++d) {
        old_begin[d] = states[d].offset / GPU_GROUP;
        old_end[d] = old_begin[d] + states[d].padded / GPU_GROUP;
        new_begin[d] = groups * d / count;
        new_end[d] = groups * (d + 1) / count;
        if ((new_end[d] - new_begin[d]) * GPU_GROUP > states[d].capacity)
            throw std::runtime_error("GPU rebalance exceeds device capacity");
    }
    for (u64 d = 0; d < count; ++d) {
        DeviceState &destination = states[d];
        CUDA_CHECK(cudaSetDevice(destination.id));
        u64 position = new_begin[d];
        while (position < new_end[d]) {
            u64 source = 0;
            while (source + 1 < count && position >= old_end[source]) ++source;
            if (position < old_begin[source] || position >= old_end[source])
                throw std::runtime_error("GPU rebalance source range is missing");
            u64 end = std::min(new_end[d], old_end[source]);
            u32 *target = destination.linear_digits + (position - new_begin[d]) * GPU_GROUP;
            const u32 *input = states[source].digits + (position - old_begin[source]) * GPU_GROUP;
            u64 bytes = (end - position) * GPU_GROUP * sizeof(u32);
            if (source == d) {
                CUDA_CHECK(cudaMemcpyAsync(target, input, bytes, cudaMemcpyDeviceToDevice,
                                           destination.stream));
            } else {
                CUDA_CHECK(cudaMemcpyPeerAsync(target, destination.id, input, states[source].id,
                                               bytes, destination.stream));
            }
            position = end;
        }
        CUDA_CHECK(cudaEventRecord(destination.event, destination.stream));
    }
    for (u64 d = 0; d < count; ++d) {
        DeviceState &destination = states[d];
        CUDA_CHECK(cudaSetDevice(destination.id));
        for (u64 other = 0; other < count; ++other) {
            if (other != d)
                CUDA_CHECK(cudaStreamWaitEvent(destination.stream, states[other].event, 0));
        }
        u64 padded = (new_end[d] - new_begin[d]) * GPU_GROUP;
        u64 local_used = used - new_begin[d] * GPU_GROUP;
        if (local_used < padded) {
            rebalance_zero_tail<<<1, 256, 0, destination.stream>>>(destination.linear_digits,
                                                                  local_used, padded);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaMemcpyAsync(destination.digits, destination.linear_digits,
                                   padded * sizeof(u32), cudaMemcpyDeviceToDevice, destination.stream));
        CUDA_CHECK(cudaEventRecord(destination.event, destination.stream));
    }
    for (DeviceState &state : states)
        CUDA_CHECK(cudaEventSynchronize(state.event));
    for (u64 d = 0; d < count; ++d) {
        states[d].offset = new_begin[d] * GPU_GROUP;
        states[d].padded = (new_end[d] - new_begin[d]) * GPU_GROUP;
    }
}
#endif

static void upload_balanced(std::vector<DeviceState> &states, const std::vector<u32> &host_digits,
                            u64 used, int threads) {
    u64 groups = (used + GPU_GROUP - 1) / GPU_GROUP;
    u64 count = states.size();
    for (u64 d = 0; d < count; ++d) {
        u64 group_begin = groups * d / count;
        u64 group_end = groups * (d + 1) / count;
        states[d].offset = group_begin * GPU_GROUP;
        states[d].padded = (group_end - group_begin) * GPU_GROUP;
        u64 valid = std::min(states[d].padded, used - states[d].offset);
        CUDA_CHECK(cudaSetDevice(states[d].id));
#ifdef TWOZEROS_DEVICE_TRANSPOSE
        CUDA_CHECK(cudaMemset(states[d].linear_digits, 0, states[d].padded * sizeof(u32)));
        CUDA_CHECK(cudaMemcpy(states[d].linear_digits, host_digits.data() + states[d].offset,
                              valid * sizeof(u32), cudaMemcpyHostToDevice));
        transpose_device(states[d], states[d].linear_digits, states[d].digits, states[d].padded);
#else
        std::vector<u32> raw(states[d].padded, 0);
#pragma omp parallel for num_threads(threads)
        for (u64 i = 0; i < valid; ++i) raw[physical_index(i)] = host_digits[states[d].offset + i];
        CUDA_CHECK(cudaMemcpy(states[d].digits, raw.data(), raw.size() * sizeof(u32),
                              cudaMemcpyHostToDevice));
#endif
    }
}

#ifdef TWOZEROS_PINNED_HOST
struct PinnedHostVector : std::vector<u32> {
    void *registered = nullptr;
    size_t attempted_capacity = 0;
    bool warned = false;

    PinnedHostVector() = default;
    explicit PinnedHostVector(std::vector<u32> &&other) : std::vector<u32>(std::move(other)) {}
    PinnedHostVector(const PinnedHostVector &) = delete;
    PinnedHostVector(PinnedHostVector &&) = delete;
    PinnedHostVector &operator=(const PinnedHostVector &) = delete;
    PinnedHostVector &operator=(PinnedHostVector &&) = delete;
    ~PinnedHostVector() {
        if (registered) cudaHostUnregister(registered);
    }

    void resize(size_t count) {
        if (count > this->capacity()) {
            if (registered) {
                CUDA_CHECK(cudaHostUnregister(registered));
                registered = nullptr;
            }
            attempted_capacity = 0;
        }
        std::vector<u32>::resize(count);
        if (!registered && attempted_capacity != this->capacity()) {
            attempted_capacity = this->capacity();
            if (!attempted_capacity) return;
            cudaError_t status = cudaHostRegister(this->data(), attempted_capacity * sizeof(u32),
                                                  cudaHostRegisterDefault);
            if (status == cudaSuccess) {
                registered = this->data();
                std::cerr << "pinned_host_digits capacity_bytes=" << attempted_capacity * sizeof(u32) << "\n";
            } else {
                cudaGetLastError();
                if (!warned) {
                    std::cerr << "pinned host registration unavailable; using pageable memory\n";
                    warned = true;
                }
            }
        }
    }
};
using HostDigits = PinnedHostVector;
#else
using HostDigits = std::vector<u32>;
#endif

template <typename HostVector>
static void download_all(std::vector<DeviceState> &states, u64 used, int threads,
                         HostVector &host_digits) {
    host_digits.resize(used);
    for (DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        u64 valid = std::min(state.padded, used - state.offset);
#ifdef TWOZEROS_DEVICE_TRANSPOSE
        transpose_device(state, state.digits, state.linear_digits, state.padded);
        CUDA_CHECK(cudaMemcpy(host_digits.data() + state.offset, state.linear_digits,
                              valid * sizeof(u32), cudaMemcpyDeviceToHost));
#else
        std::vector<u32> raw(state.padded);
        CUDA_CHECK(cudaMemcpy(raw.data(), state.digits, state.padded * sizeof(u32),
                              cudaMemcpyDeviceToHost));
#pragma omp parallel for num_threads(threads)
        for (u64 i = 0; i < valid; ++i) host_digits[state.offset + i] = raw[physical_index(i)];
#endif
    }
}

__global__ void boundary_hit_kernel(const u32 *digits, u64 used, u64 offset, u64 padded,
                                    u64 index, int stride, int initial_shift,
                                    const u64 *decimal_lengths, int needed, int *flag) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        *flag = shifted_hit(digits, used, offset, padded, index, stride, initial_shift,
                            decimal_lengths, needed);
}

static bool boundary_has_filtered(std::vector<DeviceState> &states, u64 used, u64 exponent,
                                  int needed) {
    Parameters p = gpu_parameters();
    for (u64 d = 1; d < states.size(); ++d) {
        u64 boundary = states[d].offset;
        if (boundary == 0 || boundary >= used) continue;
        DeviceState &left = states[d - 1];
        DeviceState &right = states[d];
        std::vector<u32> left_raw(GPU_GROUP), right_raw(GPU_GROUP);
        CUDA_CHECK(cudaSetDevice(left.id));
        CUDA_CHECK(cudaMemcpy(left_raw.data(), left.digits + boundary - GPU_GROUP - left.offset,
                              GPU_GROUP * sizeof(u32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(right.id));
        CUDA_CHECK(cudaMemcpy(right_raw.data(), right.digits + boundary - right.offset,
                              GPU_GROUP * sizeof(u32), cudaMemcpyDeviceToHost));
        std::vector<u32> joined(2 * GPU_GROUP);
        for (u64 i = 0; i < GPU_GROUP; ++i) {
            joined[i] = left_raw[physical_index(i)];
            joined[GPU_GROUP + i] = right_raw[physical_index(i)];
        }
        std::vector<u64> candidates;
        collect_all_candidates(joined, p.threshold, candidates);
        u64 decimal_digits = pow2_decimal_digits(exponent);
#ifdef TWOZEROS_DIRECT_FILTER
        u32 *device_joined = nullptr;
        u64 *device_lengths = nullptr;
        if (!candidates.empty()) {
            std::vector<u64> lengths(p.stride);
            u64 first = exponent - p.forward;
            for (int k = 0; k < p.stride; ++k)
                lengths[k] = pow2_decimal_digits(first + k);
            std::vector<u32> physical_joined(joined.size());
            for (u64 i = 0; i < joined.size(); ++i)
                physical_joined[physical_index(i)] = joined[i];
            CUDA_CHECK(cudaSetDevice(right.id));
            CUDA_CHECK(cudaMalloc(&device_joined, joined.size() * sizeof(u32)));
            CUDA_CHECK(cudaMalloc(&device_lengths, lengths.size() * sizeof(u64)));
            CUDA_CHECK(cudaMemcpy(device_joined, physical_joined.data(), joined.size() * sizeof(u32),
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(device_lengths, lengths.data(), lengths.size() * sizeof(u64),
                                  cudaMemcpyHostToDevice));
        }
#endif
        for (u64 index : candidates) {
            u64 global_index = boundary - GPU_GROUP + index;
            if (global_index + 4 < boundary || global_index > boundary + 4) continue;
#ifdef TWOZEROS_DIRECT_FILTER
            CUDA_CHECK(cudaMemset(right.filter_flag, 0, sizeof(int)));
            boundary_hit_kernel<<<1, 1>>>(device_joined, used, boundary - GPU_GROUP,
                                          2 * GPU_GROUP, global_index, p.stride, -p.forward,
                                          device_lengths, 21, right.filter_flag);
            CUDA_CHECK(cudaGetLastError());
            int flag;
            CUDA_CHECK(cudaMemcpy(&flag, right.filter_flag, sizeof(flag), cudaMemcpyDeviceToHost));
            if (flag) {
                CUDA_CHECK(cudaFree(device_joined));
                CUDA_CHECK(cudaFree(device_lengths));
                return true;
            }
#else
            u64 position;
            int length;
            if (near_hit(joined, index, needed, position, length) &&
                boundary - GPU_GROUP + position + needed <= decimal_digits)
                return true;
#endif
        }
#ifdef TWOZEROS_DIRECT_FILTER
        if (device_joined) CUDA_CHECK(cudaFree(device_joined));
        if (device_lengths) CUDA_CHECK(cudaFree(device_lengths));
#endif
    }
    return false;
}

__global__ void division_prepare(const u32 *digits, u64 padded_size, u64 initial_remainder,
                                 u64 divisor, u64 *remainders) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded_size / GPU_CHUNK;
    if (chunk >= chunks) return;
    if (chunk + 1 == chunks) {
        remainders[chunk] = initial_remainder;
        return;
    }
    if (divisor <= (1ULL << 36)) {
        u64 start = (chunk + 1) * GPU_CHUNK;
        u128 value = 0, place = 1;
        for (int i = 0; i < 4; ++i) {
            value += place * digits[physical_index(start + i)];
            place *= BASE;
        }
        remainders[chunk] = static_cast<u64>(value & (divisor - 1));
        return;
    }
    int shift = __ffsll(static_cast<long long>(divisor)) - 1;
    int count = (shift + 8) / 9;
    u64 start = (chunk + 1) * GPU_CHUNK;
    u128 value = 0, place = 1, mask = divisor - 1;
    for (int i = 0; i < count; ++i) {
        value += place * (digits[physical_index(start + i)] & mask);
        value &= mask;
        place = (place * BASE) & mask;
    }
    remainders[chunk] = static_cast<u64>(value);
}

__global__ void division_apply(u32 *digits, u64 padded_size, u64 digit_offset, u64 divisor,
                               u64 *remainders, u64 *candidates, u32 *candidate_count,
                               u32 threshold) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded_size / GPU_CHUNK;
    if (chunk >= chunks) return;
    u64 group = chunk / GPU_CHUNK;
    u64 lane = chunk % GPU_CHUNK;
    u64 remainder = remainders[chunk];
    int shift = __ffsll(static_cast<long long>(divisor)) - 1;
    for (int i = GPU_CHUNK - 1; i >= 0; --i) {
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        u32 digit;
        if (divisor <= (1ULL << 34)) {
            u64 current = digits[index] + remainder * BASE;
            digit = current >> shift;
            remainder = current & (divisor - 1);
        } else {
            u128 current = static_cast<u128>(digits[index]) + static_cast<u128>(remainder) * BASE;
            digit = static_cast<u32>(current >> shift);
            remainder = static_cast<u64>(current & (divisor - 1));
        }
        digits[index] = digit;
        if (digit < threshold) {
            u32 slot = atomicAdd(candidate_count, 1);
            if (slot < CANDIDATE_CAPACITY)
                candidates[slot] = digit_offset + chunk * GPU_CHUNK + i;
        }
    }
    remainders[chunk] = remainder;
}

static void divide_gpu(std::vector<DeviceState> &states, u64 divisor, u64 used_bound = ~0ULL) {
    if (!divisor || divisor > (1ULL << 63) || (divisor & (divisor - 1)))
        throw std::runtime_error("GPU divisor must be a power of two");
    std::vector<u64> initial(states.size()), low_remainders(states.size());
    int shift = divisor <= (1ULL << 36) ? 36 : __builtin_ffsll(divisor) - 1;
    int count = (shift + 8) / 9;
    for (u64 d = 0; d < states.size(); ++d) {
        std::array<u32, 7> low{};
        CUDA_CHECK(cudaSetDevice(states[d].id));
        for (int i = 0; i < count; ++i)
            CUDA_CHECK(cudaMemcpy(&low[i], states[d].digits + physical_index(i), sizeof(u32),
                                  cudaMemcpyDeviceToHost));
        u128 value = 0, place = 1, mask = divisor - 1;
        for (int i = 0; i < count; ++i) {
            value += place * (low[i] & mask);
            value &= mask;
            place = (place * BASE) & mask;
        }
        low_remainders[d] = static_cast<u64>(value);
    }
    initial.back() = 0;
    for (u64 d = states.size() - 1; d-- > 0;) initial[d] = low_remainders[d + 1];
    for (DeviceState &state : states) {
        u64 chunks = state.padded / GPU_CHUNK;
        u32 blocks = static_cast<u32>((chunks + 255) / 256);
        CUDA_CHECK(cudaSetDevice(state.id));
        division_prepare<<<blocks, 256>>>(state.digits, state.padded, initial[&state - states.data()],
                                          divisor, state.division_remainders);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemset(state.candidate_count, 0, sizeof(u32)));
#ifdef TWOZEROS_PAIR_FILTER
        pair_division_apply<<<blocks, 256>>>(state.digits, state.padded, used_bound, state.offset,
                                             divisor, state.division_remainders, state.candidates,
                                             state.candidate_count, gpu_parameters().threshold);
        pair_boundary_candidates<<<(state.padded / GPU_CHUNK + 255) / 256, 256>>>(
            state.digits, used_bound, state.offset, state.padded, 9,
            state.candidates, state.candidate_count);
#else
        division_apply<<<blocks, 256>>>(state.digits, state.padded, state.offset, divisor,
                                        state.division_remainders, state.candidates,
                                        state.candidate_count, gpu_parameters().threshold);
#endif
        CUDA_CHECK(cudaGetLastError());
    }
    u64 remainder;
    CUDA_CHECK(cudaSetDevice(states.front().id));
    CUDA_CHECK(cudaMemcpy(&remainder, states.front().division_remainders, sizeof(remainder),
                          cudaMemcpyDeviceToHost));
    if (remainder != 0) throw std::runtime_error("GPU division mismatch");
}

using BacktrackStep = int (*)(std::vector<DeviceState> &, u64, u64 &, u64);
using BacktrackPrefilter = int (*)(std::vector<DeviceState> &, u64, u64);
using BacktrackCandidates = void (*)(std::vector<DeviceState> &, u64);

static BacktrackPrefilter backtrack_prefilter = nullptr;

static bool gpu_backtrack(std::vector<DeviceState> &states, u64 sample_exponent,
                          int threads, const std::string &path, u64 extra_backward = 0,
                          BacktrackStep step = nullptr, BacktrackCandidates candidates = nullptr) {
    auto started = Clock::now();
    Parameters p = gpu_parameters();
    if (sample_exponent < p.forward + extra_backward) return false;
    if (backtrack_prefilter && backtrack_prefilter(states, sample_exponent, extra_backward))
        return false;
    u64 first = sample_exponent - p.forward - extra_backward;
    u64 last = sample_exponent + p.backward;
#ifdef TWOZEROS_SHORT_BACKTRACK
    if (extra_backward) last = first + p.stride;
#endif
    std::vector<DeviceState> work = states;
    for (u64 d = 0; d < work.size(); ++d) {
        work[d].digits = states[d].scratch;
        CUDA_CHECK(cudaSetDevice(work[d].id));
        CUDA_CHECK(cudaMemcpy(work[d].digits, states[d].digits, work[d].padded * sizeof(u32),
                              cudaMemcpyDeviceToDevice));
    }
    for (u64 remaining = extra_backward; remaining;) {
        u64 step = std::min<u64>(remaining, 34);
#ifdef TWOZEROS_PAIR_FILTER
        u64 used_bound = (pow2_decimal_digits(first + remaining) + 8) / 9;
        divide_gpu(work, 1ULL << step, used_bound);
#else
        divide_gpu(work, 1ULL << step);
#endif
        remaining -= step;
    }
#ifdef TWOZEROS_PAIR_FILTER
    divide_gpu(work, 1ULL << p.forward,
               (pow2_decimal_digits(first) + 8) / 9);
#else
    divide_gpu(work, 1ULL << p.forward);
#endif
#ifdef TWOZEROS_TRACE_BACKTRACK
    std::cerr << "backtrack_prepare exponent=" << sample_exponent
              << " backward=" << extra_backward << " first=" << first << " last=" << last
              << " seconds=" << seconds(started) << "\n";
#endif
    u64 first_decimal_digits = pow2_decimal_digits(first);
    u64 used = (first_decimal_digits + 8) / 9;
    if (candidates) candidates(work, used);
    std::vector<u32> host_digits;
    std::vector<u64> host_candidates;
    Hit hit;
    int initial_flag = 0;
    for (DeviceState &state : work) {
        u32 count;
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaMemcpy(&count, state.candidate_count, sizeof(u32), cudaMemcpyDeviceToHost));
        if (count > CANDIDATE_CAPACITY)
            throw std::runtime_error("GPU candidate buffer overflow in initial backtrack: exponent=" +
                std::to_string(first) + " device=" + std::to_string(state.id) +
                " count=" + std::to_string(count) + " used=" + std::to_string(used) +
                " offset=" + std::to_string(state.offset) + " padded=" + std::to_string(state.padded));
        CUDA_CHECK(cudaMemset(state.filter_flag, 0, sizeof(int)));
        if (count) {
            mg_filter<<<(count + 255) / 256, 256>>>(state.digits, used, state.offset, state.padded,
                                                     first_decimal_digits, p.target, state.candidates,
                                                     count, state.filter_flag);
            CUDA_CHECK(cudaGetLastError());
        }
        int device_flag;
        CUDA_CHECK(cudaMemcpy(&device_flag, state.filter_flag, sizeof(int), cudaMemcpyDeviceToHost));
        initial_flag |= device_flag;
    }
    bool initial_confirmation = initial_flag & 1;
    if ((initial_flag & 2) && !initial_confirmation)
        initial_confirmation = boundary_has_filtered(work, used, first, p.target);
    if (initial_confirmation) {
        download_all(work, used, threads, host_digits);
        collect_all_candidates(host_digits, p.threshold, host_candidates);
        if (find_hit(host_digits, host_candidates, first, p.target, hit)) {
            report(hit, host_digits);
            save(path + ".found", host_digits, first);
            return true;
        }
    }
#ifdef TWOZEROS_TRACE_BACKTRACK
    std::cerr << "backtrack_initial exponent=" << sample_exponent
              << " seconds=" << seconds(started) << "\n";
#endif
    if (std::getenv("TWOZEROS_VERIFY_BACKTRACK")) {
        std::vector<u32> expected;
        u64 sample_used = (pow2_decimal_digits(sample_exponent) + 8) / 9;
        download_all(states, sample_used, threads, expected);
        for (u64 remaining = extra_backward; remaining;) {
            u64 step = std::min<u64>(remaining, 34);
            divide_small(expected, 1ULL << step);
            remaining -= step;
        }
        divide_small(expected, 1ULL << p.forward);
        download_all(work, used, threads, host_digits);
        if (expected != static_cast<const std::vector<u32> &>(host_digits)) {
            for (u64 i = 0; i < std::min(expected.size(), host_digits.size()); ++i) {
                if (expected[i] != host_digits[i]) {
                    std::cerr << "division mismatch at " << i << " expected=" << expected[i]
                              << " actual=" << host_digits[i] << "\n";
                    break;
                }
            }
            std::cerr << "expected_size=" << expected.size() << " actual_size=" << host_digits.size() << "\n";
            throw std::runtime_error("GPU division comparison failed");
        }
    }
    for (u64 exponent = first; exponent < last; ++exponent) {
        u64 required = (used + 2 + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
        u64 padded = 0;
        for (const DeviceState &state : work) padded += state.padded;
        if (required > padded) {
            CUDA_CHECK(cudaSetDevice(work.back().id));
            CUDA_CHECK(cudaMemset(work.back().digits + work.back().padded, 0,
                                  GPU_GROUP * sizeof(u32)));
            work.back().padded += GPU_GROUP;
            padded += GPU_GROUP;
        }
        if (step) {
#ifdef TWOZEROS_TRACE_BACKTRACK
            auto step_started = Clock::now();
#endif
            u64 expected_digits = pow2_decimal_digits(exponent + 1);
            int flagged = step(work, exponent + 1, used, expected_digits);
            if (flagged & 4) throw std::runtime_error("GPU candidate buffer overflow");
            bool needs_confirmation = flagged & 1;
            if ((flagged & 2) && !needs_confirmation)
                needs_confirmation = boundary_has_filtered(work, used, exponent + 1, p.target);
            if (needs_confirmation) {
#ifdef TWOZEROS_TRACE_BACKTRACK
                auto confirmation_started = Clock::now();
#endif
                download_all(work, used, threads, host_digits);
                collect_all_candidates(host_digits, p.threshold, host_candidates);
                if (find_hit(host_digits, host_candidates, exponent + 1, p.target, hit)) {
                    report(hit, host_digits);
                    save(path + ".found", host_digits, exponent + 1);
                    return true;
                }
#ifdef TWOZEROS_TRACE_BACKTRACK
                std::cerr << "backtrack_confirmation exponent=" << exponent + 1
                          << " seconds=" << seconds(confirmation_started) << "\n";
#endif
            }
#ifdef TWOZEROS_TRACE_BACKTRACK
            std::cerr << "backtrack_step exponent=" << exponent + 1
                      << " flagged=" << flagged << " confirmation=" << needs_confirmation
                      << " seconds=" << seconds(step_started) << "\n";
#endif
            continue;
        }
        ComposeCarry compose;
        compose.multiplier = 2;
        for (DeviceState &state : work) {
            u64 chunks = state.padded / GPU_CHUNK;
            u32 blocks = static_cast<u32>((chunks + 255) / 256);
            CUDA_CHECK(cudaSetDevice(state.id));
            local_multiply<<<blocks, 256>>>(state.digits, state.padded, state.functions, 2);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(state.scan_storage, state.scan_bytes,
                                                       state.functions, state.prefix, compose,
                                                       static_cast<int>(chunks)));
        }
        std::vector<u64> initial_carries(work.size());
        u64 incoming = 0;
        for (u64 d = 0; d < work.size(); ++d) {
            DeviceState &state = work[d];
            initial_carries[d] = incoming;
            CarryFunction total;
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(&total, state.prefix + state.padded / GPU_CHUNK - 1,
                                  sizeof(total), cudaMemcpyDeviceToHost));
            incoming = total.carry + (incoming >= total.threshold);
        }
        for (u64 d = 0; d < work.size(); ++d) {
            DeviceState &state = work[d];
            u64 chunks = state.padded / GPU_CHUNK;
            u32 blocks = static_cast<u32>((chunks + 255) / 256);
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemset(state.candidate_count, 0, sizeof(u32)));
#ifdef TWOZEROS_PAIR_FILTER
            pair_mg_correct<<<blocks, 256>>>(state.digits, state.padded, used, state.prefix,
                                             initial_carries[d], state.offset, state.candidates,
                                             state.candidate_count, p.threshold);
            pair_boundary_candidates<<<(state.padded / GPU_CHUNK + 255) / 256, 256>>>(
                state.digits, used, state.offset, state.padded, 9,
                state.candidates, state.candidate_count);
#else
            mg_correct<<<blocks, 256>>>(state.digits, state.padded, state.prefix,
                                        initial_carries[d], state.offset, state.candidates,
                                        state.candidate_count, p.threshold);
#endif
            CUDA_CHECK(cudaGetLastError());
        }
        DeviceState &last_state = work.back();
        u64 copy_start = (used - 1) / GPU_GROUP * GPU_GROUP;
        u64 local_copy_start = copy_start - last_state.offset;
        u64 copy_count = padded - copy_start;
        std::array<u32, 2 * GPU_GROUP> top{};
        CUDA_CHECK(cudaSetDevice(last_state.id));
        CUDA_CHECK(cudaMemcpy(top.data(), last_state.digits + local_copy_start,
                              copy_count * sizeof(u32), cudaMemcpyDeviceToHost));
        u64 new_used = padded;
        while (new_used > 1 &&
               top[physical_index(new_used - 1 - last_state.offset) - local_copy_start] == 0)
            --new_used;
        u32 top_digit = top[physical_index(new_used - 1 - last_state.offset) - local_copy_start];
        u64 decimal_digits = (new_used - 1) * 9 + 1;
        while (top_digit >= 10) {
            ++decimal_digits;
            top_digit /= 10;
        }
        u64 expected_digits = pow2_decimal_digits(exponent + 1);
        if (decimal_digits != expected_digits) {
            std::cerr << "backtrack exponent=" << exponent + 1 << " expected=" << expected_digits
                      << " actual=" << decimal_digits << " used=" << used << " new_used=" << new_used
                      << " last_offset=" << last_state.offset << " padded=" << padded << "\n";
            throw std::runtime_error("GPU backtrack digit mismatch");
        }
        std::vector<u32> counts(work.size());
        int flagged = 0;
        for (u64 d = 0; d < work.size(); ++d) {
            DeviceState &state = work[d];
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(&counts[d], state.candidate_count, sizeof(u32), cudaMemcpyDeviceToHost));
            if (counts[d] > CANDIDATE_CAPACITY) throw std::runtime_error("GPU candidate buffer overflow");
            CUDA_CHECK(cudaMemset(state.filter_flag, 0, sizeof(int)));
            if (counts[d]) {
                mg_filter<<<(counts[d] + 255) / 256, 256>>>(state.digits, new_used, state.offset,
                                                             state.padded, decimal_digits, p.target,
                                                             state.candidates, counts[d],
                                                             state.filter_flag);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        for (DeviceState &state : work) {
            int device_flag;
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(&device_flag, state.filter_flag, sizeof(int), cudaMemcpyDeviceToHost));
            flagged |= device_flag;
        }
        used = new_used;
        bool needs_confirmation = flagged & 1;
        if ((flagged & 2) && !needs_confirmation)
            needs_confirmation = boundary_has_filtered(work, used, exponent + 1, p.target);
        if (needs_confirmation) {
            download_all(work, used, threads, host_digits);
            collect_all_candidates(host_digits, p.threshold, host_candidates);
            if (find_hit(host_digits, host_candidates, exponent + 1, p.target, hit)) {
                report(hit, host_digits);
                save(path + ".found", host_digits, exponent + 1);
                return true;
            }
        }
    }
#ifdef TWOZEROS_TRACE_BACKTRACK
    std::cerr << "backtrack_steps exponent=" << sample_exponent
              << " seconds=" << seconds(started) << "\n";
#endif
    if (std::getenv("TWOZEROS_VERIFY_BACKTRACK")) {
        download_all(work, used, threads, host_digits);
        verify(host_digits, last);
    }
    std::cerr << "gpu_backtrack exponent=" << sample_exponent << " seconds=" << seconds(started)
              << "\n";
    return false;
}

static void multi_scan(const std::string &path, u64 end, int threads, u64 checkpoint_interval,
                       double time_limit, int requested_devices) {
    Parameters p = gpu_parameters();
    auto [exponent, initial_digits] = load(path);
    HostDigits host_digits(std::move(initial_digits));
    u64 used = host_digits.size();
    u64 initial_groups = (used + GPU_GROUP - 1) / GPU_GROUP;
    int available;
    CUDA_CHECK(cudaGetDeviceCount(&available));
    int device_count = std::min({requested_devices, available, static_cast<int>(initial_groups)});
    if (device_count < 1) throw std::runtime_error("no usable GPU devices");
    u64 maximum_digits = static_cast<u64>(std::floor(end * std::log10(2.0L))) + 2;
    u64 maximum_groups = (maximum_digits / 9 + 2 * GPU_GROUP + GPU_GROUP - 1) / GPU_GROUP;
    u64 capacity_groups = maximum_groups / device_count + 1 + REBALANCE_INTERVAL;
    std::vector<DeviceState> states(device_count);
    for (int d = 0; d < device_count; ++d) {
        states[d].id = d;
        allocate_device(states[d], capacity_groups * GPU_GROUP);
    }
    upload_balanced(states, host_digits, used, threads);
    if (gpu_backtrack(states, exponent, threads, path)) return;
    std::cerr << "gpus=" << device_count << " capacity_limbs_per_gpu=" << capacity_groups * GPU_GROUP
              << " rebalance_interval=" << REBALANCE_INTERVAL << " threads=" << threads << "\n";
    auto start = Clock::now();
    auto last_report = start;
    u64 iterations = 0, backtracks = 0;
    while (exponent < end) {
        u64 required = (used + 2 + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
        u64 padded = 0;
        for (const DeviceState &state : states) padded += state.padded;
        if (required > padded) {
            CUDA_CHECK(cudaSetDevice(states.back().id));
            CUDA_CHECK(cudaMemset(states.back().digits + states.back().padded, 0,
                                  GPU_GROUP * sizeof(u32)));
            states.back().padded += GPU_GROUP;
            padded += GPU_GROUP;
        }
        ComposeCarry compose;
        compose.multiplier = GPU_MULTIPLIER;
        for (DeviceState &state : states) {
            u64 chunks = state.padded / GPU_CHUNK;
            u32 blocks = static_cast<u32>((chunks + 255) / 256);
            CUDA_CHECK(cudaSetDevice(state.id));
            local_multiply<<<blocks, 256>>>(state.digits, state.padded, state.functions,
                                            GPU_MULTIPLIER);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(state.scan_storage, state.scan_bytes,
                                                       state.functions, state.prefix, compose,
                                                       static_cast<int>(chunks)));
        }
        std::vector<u64> initial_carries(states.size());
        u64 incoming = 0;
        for (u64 d = 0; d < states.size(); ++d) {
            DeviceState &state = states[d];
            initial_carries[d] = incoming;
            CarryFunction total;
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(&total, state.prefix + state.padded / GPU_CHUNK - 1,
                                  sizeof(total), cudaMemcpyDeviceToHost));
            incoming = total.carry + (incoming >= total.threshold);
        }
        std::vector<u32> counts(states.size());
        for (u64 d = 0; d < states.size(); ++d) {
            DeviceState &state = states[d];
            u64 chunks = state.padded / GPU_CHUNK;
            u32 blocks = static_cast<u32>((chunks + 255) / 256);
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemset(state.candidate_count, 0, sizeof(u32)));
#ifdef TWOZEROS_PAIR_FILTER
            pair_mg_correct<<<blocks, 256>>>(state.digits, state.padded, used, state.prefix,
                                             initial_carries[d], state.offset, state.candidates,
                                             state.candidate_count, p.threshold);
            pair_boundary_candidates<<<(state.padded / GPU_CHUNK + 255) / 256, 256>>>(
                state.digits, used, state.offset, state.padded, 9,
                state.candidates, state.candidate_count);
#else
            mg_correct<<<blocks, 256>>>(state.digits, state.padded, state.prefix,
                                        initial_carries[d], state.offset, state.candidates,
                                        state.candidate_count, p.threshold);
#endif
            CUDA_CHECK(cudaGetLastError());
        }
        DeviceState &last = states.back();
        u64 copy_start = (used - 1) / GPU_GROUP * GPU_GROUP;
        u64 local_copy_start = copy_start - last.offset;
        u64 copy_count = padded - copy_start;
        std::array<u32, 2 * GPU_GROUP> top{};
        CUDA_CHECK(cudaSetDevice(last.id));
        CUDA_CHECK(cudaMemcpy(top.data(), last.digits + local_copy_start, copy_count * sizeof(u32),
                              cudaMemcpyDeviceToHost));
        u64 new_used = padded;
        while (new_used > 1 && top[physical_index(new_used - 1 - last.offset) - local_copy_start] == 0)
            --new_used;
        u32 top_digit = top[physical_index(new_used - 1 - last.offset) - local_copy_start];
        u64 decimal_digits = (new_used - 1) * 9 + 1;
        while (top_digit >= 10) {
            ++decimal_digits;
            top_digit /= 10;
        }
        u64 expected_digits = pow2_decimal_digits(exponent + p.stride);
        if (decimal_digits != expected_digits) {
            std::cerr << "digit length mismatch at exponent=" << exponent + p.stride
                      << " expected=" << expected_digits << " actual=" << decimal_digits
                      << " used=" << used << " new_used=" << new_used << " last_offset=" << last.offset
                      << " padded=" << padded << "\n";
            throw std::runtime_error("GPU digit length mismatch");
        }
        for (DeviceState &state : states) {
            CUDA_CHECK(cudaSetDevice(state.id));
            u32 count;
            CUDA_CHECK(cudaMemcpy(&count, state.candidate_count, sizeof(u32), cudaMemcpyDeviceToHost));
            if (count > CANDIDATE_CAPACITY) throw std::runtime_error("GPU candidate buffer overflow");
            counts[&state - states.data()] = count;
        }
        int flagged = 0;
        for (u64 d = 0; d < states.size(); ++d) {
            DeviceState &state = states[d];
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemset(state.filter_flag, 0, sizeof(int)));
            if (counts[d]) {
                mg_filter<<<(counts[d] + 255) / 256, 256>>>(state.digits, new_used, state.offset,
                                                             state.padded, decimal_digits, p.filtered,
                                                             state.candidates, counts[d],
                                                             state.filter_flag);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        for (DeviceState &state : states) {
            int device_flag;
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(&device_flag, state.filter_flag, sizeof(int), cudaMemcpyDeviceToHost));
            flagged |= device_flag;
        }
        used = new_used;
        exponent += p.stride;
        ++iterations;
        bool needs_backtrack = flagged & 1;
        if ((flagged & 2) && !needs_backtrack)
            needs_backtrack = boundary_has_filtered(states, used, exponent, p.filtered);
        if (needs_backtrack) {
            ++backtracks;
            if (gpu_backtrack(states, exponent, threads, path)) return;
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
        if (iterations % REBALANCE_INTERVAL == 0) {
            download_all(states, used, threads, host_digits);
            if (checkpoint_interval && iterations % checkpoint_interval == 0) {
                save(path, host_digits, exponent);
                std::cerr << "checkpoint saved at exponent=" << exponent
                          << " covered_through=" << exponent + p.backward << std::endl;
            }
            upload_balanced(states, host_digits, used, threads);
        }
        if (time_limit > 0 && seconds(start) >= time_limit) break;
    }
    download_all(states, used, threads, host_digits);
    save(path, host_digits, exponent);
    std::cerr << "stopped at exponent=" << exponent << " covered_through=" << exponent + p.backward
              << " after " << iterations << " iterations, " << backtracks << " backtracks and "
              << seconds(start) << " s\n";
    for (DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaFree(state.digits));
        CUDA_CHECK(cudaFree(state.scratch));
#ifdef TWOZEROS_DEVICE_TRANSPOSE
        CUDA_CHECK(cudaFree(state.linear_digits));
#endif
#ifdef TWOZEROS_BATCH_HISTORY
#ifndef TWOZEROS_THIRD_HISTORY
        CUDA_CHECK(cudaFree(state.history_digits));
#endif
        for (int step = 0; step < TWOZEROS_BATCH - 1; ++step)
            CUDA_CHECK(cudaFree(state.history_candidates[step]));
#if TWOZEROS_BATCH > 4
        for (int step = 0; step < TWOZEROS_BATCH - 4; ++step) {
#ifdef TWOZEROS_THIRD_HISTORY
            if (step % 3) continue;
#elif defined(TWOZEROS_ODD_HISTORY)
            if ((step + 3) & 1) continue;
#endif
            CUDA_CHECK(cudaFree(state.extra_history[step]));
        }
#endif
#endif
#ifdef TWOZEROS_WINDOW_FILTER
        CUDA_CHECK(cudaFree(state.candidate_windows));
        CUDA_CHECK(cudaFree(state.overlap_digits));
#endif
#ifdef TWOZEROS_SPARSE_BACKTRACK
        CUDA_CHECK(cudaFree(state.sparse_history));
        CUDA_CHECK(cudaFree(state.sparse_joined));
#endif
        CUDA_CHECK(cudaFree(state.functions));
        CUDA_CHECK(cudaFree(state.prefix));
        CUDA_CHECK(cudaFree(state.candidates));
        CUDA_CHECK(cudaFree(state.division_remainders));
#ifdef TWOZEROS_EARLY_CARRY
        CUDA_CHECK(cudaFree(state.early_carry_safe));
#endif
        CUDA_CHECK(cudaFree(state.candidate_count));
        CUDA_CHECK(cudaFree(state.filter_flag));
#ifdef TWOZEROS_DIRECT_CANDIDATES
        CUDA_CHECK(cudaFree(state.direct_flags));
#endif
        CUDA_CHECK(cudaFree(state.scan_storage));
        CUDA_CHECK(cudaEventDestroy(state.event));
        CUDA_CHECK(cudaStreamDestroy(state.stream));
    }
}

#ifndef TWOZEROS_MGPU_NO_MAIN
int main(int argc, char **argv) {
    try {
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_mgpu scan CHECKPOINT [--end N] [--threads N]"
                      << " [--checkpoint-interval N] [--seconds N] [--devices N]\n";
            return 2;
        }
        std::string path = argv[2];
        u64 end = std::numeric_limits<u64>::max() / 4;
        int threads = std::min(64, omp_get_num_procs()), devices = 8;
        u64 checkpoint_interval = 100000;
        double time_limit = 0;
        for (int i = 3; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("missing option value");
            std::string option = argv[i], value = argv[i + 1];
            if (option == "--end") end = std::stoull(value);
            else if (option == "--threads") threads = std::stoi(value);
            else if (option == "--checkpoint-interval") checkpoint_interval = std::stoull(value);
            else if (option == "--seconds") time_limit = std::stod(value);
            else if (option == "--devices") devices = std::stoi(value);
            else throw std::runtime_error("unknown option " + option);
        }
        multi_scan(path, end, threads, checkpoint_interval, time_limit, devices);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
#endif
