#define TWOZEROS_ASYNC2_NO_MAIN
#include "twozeros_async2.cu"
#include <cuda/atomic>
#include <future>
#include <csignal>
#include "twozeros_decimal.cuh"

static volatile std::sig_atomic_t graph_stop_requested = 0;

static void request_graph_stop(int) {
    graph_stop_requested = 1;
}

template <u64 PRIME>
__device__ u64 modular_pow_device(u64 base, u64 exponent) {
    u64 result = 1;
    base %= PRIME;
    while (exponent) {
        if (exponent & 1) result = result * base % PRIME;
        base = base * base % PRIME;
        exponent >>= 1;
    }
    return result;
}

template <u64 PRIME>
__global__ void modular_reduce_kernel(const u32 *digits, u64 used, u64 offset, u64 padded,
                                      u64 *partial) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= padded / GPU_CHUNK) return;
    u64 index = offset + chunk * GPU_CHUNK;
    u64 weight = modular_pow_device<PRIME>(BASE, index);
    u64 value = 0;
    for (int i = 0; i < GPU_CHUNK; ++i, ++index) {
        if (index < used) {
            u32 digit = digits[physical_index(index - offset)];
            value = (value + static_cast<u64>(digit) * weight) % PRIME;
            weight = weight * BASE % PRIME;
        }
    }
    partial[chunk] = value;
}

template <u64 PRIME>
__global__ void modular_sum_kernel(const u64 *partial, u64 count, u64 *result) {
    __shared__ u64 values[256];
    u64 value = 0;
    for (u64 i = threadIdx.x; i < count; i += blockDim.x)
        value = (value + partial[i]) % PRIME;
    values[threadIdx.x] = value;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset)
            values[threadIdx.x] = (values[threadIdx.x] + values[threadIdx.x + offset]) % PRIME;
        __syncthreads();
    }
    if (threadIdx.x == 0) *result = values[0];
}

static u64 gpu_modular_value(DeviceState &state, u64 used, u64 prime) {
    u64 chunks = state.padded / GPU_CHUNK;
    u32 blocks = static_cast<u32>((chunks + 255) / 256);
    CUDA_CHECK(cudaSetDevice(state.id));
    if (prime == 1000000007ULL)
        modular_reduce_kernel<1000000007ULL><<<blocks, 256>>>(state.digits, used, state.offset,
                                                               state.padded, state.division_remainders);
    else
        modular_reduce_kernel<1000000009ULL><<<blocks, 256>>>(state.digits, used, state.offset,
                                                               state.padded, state.division_remainders);
    CUDA_CHECK(cudaGetLastError());
    if (prime == 1000000007ULL)
        modular_sum_kernel<1000000007ULL><<<1, 256>>>(state.division_remainders, chunks,
                                                       state.division_remainders);
    else
        modular_sum_kernel<1000000009ULL><<<1, 256>>>(state.division_remainders, chunks,
                                                       state.division_remainders);
    CUDA_CHECK(cudaGetLastError());
    u64 result;
    CUDA_CHECK(cudaMemcpy(&result, state.division_remainders, sizeof(result), cudaMemcpyDeviceToHost));
    return result;
}

static void verify_gpu_checkpoint(std::vector<DeviceState> &states, u64 used, u64 exponent) {
    auto started = Clock::now();
    constexpr std::array<u64, 2> primes = {1000000007ULL, 1000000009ULL};
    for (u64 prime : primes) {
        u64 value = 0;
        for (DeviceState &state : states)
            value = (value + gpu_modular_value(state, used, prime)) % prime;
        if (value != modular_power(exponent, prime)) {
            std::cerr << "prime=" << prime << " gpu_value=" << value
                      << " expected=" << modular_power(exponent, prime) << "\n";
            throw std::runtime_error("GPU checkpoint modular verification failed");
        }
    }
    std::cerr << "GPU modular verification seconds=" << seconds(started) << "\n";
}

struct GraphParams {
    u64 padded;
    u64 offset;
    u64 used_bound;
    u64 decimal_digits;
    u64 local_start;
    u64 generation;
    u64 multiplier;
    const u32 *history;
    const u64 *decimal_lengths;
    u64 history_used;
    u64 history_padded;
    int history_stride;
    int history_shift;
    const u32 *left_boundary;
    const u32 *right_boundary;
    int filter_needed;
    int history_advance;
};

#ifndef FUSED_THREADS
#define FUSED_THREADS 512
#endif
#ifdef TWOZEROS_SKIP_STEP_SYNC
#define TWOZEROS_CARRY_BUFFERS 2
#else
#define TWOZEROS_CARRY_BUFFERS 1
#endif
static constexpr size_t FUSED_SHARED = GPU_CHUNK * FUSED_THREADS * sizeof(u32) +
                                       TWOZEROS_CARRY_BUFFERS * FUSED_THREADS * sizeof(u64) + 3 * sizeof(u64);
static_assert(GPU_CHUNK >= GPU_CARRY_DIGITS && GPU_MULTIPLIER < GPU_CARRY_RADIX,
              "direct carry requires a bounded incoming remainder");

struct CarryPeers {
    const u64 *carry[8];
    u64 *status[8];
#ifdef TWOZEROS_EARLY_CARRY
    const u32 *early_safe[8];
#endif
};

__device__ void wait_local(const u64 *address, u64 generation) {
    cuda::atomic_ref<u64, cuda::thread_scope_device> ready(*const_cast<u64 *>(address));
    while (ready.load(cuda::memory_order_acquire) != generation) {}
}

__device__ void wait_peer(const u64 *address, u64 generation) {
    cuda::atomic_ref<u64, cuda::thread_scope_system> ready(*const_cast<u64 *>(address));
    while (ready.load(cuda::memory_order_acquire) != generation) {}
}

#if defined(TWOZEROS_SPARSE_CANDIDATES) || TWOZEROS_STRIDE == 56
#define TWOZEROS_FILTERED_CANDIDATES
#endif
#if defined(TWOZEROS_GRAPH_PREFILTER) || defined(TWOZEROS_FILTERED_CANDIDATES)
#define TWOZEROS_FILTER_PREDICATE
#endif

#ifdef TWOZEROS_FILTER_PREDICATE
#if defined(TWOZEROS_SPARSE_CANDIDATES) || defined(TWOZEROS_GRAPH_PREFILTER)
static_assert(TWOZEROS_STRIDE == 42, "sparse candidates require the 42-step parameters");
#endif
#if defined(TWOZEROS_GRAPH_PREFILTER) && !defined(TWOZEROS_GROUP_FILTER)
#error "graph prefilter requires the grouped filter"
#endif
__device__ bool filtered_candidate(u32 digit, u32 next) {
#if defined(TWOZEROS_SPARSE_CANDIDATES) || defined(TWOZEROS_GRAPH_PREFILTER)
    if (!digit) return true;
    if (digit >= 100000 || next % 10000) return false;
    if (digit < 10) return true;
    if (digit < 100) return next % 100000 == 0;
    if (digit < 1000) return next % 1000000 == 0;
    if (digit < 10000) return next % 10000000 == 0;
    return next % 100000000 == 0;
#else
    if (!digit) return true;
#if defined(TWOZEROS_FILTER_BITPREFILTER) && TWOZEROS_STRIDE == 48
    if (digit >= 1000000 && (next & 127)) return false;
#endif
    if (digit >= 100000000 || next % 10) return false;
    if (digit < 10) return true;
    if (digit < 100) return next % 100 == 0;
    if (digit < 1000) return next % 1000 == 0;
    if (digit < 10000) return next % 10000 == 0;
    if (digit < 100000) return next % 100000 == 0;
    if (digit < 1000000) return next % 1000000 == 0;
    if (digit < 10000000) return next % 10000000 == 0;
    return next % 100000000 == 0;
#endif
}
#endif

__global__ void graph_fused(u32 *digits, u64 *carries, u64 *status, u64 *work,
                            CarryPeers peers, const GraphParams *params, int device,
                            u32 threshold, u64 *candidates, u32 *candidate_count) {
    extern __shared__ u32 raw[];
    u64 *local_carry = reinterpret_cast<u64 *>(raw + GPU_CHUNK * FUSED_THREADS);
    u64 *initial = local_carry + FUSED_THREADS;
    u64 *block_id = initial + 1;
    int lane = threadIdx.x;
    u64 pairs = params[device].padded / GPU_CHUNK;
    u64 block_count = (pairs + FUSED_THREADS - 1) / FUSED_THREADS;
    u64 generation = params[device].generation;
    u64 multiplier = params[device].multiplier;
    while (true) {
        if (lane == 0) *block_id = atomicAdd(reinterpret_cast<unsigned long long *>(work), 1ULL);
        __syncthreads();
        u64 block = *block_id;
        if (block >= block_count) break;
        u64 pair = block * FUSED_THREADS + lane;
        u64 local = 0;
        u64 index = 0;
        if (pair < pairs) {
            u64 group = pair / GPU_CHUNK;
            u64 chunk_lane = pair % GPU_CHUNK;
            index = group * GPU_GROUP + chunk_lane;
#pragma unroll
            for (int i = 0; i < GPU_CHUNK; ++i) {
                u32 digit;
                u64 position = index + i * GPU_CHUNK;
                if (multiplier == GPU_MULTIPLIER)
                    multiply_digit(digits[position], GPU_MULTIPLIER, local, local, digit);
                else
                    multiply_digit(digits[position], multiplier, local, local, digit);
                raw[i * FUSED_THREADS + lane] = digit;
            }
        }
        local_carry[lane] = local;
        u64 last_pair = min((block + 1) * FUSED_THREADS, pairs) - 1;
        if (pair == last_pair) {
            carries[pair] = local;
            if (block + 1 == block_count) {
                __threadfence_system();
                cuda::atomic_ref<u64, cuda::thread_scope_system> ready(status[block]);
                ready.store(generation, cuda::memory_order_release);
            } else {
                cuda::atomic_ref<u64, cuda::thread_scope_device> ready(status[block]);
                ready.store(generation, cuda::memory_order_release);
            }
        }
        if (lane == 0) {
            if (block) {
                wait_local(status + block - 1, generation);
                *initial = carries[block * FUSED_THREADS - 1];
            } else if (device) {
                int previous = device - 1;
                u64 previous_pairs = params[previous].padded / GPU_CHUNK;
                u64 previous_blocks = (previous_pairs + FUSED_THREADS - 1) / FUSED_THREADS;
                wait_peer(peers.status[previous] + previous_blocks - 1, generation);
                *initial = peers.carry[previous][previous_pairs - 1];
            } else {
                *initial = 0;
            }
        }
        __syncthreads();
        if (pair < pairs) {
            u64 incoming = lane ? local_carry[lane - 1] : *initial;
            u64 position = params[device].offset + pair * GPU_CHUNK;
#ifdef TWOZEROS_FILTERED_CANDIDATES
            u32 previous_digit = 0;
#endif
#pragma unroll
            for (int i = 0; i < GPU_CHUNK; ++i) {
                u64 global_index = index + i * GPU_CHUNK;
                u32 digit = raw[i * FUSED_THREADS + lane];
                if (incoming) {
                    u64 sum = static_cast<u64>(digit) + incoming;
                    digit = sum % BASE;
                    incoming = sum / BASE;
                }
                digits[global_index] = digit;
#ifdef TWOZEROS_FILTERED_CANDIDATES
                raw[i * FUSED_THREADS + lane] = digit;
                if (i && filtered_candidate(previous_digit, digit)) {
                    u32 slot = atomicAdd(candidate_count, 1);
                    if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i - 1;
                }
                previous_digit = digit;
#else
                if (digit < threshold) {
                    u32 slot = atomicAdd(candidate_count, 1);
                    if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
                }
#endif
            }
#ifdef TWOZEROS_FILTERED_CANDIDATES
            __syncwarp();
            bool candidate = (lane & 31) != 31
                ? filtered_candidate(previous_digit, raw[lane + 1]) : previous_digit < threshold;
            if (candidate) {
                u32 slot = atomicAdd(candidate_count, 1);
                if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + GPU_CHUNK - 1;
            }
#endif
        }
        __syncthreads();
    }
}

#ifdef TWOZEROS_GROUP_FILTER
__device__ bool group_filter_hit(const u32 *digits, u64 used, u64 offset,
                                 u64 index, u64 decimal_digits, int needed, bool linear = false) {
    u64 center = index * 9;
    u64 begin = center > static_cast<u64>(needed + 9) ? center - needed - 9 : 0;
    u64 end = center + 18 + needed;
    int run = 0;
    u64 run_start = 0;
    for (u64 limb = begin / 9; limb * 9 <= end; ++limb) {
        u32 value = limb < used
            ? (linear ? digits[limb - offset] : digits[physical_index(limb - offset)]) : 0;
#pragma unroll
        for (int part = 0; part < 3; ++part) {
            u64 position = limb * 9 + part * 3;
            if (position < begin) continue;
            if (position > end) break;
            u64 remaining = end - position + 1;
            int count = remaining < 3 ? remaining : 3;
            u32 group = part == 0 ? value % 1000 :
                        part == 1 ? value / 1000 % 1000 : value / 1000000;
            if (!group) {
                if (run == 0) run_start = position;
                run += count;
                if (run >= needed && run_start < decimal_digits) return true;
                continue;
            }
#ifdef TWOZEROS_LEAN_FILTER
            if (run == 0) continue;
#endif
#ifdef TWOZEROS_GROUP_ARITH
            int low = (group % 10 == 0) + (group % 100 == 0);
#else
            int low = 0;
            u32 rest = group;
            while (low < count && rest % 10 == 0) {
                ++low;
                rest /= 10;
            }
#endif
            if (run + low) {
                if (run == 0) run_start = position;
                run += low;
                if (run >= needed && run_start < decimal_digits) return true;
            }
            if (low < count) run = 0;
            if (count == 3) {
#ifdef TWOZEROS_GROUP_ARITH
                int high = (group < 100) + (group < 10);
#else
                int high = group < 100 ? (group < 10 ? 2 : 1) : 0;
#endif
                if (high) {
                    run = high;
                    run_start = position + 3 - high;
                } else {
                    run = 0;
                }
            } else {
                run = 0;
            }
        }
    }
    return run >= needed && run_start < decimal_digits;
}
#endif

#ifdef TWOZEROS_DIRECT_PEER_WINDOW
__device__ int direct_peer_hit(const u32 *digits, const GraphParams *params,
                               int device, bool right, u64 index) {
    u64 used = params[device].used_bound;
    u64 offset = params[device].offset;
    u64 padded = params[device].padded;
    const GraphParams &peer = params[device + (right ? 1 : -1)];
    u64 split = right ? offset + padded : offset;
    u64 peer_offset = right ? split : offset - peer.padded;
    u64 start = index > 4 ? index - 4 : 0;
    if (start < 8) return 2;
    u64 window_offset = start - 8;
    u32 joined[21];
#pragma unroll
    for (int i = 0; i < 21; ++i) {
        u64 position = window_offset + i;
        if (position >= used) {
            joined[i] = 0;
            continue;
        }
        bool from_peer = right ? position >= split : position < split;
        const u32 *source = from_peer ? peer.history : digits;
        u64 source_offset = from_peer ? peer_offset : offset;
        joined[i] = source[physical_index(position - source_offset)];
    }
    return shifted_hit(joined, used, window_offset, 21, index,
                       params[device].history_stride, params[device].history_shift,
                       params[device].decimal_lengths, TWOZEROS_TARGET, true);
}
#endif

#ifdef TWOZEROS_MERGED_FILTERS
__device__ __forceinline__ void graph_filter_impl(const u32 *digits, const u64 *candidates,
#else
__global__ void graph_filter(const u32 *digits, const u64 *candidates,
#endif
                             const u32 *candidate_count, int *flag, int needed,
                             const GraphParams *params, int device) {
    u64 used = params[device].used_bound;
    u64 offset = params[device].offset;
    u64 padded = params[device].padded;
    u64 decimal_digits = params[device].decimal_digits;
    u32 first = blockIdx.x * blockDim.x + threadIdx.x;
    u32 count = *candidate_count;
    if (count > CANDIDATE_CAPACITY) {
        if (first == 0) atomicOr(flag, 4);
        return;
    }
    u32 stride = blockDim.x * gridDim.x;
    for (u32 slot = first; slot < count && !(*flag & 1); slot += stride) {
        u64 index = candidates[slot];
#ifdef TWOZEROS_TRACE_CANDIDATES
        if (index < used)
            std::printf("candidate generation=%llu device=%d index=%llu\n",
                        static_cast<unsigned long long>(params[device].generation), device,
                        static_cast<unsigned long long>(index));
#endif
#ifdef TWOZEROS_DEBUG_FILTER
        if (index < offset || index >= offset + padded)
            std::printf("range_detail device=%d slot=%u index=%llu offset=%llu padded=%llu used=%llu\n",
                        device, slot, static_cast<unsigned long long>(index),
                        static_cast<unsigned long long>(offset), static_cast<unsigned long long>(padded),
                        static_cast<unsigned long long>(used));
#endif
        if (index >= used) continue;
        bool near_left_boundary = offset && index < offset + (params[device].history_advance ? 8 : 4);
        bool near_right_boundary = offset + padded < used && index + 4 >= offset + padded;
        if (near_left_boundary || near_right_boundary) {
#if (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)) && defined(TWOZEROS_DEBUG_FILTER)
            std::printf("odd_boundary device=%d index=%llu left=%d right=%d lp=%p rp=%p history=%p shift=%d\n",
                        device, static_cast<unsigned long long>(index), near_left_boundary,
                        near_right_boundary, params[device].left_boundary, params[device].right_boundary,
                        params[device].history, params[device].history_shift);
#endif
#ifdef TWOZEROS_PEER_BOUNDARY
            const u32 *joined = near_left_boundary ? params[device].left_boundary
                                                    : params[device].right_boundary;
            if (joined) {
                u64 joined_offset = (near_left_boundary ? offset : offset + padded) - GPU_GROUP;
                int result = 2;
                bool direct = false;
#ifdef TWOZEROS_DIRECT_PEER_WINDOW
                if (params[device].history) {
                    int peer = device + (near_right_boundary ? 1 : -1);
                    if (params[peer].history) {
                        result = direct_peer_hit(digits, params, device, near_right_boundary, index);
                        direct = true;
                    }
                }
#endif
                if (!direct) {
                    if (params[device].history) {
                        result = shifted_hit(joined, used, joined_offset, 2 * GPU_GROUP, index,
                                             params[device].history_stride, params[device].history_shift,
                                             params[device].decimal_lengths, TWOZEROS_TARGET);
                    } else {
                        result = shifted_hit(joined, used, joined_offset, 2 * GPU_GROUP, index,
                                             1, 0, &params[device].decimal_digits, TWOZEROS_TARGET);
                    }
                }
        #ifdef TWOZEROS_DEBUG_FILTER
        if (result) std::printf("filter_detail device=%d index=%llu result=%d\n", device,
                                static_cast<unsigned long long>(index), result);
#endif
        if (result == 2) result = 1;
                if (result) {
                    atomicOr(flag, result);
                    if (result & 1) return;
                }
            } else {
#if (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)) && defined(TWOZEROS_DEBUG_FILTER)
                std::printf("odd_null_boundary device=%d index=%llu offset=%llu padded=%llu used=%llu history_used=%llu left=%d right=%d\n",
                            device, static_cast<unsigned long long>(index),
                            static_cast<unsigned long long>(offset), static_cast<unsigned long long>(padded),
                            static_cast<unsigned long long>(used), static_cast<unsigned long long>(params[device].history_used),
                            near_left_boundary, near_right_boundary);
#endif
                atomicOr(flag, 2);
            }
#else
            atomicOr(flag, 2);
#endif
            continue;
        }
#ifdef TWOZEROS_GROUP_FILTER
        const u32 *filter_digits = digits;
        u64 filter_offset = offset;
        bool filter_linear = false;
#if defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)
        u32 shifted[9]{};
        if (params[device].history_advance) {
            u64 start = index > 4 ? index - 4 : 0;
            if (!shifted_window(params[device].history, params[device].history_used,
                                offset, params[device].history_padded + 4, start,
                                params[device].history_advance, shifted)) {
#ifdef TWOZEROS_DEBUG_FILTER
                std::printf("advance_window_failed device=%d index=%llu start=%llu shift=%d offset=%llu padded=%llu used=%llu\n",
                            device, static_cast<unsigned long long>(index),
                            static_cast<unsigned long long>(start), params[device].history_advance,
                            static_cast<unsigned long long>(offset),
                            static_cast<unsigned long long>(params[device].history_padded + 4),
                            static_cast<unsigned long long>(params[device].history_used));
#endif
                atomicOr(flag, 2);
                continue;
            }
            filter_digits = shifted;
            filter_offset = start;
            filter_linear = true;
        }
#endif
#ifdef TWOZEROS_GRAPH_PREFILTER
        u32 candidate_digit = filter_linear ? filter_digits[index - filter_offset]
            : filter_digits[physical_index(index - filter_offset)];
        bool prefiltered = !candidate_digit || index + 1 >= used ||
            filtered_candidate(candidate_digit, filter_linear ? filter_digits[index + 1 - filter_offset]
                : filter_digits[physical_index(index - filter_offset + 1)]);
#ifdef TWOZEROS_TRACE_CANDIDATE_INDEX
        if (index == TWOZEROS_TRACE_CANDIDATE_INDEX)
            std::printf("trace_candidate generation=%llu device=%d count=%u needed=%d digit=%u next=%u prefiltered=%d local=%d history=%p shift=%d\n",
                        static_cast<unsigned long long>(params[device].generation), device, count, needed,
                        candidate_digit, filter_linear ? filter_digits[index + 1 - filter_offset]
                            : filter_digits[physical_index(index - filter_offset + 1)], prefiltered,
                        group_filter_hit(filter_digits, used, filter_offset, index, decimal_digits, needed,
                                         filter_linear),
                        params[device].history, params[device].history_shift);
#endif
        if (!prefiltered) continue;
#ifdef TWOZEROS_TRACE_FILTERED
        std::printf("filtered generation=%llu device=%d index=%llu\n",
                    static_cast<unsigned long long>(params[device].generation), device,
                    static_cast<unsigned long long>(index));
#endif
#ifdef TWOZEROS_EXACT_LOCAL_FILTER
        bool filtered = !params[device].history
            ? group_filter_hit(filter_digits, used, filter_offset, index, decimal_digits, needed, filter_linear)
            : (candidate_digit && index + 1 < used) ||
              group_filter_hit(filter_digits, used, filter_offset, index, decimal_digits, needed, filter_linear);
#else
        bool filtered = (candidate_digit && index + 1 < used) ||
            group_filter_hit(filter_digits, used, filter_offset, index, decimal_digits, needed, filter_linear);
#endif
#else
        bool filtered = group_filter_hit(filter_digits, used, filter_offset, index, decimal_digits, needed,
                                         filter_linear);
#endif
#else
        u64 center = index * 9;
        u64 begin = center > static_cast<u64>(needed + 9) ? center - needed - 9 : 0;
        u64 end = center + 18 + needed;
        int run = 0;
        u64 run_start = 0;
        bool filtered = false;
        for (u64 position = begin; position <= end; ++position) {
            if (mg_decimal_digit(digits, used, offset, position) == 0) {
                if (run == 0) run_start = position;
                ++run;
            } else {
                if (run >= needed && run_start < decimal_digits) {
                    filtered = true;
                    break;
                }
                run = 0;
            }
        }
        if (run >= needed && run_start < decimal_digits) filtered = true;
#endif
        if (!filtered) continue;
        if (!params[device].history) {
            atomicOr(flag, 1);
            return;
        }
        int result = shifted_hit(params[device].history, params[device].history_used,
                                 offset, params[device].history_padded +
                                     (params[device].history_advance ? 4 : 0), index,
                                 params[device].history_stride, params[device].history_shift,
                                 params[device].decimal_lengths, TWOZEROS_TARGET);
#ifdef TWOZEROS_DEBUG_FILTER
        if (result) std::printf("filter_detail device=%d index=%llu result=%d\n", device,
                                static_cast<unsigned long long>(index), result);
#endif
        if (result == 2) result = 1;
        if (result) {
            atomicOr(flag, result);
            if (result & 1) return;
        }
    }
}

#ifdef TWOZEROS_MERGED_FILTERS
__global__ void graph_filter(const u32 *digits, const u64 *candidates,
                             const u32 *candidate_count, int *flag, int needed,
                             const GraphParams *params, int device) {
    graph_filter_impl(digits, candidates, candidate_count, flag, needed, params, device);
}
#endif

#ifdef TWOZEROS_FILTERED_CANDIDATES
__global__ void collect_filtered_candidates(const u32 *digits, u64 used, u64 offset, u64 padded,
                                            u32 threshold, u64 *candidates, u32 *candidate_count) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= padded / GPU_CHUNK) return;
    for (int i = 0; i < GPU_CHUNK; ++i) {
        u64 index = offset + chunk * GPU_CHUNK + i;
        if (index >= used) continue;
        u32 digit = digits[physical_index(index - offset)];
        bool candidate = index + 1 >= used || index + 1 == offset + padded ? digit < threshold
            : filtered_candidate(digit, digits[physical_index(index - offset + 1)]);
        if (candidate) {
            u32 slot = atomicAdd(candidate_count, 1);
            if (slot < CANDIDATE_CAPACITY) candidates[slot] = index;
        }
    }
}
#endif

__global__ void graph_top(const u32 *digits, TopResult *result, const GraphParams *params,
                          int device) {
    if (threadIdx.x) return;
    u64 used = params[device].used_bound;
    u64 offset = params[device].offset;
    u64 padded = params[device].padded;
    bool valid = used > offset && used <= offset + padded;
    u32 top = 0;
    u64 overflow = 0;
#if defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)
    if (valid && params[device].history_advance) {
        u32 window[9]{};
        u64 start = used > 4 ? used - 4 : 0;
        if (!shifted_window(params[device].history, params[device].history_used,
                            offset, padded + 5, start, params[device].history_advance, window)) {
            valid = false;
        } else {
            top = window[used - 1 - start];
            overflow = used < offset + padded ? window[used - start] : 0;
        }
    } else if (valid) {
        top = digits[physical_index(used - 1 - offset)];
        overflow = valid && used < offset + padded ? digits[physical_index(used - offset)] : 0;
    }
#else
    if (valid) {
        top = digits[physical_index(used - 1 - offset)];
        overflow = valid && used < offset + padded ? digits[physical_index(used - offset)] : 0;
    }
#endif
    u64 decimal_digits = (used - 1) * 9 + 1;
    u32 leading = top;
    while (leading >= 10) {
        ++decimal_digits;
        leading /= 10;
    }
    result->used = used;
    result->decimal_digits = decimal_digits;
    result->expected = params[device].decimal_digits;
    result->top = top;
    result->overflow = overflow;
    result->error = !valid || !top || overflow || decimal_digits != params[device].decimal_digits;
}

#ifndef TWOZEROS_BATCH
#define TWOZEROS_BATCH 4
#endif
static constexpr int BATCH = TWOZEROS_BATCH;

struct GraphCapture {
    std::vector<DeviceState> &states;
    const CarryPeers &peers;
    const std::vector<GraphParams *> &device_params;
    GraphParams *host_params;
    int *pinned_flags;
    TopResult *pinned_result;
    const std::vector<TopResult *> &device_results;
    const std::vector<cudaEvent_t> &finish;
    const std::vector<u64 *> &incoming;
    cudaEvent_t fork = nullptr;
};

__global__ void reset_fused(u32 *candidate_count, int *flag, u64 *work) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *candidate_count = 0;
        *flag = 0;
        *work = 0;
    }
}

static cudaGraph_t capture_graph(GraphCapture capture, int steps = BATCH, int needed = -1) {
    Parameters p = gpu_parameters();
    if (needed < 0) needed = p.filtered;
    auto &states = capture.states;
    int device_count = states.size();
    for (const DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaFuncSetAttribute(graph_fused, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        FUSED_SHARED));
    }
    CUDA_CHECK(cudaSetDevice(0));
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, graph_fused,
                                                              FUSED_THREADS, FUSED_SHARED));
    cudaDeviceProp properties;
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    u64 grid_limit = per_sm * properties.multiProcessorCount;
    CUDA_CHECK(cudaGetLastError());
    static cudaEvent_t fork = nullptr;
    if (!fork) CUDA_CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamBeginCapture(states[0].stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaEventRecord(fork, states[0].stream));
    for (int d = 1; d < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaStreamWaitEvent(states[d].stream, fork, 0));
    }
    CUDA_CHECK(cudaGetLastError());
    for (int step = 0; step < steps; ++step) {
        for (DeviceState &state : states) {
            int d = &state - states.data();
            u64 tiles = (state.padded / GPU_CHUNK+ FUSED_THREADS - 1) / FUSED_THREADS;
            u32 blocks = static_cast<u32>(std::min(tiles, grid_limit));
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMemcpyAsync(capture.device_params[d] + step * 8,
                                       capture.host_params + step * 8,
                                       8 * sizeof(GraphParams), cudaMemcpyHostToDevice, state.stream));
            reset_fused<<<1, 32, 0, state.stream>>>(state.candidate_count, state.filter_flag,
                                                     reinterpret_cast<u64 *>(state.functions));
            graph_fused<<<blocks, FUSED_THREADS, FUSED_SHARED, state.stream>>>(
                state.digits, state.division_remainders, capture.peers.status[d],
                reinterpret_cast<u64 *>(state.functions), capture.peers,
                capture.device_params[d] + step * 8, d, p.threshold,
                state.candidates, state.candidate_count);
            CUDA_CHECK(cudaGetLastError());
        }
        for (DeviceState &state : states) {
            int d = &state - states.data();
            CUDA_CHECK(cudaSetDevice(d));
            if (d == device_count - 1) {
                graph_top<<<1, 256, 0, state.stream>>>(state.digits, capture.device_results[d],
                                                        capture.device_params[d] + step * 8, d);
                CUDA_CHECK(cudaMemcpyAsync(capture.pinned_result + step, capture.device_results[d],
                                           sizeof(TopResult), cudaMemcpyDeviceToHost, state.stream));
            }
            graph_filter<<<32, 256, 0, state.stream>>>(state.digits, state.candidates,
                                                          state.candidate_count, state.filter_flag,
                                                          needed,
                                                          capture.device_params[d] + step * 8, d);
            CUDA_CHECK(cudaMemcpyAsync(capture.pinned_flags + step * device_count + d,
                                       state.filter_flag, sizeof(int), cudaMemcpyDeviceToHost,
                                       state.stream));
        }
        if (step + 1 < steps) {
            for (DeviceState &state : states) {
                CUDA_CHECK(cudaSetDevice(state.id));
                CUDA_CHECK(cudaEventRecord(state.event, state.stream));
            }
            for (DeviceState &state : states) {
                CUDA_CHECK(cudaSetDevice(state.id));
                for (DeviceState &other : states) {
                    if (other.id != state.id)
                        CUDA_CHECK(cudaStreamWaitEvent(state.stream, other.event, 0));
                }
            }
        }
    }
    for (DeviceState &state : states) {
        int d = &state - states.data();
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaEventRecord(capture.finish[d], state.stream));
    }
    CUDA_CHECK(cudaSetDevice(0));
    for (int d = 1; d < device_count; ++d)
        CUDA_CHECK(cudaStreamWaitEvent(states[0].stream, capture.finish[d], 0));
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(states[0].stream, &graph));
    return graph;
}

static cudaGraph_t (*graph_capture_override)(GraphCapture, int, int) = nullptr;

static cudaGraph_t capture_selected(GraphCapture capture, int steps = BATCH, int needed = -1) {
    return graph_capture_override ? graph_capture_override(capture, steps, needed)
                                  : capture_graph(capture, steps, needed);
}

static void update_graph(cudaGraphExec_t &exec, GraphCapture capture, bool &ready) {
    cudaGraph_t graph = capture_selected(capture);
    if (!ready) {
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        ready = true;
    } else {
        cudaGraphExecUpdateResult result;
        cudaGraphNode_t error_node = nullptr;
        cudaError_t status = cudaGraphExecUpdate(exec, graph, &error_node, &result);
        if (status != cudaSuccess) {
            cudaGetLastError();
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        }
    }
    CUDA_CHECK(cudaGraphDestroy(graph));
}

struct FusedStepAccelerator {
    std::vector<u64 *> incoming;
    std::vector<u64 *> status;
    std::vector<TopResult *> device_results;
    std::vector<GraphParams *> device_params;
    std::vector<cudaEvent_t> finish;
    CarryPeers peers{};
    GraphParams *host_params = nullptr;
    int *pinned_flags = nullptr;
    TopResult *pinned_result = nullptr;
    cudaEvent_t done = nullptr;
    cudaGraphExec_t exec = nullptr;
    u64 generation = 0;

    void initialize(std::vector<DeviceState> &states) {
        int count = states.size();
        incoming.resize(count);
        status.resize(count);
        device_results.resize(count);
        device_params.resize(count);
        finish.resize(count);
        CUDA_CHECK(cudaHostAlloc(&host_params, 8 * sizeof(GraphParams), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&pinned_flags, count * sizeof(int), cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&pinned_result, sizeof(TopResult), cudaHostAllocPortable));
        for (int d = 0; d < count; ++d) {
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaMalloc(&incoming[d], sizeof(u64)));
    #ifdef TWOZEROS_BATCH_RESULTS
        CUDA_CHECK(cudaMalloc(&device_results[d], BATCH * sizeof(TopResult)));
#else
        CUDA_CHECK(cudaMalloc(&device_results[d], sizeof(TopResult)));
#endif
            CUDA_CHECK(cudaMalloc(&device_params[d], 8 * sizeof(GraphParams)));
            u64 bytes = ((states[d].capacity / GPU_CHUNK + FUSED_THREADS - 1) /
                         FUSED_THREADS + 1) * sizeof(u64);
            CUDA_CHECK(cudaMalloc(&status[d], bytes));
            CUDA_CHECK(cudaMemset(status[d], 0, bytes));
            CUDA_CHECK(cudaEventCreateWithFlags(&finish[d], cudaEventDisableTiming));
            peers.carry[d] = states[d].division_remainders;
            peers.status[d] = status[d];
        }
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        GraphCapture capture{states, peers, device_params, host_params, pinned_flags,
                             pinned_result, device_results, finish, incoming};
        cudaGraph_t graph = capture_selected(capture, 1, gpu_parameters().target);
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    int multiply(std::vector<DeviceState> &states, u64 exponent, u64 &used,
                 u64 decimal_digits) {
        if (!exec) initialize(states);
        u64 current = ++generation;
        for (int d = 0; d < static_cast<int>(states.size()); ++d) {
            host_params[d].padded = states[d].padded;
            host_params[d].offset = states[d].offset;
            host_params[d].used_bound = (decimal_digits + 8) / 9;
            host_params[d].decimal_digits = decimal_digits;
            host_params[d].local_start = d + 1 == static_cast<int>(states.size())
                ? (used - 1) / GPU_GROUP * GPU_GROUP - states[d].offset : 0;
            host_params[d].generation = current;
            host_params[d].multiplier = 2;
            host_params[d].history = nullptr;
            host_params[d].decimal_lengths = nullptr;
            host_params[d].history_used = 0;
            host_params[d].history_padded = 0;
            host_params[d].history_stride = 0;
            host_params[d].history_shift = 0;
            host_params[d].history_advance = 0;
            host_params[d].left_boundary = d ? states[d].boundary_digits : nullptr;
            host_params[d].right_boundary = d + 1 == static_cast<int>(states.size())
                ? nullptr : states[d + 1].boundary_digits;
        }
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaGraphLaunch(exec, states[0].stream));
        CUDA_CHECK(cudaEventRecord(done, states[0].stream));
        CUDA_CHECK(cudaEventSynchronize(done));
        if (pinned_result->error) {
            std::cerr << "fused backtrack digit mismatch at exponent=" << exponent
                      << " expected=" << decimal_digits << " actual=" << pinned_result->decimal_digits
                      << "\n";
            throw std::runtime_error("fused backtrack digit mismatch");
        }
        used = pinned_result->used;
        int flagged = 0;
        for (int d = 0; d < static_cast<int>(states.size()); ++d) flagged |= pinned_flags[d];
        if (flagged & 4) {
            for (const DeviceState &state : states) {
                u32 count;
                CUDA_CHECK(cudaSetDevice(state.id));
                CUDA_CHECK(cudaMemcpy(&count, state.candidate_count, sizeof(u32), cudaMemcpyDeviceToHost));
                std::cerr << "fused backtrack candidate overflow: exponent=" << exponent
                          << " device=" << state.id << " count=" << count << " used=" << used
                          << " offset=" << state.offset << " padded=" << state.padded << "\n";
            }
        }
        return flagged;
    }
};

static int fused_backtrack_step(std::vector<DeviceState> &states, u64 exponent,
                                u64 &used, u64 decimal_digits) {
#ifdef TWOZEROS_THREADED_SCANS
    thread_local FusedStepAccelerator accelerator;
#else
    static FusedStepAccelerator accelerator;
#endif
    return accelerator.multiply(states, exponent, used, decimal_digits);
}

static void filter_initial_candidates(std::vector<DeviceState> &states, u64 used) {
#ifdef TWOZEROS_FILTERED_CANDIDATES
    for (DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaMemset(state.candidate_count, 0, sizeof(u32)));
        collect_filtered_candidates<<<(state.padded / GPU_CHUNK + 255) / 256, 256>>>(
            state.digits, used, state.offset, state.padded, gpu_parameters().threshold,
            state.candidates, state.candidate_count);
        CUDA_CHECK(cudaGetLastError());
    }
#else
    (void)states;
    (void)used;
#endif
}

#ifdef TWOZEROS_BATCH_TIMING
static void report_batch_times(std::vector<DeviceState> &states);
#endif

static void graph_scan(const std::string &path, u64 end, int threads, u64 checkpoint_interval,
                       double time_limit, int requested_devices) {
#ifndef TWOZEROS_SCAN_NO_RESET
    graph_stop_requested = 0;
#endif
    if (std::signal(SIGTERM, request_graph_stop) == SIG_ERR ||
        std::signal(SIGINT, request_graph_stop) == SIG_ERR)
        throw std::runtime_error("cannot install checkpoint signal handler");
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
#ifdef TWOZEROS_COMPACT_REBALANCE_CAPACITY
    static_assert(GPU_MULTIPLIER == (1ULL << 38) || GPU_MULTIPLIER == (1ULL << 41) ||
                  GPU_MULTIPLIER == (1ULL << 42) || GPU_MULTIPLIER == (1ULL << 48) ||
                  GPU_MULTIPLIER == (1ULL << 56),
                  "compact capacity bound requires a supported stride");
    constexpr u64 rebalance_capacity = (REBALANCE_INTERVAL + 31) / 32;
    static_assert(rebalance_capacity * GPU_GROUP >= 2 * REBALANCE_INTERVAL,
                  "rebalance capacity must cover two new limbs per iteration");
#else
    constexpr u64 rebalance_capacity = REBALANCE_INTERVAL;
#endif
    u64 capacity_groups = maximum_groups / device_count + 1 + rebalance_capacity;
    std::vector<DeviceState> states(device_count);
    for (int d = 0; d < device_count; ++d) {
        states[d].id = d;
        allocate_device(states[d], capacity_groups * GPU_GROUP);
    }
    std::vector<u64 *> incoming(device_count);
    std::vector<TopResult *> device_results(device_count);
    std::vector<GraphParams *> device_params(device_count);
    std::vector<u64 *> fused_status(device_count);
    std::vector<cudaEvent_t> finish(device_count);
    GraphParams *host_params = nullptr;
    int *pinned_flags = nullptr;
    TopResult *pinned_result = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_params, BATCH * 8 * sizeof(GraphParams), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&pinned_flags, BATCH * device_count * sizeof(int), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&pinned_result, BATCH * sizeof(TopResult), cudaHostAllocPortable));
    for (int d = 0; d < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMalloc(&incoming[d], sizeof(u64)));
#ifdef TWOZEROS_BATCH_RESULTS
        CUDA_CHECK(cudaMalloc(&device_results[d], BATCH * sizeof(TopResult)));
#else
        CUDA_CHECK(cudaMalloc(&device_results[d], sizeof(TopResult)));
#endif
        CUDA_CHECK(cudaMalloc(&device_params[d], BATCH * 8 * sizeof(GraphParams)));
        u64 status_size = ((states[d].capacity / GPU_CHUNK+ FUSED_THREADS - 1) / FUSED_THREADS + 1)
                          * sizeof(u64);
#ifdef TWOZEROS_BATCH_HISTORY
        status_size *= BATCH;
#endif
        CUDA_CHECK(cudaMalloc(&fused_status[d], status_size));
        CUDA_CHECK(cudaMemset(fused_status[d], 0, status_size));
        CUDA_CHECK(cudaEventCreateWithFlags(&finish[d], cudaEventDisableTiming));
        for (int other = 0; other < device_count; ++other) {
            if (d == other) continue;
            int accessible = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&accessible, d, other));
            if (!accessible) throw std::runtime_error("GPU peer access unavailable");
            cudaError_t status = cudaDeviceEnablePeerAccess(other, 0);
            if (status != cudaSuccess && status != cudaErrorPeerAccessAlreadyEnabled)
                CUDA_CHECK(status);
            cudaGetLastError();
        }
    }
#if defined(TWOZEROS_ZERO_COPY_LENGTHS) && !defined(TWOZEROS_BATCH_RESULTS)
#error "zero-copy length tables require the shared last-step table"
#endif
#ifdef TWOZEROS_DIRECT_FILTER
    std::vector<u64 *> history_lengths(device_count, nullptr);
    u64 *host_lengths = nullptr;
#ifdef TWOZEROS_ZERO_COPY_LENGTHS
    CUDA_CHECK(cudaHostAlloc(&host_lengths, BATCH * p.stride * sizeof(u64),
                             cudaHostAllocPortable | cudaHostAllocMapped));
#else
    CUDA_CHECK(cudaHostAlloc(&host_lengths, BATCH * p.stride * sizeof(u64), cudaHostAllocPortable));
#endif
    for (int d = 0; d < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
#ifdef TWOZEROS_ZERO_COPY_LENGTHS
        void *mapped_lengths = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&mapped_lengths,
                                            host_lengths + (BATCH - 1) * p.stride, 0));
        history_lengths[d] = static_cast<u64 *>(mapped_lengths);
#else
        CUDA_CHECK(cudaMalloc(&history_lengths[d], p.stride * sizeof(u64)));
#endif
    }
#endif
    cudaEvent_t done;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    upload_balanced(states, host_digits, used, threads);
    if (gpu_backtrack(states, exponent, threads, path, 0, fused_backtrack_step, filter_initial_candidates)) return;
    CarryPeers peers{};
    for (int d = 0; d < device_count; ++d) {
        peers.carry[d] = states[d].division_remainders;
        peers.status[d] = fused_status[d];
    }
    GraphCapture capture{states, peers, device_params, host_params, pinned_flags,
                         pinned_result, device_results, finish, incoming};
    cudaGraphExec_t exec = nullptr;
    bool ready = false;
    std::cerr << "graph gpus=" << device_count << " threads=" << threads << "\n";
    auto start = Clock::now();
    auto last_report = start;
    u64 iterations = 0, backtracks = 0, graph_updates = 0;
#ifdef TWOZEROS_HOST_TIMING
    double host_graph_seconds = 0, host_between_seconds = 0, host_launch_seconds = 0;
    Clock::time_point host_sync_time;
    bool host_have_sync = false;
    u64 host_batches = 0;
#endif
    std::future<void> save_task;
    while (exponent < end && !graph_stop_requested) {
        u64 last_sample = exponent + BATCH * p.stride;
        u64 final_used = (pow2_decimal_digits(last_sample) + 8) / 9;
        u64 required = (final_used + 2 + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
        u64 padded = 0;
        for (const DeviceState &state : states) padded += state.padded;
        while (required > padded) {
            CUDA_CHECK(cudaSetDevice(states.back().id));
            CUDA_CHECK(cudaMemset(states.back().digits + states.back().padded, 0,
                                  GPU_GROUP * sizeof(u32)));
            states.back().padded += GPU_GROUP;
            padded += GPU_GROUP;
        }
        if (!ready) {
            update_graph(exec, capture, ready);
            ++graph_updates;
        }
        for (int step = 0; step < BATCH; ++step) {
            u64 sample = exponent + (step + 1) * p.stride;
            u64 previous = exponent + step * p.stride;
            u64 used_bound = (pow2_decimal_digits(sample) + 8) / 9;
            u64 previous_used = (pow2_decimal_digits(previous) + 8) / 9;
            u64 decimal_digits = pow2_decimal_digits(sample);
#if defined(TWOZEROS_DIRECT_FILTER) && !defined(TWOZEROS_BATCH_RESULTS)
            u64 first = sample - p.forward;
            for (int k = 0; k < p.stride; ++k)
                host_lengths[step * p.stride + k] = pow2_decimal_digits(first + k);
#elif defined(TWOZEROS_DIRECT_FILTER)
            if (step + 1 == BATCH) {
                u64 first = sample - p.forward;
                for (int k = 0; k < p.stride; ++k)
                    host_lengths[step * p.stride + k] = pow2_decimal_digits(first + k);
            }
#endif
            for (int d = 0; d < device_count; ++d) {
                int index = step * 8 + d;
                host_params[index].padded = states[d].padded;
                host_params[index].offset = states[d].offset;
                host_params[index].used_bound = used_bound;
                host_params[index].decimal_digits = decimal_digits;
                host_params[index].local_start = d == device_count - 1
                    ? (previous_used - 1) / GPU_GROUP * GPU_GROUP - states[d].offset : 0;
                host_params[index].generation = iterations + step + 1;
                host_params[index].multiplier = GPU_MULTIPLIER;
                host_params[index].history = nullptr;
                host_params[index].decimal_lengths = nullptr;
                host_params[index].history_used = 0;
                host_params[index].history_padded = 0;
                host_params[index].history_stride = 0;
                host_params[index].history_shift = 0;
                int history_back = 0;
#ifdef TWOZEROS_THIRD_HISTORY
                history_back = step % 3;
#elif defined(TWOZEROS_ODD_HISTORY)
                history_back = (step & 1) && step + 1 < BATCH;
#endif
                host_params[index].history_advance = history_back * p.stride;
#ifdef TWOZEROS_DIRECT_CANDIDATES
                host_params[index].left_boundary = d
                    ? states[d - 1].boundary_digits + step * 32 : nullptr;
                host_params[index].right_boundary = d == device_count - 1
                    ? nullptr : states[d + 1].boundary_digits + step * 32 + 16;
#elif defined(TWOZEROS_SPARSE_BACKTRACK)
                host_params[index].left_boundary = d
                    ? states[d - 1].sparse_joined + step * 2 * GPU_GROUP : nullptr;
                host_params[index].right_boundary = d == device_count - 1
                    ? nullptr : states[d + 1].sparse_joined + step * 2 * GPU_GROUP;
#else
                host_params[index].left_boundary = d
                    ? states[d].boundary_digits + (step - history_back) * 2 * GPU_GROUP : nullptr;
                host_params[index].right_boundary = d == device_count - 1
                    ? nullptr : states[d + 1].boundary_digits + (step - history_back) * 2 * GPU_GROUP;
#endif
#ifdef TWOZEROS_DIRECT_FILTER
#ifdef TWOZEROS_BATCH_HISTORY
                u32 *histories[BATCH];
                histories[0] = states[d].scratch;
                histories[1] = states[d].linear_digits;
                histories[2] = states[d].history_digits;
#if TWOZEROS_BATCH > 4
                for (int h = 3; h < BATCH - 1; ++h)
                    histories[h] = states[d].extra_history[h - 3];
#endif
                histories[BATCH - 1] = states[d].digits;
                host_params[index].history = histories[step - history_back];
#else
                host_params[index].history = states[d].digits;
#endif
                host_params[index].decimal_lengths = history_lengths[d];
                host_params[index].history_used = history_back
                    ? (pow2_decimal_digits(sample - history_back * p.stride) + 8) / 9
                    : used_bound;
                host_params[index].history_padded = states[d].padded;
                host_params[index].history_stride = p.stride;
                host_params[index].history_shift = -p.forward + history_back * p.stride;
#ifndef TWOZEROS_BATCH_RESULTS
                CUDA_CHECK(cudaMemcpyAsync(history_lengths[d], host_lengths + step * p.stride,
                                           p.stride * sizeof(u64), cudaMemcpyHostToDevice,
                                           states[d].stream));
#endif
#endif
#if defined(TWOZEROS_BATCH_RESULTS) && !defined(TWOZEROS_ZERO_COPY_LENGTHS)
        CUDA_CHECK(cudaMemcpyAsync(history_lengths[d], host_lengths + (BATCH - 1) * p.stride,
                                   p.stride * sizeof(u64), cudaMemcpyHostToDevice, states[d].stream));
#endif
            }
        }
#ifdef TWOZEROS_HOST_TIMING
        auto host_before_launch = Clock::now();
        if (host_have_sync)
            host_between_seconds += std::chrono::duration<double>(host_before_launch - host_sync_time).count();
#endif
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaGraphLaunch(exec, states[0].stream));
#ifdef TWOZEROS_HOST_TIMING
        auto host_after_launch = Clock::now();
        host_launch_seconds += std::chrono::duration<double>(host_after_launch - host_before_launch).count();
        ++host_batches;
#endif
        CUDA_CHECK(cudaEventRecord(done, states[0].stream));
        CUDA_CHECK(cudaEventSynchronize(done));
#ifdef TWOZEROS_HOST_TIMING
        host_sync_time = Clock::now();
        host_graph_seconds += std::chrono::duration<double>(host_sync_time - host_after_launch).count();
        host_have_sync = true;
#endif
#ifdef TWOZEROS_BATCH_TIMING
        report_batch_times(states);
#endif
#ifdef TWOZEROS_TIME_KERNELS
        report_tail_timings(states);
#endif
        for (int step = 0; step < BATCH; ++step) {
            int flagged = 0;
            for (int d = 0; d < device_count; ++d)
#ifdef TWOZEROS_BATCH_FLAGS
                flagged |= pinned_flags[d * BATCH + step];
#else
                flagged |= pinned_flags[step * device_count + d];
#endif
            if (flagged & 4) throw std::runtime_error("GPU candidate buffer overflow");
            if (pinned_result[step].error) {
                std::cerr << "graph digit length mismatch at exponent="
                          << exponent + (step + 1) * p.stride
                          << " actual=" << pinned_result[step].decimal_digits
                          << " expected=" << pinned_result[step].expected
                          << " used=" << pinned_result[step].used
                          << " top=" << pinned_result[step].top
                          << " overflow=" << pinned_result[step].overflow << "\n";
                download_all(states, pinned_result[step].used, threads, host_digits);
                save(path + ".invalid", host_digits, exponent + (step + 1) * p.stride, true);
                try {
                    verify_gpu_checkpoint(states, pinned_result[step].used,
                                          exponent + (step + 1) * p.stride);
                    std::cerr << "GPU state modular verification passed after length error\n";
                } catch (const std::exception &error) {
                    std::cerr << "GPU state modular verification failed after length error: "
                              << error.what() << "\n";
                }
                throw std::runtime_error("graph digit length mismatch");
            }
        }
        used = pinned_result[BATCH - 1].used;
        exponent = last_sample;
        iterations += BATCH;
        for (int step = 0; step < BATCH; ++step) {
            int flagged = 0;
            for (int d = 0; d < device_count; ++d)
#ifdef TWOZEROS_BATCH_FLAGS
                flagged |= pinned_flags[d * BATCH + step];
#else
                flagged |= pinned_flags[step * device_count + d];
#endif
            if (std::getenv("TWOZEROS_TEST_BATCH_BACKTRACK")) {
#ifdef TWOZEROS_TEST_FIRST_BACKTRACK
                flagged = step == 0;
#else
                flagged = 1;
#endif
            }
#ifdef TWOZEROS_DEBUG_FILTER
            if (flagged)
                std::cerr << "filter_debug exponent=" << last_sample << " step=" << step
                          << " flags=" << flagged << "\n";
            if (flagged && std::getenv("TWOZEROS_STOP_ON_FILTER"))
                throw std::runtime_error("stopped after debug filter flag");
#endif
            bool needs_backtrack = flagged & 1;
            if ((flagged & 2) && !needs_backtrack) {
                needs_backtrack = step + 1 == BATCH
                    ? boundary_has_filtered(states, used, last_sample, p.filtered) : true;
            }
            if (needs_backtrack) {
                ++backtracks;
                if (gpu_backtrack(states, last_sample, threads, path,
                                  (BATCH - 1 - step) * p.stride, fused_backtrack_step, filter_initial_candidates)) {
                    if (save_task.valid()) save_task.get();
                    return;
                }
            }
        }
        auto now = Clock::now();
        if (seconds(last_report) >= 60) {
            double elapsed = seconds(start);
            std::cerr << "exponent=" << exponent << " covered_through=" << exponent + p.backward
                      << " digits=" << pinned_result[BATCH - 1].decimal_digits << " iterations=" << iterations
                      << " backtracks=" << backtracks << " graph_updates=" << graph_updates
                      << " iter/s=" << iterations / elapsed
                      << " elapsed_s=" << static_cast<u64>(elapsed) << std::endl;
            last_report = now;
        }
        bool save_checkpoint = checkpoint_interval && iterations % checkpoint_interval == 0;
        bool rebalance = iterations % REBALANCE_INTERVAL == 0;
        if (rebalance || save_checkpoint) {
            if (save_task.valid()) save_task.get();
#ifdef TWOZEROS_GPU_REBALANCE
            if (save_checkpoint) {
#endif
                download_all(states, used, threads, host_digits);
#ifdef TWOZEROS_GPU_REBALANCE
            }
#endif
            if (save_checkpoint) {
                verify_gpu_checkpoint(states, used, exponent);
                u64 saved_exponent = exponent;
                std::vector<u32> *save_digits = &host_digits;
                save_task = std::async(std::launch::async, [&, save_digits, saved_exponent] {
                    auto save_started = Clock::now();
                    save(path, *save_digits, saved_exponent, true);
                    std::string message = "checkpoint saved at exponent=" +
                        std::to_string(saved_exponent) + " covered_through=" +
                        std::to_string(saved_exponent + p.backward) + " save_seconds=" +
                        std::to_string(seconds(save_started));
                    std::cerr << message << std::endl;
                });
            }
            if (rebalance) {
#ifdef TWOZEROS_GPU_REBALANCE
                rebalance_direct(states, used);
#else
                upload_balanced(states, host_digits, used, threads);
#endif
            }
        }
        if (time_limit > 0 && seconds(start) >= time_limit) break;
    }
    if (save_task.valid()) save_task.get();
    double loop_seconds = seconds(start);
    if (!std::getenv("TWOZEROS_BENCHMARK")) {
        download_all(states, used, threads, host_digits);
        verify_gpu_checkpoint(states, used, exponent);
        save(path, host_digits, exponent, true);
    }
    std::cerr << "stopped at exponent=" << exponent << " covered_through=" << exponent + p.backward
              << " after " << iterations << " iterations, " << backtracks << " backtracks, "
              << graph_updates << " graph updates and " << loop_seconds << " search seconds, "
              << seconds(start) << " total seconds\n";
#ifdef TWOZEROS_HOST_TIMING
    std::cerr << "host_timing batches=" << host_batches
              << " graph_wait_seconds=" << host_graph_seconds
              << " between_seconds=" << host_between_seconds
              << " launch_seconds=" << host_launch_seconds
              << " measured_host_fraction="
              << (host_between_seconds + host_launch_seconds) / loop_seconds << "\n";
#endif
}

#include "twozeros_pipeline.cuh"

#ifndef TWOZEROS_ASYNCIO_NO_MAIN
int main(int argc, char **argv) {
    try {
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_graph scan CHECKPOINT [--end N] [--threads N]"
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
#ifdef TWOZEROS_GRAPH_PIPELINE
        if (true)
            graph_scan_pipeline(path, end, threads, checkpoint_interval, time_limit, devices);
        else
#endif
            graph_scan(path, end, threads, checkpoint_interval, time_limit, devices);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
#endif
