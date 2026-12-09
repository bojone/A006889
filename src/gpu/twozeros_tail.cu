#define TWOZEROS_ASYNCIO_NO_MAIN
#ifdef TWOZEROS_TIME_KERNELS
#include <vector>
struct DeviceState;
static void report_tail_timings(std::vector<DeviceState> &states);
#endif
#ifndef TWOZEROS_TAIL_FUSED_NAME
#define TWOZEROS_TAIL_FUSED_NAME graph_fused
#endif
#define graph_fused chained_graph_fused
#include "twozeros_micro.cu"
#undef graph_fused
#define graph_fused TWOZEROS_TAIL_FUSED_NAME

#ifdef TWOZEROS_STREAMING_LOAD
#define TWOZEROS_TAIL_LOAD(pointer) __ldcs(pointer)
#else
#define TWOZEROS_TAIL_LOAD(pointer) (*(pointer))
#endif
#ifdef TWOZEROS_STREAMING_STORE
#define TWOZEROS_TAIL_STORE(pointer, value) __stcs(pointer, value)
#else
#define TWOZEROS_TAIL_STORE(pointer, value) (*(pointer) = (value))
#endif

#ifdef TWOZEROS_TIME_KERNELS
__device__ u64 tail_clock();
__device__ void record_prepare_time(const GraphParams *params, int device, u64 start);
__device__ void record_multiply_time(u64 generation, u64 start);
#endif

#ifdef TWOZEROS_WARP_TAIL
static_assert(GPU_CHUNK == 32 && GPU_CARRY_DIGITS == 2,
              "warp tail preparation requires two-limb carry groups");
static constexpr int TAIL_LANES = GPU_CHUNK / GPU_CARRY_DIGITS;
__global__ void prepare_tails(const u32 *digits, CarryFunction *tails, u64 *status,
                              const GraphParams *params, int device) {
    u64 pairs = params[device].padded / GPU_CHUNK;
    u64 block_count = (pairs + FUSED_THREADS - 1) / FUSED_THREADS;
    u64 block = (static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x) / TAIL_LANES;
    int lane = threadIdx.x % TAIL_LANES;
    bool active = block < block_count;
    u64 pair = active ? min((block + 1) * FUSED_THREADS, pairs) - 1 : 0;
    u64 group = pair / GPU_CHUNK;
    u64 chunk_lane = pair % GPU_CHUNK;
    u64 index = group * GPU_GROUP + chunk_lane + lane * GPU_CARRY_DIGITS * GPU_CHUNK;
    u64 multiplier = params[device].multiplier;
    u64 carry = 0, low = 0;
    if (active) {
#pragma unroll
        for (int i = 0; i < GPU_CARRY_DIGITS; ++i) {
            u32 digit;
            if (multiplier == GPU_MULTIPLIER)
                multiply_digit(TWOZEROS_TAIL_LOAD(digits + index + i * GPU_CHUNK),
                               GPU_MULTIPLIER, carry, carry, digit);
            else
                multiply_digit(TWOZEROS_TAIL_LOAD(digits + index + i * GPU_CHUNK),
                               multiplier, carry, carry, digit);
            if (i == 0) low = digit;
            if (i == 1) low += static_cast<u64>(digit) * BASE;
        }
    }
    u64 threshold = multiplier;
    if (active && low) {
        u64 complement = GPU_CARRY_RADIX - low;
        if (complement < multiplier) threshold = complement;
    }
#pragma unroll
    for (int offset = 1; offset < TAIL_LANES; offset <<= 1) {
        u64 previous_carry = __shfl_up_sync(0xffffffffU, carry, offset);
        u64 previous_threshold = __shfl_up_sync(0xffffffffU, threshold, offset);
        if (lane >= offset) {
            if (threshold <= previous_carry) {
                ++carry;
                threshold = multiplier;
            } else if (threshold > previous_carry + 1 || threshold == multiplier) {
                threshold = multiplier;
            } else {
                threshold = previous_threshold;
            }
        }
    }
    if (active && lane + 1 == TAIL_LANES) {
        tails[block] = {carry, threshold};
        if (block + 1 == block_count) __threadfence_system();
        cuda::atomic_ref<u64, cuda::thread_scope_system> ready(status[block]);
        u64 generation = params[device].generation;
        ready.store(2 * generation + (threshold > 1), cuda::memory_order_release);
    }
}
#else
#ifdef TWOZEROS_WIDE_MULTIPLY
__device__ void multiply_pair(u64 value, u64 carry, u64 &next, u64 &digit) {
    constexpr u64 wide_base = 1000000000000000000ULL;
    u128 product = static_cast<u128>(value) * GPU_MULTIPLIER + carry;
    u64 high = product >> 64;
    u64 low = product;
    double estimate = __ull2double_rn(high) * 18.446744073709551616 +
                      __ull2double_rn(low) * 1e-18;
    u64 quotient = __double2ull_rd(estimate);
    __int128 remainder = static_cast<__int128>(product) -
                         static_cast<__int128>(quotient) * wide_base;
    if (remainder < 0) {
        --quotient;
        remainder += wide_base;
    } else if (remainder >= wide_base) {
        ++quotient;
        remainder -= wide_base;
    }
    next = quotient;
    digit = remainder;
}
#endif

__global__ void prepare_tails(const u32 *digits, CarryFunction *tails, u64 *status,
                              const GraphParams *params, int device) {
#ifdef TWOZEROS_TIME_KERNELS
    u64 timing_start = threadIdx.x == 0 ? tail_clock() : 0;
#endif
    u64 pairs = params[device].padded / GPU_CHUNK;
    u64 block_count = (pairs + FUSED_THREADS - 1) / FUSED_THREADS;
    u64 block = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= block_count) {
#ifdef TWOZEROS_TIME_KERNELS
        record_prepare_time(params, device, timing_start);
#endif
        return;
    }
    u64 pair = min((block + 1) * FUSED_THREADS, pairs) - 1;
    u64 group = pair / GPU_CHUNK;
    u64 lane = pair % GPU_CHUNK;
    u64 index = group * GPU_GROUP + lane;
    u64 multiplier = params[device].multiplier;
    u64 carry = 0, low = 0;
    bool high_maximum = true;
#pragma unroll
#ifdef TWOZEROS_WIDE_MULTIPLY
    for (int i = 0; i < GPU_CHUNK; i += 2) {
#else
    for (int i = 0; i < GPU_CHUNK; ++i) {
#endif
#ifdef TWOZEROS_WIDE_MULTIPLY
        if (multiplier == GPU_MULTIPLIER) {
            u64 packed = TWOZEROS_TAIL_LOAD(digits + index + i * GPU_CHUNK) +
                static_cast<u64>(TWOZEROS_TAIL_LOAD(digits + index + (i + 1) * GPU_CHUNK)) * BASE;
            u64 digit_pair;
            multiply_pair(packed, carry, carry, digit_pair);
            if (i == 0) low = digit_pair;
            if (i == 2 && GPU_CARRY_DIGITS == 3)
                low += (digit_pair % BASE) * BASE * BASE;
            if (i >= GPU_CARRY_DIGITS && digit_pair % BASE != BASE - 1) high_maximum = false;
            if (i + 1 >= GPU_CARRY_DIGITS && digit_pair / BASE != BASE - 1) high_maximum = false;
        } else {
            for (int j = 0; j < 2; ++j) {
                u32 digit;
                multiply_digit(TWOZEROS_TAIL_LOAD(digits + index + (i + j) * GPU_CHUNK),
                               multiplier, carry, carry, digit);
                if (i + j == 0) low = digit;
                if (i + j == 1) low += static_cast<u64>(digit) * BASE;
                if (i + j == 2 && GPU_CARRY_DIGITS == 3)
                    low += static_cast<u64>(digit) * BASE * BASE;
                if (i + j >= GPU_CARRY_DIGITS && digit != BASE - 1) high_maximum = false;
            }
        }
#else
        u32 digit;
        multiply_digit(TWOZEROS_TAIL_LOAD(digits + index + i * GPU_CHUNK),
                       multiplier, carry, carry, digit);
        if (i == 0) low = digit;
        if (i == 1) low += static_cast<u64>(digit) * BASE;
        if (i == 2 && GPU_CARRY_DIGITS == 3) low += static_cast<u64>(digit) * BASE * BASE;
        if (i >= GPU_CARRY_DIGITS && digit != BASE - 1) high_maximum = false;
#endif
    }
    u64 threshold = multiplier;
    if (high_maximum && low) {
        u64 complement = GPU_CARRY_RADIX - low;
        if (complement < multiplier) threshold = complement;
    }
    tails[block] = {carry, threshold};
    if (block + 1 == block_count) __threadfence_system();
    u64 generation = params[device].generation;
#ifdef TWOZEROS_LOCAL_STATUS
    if (block + 1 != block_count) {
        cuda::atomic_ref<u64, cuda::thread_scope_device> ready(status[block]);
        ready.store(2 * generation + (threshold > 1), cuda::memory_order_release);
    } else
#endif
    {
        cuda::atomic_ref<u64, cuda::thread_scope_system> ready(status[block]);
        ready.store(2 * generation + (threshold > 1), cuda::memory_order_release);
    }
#ifdef TWOZEROS_TIME_KERNELS
    record_prepare_time(params, device, timing_start);
#endif
}
#endif

#ifdef TWOZEROS_SPLIT_CORRECTION
static_assert(GPU_MULTIPLIER == (1ULL << 42),
              "split carry correction requires the 42-bit multiplier");
__device__ void split_carry(u32 &digit, u64 &incoming) {
    constexpr u64 C = 294967296ULL;
    u64 sum = static_cast<u64>(digit) + incoming;
    u64 high1 = sum >> 32;
    u64 rest1 = static_cast<u32>(sum) + high1 * C;
    u64 high2 = rest1 >> 32;
    u64 rest2 = static_cast<u32>(rest1) + high2 * C;
    u64 high3 = rest2 >> 32;
    u64 rest3 = static_cast<u32>(rest2) + high3 * C;
    u32 quotient = rest3 >= 4000000000ULL ? 4 + (rest3 >= 5000000000ULL)
        : rest3 >= 2000000000ULL ? 2 + (rest3 >= 3000000000ULL)
        : rest3 >= 1000000000ULL;
    digit = rest3 - static_cast<u64>(quotient) * BASE;
    incoming = 4 * (high1 + high2 + high3) + quotient;
}
#endif

#ifdef TWOZEROS_OCCUPANCY_TARGET
__launch_bounds__(FUSED_THREADS, 2048 / FUSED_THREADS)
#elif defined(TWOZEROS_BALLOT_CANDIDATES)
__launch_bounds__(FUSED_THREADS, 3)
#endif
__global__ void graph_fused(u32 *digits, u64 *carries, u64 *status, u64 *work,
                            CarryPeers peers, const GraphParams *params, int device,
                            u32 threshold, u64 *candidates, u32 *candidate_count) {
    extern __shared__ u32 raw[];
    u64 *local_carry = reinterpret_cast<u64 *>(raw + GPU_CHUNK * FUSED_THREADS);
    u64 *initial = local_carry + FUSED_THREADS;
    u64 *outgoing = initial + 1;
    u64 *block_id = outgoing + 1;
#ifdef TWOZEROS_BLOCK_CANDIDATES
    __shared__ u32 candidate_block_count, candidate_block_base;
#endif
    CarryFunction *tails = reinterpret_cast<CarryFunction *>(carries);
    int lane = threadIdx.x;
    u64 pairs = params[device].padded / GPU_CHUNK;
    u64 block_count = (pairs + FUSED_THREADS - 1) / FUSED_THREADS;
    u64 generation = params[device].generation;
    u64 multiplier = params[device].multiplier;
#ifdef TWOZEROS_TIME_KERNELS
    u64 timing_start = lane == 0 ? tail_clock() : 0;
#endif
#ifdef TWOZEROS_STATIC_BLOCKS
    for (u64 block = blockIdx.x; block < block_count; block += gridDim.x) {
#else
#ifdef TWOZEROS_TILE_BATCH
    while (true) {
        if (lane == 0) {
#ifdef TWOZEROS_BLOCK_CANDIDATES
            candidate_block_count = 0;
#endif
            *block_id = atomicAdd(reinterpret_cast<unsigned long long *>(work), TWOZEROS_TILE_BATCH);
        }
        __syncthreads();
        u64 first = *block_id;
        if (first >= block_count) break;
        for (u64 block = first; block < min(first + TWOZEROS_TILE_BATCH, block_count); ++block) {
#else
    while (true) {
        if (lane == 0) {
#ifdef TWOZEROS_BLOCK_CANDIDATES
            candidate_block_count = 0;
#endif
            *block_id = atomicAdd(reinterpret_cast<unsigned long long *>(work), 1ULL);
        }
        __syncthreads();
        u64 block = *block_id;
        if (block >= block_count) break;
#endif
#endif
        u64 pair = block * FUSED_THREADS + lane;
        u64 local = 0;
        u64 index = 0;
        if (pair < pairs) {
            u64 group = pair / GPU_CHUNK;
            u64 chunk_lane = pair % GPU_CHUNK;
            index = group * GPU_GROUP + chunk_lane;
#ifdef TWOZEROS_PACK_SHARED
#pragma unroll
            for (int i = 0; i < GPU_CHUNK; i += 2) {
                u32 low, high;
                multiply_digit(TWOZEROS_TAIL_LOAD(digits + index + i * GPU_CHUNK),
                               multiplier, local, local, low);
                multiply_digit(TWOZEROS_TAIL_LOAD(digits + index + (i + 1) * GPU_CHUNK),
                               multiplier, local, local, high);
                reinterpret_cast<u64 *>(raw)[(i / 2) * FUSED_THREADS + lane] =
                    static_cast<u64>(low) | static_cast<u64>(high) << 32;
            }
#else
#pragma unroll
#ifdef TWOZEROS_WIDE_MULTIPLY
            for (int i = 0; i < GPU_CHUNK; i += 2) {
#else
            for (int i = 0; i < GPU_CHUNK; ++i) {
#endif
#ifdef TWOZEROS_WIDE_MULTIPLY
                if (multiplier == GPU_MULTIPLIER) {
                    u64 packed = TWOZEROS_TAIL_LOAD(digits + index + i * GPU_CHUNK) +
                        static_cast<u64>(TWOZEROS_TAIL_LOAD(digits + index + (i + 1) * GPU_CHUNK)) * BASE;
                    u64 digit_pair;
                    multiply_pair(packed, local, local, digit_pair);
                    raw[i * FUSED_THREADS + lane] = digit_pair % BASE;
                    raw[(i + 1) * FUSED_THREADS + lane] = digit_pair / BASE;
                } else {
                    for (int j = 0; j < 2; ++j) {
                        u32 digit;
                        u64 position = index + (i + j) * GPU_CHUNK;
                        multiply_digit(TWOZEROS_TAIL_LOAD(digits + position), multiplier, local, local, digit);
                        raw[(i + j) * FUSED_THREADS + lane] = digit;
                    }
                }
#else
                u32 digit;
                u64 position = index + i * GPU_CHUNK;
                multiply_digit(TWOZEROS_TAIL_LOAD(digits + position), multiplier, local, local, digit);
                raw[i * FUSED_THREADS + lane] = digit;
#endif
            }
#endif
        }
#ifdef TWOZEROS_SHUFFLE_CARRY
        u64 previous_carry = __shfl_up_sync(0xffffffffU, local, 1);
        if (lane % 32 == 31) local_carry[lane / 32] = local;
#else
        local_carry[lane] = local;
#endif
        u64 last_pair = min((block + 1) * FUSED_THREADS, pairs) - 1;
        if (lane == 0) {
            if (block) {
                if (tails[block - 1].threshold == 1)
                    wait_local(status + block - 1, 2 * generation + 1);
                *initial = tails[block - 1].carry;
            } else if (device) {
                int previous = device - 1;
                u64 previous_pairs = params[previous].padded / GPU_CHUNK;
                u64 previous_blocks = (previous_pairs + FUSED_THREADS - 1) / FUSED_THREADS;
                const CarryFunction *previous_tails = reinterpret_cast<const CarryFunction *>(peers.carry[previous]);
                wait_peer(peers.status[previous] + previous_blocks - 1, 2 * generation + 1);
                *initial = previous_tails[previous_blocks - 1].carry;
            } else {
                *initial = 0;
            }
            *outgoing = tails[block].carry;
            if (tails[block].threshold == 1)
                *outgoing += *initial >= tails[block].threshold;
        }
        __syncthreads();
        if (pair < pairs) {
#if defined(TWOZEROS_BALLOT_CANDIDATES) || defined(TWOZEROS_PAIR_FILTER)
            const u64 used_bound = params[device].used_bound;
#endif
#ifdef TWOZEROS_SHUFFLE_CARRY
            u64 incoming = lane % 32 ? previous_carry : lane ? local_carry[lane / 32 - 1] : *initial;
#else
            u64 incoming = lane ? local_carry[lane - 1] : *initial;
#endif
            u64 position = params[device].offset + pair * GPU_CHUNK;
#ifdef TWOZEROS_FILTERED_CANDIDATES
            u32 previous_digit = 0;
#endif
#if defined(TWOZEROS_BLOCK_CANDIDATES) || defined(TWOZEROS_WARP_CANDIDATES)
            u32 candidate_mask = 0;
#endif
#pragma unroll
            for (int i = 0; i < GPU_CHUNK; ++i) {
                u64 global_index = index + i * GPU_CHUNK;
#ifdef TWOZEROS_PACK_SHARED
                u64 packed_digit = reinterpret_cast<u64 *>(raw)[(i / 2) * FUSED_THREADS + lane];
                u32 digit = i % 2 ? static_cast<u32>(packed_digit >> 32)
                                  : static_cast<u32>(packed_digit);
#else
                u32 digit = raw[i * FUSED_THREADS + lane];
#endif
                if (incoming) {
#ifdef TWOZEROS_SPLIT_CORRECTION
                    split_carry(digit, incoming);
#else
                    u64 sum = static_cast<u64>(digit) + incoming;
                    digit = sum % BASE;
                    incoming = sum / BASE;
#endif
                }
                TWOZEROS_TAIL_STORE(digits + global_index, digit);
#ifdef TWOZEROS_FILTERED_CANDIDATES
                raw[i * FUSED_THREADS + lane] = digit;
                if (i && filtered_candidate(previous_digit, digit)) {
                    u32 slot = atomicAdd(candidate_count, 1);
                    if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i - 1;
                }
                previous_digit = digit;
#else
#ifdef TWOZEROS_PAIR_FILTER
                raw[i * FUSED_THREADS + lane] = digit;
                bool candidate = position + i < used_bound && i > 0 &&
                    pair_zero_candidate(raw[(i - 1) * FUSED_THREADS + lane], digit, 9);
                if ((position < params[device].offset + 4 ||
                     position + 4 >= params[device].offset + params[device].padded) &&
                    digit < threshold) candidate = true;
                if (candidate) candidate_mask |= 1U << i;
#else
#ifdef TWOZEROS_CHUNK_FILTER
                raw[i * FUSED_THREADS + lane] = digit;
#endif
#ifdef TWOZEROS_WARP_CANDIDATES
#ifdef TWOZEROS_CHUNK_FILTER
                if (digit < threshold && (i < 4 || i + 4 >= GPU_CHUNK))
#else
                if (digit < threshold)
#endif
                    candidate_mask |= 1U << i;
#else
#ifdef TWOZEROS_BALLOT_CANDIDATES
                bool candidate = digit < threshold && position + i < used_bound;
                u32 votes = __ballot_sync(0xffffffffU, candidate);
                if (votes) {
                    int warp_lane = threadIdx.x % 32;
                    int leader = __ffs(votes) - 1;
                    u32 base;
                    if (warp_lane == leader)
                        base = atomicAdd(candidate_count, __popc(votes));
                    base = __shfl_sync(0xffffffffU, base, leader);
                    if (candidate) {
                        u32 slot = base + __popc(votes & ((1U << warp_lane) - 1));
                        if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
                    }
                }
#else
#ifdef TWOZEROS_BLOCK_CANDIDATES
                if (digit < threshold) {
                    candidate_mask |= 1U << i;
                    raw[i * FUSED_THREADS + lane] = atomicAdd(&candidate_block_count, 1);
                }
#else
#ifdef TWOZEROS_CHUNK_FILTER
                if (digit < threshold && (i < 4 || i + 4 >= GPU_CHUNK)) {
#else
                if (digit < threshold) {
#endif
                    u32 slot = atomicAdd(candidate_count, 1);
                    if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
                }
#endif
#endif
#endif
#endif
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
#ifdef TWOZEROS_CHUNK_FILTER
            int needed = params[device].filter_needed;
            for (int i = 4; i + 4 < GPU_CHUNK; ++i) {
                u32 digit = raw[i * FUSED_THREADS + lane];
                if (digit < threshold &&
                    (needed <= 0 || group_filter_hit(raw, GPU_CHUNK, 0, i,
                                                     params[device].decimal_digits, needed, true))) {
#ifdef TWOZEROS_WARP_CANDIDATES
                    candidate_mask |= 1U << i;
#else
                    u32 slot = atomicAdd(candidate_count, 1);
                    if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
#endif
                }
            }
#endif
#ifdef TWOZEROS_WARP_CANDIDATES
#ifdef TWOZEROS_WARP_EMPTY
            if (__any_sync(0xffffffffU, candidate_mask != 0)) {
#endif
            int warp_lane = threadIdx.x % 32;
            u32 count = __popc(candidate_mask);
            u32 prefix = count;
#pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                u32 previous = __shfl_up_sync(0xffffffffU, prefix, offset);
                if (warp_lane >= offset) prefix += previous;
            }
            u32 base = 0;
            if (warp_lane == 31 && prefix) base = atomicAdd(candidate_count, prefix);
            base = __shfl_sync(0xffffffffU, base, 31);
            u32 slot = base + prefix - count;
            while (candidate_mask) {
                int i = __ffs(candidate_mask) - 1;
                candidate_mask &= candidate_mask - 1;
                if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
                ++slot;
            }
#ifdef TWOZEROS_WARP_EMPTY
            }
#endif
#endif
#ifdef TWOZEROS_BLOCK_CANDIDATES
            __syncthreads();
            if (lane == 0 && candidate_block_count)
                candidate_block_base = atomicAdd(candidate_count, candidate_block_count);
            __syncthreads();
            if (candidate_mask) {
#pragma unroll
                for (int i = 0; i < GPU_CHUNK; ++i) {
                    if (candidate_mask & (1U << i)) {
                        u32 slot = candidate_block_base + raw[i * FUSED_THREADS + lane];
                        if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
                    }
                }
            }
#endif
        }
        if (lane == 0 && tails[block].threshold == 1) {
            tails[block].carry = *outgoing;
            if (block + 1 == block_count) __threadfence_system();
#ifdef TWOZEROS_LOCAL_STATUS
            if (block + 1 != block_count) {
                cuda::atomic_ref<u64, cuda::thread_scope_device> ready(status[block]);
                ready.store(2 * generation + 1, cuda::memory_order_release);
            } else
#endif
            {
                cuda::atomic_ref<u64, cuda::thread_scope_system> ready(status[block]);
                ready.store(2 * generation + 1, cuda::memory_order_release);
            }
        }
        __syncthreads();
    }
#ifdef TWOZEROS_TILE_BATCH
    }
#endif
#ifdef TWOZEROS_TIME_KERNELS
    record_multiply_time(generation, timing_start);
#endif
}

#ifdef TWOZEROS_TIME_KERNELS
struct TailKernelTimes {
    u64 prepare_start, prepare_finish, multiply_start, multiply_finish;
};
__device__ TailKernelTimes tail_kernel_times[BATCH];
static bool tail_timing_ready = false;

__device__ u64 tail_clock() {
    u64 value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

__device__ void record_prepare_time(const GraphParams *params, int device, u64 start) {
    if (threadIdx.x) return;
    int step = (params[device].generation - 1) % BATCH;
    if (blockIdx.x == 0) tail_kernel_times[step].prepare_start = start;
    atomicMax(reinterpret_cast<unsigned long long *>(&tail_kernel_times[step].prepare_finish),
              tail_clock());
}

__device__ void record_multiply_time(u64 generation, u64 start) {
    if (threadIdx.x) return;
    int step = (generation - 1) % BATCH;
    if (blockIdx.x == 0) tail_kernel_times[step].multiply_start = start;
    atomicMax(reinterpret_cast<unsigned long long *>(&tail_kernel_times[step].multiply_finish),
              tail_clock());
}

static void prepare_tail_timings(std::vector<DeviceState> &states) {
    if (tail_timing_ready || !std::getenv("TWOZEROS_TIME_KERNELS")) return;
    TailKernelTimes initial[BATCH]{};
    for (const DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaMemcpyToSymbol(tail_kernel_times, initial, sizeof(initial)));
    }
    tail_timing_ready = true;
}

static void report_tail_timings(std::vector<DeviceState> &states) {
    static bool reported = false;
    if (reported || !tail_timing_ready) return;
    reported = true;
    for (const DeviceState &state : states) {
        TailKernelTimes times[BATCH];
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaMemcpyFromSymbol(times, tail_kernel_times, sizeof(times)));
        for (int step = 0; step < BATCH; ++step) {
            double prepare = (times[step].prepare_finish - times[step].prepare_start) / 1e6;
            double multiply = (times[step].multiply_finish - times[step].multiply_start) / 1e6;
            std::cerr << "kernel_timing step=" << step << " device=" << state.id
                      << " prepare_ms=" << prepare << " multiply_ms=" << multiply << "\n";
        }
    }
}
#endif

#ifdef TWOZEROS_PEER_BOUNDARY
__global__ void join_peer_boundary(const u32 *left, const u32 *right, u32 *joined) {
    u32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= GPU_GROUP) return;
    joined[index] = left[index];
    joined[GPU_GROUP + index] = right[index];
}
#endif

static cudaGraph_t tail_capture_graph(GraphCapture capture, int steps = BATCH, int needed = -1) {
    Parameters p = gpu_parameters();
    if (needed < 0) needed = p.filtered;
    auto &states = capture.states;
#ifdef TWOZEROS_TIME_KERNELS
    prepare_tail_timings(states);
#endif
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
#ifdef TWOZEROS_THREADED_SCANS
    cudaEvent_t &fork = capture.fork;
#else
    static cudaEvent_t fork = nullptr;
#endif
    if (!fork) {
        CUDA_CHECK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
        std::cerr << "tail_threads=" << FUSED_THREADS << " blocks_per_sm=" << per_sm << "\n";
    }
#ifdef TWOZEROS_THREADED_SCANS
    constexpr cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeThreadLocal;
#else
    constexpr cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeGlobal;
#endif
    CUDA_CHECK(cudaStreamBeginCapture(states[0].stream, capture_mode));
    CUDA_CHECK(cudaEventRecord(fork, states[0].stream));
    for (int d = 1; d < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaStreamWaitEvent(states[d].stream, fork, 0));
    }
    for (int step = 0; step < steps; ++step) {
        for (DeviceState &state : states) {
            int d = &state - states.data();
            u64 tiles = (state.padded / GPU_CHUNK + FUSED_THREADS - 1) / FUSED_THREADS;
#ifdef TWOZEROS_ACTIVE_TAIL_ONLY
            u64 tail_tiles = tiles;
#else
            u64 tail_tiles = (state.capacity / GPU_CHUNK + FUSED_THREADS - 1) / FUSED_THREADS;
#endif
#ifdef TWOZEROS_WARP_TAIL
            tail_tiles *= TAIL_LANES;
#endif
            u32 blocks = static_cast<u32>(std::min(tiles, grid_limit));
            CUDA_CHECK(cudaSetDevice(d));
#ifdef TWOZEROS_CHUNK_FILTER
            capture.host_params[step * 8 + d].filter_needed = needed;
#endif
            CUDA_CHECK(cudaMemcpyAsync(capture.device_params[d] + step * 8,
                                       capture.host_params + step * 8,
                                       8 * sizeof(GraphParams), cudaMemcpyHostToDevice, state.stream));
            reset_fused<<<1, 32, 0, state.stream>>>(state.candidate_count, state.filter_flag,
                                                     reinterpret_cast<u64 *>(state.functions));
            u32 *target = state.digits;
            prepare_tails<<<static_cast<u32>((tail_tiles + 255) / 256), 256, 0, state.stream>>>(
                target, reinterpret_cast<CarryFunction *>(state.division_remainders),
                capture.peers.status[d], capture.device_params[d] + step * 8, d);
            graph_fused<<<blocks, FUSED_THREADS, FUSED_SHARED, state.stream>>>(
                target, state.division_remainders, capture.peers.status[d],
                reinterpret_cast<u64 *>(state.functions), capture.peers,
                capture.device_params[d] + step * 8, d, p.threshold,
                state.candidates, state.candidate_count);
#ifdef TWOZEROS_PAIR_FILTER
            pair_boundary_candidates<<<(state.padded / GPU_CHUNK + 255) / 256, 256, 0, state.stream>>>(
                target, capture.host_params[step * 8 + d].used_bound, state.offset, state.padded,
                9, state.candidates, state.candidate_count);
#endif
            CUDA_CHECK(cudaGetLastError());
        }
#ifdef TWOZEROS_PEER_BOUNDARY
        for (const DeviceState &state : states) {
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaEventRecord(state.event, state.stream));
        }
        for (int d = 1; d < device_count; ++d) {
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaStreamWaitEvent(states[d].stream, states[d - 1].event, 0));
            join_peer_boundary<<<GPU_GROUP / 256, 256, 0, states[d].stream>>>(
                states[d - 1].digits + states[d - 1].padded - GPU_GROUP,
                states[d].digits, states[d].boundary_digits);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(states[d].boundary_event, states[d].stream));
        }
        for (int d = 0; d + 1 < device_count; ++d) {
            CUDA_CHECK(cudaSetDevice(d));
            CUDA_CHECK(cudaStreamWaitEvent(states[d].stream, states[d + 1].boundary_event, 0));
        }
#endif
        for (DeviceState &state : states) {
            int d = &state - states.data();
            u32 *target = state.digits;
            CUDA_CHECK(cudaSetDevice(d));
            if (d == device_count - 1) {
                graph_top<<<1, 256, 0, state.stream>>>(target, capture.device_results[d],
                                                        capture.device_params[d] + step * 8, d);
                CUDA_CHECK(cudaMemcpyAsync(capture.pinned_result + step, capture.device_results[d],
                                           sizeof(TopResult), cudaMemcpyDeviceToHost, state.stream));
            }
#ifdef TWOZEROS_FILTER_BLOCKS
            graph_filter<<<TWOZEROS_FILTER_BLOCKS, 256, 0, state.stream>>>(target, state.candidates,
#else
            graph_filter<<<32, 256, 0, state.stream>>>(target, state.candidates,
#endif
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
#undef graph_fused

#ifndef TWOZEROS_TAIL_NO_MAIN
int main(int argc, char **argv) {
    try {
        graph_capture_override = tail_capture_graph;
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_tail scan CHECKPOINT [--end N] [--threads N]"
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
        graph_scan(path, end, threads, checkpoint_interval, time_limit, devices);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
#endif
