#ifndef FUSED_THREADS
#define FUSED_THREADS 320
#endif
#ifndef TWOZEROS_BATCH_OCCUPANCY
#define TWOZEROS_BATCH_OCCUPANCY 5
#endif
#ifndef TWOZEROS_BATCH
#define TWOZEROS_BATCH 16
#endif
#define TWOZEROS_BATCH_HISTORY
#define TWOZEROS_SHIFT_NO_MAIN
#define TWOZEROS_BATCH_FLAGS
#define TWOZEROS_BATCH_RESULTS
#define TWOZEROS_GROUP_ARITH
#ifdef TWOZEROS_FLAT_LAYOUT
#include "twozeros_group42.cu"
#else
#include "twozeros_transpose42.cu"
#endif

static_assert(BATCH == 16 || BATCH == 20 || BATCH == 24, "supported batch sizes are 16, 20, and 24");
static_assert(GPU_MULTIPLIER == (1ULL << 38) || GPU_MULTIPLIER == (1ULL << 41) ||
              GPU_MULTIPLIER == (1ULL << 42) || GPU_MULTIPLIER == (1ULL << 48) ||
              GPU_MULTIPLIER == (1ULL << 56),
              "packed carry requires a supported multiplier");
#if defined(TWOZEROS_PRECOMPUTED_CANDIDATES) && \
    (defined(TWOZEROS_FILTERED_CANDIDATES) || defined(TWOZEROS_PACKED_SHARED) || \
     defined(TWOZEROS_PACKED_HISTORY) || defined(TWOZEROS_CURRENT_HISTORY) || \
     defined(TWOZEROS_CARRY_GROUP2) || TWOZEROS_REGISTER_TAIL || TWOZEROS_SCALAR_TAIL)
#error "precomputed candidates require the plain unpacked candidate path"
#endif
#if defined(TWOZEROS_FILTERED_CANDIDATES) && defined(TWOZEROS_SKIP_FINAL_RAW_STORE)
#error "filtered candidates require corrected shared digits"
#endif
#if defined(TWOZEROS_WARP_SKIP_STEP_SYNC) && \
    (!defined(TWOZEROS_WARP_CARRY) || defined(TWOZEROS_FILTERED_CANDIDATES))
#error "warp-only step sync requires warp carry and independent raw digits"
#endif
#if defined(TWOZEROS_WARP_PIPELINE) && \
    (!defined(TWOZEROS_WARP_CARRY) || defined(TWOZEROS_FILTERED_CANDIDATES) || \
     defined(TWOZEROS_PACKED_SHARED) || TWOZEROS_BATCH != 16 || FUSED_THREADS != 256)
#error "warp pipeline requires the 16-step 256-thread warp-carry baseline"
#endif
#ifdef TWOZEROS_PACKED_HISTORY
#include "twozeros_packed_history.cuh"
#endif

#ifndef TWOZEROS_DEBUG_WAIT_LIMIT
#define TWOZEROS_DEBUG_WAIT_LIMIT 1000000000ULL
#endif
#ifndef TWOZEROS_REGISTER_TAIL
#define TWOZEROS_REGISTER_TAIL 0
#endif
#ifndef TWOZEROS_SCALAR_TAIL
#define TWOZEROS_SCALAR_TAIL 0
#endif
#if TWOZEROS_SCALAR_TAIL && !TWOZEROS_REGISTER_TAIL
#error "scalar tail requires register tail storage"
#endif
#if TWOZEROS_REGISTER_TAIL
#if !defined(TWOZEROS_WARP_CARRY) || defined(TWOZEROS_WARP_PIPELINE) || \
    defined(TWOZEROS_PACKED_SHARED) || defined(TWOZEROS_CARRY_GROUP2) || \
    defined(TWOZEROS_FILTERED_CANDIDATES)
#error "register tail requires the independent-digit warp-carry path"
#endif
#if TWOZEROS_SCALAR_TAIL && (defined(TWOZEROS_CURRENT_HISTORY) || defined(TWOZEROS_PACKED_HISTORY) || \
    defined(TWOZEROS_LIMB_UNROLL_4) || defined(TWOZEROS_SMALL_CARRY_QUOTIENT) || \
    defined(TWOZEROS_PEEL_SMALL_CARRY) || defined(TWOZEROS_SKIP_FINAL_RAW_STORE) || \
    defined(TWOZEROS_SKIP_NONBOUNDARY_FINAL_RAW_STORE))
#error "scalar tail requires the plain independent-digit history path"
#endif
static_assert(TWOZEROS_REGISTER_TAIL == 4 ||
              (TWOZEROS_SCALAR_TAIL && TWOZEROS_REGISTER_TAIL == 1),
              "tested tails contain one scalar digit or four digits");
#endif

__device__ void store_batch_status(u64 *address, u64 value, bool peer) {
    if (peer) {
        cuda::atomic_ref<u64, cuda::thread_scope_system> ready(*address);
        ready.store(value, cuda::memory_order_release);
    } else {
        cuda::atomic_ref<u64, cuda::thread_scope_device> ready(*address);
#ifdef TWOZEROS_CARRY_HISTORY
        ready.store(value, cuda::memory_order_release);
#else
        ready.store(value, cuda::memory_order_relaxed);
#endif
    }
}

#ifdef TWOZEROS_CARRY_HISTORY
__device__ u64 wait_batch_local(u64 *address, u64 tag, const u64 *history, u64 block_count) {
    cuda::atomic_ref<u64, cuda::thread_scope_device> ready(*address);
    u64 value;
    do value = ready.load(cuda::memory_order_acquire); while ((value & 31) < tag);
    return history[(tag - 1) * block_count];
}

__device__ u64 wait_batch_peer(u64 *address, u64 tag, const u64 *history, u64 block_count) {
    cuda::atomic_ref<u64, cuda::thread_scope_system> ready(*address);
    u64 value;
    do value = ready.load(cuda::memory_order_acquire); while ((value & 31) < tag);
    return history[(tag - 1) * block_count];
}
#else
__device__ u64 wait_batch_local(u64 *address, u64 tag
#ifdef TWOZEROS_DEBUG_TILES
    , u64 debug_id
#endif
    ) {
    cuda::atomic_ref<u64, cuda::thread_scope_device> ready(*address);
    u64 value;
#ifdef TWOZEROS_DEBUG_TILES
    u64 spins = 0;
#endif
    do {
        value = ready.load(cuda::memory_order_relaxed);
#ifdef TWOZEROS_DEBUG_TILES
        if ((value & 31) != tag && ++spins > TWOZEROS_DEBUG_WAIT_LIMIT) {
            std::printf("LOCAL_WAIT debug=%llu tag=%llu value=%llu address=%p\n",
                        debug_id, tag, value, address);
            __trap();
        }
#endif
    } while ((value & 31) != tag);
    return value >> 5;
}

__device__ u64 wait_batch_peer(u64 *address, u64 tag
#ifdef TWOZEROS_DEBUG_TILES
    , u64 debug_id
#endif
    ) {
    cuda::atomic_ref<u64, cuda::thread_scope_system> ready(*address);
    u64 value;
#ifdef TWOZEROS_DEBUG_TILES
    u64 spins = 0;
#endif
    do {
        value = ready.load(cuda::memory_order_acquire);
#ifdef TWOZEROS_DEBUG_TILES
        if ((value & 31) != tag && ++spins > TWOZEROS_DEBUG_WAIT_LIMIT) {
            std::printf("PEER_WAIT debug=%llu tag=%llu value=%llu address=%p\n",
                        debug_id, tag, value, address);
            __trap();
        }
#endif
    } while ((value & 31) != tag);
    return value >> 5;
}
#endif

struct BatchBuffers {
    u32 *digits[BATCH - 1];
    u64 *candidates[BATCH - 1];
};

#if defined(TWOZEROS_MERGED_FILTERS) && \
    (defined(TWOZEROS_CURRENT_HISTORY) || defined(TWOZEROS_PACKED_HISTORY))
#error "merged filters require independent unpacked history buffers"
#endif
#ifdef TWOZEROS_MERGED_FILTERS
__global__ void batch_graph_filters(BatchBuffers history, u32 *final_digits,
                                    u64 *initial_candidates, u32 *candidate_counts, int *flags,
                                    int needed, const GraphParams *params, int device) {
    int step = blockIdx.y;
    int history_back = 0;
#ifdef TWOZEROS_THIRD_HISTORY
    history_back = step % 3;
#elif defined(TWOZEROS_ODD_HISTORY)
    history_back = (step & 1) && step + 1 < BATCH;
#endif
    const u32 *target = step + 1 == BATCH ? final_digits : history.digits[step - history_back];
    u64 *candidates = step ? history.candidates[step - 1] : initial_candidates;
    graph_filter_impl(target, candidates, candidate_counts + step, flags + step,
                      needed, params + step * 8, device);
}
#endif

#if defined(TWOZEROS_MERGED_BOUNDARIES) && \
    (defined(TWOZEROS_CURRENT_HISTORY) || defined(TWOZEROS_PACKED_HISTORY))
#error "merged boundaries require independent unpacked history buffers"
#endif
#ifdef TWOZEROS_MERGED_BOUNDARIES
__global__ void batch_join_peer_boundaries(BatchBuffers previous_history, BatchBuffers current_history,
                                           const u32 *previous_final, const u32 *current_final,
                                           u64 previous_padded, u32 *joined) {
    int step = blockIdx.y;
    int history_back = 0;
#ifdef TWOZEROS_THIRD_HISTORY
    history_back = step % 3;
#elif defined(TWOZEROS_ODD_HISTORY)
    history_back = (step & 1) && step + 1 < BATCH;
#endif
    int history_step = step - history_back;
    const u32 *previous = history_step + 1 == BATCH
        ? previous_final : previous_history.digits[history_step];
    const u32 *current = history_step + 1 == BATCH
        ? current_final : current_history.digits[history_step];
    const u32 *left = previous + previous_padded - GPU_GROUP;
    u32 *target = joined + (step - history_back) * 2 * GPU_GROUP;
    u32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= GPU_GROUP) return;
    target[index] = left[index];
    target[index + GPU_GROUP] = current[index];
}
#endif

#ifdef TWOZEROS_BATCH_TIMING
struct BatchStepTimes {
    u64 start, raw, wait, correct;
};
__device__ BatchStepTimes batch_step_times[BATCH];

__device__ u64 batch_clock() {
    u64 value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

__device__ void batch_mark(u64 block, int lane, int step, int stage) {
    if (lane || (block & 63)) return;
    u64 now = batch_clock();
    if (stage == 0) {
        atomicMin(reinterpret_cast<unsigned long long *>(&batch_step_times[step].start), now);
    } else if (stage == 1) {
        atomicMax(reinterpret_cast<unsigned long long *>(&batch_step_times[step].raw), now);
    } else if (stage == 2) {
        atomicMax(reinterpret_cast<unsigned long long *>(&batch_step_times[step].wait), now);
    } else {
        atomicMax(reinterpret_cast<unsigned long long *>(&batch_step_times[step].correct), now);
    }
}
#endif

#ifdef TWOZEROS_TEST_BATCH_FLAG
__global__ void inject_batch_flag(const GraphParams *params, int *flag) {
    if (params[0].generation == 3) *flag = 1;
}
#endif

__global__ void reset_batch_fused(u32 *counts, int *flag, u64 *work,
                                  u64 *status, u64 status_count) {
    u64 index = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < status_count) status[index] = 0;
    if (blockIdx.x || threadIdx.x) return;
    for (int step = 0; step < BATCH; ++step) {
        counts[step] = 0;
        flag[step] = 0;
    }
    *work = 0;
}

#ifdef TWOZEROS_PACKED_SHARED
static_assert(GPU_CHUNK == 32 && FUSED_THREADS % 32 == 0,
              "paired shared digits require full warps");
#if !defined(TWOZEROS_CURRENT_HISTORY) || defined(TWOZEROS_PACKED_HISTORY) || \
    defined(TWOZEROS_FILTERED_CANDIDATES) || defined(TWOZEROS_SKIP_FINAL_RAW_STORE) || \
    defined(TWOZEROS_SKIP_NONBOUNDARY_FINAL_RAW_STORE) || defined(TWOZEROS_LIMB_UNROLL_4) || \
    defined(TWOZEROS_SMALL_CARRY_QUOTIENT) || defined(TWOZEROS_PEEL_SMALL_CARRY)
#error "paired shared digits require the current-history baseline"
#endif
__device__ __forceinline__ void correct_packed_digit(u32 &digit, u64 &incoming) {
    if (!incoming) return;
    u64 sum = static_cast<u64>(digit) + incoming;
    if (sum < BASE) {
        digit = sum;
        incoming = 0;
    } else {
        u32 quotient = __umulhi(static_cast<u32>(sum >> 29), 2305843009U);
        digit = static_cast<u32>(sum) - quotient * 1000000000U;
        if (digit >= BASE) {
            digit -= BASE;
            ++quotient;
        }
        incoming = quotient;
    }
}

__device__ __forceinline__ u32 load_packed_digit(const u32 *raw, int i, int lane) {
    u64 pair = reinterpret_cast<const u64 *>(raw)[(i / 2) * FUSED_THREADS + lane];
    return i & 1 ? static_cast<u32>(pair >> 32) : static_cast<u32>(pair);
}
#endif

#ifdef TWOZEROS_WARP_PIPELINE
struct WarpStepStatus {
    u64 carry;
    u64 tag;
};

__device__ __forceinline__ void publish_warp_step(WarpStepStatus *status, u64 carry, u64 tag) {
    status->carry = carry;
    cuda::atomic_ref<u64, cuda::thread_scope_block> ready(status->tag);
    ready.store(tag, cuda::memory_order_release);
}

__device__ __forceinline__ u64 wait_warp_step(const WarpStepStatus *status, u64 tag) {
    cuda::atomic_ref<u64, cuda::thread_scope_block> ready(const_cast<u64 &>(status->tag));
    while (ready.load(cuda::memory_order_acquire) != tag) {}
    return status->carry;
}
#endif

#ifdef TWOZEROS_WARP_CARRY
#ifdef TWOZEROS_WARP_PIPELINE
static constexpr size_t BATCH_FUSED_SHARED = GPU_CHUNK * FUSED_THREADS * sizeof(u32) +
    2 * BATCH * (FUSED_THREADS / 32) * sizeof(u64) + 3 * sizeof(u64);
static_assert(BATCH_FUSED_SHARED == FUSED_SHARED,
              "warp pipeline must retain the original shared-memory footprint");
#else
static constexpr size_t BATCH_FUSED_SHARED =
    (GPU_CHUNK - TWOZEROS_REGISTER_TAIL) * FUSED_THREADS * sizeof(u32) +
    (FUSED_THREADS / 32) * sizeof(u64) + 3 * sizeof(u64);
#endif
#else
static constexpr size_t BATCH_FUSED_SHARED = FUSED_SHARED;
#endif

#include "twozeros_early_carry.cuh"

__launch_bounds__(FUSED_THREADS, TWOZEROS_BATCH_OCCUPANCY)
__global__ void batch_graph_fused(u32 *digits, u64 *status, u64 *work,
                                  CarryPeers peers, const GraphParams *params, int device,
                                  u32 threshold, u64 *candidates, u32 *candidate_counts,
#ifdef TWOZEROS_GRID_CONSTANT_HISTORY
                                  __grid_constant__ const BatchBuffers history,
#else
                                  BatchBuffers history,
#endif
                                  u64 *carry_history, const u32 *early_safe) {
#if defined(TWOZEROS_EARLY_CARRY) && defined(TWOZEROS_CARRY_HISTORY)
#error "early carry uses the otherwise-unused carry history buffer"
#endif
#ifdef TWOZEROS_SKIP_STEP_SYNC
#define TWOZEROS_CARRY_BUFFER_INDEX(step) (step & 1)
#else
#define TWOZEROS_CARRY_BUFFER_INDEX(step) 0
#endif
    extern __shared__ u32 raw[];
    int lane = threadIdx.x;
#if TWOZEROS_SCALAR_TAIL
#if TWOZEROS_REGISTER_TAIL == 1
    u32 tail0;
#define RAW_DIGIT(i) ((i) < GPU_CHUNK - 1 ? raw[(i) * FUSED_THREADS + lane] : tail0)
#else
    u32 tail0, tail1, tail2, tail3;
#define RAW_DIGIT(i) ((i) < GPU_CHUNK - TWOZEROS_REGISTER_TAIL \
    ? raw[(i) * FUSED_THREADS + lane] : (i) == GPU_CHUNK - 4 ? tail0 \
    : (i) == GPU_CHUNK - 3 ? tail1 : (i) == GPU_CHUNK - 2 ? tail2 : tail3)
#endif
#elif TWOZEROS_REGISTER_TAIL
    u32 raw_tail[TWOZEROS_REGISTER_TAIL];
#define RAW_DIGIT(i) ((i) < GPU_CHUNK - TWOZEROS_REGISTER_TAIL \
    ? raw[(i) * FUSED_THREADS + lane] : raw_tail[(i) - (GPU_CHUNK - TWOZEROS_REGISTER_TAIL)])
#else
#define RAW_DIGIT(i) raw[(i) * FUSED_THREADS + lane]
#endif
#ifdef TWOZEROS_WARP_PIPELINE
    WarpStepStatus *warp_status = reinterpret_cast<WarpStepStatus *>(raw + GPU_CHUNK * FUSED_THREADS);
    u64 *initial = reinterpret_cast<u64 *>(warp_status + BATCH * (FUSED_THREADS / 32));
#elif defined(TWOZEROS_WARP_CARRY)
    u64 *warp_carry = reinterpret_cast<u64 *>(raw + (GPU_CHUNK - TWOZEROS_REGISTER_TAIL) * FUSED_THREADS);
    u64 *initial = warp_carry + FUSED_THREADS / 32;
#else
    u64 *local_carry = reinterpret_cast<u64 *>(raw + GPU_CHUNK * FUSED_THREADS);
    u64 *initial = local_carry + TWOZEROS_CARRY_BUFFERS * FUSED_THREADS;
#endif
    u64 *block_id = initial + 1;
#define INITIAL_VALUE (*initial)
#ifdef TWOZEROS_WARP_PIPELINE
    for (int i = lane; i < BATCH * (FUSED_THREADS / 32); i += FUSED_THREADS)
        warp_status[i].tag = 0;
#endif
    u64 pairs = params[device].padded / GPU_CHUNK;
    u64 block_count = (pairs + FUSED_THREADS - 1) / FUSED_THREADS;
    while (true) {
#ifdef TWOZEROS_BATCH_TILES
        if (lane == 0) *block_id = atomicAdd(reinterpret_cast<unsigned long long *>(work), TWOZEROS_BATCH_TILES);
        __syncthreads();
        u64 first = *block_id;
        if (first >= block_count) break;
        for (u64 block = first; block < min(first + TWOZEROS_BATCH_TILES, block_count); ++block) {
#else
        if (lane == 0) *block_id = atomicAdd(reinterpret_cast<unsigned long long *>(work), 1ULL);
        __syncthreads();
        u64 block = *block_id;
        if (block >= block_count) break;
#endif
        u64 pair = block * FUSED_THREADS + lane;
        u64 last_pair = min((block + 1) * FUSED_THREADS, pairs) - 1;
        u64 index = 0;
#ifdef TWOZEROS_PACKED_HISTORY
        u64 packed_base = 0;
#endif
        if (pair < pairs) {
            u64 group = pair / GPU_CHUNK;
            u64 chunk_lane = pair % GPU_CHUNK;
            index = group * GPU_GROUP + chunk_lane;
#ifdef TWOZEROS_PACKED_HISTORY
            packed_base = group * (GPU_GROUP / 2) + chunk_lane;
#endif
        }
#if defined(TWOZEROS_BATCH_UNROLL) && TWOZEROS_BATCH_UNROLL == 1
#pragma unroll 1
#elif defined(TWOZEROS_BATCH_UNROLL) && TWOZEROS_BATCH_UNROLL == 2
#pragma unroll 2
#elif defined(TWOZEROS_BATCH_UNROLL) && TWOZEROS_BATCH_UNROLL == 4
#pragma unroll 4
#elif defined(TWOZEROS_BATCH_UNROLL)
#error "supported outer unroll values are 1, 2, and 4"
#endif
        for (int step = 0; step < BATCH; ++step) {
            const GraphParams *current = params + step * 8;
#ifdef TWOZEROS_PRECOMPUTED_CANDIDATES
            u32 raw_candidate_mask = 0;
#endif
#ifdef TWOZEROS_BATCH_TIMING
            batch_mark(block, lane, step, 0);
#endif
            u64 *step_status = status + step * block_count;
            u64 local = 0;
#ifdef TWOZEROS_CARRY_GROUP2
            u64 correction = 0;
            if (pair < pairs) {
#pragma unroll
                for (int group = 0; group < 2; ++group) {
                    u64 group_carry = 0;
#pragma unroll
                    for (int i = group * (GPU_CHUNK / 2); i < (group + 1) * (GPU_CHUNK / 2); ++i) {
                        u64 position = index + i * GPU_CHUNK;
                        u32 input = step ? RAW_DIGIT(i) : digits[position];
                        u32 digit;
                        u64 product = static_cast<u64>(input) * (GPU_MULTIPLIER % BASE) + group_carry;
                        u32 quotient = __umulhi(static_cast<u32>(product >> 28), 1152921504U);
                        digit = static_cast<u32>(product) - quotient * 1000000000U;
                        if (digit >= BASE) {
                            digit -= BASE;
                            ++quotient;
                        }
                        group_carry = static_cast<u64>(input) * (GPU_MULTIPLIER / BASE) + quotient;
                        RAW_DIGIT(i) = digit;
                    }
                    for (int i = group * (GPU_CHUNK / 2); correction && i < (group + 1) * (GPU_CHUNK / 2); ++i) {
                        u64 sum = static_cast<u64>(RAW_DIGIT(i)) + correction;
                        u32 quotient = __umulhi(static_cast<u32>(sum >> 29), 2305843009U);
                        RAW_DIGIT(i) = static_cast<u32>(sum) - quotient * 1000000000U;
                        if (RAW_DIGIT(i) >= BASE) {
                            RAW_DIGIT(i) -= BASE;
                            ++quotient;
                        }
                        correction = quotient;
                    }
                    group_carry += correction;
                    correction = group_carry;
                }
                local = correction;
            }
#else
            if (pair < pairs) {
#ifdef TWOZEROS_PACKED_SHARED
#pragma unroll
                for (int i = 0; i < GPU_CHUNK; i += 2) {
                    u64 packed = step
                        ? reinterpret_cast<const u64 *>(raw)[(i / 2) * FUSED_THREADS + lane] : 0;
                    u32 inputs[2] = {
                        step ? static_cast<u32>(packed) : digits[index + i * GPU_CHUNK],
                        step ? static_cast<u32>(packed >> 32) : digits[index + (i + 1) * GPU_CHUNK]
                    };
                    u32 digits_out[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        u32 input = inputs[j];
                        u64 product = static_cast<u64>(input) * (GPU_MULTIPLIER % BASE) + local;
                        u32 quotient = __umulhi(static_cast<u32>(product >> 28), 1152921504U);
                        digits_out[j] = static_cast<u32>(product) - quotient * 1000000000U;
                        if (digits_out[j] >= BASE) {
                            digits_out[j] -= BASE;
                            ++quotient;
                        }
                        local = static_cast<u64>(input) * (GPU_MULTIPLIER / BASE) + quotient;
                    }
                    reinterpret_cast<u64 *>(raw)[(i / 2) * FUSED_THREADS + lane] =
                        static_cast<u64>(digits_out[0]) | static_cast<u64>(digits_out[1]) << 32;
                }
#else
#ifdef TWOZEROS_LIMB_UNROLL_4
#pragma unroll 4
#else
#pragma unroll
#endif
                for (int i = 0; i < GPU_CHUNK; ++i) {
                    u64 position = index + i * GPU_CHUNK;
                    u32 input = step ? RAW_DIGIT(i) : digits[position];
                    u32 digit;
                    u64 product = static_cast<u64>(input) * (GPU_MULTIPLIER % BASE) + local;
                    u32 quotient = __umulhi(static_cast<u32>(product >> 28), 1152921504U);
                    digit = static_cast<u32>(product) - quotient * 1000000000U;
                    if (digit >= BASE) {
                        digit -= BASE;
                        ++quotient;
                    }
                    local = static_cast<u64>(input) * (GPU_MULTIPLIER / BASE) + quotient;
                    RAW_DIGIT(i) = digit;
#ifdef TWOZEROS_PRECOMPUTED_CANDIDATES
                    if (digit < threshold) raw_candidate_mask |= 1U << i;
#endif
                }
#endif
            }
#endif
#ifdef TWOZEROS_WARP_PIPELINE
            if ((lane & 31) == 31)
                publish_warp_step(warp_status + step * (FUSED_THREADS / 32) + lane / 32,
                                  local, block * BATCH + step + 1);
#elif defined(TWOZEROS_WARP_CARRY)
            if ((lane & 31) == 31) warp_carry[lane / 32] = local;
#else
            local_carry[TWOZEROS_CARRY_BUFFER_INDEX(step) * FUSED_THREADS + lane] = local;
#endif
            if (pair == last_pair) {
#ifdef TWOZEROS_CARRY_HISTORY
                carry_history[step * block_count + block] = local;
#endif
                store_batch_status(step_status + block, (local << 5) | (step + 1),
                                   block + 1 == block_count);
            }
#ifdef TWOZEROS_BATCH_TIMING
            batch_mark(block, lane, step, 1);
#endif
#ifdef TWOZEROS_WARP_PIPELINE
            u64 local_previous = __shfl_up_sync(0xffffffffU, local, 1);
            u64 warp_initial = 0;
            if (lane && !(lane & 31))
                warp_initial = wait_warp_step(
                    warp_status + step * (FUSED_THREADS / 32) + lane / 32 - 1,
                    block * BATCH + step + 1);
#endif
            if (lane == 0) {
                if (block) {
#ifdef TWOZEROS_EARLY_CARRY
                    if (early_carry_safe(early_safe + block - 1) & (1U << step))
                        INITIAL_VALUE = carry_history[step * block_count + block - 1];
                    else
#endif
#ifdef TWOZEROS_CARRY_HISTORY
                    INITIAL_VALUE = wait_batch_local(step_status + block - 1, step + 1,
                                                carry_history + block - 1, block_count);
#else
#ifdef TWOZEROS_DEBUG_TILES
                    INITIAL_VALUE = wait_batch_local(step_status + block - 1, step + 1,
                                                (static_cast<u64>(device) << 32) | block);
#else
                    INITIAL_VALUE = wait_batch_local(step_status + block - 1, step + 1);
#endif
#endif
                } else if (device) {
                    int previous = device - 1;
                    u64 previous_pairs = params[previous].padded / GPU_CHUNK;
                    u64 previous_blocks = (previous_pairs + FUSED_THREADS - 1) / FUSED_THREADS;
#ifdef TWOZEROS_EARLY_CARRY
                    if (early_carry_safe(peers.early_safe[previous] + previous_blocks - 1) &
                        (1U << step))
                        INITIAL_VALUE = peers.carry[previous][
                            step * previous_blocks + previous_blocks - 1];
                    else
#endif
#ifdef TWOZEROS_CARRY_HISTORY
                    INITIAL_VALUE = wait_batch_peer(
                        peers.status[previous] + step * previous_blocks + previous_blocks - 1, step + 1,
                        peers.carry[previous] + previous_blocks - 1, previous_blocks);
#else
#ifdef TWOZEROS_DEBUG_TILES
                    INITIAL_VALUE = wait_batch_peer(
                        peers.status[previous] + step * previous_blocks + previous_blocks - 1, step + 1,
                        (static_cast<u64>(device) << 32) | block);
#else
                    INITIAL_VALUE = wait_batch_peer(
                        peers.status[previous] + step * previous_blocks + previous_blocks - 1, step + 1);
#endif
#endif
                } else {
                    INITIAL_VALUE = 0;
                }
            }
#ifdef TWOZEROS_BATCH_TIMING
            batch_mark(block, lane, step, 2);
#endif
#ifndef TWOZEROS_WARP_PIPELINE
            __syncthreads();
#endif
#if defined(TWOZEROS_WARP_CARRY) && !defined(TWOZEROS_WARP_PIPELINE)
            u64 local_previous = __shfl_up_sync(0xffffffffU, local, 1);
#endif
            if (pair < pairs) {
#ifdef TWOZEROS_WARP_PIPELINE
                u64 incoming = lane ? ((lane & 31) ? local_previous : warp_initial) : INITIAL_VALUE;
#elif defined(TWOZEROS_WARP_CARRY)
                u64 incoming = lane ? ((lane & 31) ? local_previous : warp_carry[lane / 32 - 1]) : INITIAL_VALUE;
#else
                u64 incoming = lane ? local_carry[TWOZEROS_CARRY_BUFFER_INDEX(step) * FUSED_THREADS + lane - 1] : INITIAL_VALUE;
#endif
                u64 position = current[device].offset + pair * GPU_CHUNK;
                u32 *target = step == BATCH - 1 ? digits : history.digits[step];
#ifdef TWOZEROS_CURRENT_HISTORY
                u64 top_width = current[device].padded < 2 * GPU_GROUP
                    ? current[device].padded : 2 * GPU_GROUP;
#endif
#ifdef TWOZEROS_THIRD_HISTORY
                bool store_history = step % 3 == 0 || step + 1 == BATCH;
#elif defined(TWOZEROS_ODD_HISTORY)
                bool store_history = !(step & 1) || step + 1 == BATCH;
#else
                bool store_history = true;
#endif
                u64 *step_candidates = step ? history.candidates[step - 1] : candidates;
#ifdef TWOZEROS_PRECOMPUTED_CANDIDATES
                u32 candidate_mask = raw_candidate_mask;
#else
                u32 candidate_mask = 0;
#endif
#ifdef TWOZEROS_FILTERED_CANDIDATES
                u32 previous_digit = 0;
#endif
#ifndef TWOZEROS_PACKED_SHARED
#if TWOZEROS_SCALAR_TAIL && !defined(TWOZEROS_SCALAR_ORIGINAL_LOOPS)
                int i = 0;
#define PROCESS_SCALAR_DIGIT(INDEX, slot) { \
                u64 global_index = index + (INDEX) * GPU_CHUNK; \
                u32 digit = slot; \
                if (incoming) { \
                    u64 sum = static_cast<u64>(digit) + incoming; \
                    if (sum < BASE) { \
                        digit = sum; \
                        incoming = 0; \
                    } else { \
                        u32 quotient = __umulhi(static_cast<u32>(sum >> 29), 2305843009U); \
                        digit = static_cast<u32>(sum) - quotient * 1000000000U; \
                        if (digit >= BASE) { \
                            digit -= BASE; \
                            ++quotient; \
                        } \
                        incoming = quotient; \
                    } \
                } \
                slot = digit; \
                if (store_history) target[global_index] = digit; \
                if (digit < threshold) candidate_mask |= 1U << (INDEX); \
}
#pragma unroll
                for (; i < GPU_CHUNK - TWOZEROS_REGISTER_TAIL && incoming; ++i)
                    PROCESS_SCALAR_DIGIT(i, raw[i * FUSED_THREADS + lane]);
#pragma unroll
                for (; i < GPU_CHUNK - TWOZEROS_REGISTER_TAIL; ++i)
                    PROCESS_SCALAR_DIGIT(i, raw[i * FUSED_THREADS + lane]);
#if TWOZEROS_REGISTER_TAIL == 1
                if (i == GPU_CHUNK - 1) { PROCESS_SCALAR_DIGIT(GPU_CHUNK - 1, tail0); ++i; }
#else
                if (i == GPU_CHUNK - 4) { PROCESS_SCALAR_DIGIT(GPU_CHUNK - 4, tail0); ++i; }
                if (i == GPU_CHUNK - 3) { PROCESS_SCALAR_DIGIT(GPU_CHUNK - 3, tail1); ++i; }
                if (i == GPU_CHUNK - 2) { PROCESS_SCALAR_DIGIT(GPU_CHUNK - 2, tail2); ++i; }
                if (i == GPU_CHUNK - 1) { PROCESS_SCALAR_DIGIT(GPU_CHUNK - 1, tail3); ++i; }
#endif
#undef PROCESS_SCALAR_DIGIT
#else
                int i = 0;
#ifdef TWOZEROS_LIMB_UNROLL_4
#pragma unroll 4
#else
#pragma unroll
#endif
                for (; i < GPU_CHUNK && incoming; ++i) {
                    u64 global_index = index + i * GPU_CHUNK;
                    u32 digit = RAW_DIGIT(i);
                    u64 sum = static_cast<u64>(digit) + incoming;
                    if (sum < BASE) {
                        digit = sum;
                        incoming = 0;
                    } else {
#ifdef TWOZEROS_SMALL_CARRY_QUOTIENT
                        if (sum < 2 * BASE) {
                            digit = sum - BASE;
                            incoming = 1;
                        } else
#elif defined(TWOZEROS_PEEL_SMALL_CARRY)
                        if (i) {
                            digit = sum - BASE;
                            incoming = 1;
                        } else
#endif
                        {
                            u32 quotient = __umulhi(static_cast<u32>(sum >> 29), 2305843009U);
                            digit = static_cast<u32>(sum) - quotient * 1000000000U;
                            if (digit >= BASE) {
                                digit -= BASE;
                                ++quotient;
                            }
                            incoming = quotient;
                        }
                    }
#ifdef TWOZEROS_SKIP_FINAL_RAW_STORE
                    if (step + 1 < BATCH) RAW_DIGIT(i) = digit;
#elif defined(TWOZEROS_SKIP_NONBOUNDARY_FINAL_RAW_STORE)
                    if (step + 1 < BATCH || i == 0) RAW_DIGIT(i) = digit;
#else
                    RAW_DIGIT(i) = digit;
#endif
#ifdef TWOZEROS_PACKED_HISTORY
                    if (step + 1 == BATCH) {
    #ifdef TWOZEROS_CURRENT_HISTORY
                    if (store_history && step + 1 == BATCH) target[global_index] = digit;
#else
                    if (store_history) target[global_index] = digit;
#endif
                    } else if (i & 1) {
                        reinterpret_cast<u64 *>(target)[packed_base + (i >> 1) * GPU_CHUNK] =
                            static_cast<u64>(raw[(i - 1) * FUSED_THREADS + lane]) |
                            static_cast<u64>(digit) << 30;
                    }
#else
#ifdef TWOZEROS_CURRENT_HISTORY
                    if (store_history && step + 1 == BATCH) target[global_index] = digit;
#else
                    if (store_history) target[global_index] = digit;
#endif
#endif
#ifdef TWOZEROS_FILTERED_CANDIDATES
                    if (digit < threshold) {
                        if (!digit || position + i + 1 >= current[device].used_bound) {
                            candidate_mask |= 1U << i;
                        } else if (i && filtered_candidate(previous_digit, digit)) {
                            candidate_mask |= 1U << (i - 1);
                        }
                    }
                    previous_digit = digit;
#else
#ifdef TWOZEROS_PRECOMPUTED_CANDIDATES
                    if (digit < threshold) candidate_mask |= 1U << i;
                    else candidate_mask &= ~(1U << i);
#else
                    if (digit < threshold) candidate_mask |= 1U << i;
#endif
#endif
                }
#ifdef TWOZEROS_PRECOMPUTED_CANDIDATES
                if (store_history) {
#ifdef TWOZEROS_LIMB_UNROLL_4
#pragma unroll 4
#else
#pragma unroll
#endif
                    for (; i < GPU_CHUNK; ++i)
                        target[index + i * GPU_CHUNK] = RAW_DIGIT(i);
                }
#else
#ifdef TWOZEROS_LIMB_UNROLL_4
#pragma unroll 4
#else
#pragma unroll
#endif
                for (; i < GPU_CHUNK; ++i) {
                    u64 global_index = index + i * GPU_CHUNK;
                    u32 digit = RAW_DIGIT(i);
#ifdef TWOZEROS_SKIP_FINAL_RAW_STORE
                    if (step + 1 < BATCH) RAW_DIGIT(i) = digit;
#elif defined(TWOZEROS_SKIP_NONBOUNDARY_FINAL_RAW_STORE)
                    if (step + 1 < BATCH || i == 0) RAW_DIGIT(i) = digit;
#else
                    RAW_DIGIT(i) = digit;
#endif
#ifdef TWOZEROS_PACKED_HISTORY
                    if (step + 1 == BATCH) {
    #ifdef TWOZEROS_CURRENT_HISTORY
                    if (store_history && step + 1 == BATCH) target[global_index] = digit;
#else
                    if (store_history) target[global_index] = digit;
#endif
                    } else if (i & 1) {
                        reinterpret_cast<u64 *>(target)[packed_base + (i >> 1) * GPU_CHUNK] =
                            static_cast<u64>(raw[(i - 1) * FUSED_THREADS + lane]) |
                            static_cast<u64>(digit) << 30;
                    }
#else
#ifdef TWOZEROS_CURRENT_HISTORY
                    if (store_history && step + 1 == BATCH) target[global_index] = digit;
#else
                    if (store_history) target[global_index] = digit;
#endif
#endif
#ifdef TWOZEROS_FILTERED_CANDIDATES
                    if (digit < threshold) {
                        if (!digit || position + i + 1 >= current[device].used_bound) {
                            candidate_mask |= 1U << i;
                        } else if (i && filtered_candidate(previous_digit, digit)) {
                            candidate_mask |= 1U << (i - 1);
                        }
                    }
                    previous_digit = digit;
#else
                    if (digit < threshold) candidate_mask |= 1U << i;
#endif
                }
#endif
#endif
#else
                int i = 0;
#pragma unroll
                for (; i < GPU_CHUNK && incoming; i += 2) {
                    u64 packed = reinterpret_cast<const u64 *>(raw)[(i / 2) * FUSED_THREADS + lane];
                    u32 output[2] = {static_cast<u32>(packed), static_cast<u32>(packed >> 32)};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        correct_packed_digit(output[j], incoming);
                        u64 global_index = index + (i + j) * GPU_CHUNK;
                        if (store_history && step + 1 == BATCH) target[global_index] = output[j];
                        if (output[j] < threshold) candidate_mask |= 1U << (i + j);
                    }
                    reinterpret_cast<u64 *>(raw)[(i / 2) * FUSED_THREADS + lane] =
                        static_cast<u64>(output[0]) | static_cast<u64>(output[1]) << 32;
                }
#pragma unroll
                for (; i < GPU_CHUNK; i += 2) {
                    u64 packed = reinterpret_cast<const u64 *>(raw)[(i / 2) * FUSED_THREADS + lane];
                    u32 output[2] = {static_cast<u32>(packed), static_cast<u32>(packed >> 32)};
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        u64 global_index = index + (i + j) * GPU_CHUNK;
                        if (store_history && step + 1 == BATCH) target[global_index] = output[j];
                        if (output[j] < threshold) candidate_mask |= 1U << (i + j);
                    }
                }
#endif
#ifdef TWOZEROS_FILTERED_CANDIDATES
                __syncwarp();
                if ((lane & 31) != 31) {
                    if (filtered_candidate(previous_digit, raw[lane + 1]))
                        candidate_mask |= 1U << (GPU_CHUNK - 1);
                } else if (previous_digit < threshold) {
                    candidate_mask |= 1U << (GPU_CHUNK - 1);
                }
#endif
                u32 active = __activemask();
                if (__any_sync(active, candidate_mask != 0)) {
                    int warp_lane = threadIdx.x % 32;
                    int leader = 31 - __clz(active);
                    u32 count = __popc(candidate_mask);
                    u32 prefix = count;
#pragma unroll
                    for (int offset = 1; offset < 32; offset <<= 1) {
                        u32 previous = __shfl_up_sync(active, prefix, offset);
                        if (warp_lane >= offset) prefix += previous;
                    }
                    u32 base = 0;
                    if (warp_lane == leader && prefix)
                        base = atomicAdd(candidate_counts + step, prefix);
                    base = __shfl_sync(active, base, leader);
                    u32 slot = base + prefix - count;
                    while (candidate_mask) {
                        int i = __ffs(candidate_mask) - 1;
                        candidate_mask &= candidate_mask - 1;
#ifdef TWOZEROS_TRACE_CANDIDATE_INDEX
                        if (position + i == TWOZEROS_TRACE_CANDIDATE_INDEX)
                            std::printf("trace_store step=%d slot=%u\n", step, slot);
#endif
                        if (slot < CANDIDATE_CAPACITY) step_candidates[slot] = position + i;
                        ++slot;
                    }
                }
#ifdef TWOZEROS_CURRENT_HISTORY
                if (step + 1 < BATCH && store_history &&
                    index >= current[device].padded - top_width) {
                    u64 top_index = index + top_width - current[device].padded;
#pragma unroll
                    for (int j = 0; j < GPU_CHUNK; ++j) {
#ifdef TWOZEROS_PACKED_SHARED
                        target[top_index + j * GPU_CHUNK] = load_packed_digit(raw, j, lane);
#else
                        target[top_index + j * GPU_CHUNK] = raw[j * FUSED_THREADS + lane];
#endif
                    }
                }
#endif
            }
#ifdef TWOZEROS_BATCH_TIMING
            batch_mark(block, lane, step, 3);
#endif
#if defined(TWOZEROS_SKIP_STEP_SYNC) && defined(TWOZEROS_FILTERED_CANDIDATES)
#error "step sync is required when adjacent digits are filtered"
#endif
#if !defined(TWOZEROS_SKIP_STEP_SYNC) && !defined(TWOZEROS_WARP_SKIP_STEP_SYNC) && \
    !defined(TWOZEROS_WARP_PIPELINE)
            __syncthreads();
#endif
        }
#ifdef TWOZEROS_BATCH_TILES
        }
#endif
    }
#undef RAW_DIGIT
#undef INITIAL_VALUE
}

#ifdef TWOZEROS_CURRENT_HISTORY
__global__ void current_graph_top(const u32 *digits, TopResult *result,
                                  const GraphParams *params, int device) {
    if (threadIdx.x) return;
    u64 used = params[device].used_bound;
    u64 top_width = params[device].padded < 2 * GPU_GROUP ? params[device].padded : 2 * GPU_GROUP;
    u64 offset = params[device].offset + params[device].padded - top_width;
    bool valid = used > offset && used <= params[device].offset + params[device].padded;
    u32 top = 0, overflow = 0;
    if (valid) {
        top = digits[physical_index(used - 1 - offset)];
        if (used < params[device].offset + params[device].padded)
            overflow = digits[physical_index(used - offset)];
    }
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
#endif

static u32 *batch_target(DeviceState &state, int step) {
#ifdef TWOZEROS_CURRENT_HISTORY
    if (step < BATCH - 1) return state.history_digits + step * (2 * GPU_GROUP);
#endif
    if (step == 0) return state.scratch;
    if (step == 1) return state.linear_digits;
    if (step == 2) return state.history_digits;
    if (step < BATCH - 1) return state.extra_history[step - 3];
    return state.digits;
}

#if (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)) && !defined(TWOZEROS_BATCH_HISTORY)
#error "compressed history requires batch history"
#endif
#if (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY)) && defined(TWOZEROS_PACKED_HISTORY)
#error "compressed history requires unpacked history"
#endif
#if defined(TWOZEROS_CURRENT_HISTORY) && (defined(TWOZEROS_ODD_HISTORY) || defined(TWOZEROS_THIRD_HISTORY))
#error "current history and compressed history are mutually exclusive"
#endif
#if defined(TWOZEROS_CURRENT_HISTORY) && defined(TWOZEROS_PACKED_HISTORY)
#error "current history requires unpacked history"
#endif

#ifdef TWOZEROS_THIRD_HISTORY
static int history_back_steps(int step) {
    return step % 3;
}
#elif defined(TWOZEROS_ODD_HISTORY)
static int history_back_steps(int step) {
    return (step & 1) && step + 1 < BATCH;
}
#else
static int history_back_steps(int) {
    return 0;
}
#endif

static u32 *batch_history_target(DeviceState &state, int step) {
#ifdef TWOZEROS_CURRENT_HISTORY
    return state.digits;
#else
    return batch_target(state, step - history_back_steps(step));
#endif
}

static u64 *batch_candidates(DeviceState &state, int step) {
    return step ? state.history_candidates[step - 1] : state.candidates;
}

static cudaGraph_t batch_capture_graph(GraphCapture capture, int steps = BATCH, int needed = -1) {
    if (steps != BATCH) return tail_capture_graph(capture, steps, needed);
    Parameters p = gpu_parameters();
    if (needed < 0) needed = p.filtered;
    auto &states = capture.states;
    int device_count = states.size();
    for (const DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaFuncSetAttribute(batch_graph_fused, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        BATCH_FUSED_SHARED));
    }
    CUDA_CHECK(cudaSetDevice(0));
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, batch_graph_fused,
                                                              FUSED_THREADS, BATCH_FUSED_SHARED));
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
        std::cerr << "batch_threads=" << FUSED_THREADS << " blocks_per_sm=" << per_sm << "\n";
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
    for (DeviceState &state : states) {
        int d = &state - states.data();
        u64 tiles = (state.padded / GPU_CHUNK + FUSED_THREADS - 1) / FUSED_THREADS;
        u32 blocks = static_cast<u32>(std::min(tiles, grid_limit));
        BatchBuffers history{};
        for (int step = 0; step < BATCH - 1; ++step) {
            history.digits[step] = batch_target(state, step);
            history.candidates[step] = batch_candidates(state, step + 1);
        }
        CUDA_CHECK(cudaSetDevice(d));
        for (int step = 0; step < BATCH; ++step) {
            capture.host_params[step * 8 + d].history = batch_history_target(state, step);
            capture.host_params[step * 8 + d].left_boundary = d
                ? states[d - 1].boundary_digits + (step - history_back_steps(step)) * 2 * GPU_GROUP : nullptr;
            capture.host_params[step * 8 + d].right_boundary = d + 1 < device_count
                ? states[d + 1].boundary_digits + (step - history_back_steps(step)) * 2 * GPU_GROUP : nullptr;
        }
        CUDA_CHECK(cudaMemcpyAsync(capture.device_params[d], capture.host_params,
                                   BATCH * 8 * sizeof(GraphParams), cudaMemcpyHostToDevice,
                                   state.stream));
        u64 capacity_tiles = (state.capacity / GPU_CHUNK + FUSED_THREADS - 1) / FUSED_THREADS;
        u32 reset_blocks = static_cast<u32>((capacity_tiles * BATCH + 255) / 256);
        reset_batch_fused<<<reset_blocks, 256, 0, state.stream>>>(
            state.candidate_count, state.filter_flag, reinterpret_cast<u64 *>(state.functions),
            capture.peers.status[d], capacity_tiles * BATCH);
#ifdef TWOZEROS_EARLY_CARRY
        CUDA_CHECK(cudaMemsetAsync(state.early_carry_safe, 0, capacity_tiles * sizeof(u32),
                                   state.stream));
#endif
        CUDA_CHECK(cudaEventRecord(state.event, state.stream));
        if (d) CUDA_CHECK(cudaStreamWaitEvent(states[d].stream, states[d - 1].event, 0));
#ifdef TWOZEROS_BATCH_TIMING
        BatchStepTimes initial[BATCH]{};
        for (int step = 0; step < BATCH; ++step) initial[step].start = ~0ULL;
        CUDA_CHECK(cudaMemcpyToSymbol(batch_step_times, initial, sizeof(initial)));
#endif
#ifdef TWOZEROS_EARLY_CARRY
        u32 early_blocks = static_cast<u32>(std::min(
            (tiles + FUSED_THREADS - 1) / FUSED_THREADS, grid_limit));
        prepare_early_carry<<<early_blocks, FUSED_THREADS, BATCH_FUSED_SHARED, state.stream>>>(
            state.digits, state.division_remainders, state.early_carry_safe,
            capture.device_params[d], d
#ifdef TWOZEROS_EARLY_TRACE
            , nullptr
#endif
            );
#endif
        batch_graph_fused<<<blocks, FUSED_THREADS, BATCH_FUSED_SHARED, state.stream>>>(
            state.digits, capture.peers.status[d],
            reinterpret_cast<u64 *>(state.functions), capture.peers,
            capture.device_params[d], d, p.threshold, state.candidates, state.candidate_count, history,
            state.division_remainders,
#ifdef TWOZEROS_EARLY_CARRY
            state.early_carry_safe);
#else
            nullptr);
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
#ifdef TWOZEROS_MERGED_BOUNDARIES
        BatchBuffers previous_history{}, current_history{};
        for (int step = 0; step < BATCH - 1; ++step) {
            previous_history.digits[step] = batch_target(states[d - 1], step);
            current_history.digits[step] = batch_target(states[d], step);
        }
#endif
#if !defined(TWOZEROS_SKIP_PEER_JOIN) || !defined(TWOZEROS_DIRECT_PEER_WINDOW)
        for (int step = 0; step < BATCH; ++step) {
#ifdef TWOZEROS_PACKED_HISTORY
            if (step + 1 < BATCH) {
                join_packed_history<<<(2 * GPU_GROUP + 255) / 256, 256, 0, states[d].stream>>>(
                    batch_history_target(states[d - 1], step), states[d - 1].padded,
                    batch_history_target(states[d], step), states[d].boundary_digits + (step - history_back_steps(step)) * 2 * GPU_GROUP);
            } else {
                join_peer_boundary<<<(GPU_GROUP + 255) / 256, 256, 0, states[d].stream>>>(
                    batch_history_target(states[d - 1], step) + states[d - 1].padded - GPU_GROUP,
                    batch_history_target(states[d], step), states[d].boundary_digits + (step - history_back_steps(step)) * 2 * GPU_GROUP);
            }
#elif defined(TWOZEROS_MERGED_BOUNDARIES)
            if (step == 0)
                batch_join_peer_boundaries<<<dim3((GPU_GROUP + 255) / 256, BATCH), 256, 0, states[d].stream>>>(
                    previous_history, current_history, states[d - 1].digits, states[d].digits,
                    states[d - 1].padded, states[d].boundary_digits);
#else
            join_peer_boundary<<<(GPU_GROUP + 255) / 256, 256, 0, states[d].stream>>>(
                batch_history_target(states[d - 1], step) + states[d - 1].padded - GPU_GROUP,
                batch_history_target(states[d], step), states[d].boundary_digits + (step - history_back_steps(step)) * 2 * GPU_GROUP);
#endif
            CUDA_CHECK(cudaGetLastError());
        }
#endif
        CUDA_CHECK(cudaEventRecord(states[d].boundary_event, states[d].stream));
    }
    for (int d = 0; d + 1 < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaStreamWaitEvent(states[d].stream, states[d + 1].boundary_event, 0));
    }
#endif
    for (DeviceState &state : states) {
        int d = &state - states.data();
        CUDA_CHECK(cudaSetDevice(d));
#ifdef TWOZEROS_MERGED_FILTERS
        BatchBuffers merged_history{};
        for (int step = 0; step < BATCH - 1; ++step) {
            merged_history.digits[step] = batch_target(state, step);
            merged_history.candidates[step] = batch_candidates(state, step + 1);
        }
#endif
        for (int step = 0; step < BATCH; ++step) {
            u32 *target = batch_history_target(state, step);
            if (d == device_count - 1) {
#ifdef TWOZEROS_CURRENT_HISTORY
                if (step + 1 < BATCH)
                    current_graph_top<<<1, 256, 0, state.stream>>>(
                        batch_target(state, step), capture.device_results[d] + step,
                        capture.device_params[d] + step * 8, d);
                else
                    graph_top<<<1, 256, 0, state.stream>>>(target, capture.device_results[d] + step,
                                                            capture.device_params[d] + step * 8, d);
#else
#ifdef TWOZEROS_PACKED_HISTORY
                if (step + 1 < BATCH)
                    packed_history_top<<<1, 256, 0, state.stream>>>(
                        target, capture.device_results[d] + step, capture.device_params[d] + step * 8, d);
                else
#endif
                graph_top<<<1, 256, 0, state.stream>>>(target, capture.device_results[d] + step,
                                                        capture.device_params[d] + step * 8, d);
#endif
            }
#ifdef TWOZEROS_PACKED_HISTORY
            if (step + 1 < BATCH) {
                packed_history_filter<<<32, 256, 0, state.stream>>>(
                    target, batch_candidates(state, step), state.candidate_count + step,
                    state.filter_flag + step, needed, capture.device_params[d] + step * 8, d,
                    device_count);
            } else {
                graph_filter<<<32, 256, 0, state.stream>>>(
                    target, batch_candidates(state, step), state.candidate_count + step,
                    state.filter_flag + step, needed, capture.device_params[d] + step * 8, d);
            }
#elif defined(TWOZEROS_MERGED_FILTERS)
            if (step == 0)
                batch_graph_filters<<<dim3(32, BATCH), 256, 0, state.stream>>>(
                    merged_history, state.digits, state.candidates, state.candidate_count,
                    state.filter_flag, needed, capture.device_params[d], d);
#else
            graph_filter<<<32, 256, 0, state.stream>>>(
                target, batch_candidates(state, step), state.candidate_count + step,
                state.filter_flag + step, needed, capture.device_params[d] + step * 8, d);
#endif
#ifdef TWOZEROS_TEST_BATCH_FLAG
            if (d == 0 && step == 2)
                inject_batch_flag<<<1, 1, 0, state.stream>>>(
                    capture.device_params[d] + step * 8, state.filter_flag + step);
#endif
        }
        if (d == device_count - 1) {
            CUDA_CHECK(cudaMemcpyAsync(capture.pinned_result, capture.device_results[d],
                                       BATCH * sizeof(TopResult), cudaMemcpyDeviceToHost, state.stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(capture.pinned_flags + d * BATCH, state.filter_flag,
                                   BATCH * sizeof(int), cudaMemcpyDeviceToHost, state.stream));
    }
    for (DeviceState &state : states) {
        int d = &state - states.data();
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaEventRecord(capture.finish[d], state.stream));
    }
    CUDA_CHECK(cudaSetDevice(0));
    for (int d = 1; d < device_count; ++d)
        CUDA_CHECK(cudaStreamWaitEvent(states[0].stream, capture.finish[d], 0));
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(states[0].stream, &graph));
    return graph;
}

#ifdef TWOZEROS_BATCH_TIMING
static void report_batch_times(std::vector<DeviceState> &states) {
    static bool reported = false;
    if (reported || !std::getenv("TWOZEROS_BATCH_TIMING")) return;
    reported = true;
    for (const DeviceState &state : states) {
        BatchStepTimes times[BATCH];
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaMemcpyFromSymbol(times, batch_step_times, sizeof(times)));
        for (int step = 0; step < BATCH; ++step) {
            if (times[step].start == ~0ULL) continue;
            double start = static_cast<double>(times[step].start);
            std::cerr << "batch_timing device=" << state.id << " step=" << step
                      << " raw_ms=" << (times[step].raw - start) / 1e6
                      << " wait_ms=" << (times[step].wait - start) / 1e6
                      << " correct_ms=" << (times[step].correct - start) / 1e6 << "\n";
        }
    }
}
#endif

#ifndef TWOZEROS_TEST_NO_MAIN
int main(int argc, char **argv) {
    try {
        Parameters p = gpu_parameters();
        if (p.stride > 63) throw std::runtime_error("sample shift exceeds 62 bits");
        graph_capture_override = batch_capture_graph;
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_fused16 scan CHECKPOINT [--end N] [--threads N]"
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
