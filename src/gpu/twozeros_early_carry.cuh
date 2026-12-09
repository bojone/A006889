#ifdef TWOZEROS_EARLY_CARRY
static_assert(GPU_MULTIPLIER == (1ULL << TWOZEROS_STRIDE),
              "early carry requires a power-of-two multiplier");
static_assert(GPU_CHUNK >= 9 && FUSED_THREADS >= BATCH,
              "early carry requires the full production tile");
static_assert((GPU_CHUNK - 9) * 9 * 1000000 > BATCH * TWOZEROS_STRIDE * 301030,
              "top-limb certificate must bound the largest batch disturbance");

__device__ u32 early_carry_safe(const u32 *address) {
    cuda::atomic_ref<u32, cuda::thread_scope_system> ready(*const_cast<u32 *>(address));
    return ready.load(cuda::memory_order_acquire);
}

__launch_bounds__(FUSED_THREADS, TWOZEROS_BATCH_OCCUPANCY)
__global__ void prepare_early_carry(const u32 *digits, u64 *values, u32 *safe,
                                    const GraphParams *params, int device
#ifdef TWOZEROS_EARLY_TRACE
                                    , u32 *trace
#endif
                                    ) {
    extern __shared__ u32 raw[];
    int lane = threadIdx.x;
    u64 pairs = params[device].padded / GPU_CHUNK;
    u64 block_count = (pairs + FUSED_THREADS - 1) / FUSED_THREADS;
    for (u64 block = static_cast<u64>(blockIdx.x) * blockDim.x + lane;
         block < block_count; block += static_cast<u64>(gridDim.x) * blockDim.x) {
        u64 pair = min((block + 1) * FUSED_THREADS, pairs) - 1;
        u64 group = pair / GPU_CHUNK;
        u64 chunk_lane = pair % GPU_CHUNK;
        u64 index = group * GPU_GROUP + chunk_lane;
        u32 prefix = (block + 1) * FUSED_THREADS <= pairs ? (1U << BATCH) - 1 : 0;
        for (int step = 0; step < BATCH; ++step) {
            u64 local = 0;
#pragma unroll
            for (int i = 0; i < GPU_CHUNK; ++i) {
                u32 input = step ? raw[i * FUSED_THREADS + lane]
                                 : digits[index + i * GPU_CHUNK];
                u64 product = static_cast<u64>(input) * (GPU_MULTIPLIER % BASE) + local;
                u32 quotient = __umulhi(static_cast<u32>(product >> 28), 1152921504U);
                u32 digit = static_cast<u32>(product) - quotient * 1000000000U;
                if (digit >= BASE) {
                    digit -= BASE;
                    ++quotient;
                }
                local = static_cast<u64>(input) * (GPU_MULTIPLIER / BASE) + quotient;
                raw[i * FUSED_THREADS + lane] = digit;
            }
#ifdef TWOZEROS_EARLY_TRACE
            for (int i = 0; i < GPU_CHUNK; ++i)
                trace[step * GPU_CHUNK + i] = raw[i * FUSED_THREADS + lane];
#endif
            bool uncertain = true;
#pragma unroll
            for (int i = GPU_CHUNK - 9; i < GPU_CHUNK; ++i)
                uncertain &= raw[i * FUSED_THREADS + lane] == BASE - 1;
            if (uncertain) prefix &= (1U << step) - 1;
            if (prefix & (1U << step)) values[step * block_count + block] = local;
        }
        __threadfence_system();
        cuda::atomic_ref<u32, cuda::thread_scope_system> ready(safe[block]);
        ready.store(prefix, cuda::memory_order_release);
    }
}
#endif
