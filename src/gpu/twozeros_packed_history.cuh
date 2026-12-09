__device__ u64 packed_history_index(u64 physical) {
    return (physical / GPU_GROUP) * (GPU_GROUP / 2) +
           ((physical % GPU_GROUP) / (2 * GPU_CHUNK)) * GPU_CHUNK + physical % GPU_CHUNK;
}

__device__ u32 packed_history_digit(const u32 *digits, u64 physical) {
    u64 pair = reinterpret_cast<const u64 *>(digits)[packed_history_index(physical)];
    return (pair >> ((physical & GPU_CHUNK) ? 30 : 0)) & ((1U << 30) - 1);
}

__device__ u32 packed_history_logical(const u32 *digits, u64 used, u64 offset, u64 padded, u64 index) {
    return index >= offset && index < used && index < offset + padded
        ? packed_history_digit(digits, physical_index(index - offset)) : 0;
}

__global__ void packed_history_top(const u32 *digits, TopResult *result,
                                   const GraphParams *params, int device) {
    if (threadIdx.x) return;
    u64 used = params[device].used_bound;
    u64 offset = params[device].offset;
    u64 padded = params[device].padded;
    bool valid = used > offset && used <= offset + padded;
    u32 top = valid ? packed_history_digit(digits, physical_index(used - 1 - offset)) : 0;
    u64 overflow = valid && used < offset + padded
        ? packed_history_digit(digits, physical_index(used - offset)) : 0;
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

__global__ void join_packed_history(const u32 *left, u64 left_padded,
                                    const u32 *right, u32 *joined) {
    u64 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 2 * GPU_GROUP) return;
    joined[index] = index < GPU_GROUP
        ? packed_history_digit(left, left_padded - GPU_GROUP + index)
        : packed_history_digit(right, index - GPU_GROUP);
}

__global__ void packed_history_filter(const u32 *digits, const u64 *candidates,
                                      const u32 *candidate_count, int *flag, int needed,
                                      const GraphParams *params, int device, int device_count) {
    u64 used = params[device].used_bound;
    u64 offset = params[device].offset;
    u64 padded = params[device].padded;
    u64 decimal_digits = params[device].decimal_digits;
    u32 first = blockIdx.x * blockDim.x + threadIdx.x;
    u32 count = *candidate_count;
    if (count > CANDIDATE_CAPACITY) {
        if (!first) atomicOr(flag, 4);
        return;
    }
    u32 stride = blockDim.x * gridDim.x;
    for (u32 slot = first; slot < count && !(*flag & 1); slot += stride) {
        u64 index = candidates[slot];
        if (index >= used) continue;
        bool near_left = device && index < offset + 4;
        bool near_right = device + 1 < device_count && index + 9 >= offset + padded;
        if (near_left || near_right) {
            const u32 *joined = near_left ? params[device].left_boundary : params[device].right_boundary;
            if (joined) {
                u64 joined_offset = (near_left ? offset : offset + padded) - GPU_GROUP;
                int result = shifted_hit(joined, used, joined_offset, 2 * GPU_GROUP, index,
                                         params[device].history_stride, params[device].history_shift,
                                         params[device].decimal_lengths, 21);
                if (result == 2) result = 1;
                if (result) {
                    atomicOr(flag, result);
                    if (result & 1) return;
                }
            } else {
                atomicOr(flag, 2);
            }
            continue;
        }
        u64 start = index >= 4 ? index - 4 : 0;
        u32 window[21]{};
#pragma unroll
        for (int i = 0; i < 17; ++i)
            window[i + 4] = packed_history_logical(digits, used, offset, padded, start + i);
        if (!group_filter_hit(window + 4, used, start, index, decimal_digits, needed, true)) continue;
        int result = shifted_hit(window, params[device].history_used, start >= 4 ? start - 4 : 0, 21,
                                 index, params[device].history_stride, params[device].history_shift,
                                 params[device].decimal_lengths, 21, true);
        if (result == 2) result = 1;
        if (result) {
            atomicOr(flag, result);
            if (result & 1) return;
        }
    }
}
