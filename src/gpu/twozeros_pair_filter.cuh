#pragma once

using u8 = std::uint8_t;

__host__ __device__ int pair_suffix_zeros(u32 value) {
    if (!value) return 9;
    int count = 0;
    while (value % 10 == 0) {
        ++count;
        value /= 10;
    }
    return count;
}

__host__ __device__ int pair_prefix_zeros(u32 value) {
    if (!value) return 9;
    int count = 0;
    u32 threshold = 100000000;
    while (value < threshold) {
        ++count;
        threshold /= 10;
    }
    return count;
}

__host__ __device__ bool pair_zero_candidate(u32 previous, u32 current, int needed) {
    if (needed < 9) return false;
    if (previous == 0 || current == 0) return true;
    if (current % 10) return false;
    int previous_suffix = pair_suffix_zeros(previous);
    int current_suffix = pair_suffix_zeros(current);
    if (previous_suffix + current_suffix >= needed) return true;
    if (previous >= 100000000) return false;
    return pair_prefix_zeros(previous) + current_suffix >= needed;
}

__global__ void pair_boundary_candidates(const u32 *digits, u64 used, u64 offset, u64 padded,
                                         int needed, u64 *candidates, u32 *candidate_count) {
    if (needed < 9 || padded < 2 * GPU_CHUNK) return;
    u64 boundaries = padded / GPU_CHUNK - 1;
    u64 index = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= boundaries) return;
    u64 pair = index + 1;
    u64 previous_pair = pair - 1;
    u64 current = (pair / GPU_CHUNK) * GPU_GROUP + pair % GPU_CHUNK;
    u64 previous = (previous_pair / GPU_CHUNK) * GPU_GROUP + previous_pair % GPU_CHUNK +
                   (GPU_CHUNK - 1) * GPU_CHUNK;
    if (!pair_zero_candidate(digits[previous], digits[current], needed)) return;
    u64 position = offset + pair * GPU_CHUNK;
    if (position >= used) return;
    u32 slot = atomicAdd(candidate_count, 1);
    if (slot < CANDIDATE_CAPACITY) candidates[slot] = position;
}

__global__ void pair_candidates(const u32 *digits, u64 used, u64 offset, u64 padded,
                                int needed, u32 threshold, u64 *candidates, u32 *candidate_count) {
    u64 index = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= padded || offset + index >= used) return;
    u32 digit = digits[physical_index(index)];
    bool candidate = needed < 9 ? digit < threshold
                                : index && pair_zero_candidate(digits[physical_index(index - 1)], digit, needed);
    u64 chunk_position = offset + index / GPU_CHUNK * GPU_CHUNK;
    if ((chunk_position < offset + 4 || chunk_position + 4 >= offset + padded) &&
        digit < threshold) candidate = true;
    if (!candidate) return;
    u32 slot = atomicAdd(candidate_count, 1);
    if (slot < CANDIDATE_CAPACITY) candidates[slot] = offset + index;
}

__host__ __device__ u8 pair_zero_info(u32 value) {
    if (!value) return 0x99;
    if (value >= 100000000 && value % 10) return 0;
    u8 suffix = pair_suffix_zeros(value);
    u8 prefix = pair_prefix_zeros(value);
    return static_cast<u8>((prefix << 4) | suffix);
}

__device__ bool pair_info_candidate(u8 previous, u8 current, int needed) {
    if (needed < 9) return false;
    if (previous == 0x99 || current == 0x99) return true;
    int current_suffix = current & 15;
    if (!current_suffix) return false;
    int previous_suffix = previous & 15;
    if (previous_suffix + current_suffix >= needed) return true;
    return (previous >> 4) + current_suffix >= needed;
}

__global__ void pair_info_candidates(const u8 *info, const u32 *digits, u64 used, u64 offset,
                                     u64 padded, int needed, u32 threshold, u64 *candidates,
                                     u32 *candidate_count) {
    u64 index = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= padded || offset + index >= used) return;
    bool candidate = false;
    if (needed < 9) {
        candidate = digits[physical_index(index)] < threshold;
    } else if (index) {
        candidate = pair_info_candidate(info[physical_index(index - 1)],
                                        info[physical_index(index)], needed);
    }
    u64 chunk_position = offset + index / GPU_CHUNK * GPU_CHUNK;
    if ((chunk_position < offset + 4 || chunk_position + 4 >= offset + padded) &&
        digits[physical_index(index)] < threshold) candidate = true;
    if (!candidate) return;
    u32 slot = atomicAdd(candidate_count, 1);
    if (slot < CANDIDATE_CAPACITY) candidates[slot] = offset + index;
}
