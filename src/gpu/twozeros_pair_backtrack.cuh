#pragma once

__global__ void pair_mg_correct(u32 *digits, u64 padded, u64 used, const CarryFunction *prefix,
                                u64 initial_carry, u64 digit_offset, u64 *candidates,
                                u32 *candidate_count, u32 threshold) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded / GPU_CHUNK;
    if (chunk >= chunks) return;
    u64 group = chunk / GPU_CHUNK;
    u64 lane = chunk % GPU_CHUNK;
    u64 incoming = chunk == 0 ? initial_carry : prefix[chunk - 1].carry;
    u64 position = digit_offset + chunk * GPU_CHUNK;
    for (int i = 0; i < GPU_CHUNK; ++i) {
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        if (incoming) {
            u64 sum = static_cast<u64>(digits[index]) + incoming;
            digits[index] = sum % BASE;
            incoming = sum / BASE;
        }
        if ((position < digit_offset + 4 || position + 4 >= digit_offset + padded) &&
            digits[index] < threshold) {
            u32 slot = atomicAdd(candidate_count, 1);
            if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
        }
    }
    for (int i = 1; i < GPU_CHUNK; ++i) {
        if (chunk * GPU_CHUNK + i >= used) continue;
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        if (!pair_zero_candidate(digits[index - GPU_CHUNK], digits[index], 9)) continue;
        u32 slot = atomicAdd(candidate_count, 1);
        if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
    }
}

__global__ void pair_division_apply(u32 *digits, u64 padded, u64 used, u64 digit_offset,
                                    u64 divisor, u64 *remainders, u64 *candidates,
                                    u32 *candidate_count, u32 threshold) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded / GPU_CHUNK;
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
        u64 position = digit_offset + chunk * GPU_CHUNK;
        if ((position < digit_offset + 4 || position + 4 >= digit_offset + padded) &&
            digit < threshold) {
            u32 slot = atomicAdd(candidate_count, 1);
            if (slot < CANDIDATE_CAPACITY) candidates[slot] = position + i;
        }
    }
    remainders[chunk] = remainder;
    for (int i = 1; i < GPU_CHUNK; ++i) {
        if (chunk * GPU_CHUNK + i >= used) continue;
        u64 index = group * GPU_GROUP + i * GPU_CHUNK + lane;
        if (!pair_zero_candidate(digits[index - GPU_CHUNK], digits[index], 9)) continue;
        u32 slot = atomicAdd(candidate_count, 1);
        if (slot < CANDIDATE_CAPACITY) candidates[slot] = digit_offset + chunk * GPU_CHUNK + i;
    }
}
