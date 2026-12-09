#define TWOZEROS_TAIL_NO_MAIN
#include "twozeros_tail.cu"

__global__ void collect_small_digits(const u32 *digits, u64 padded, u64 used, u64 offset,
                                     u32 threshold, u64 *candidates, u32 *count) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= padded / GPU_CHUNK) return;
#ifdef TWOZEROS_DEBUG_LOCAL_KERNEL
    if (blockIdx.x == 0 && threadIdx.x == 0)
        printf("collect entry offset=%llu padded=%llu used=%llu\n",
               static_cast<unsigned long long>(offset), static_cast<unsigned long long>(padded),
               static_cast<unsigned long long>(used));
    if (chunk == offset / GPU_CHUNK)
        printf("collect chunk=%llu offset=%llu digit=%u used=%llu padded=%llu\n",
               static_cast<unsigned long long>(chunk), static_cast<unsigned long long>(offset),
               digits[physical_index(0)], static_cast<unsigned long long>(used),
               static_cast<unsigned long long>(padded));
#endif
    for (int i = 0; i < GPU_CHUNK; ++i) {
        u64 index = offset + chunk * GPU_CHUNK + i;
        if (index < offset || index >= used) continue;
#ifdef TWOZEROS_DEBUG_LOCAL_KERNEL
        if (index == offset)
            printf("first valid index=%llu digit=%u threshold=%u\n",
                   static_cast<unsigned long long>(index), digits[physical_index(index - offset)], threshold);
#endif
        if (digits[physical_index(index - offset)] < threshold) {
            u32 slot = atomicAdd(count, 1);
            if (slot < CANDIDATE_CAPACITY) candidates[slot] = index;
        }
    }
}

static std::vector<std::vector<u64>> sample_candidates(std::vector<DeviceState> &states,
                                                        u64 exponent, u32 threshold) {
    std::vector<std::vector<u64>> result(states.size());
    u64 used = (static_cast<u64>(std::floor(exponent * std::log10(2.0L))) + 9) / 9;
    for (DeviceState &state : states) {
        CUDA_CHECK(cudaSetDevice(state.id));
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemsetAsync(state.candidate_count, 0, sizeof(u32), state.stream));
        u32 blocks = static_cast<u32>((state.padded / GPU_CHUNK + 255) / 256);
        collect_small_digits<<<blocks, 256, 0, state.stream>>>(
            state.digits, state.padded, used, state.offset, threshold,
            state.candidates, state.candidate_count);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        u32 count;
        CUDA_CHECK(cudaMemcpy(&count, state.candidate_count, sizeof(u32), cudaMemcpyDeviceToHost));
        if (std::getenv("TWOZEROS_DEBUG_LOCAL")) {
            int stream_device = -1, current_device = -1;
            CUDA_CHECK(cudaStreamGetDevice(state.stream, &stream_device));
            CUDA_CHECK(cudaGetDevice(&current_device));
            std::cerr << "collect launch device=" << state.id << " stream_device=" << stream_device
                      << " current=" << current_device << " blocks=" << blocks
                      << " offset=" << state.offset << " count=" << count
                      << " count_ptr=" << state.candidate_count << " digits_ptr=" << state.digits << "\n";
        }
        if (count > CANDIDATE_CAPACITY)
            throw std::runtime_error("candidate buffer overflow: exponent=" +
                std::to_string(exponent) + " device=" + std::to_string(state.id) +
                " count=" + std::to_string(count) + " padded=" + std::to_string(state.padded) +
                " used=" + std::to_string(used));
        result[&state - states.data()].resize(count);
        if (count)
            CUDA_CHECK(cudaMemcpy(result[&state - states.data()].data(), state.candidates,
                                  count * sizeof(u64), cudaMemcpyDeviceToHost));
        if (std::getenv("TWOZEROS_DEBUG_LOCAL")) {
            std::cerr << "sample_candidates device=" << state.id << " offset=" << state.offset
                      << " padded=" << state.padded << " count=" << count << "\n";
            auto sorted = result[&state - states.data()];
            std::sort(sorted.begin(), sorted.end());
            std::ofstream out("gpu-right-" + std::to_string(state.id) + ".txt");
            for (u64 index : sorted) out << index << "\n";
        }
    }
    return result;
}

__device__ void multiply_window(u32 *window, int k, u64 carry) {
    for (int step = 0; step < k; ++step) {
#pragma unroll
        for (int i = 0; i < 11; ++i) {
            u64 product = static_cast<u64>(window[i]) * 2 + carry;
            window[i] = product % BASE;
            carry = product / BASE;
        }
    }
}

__global__ void local_backtrack_kernel(const u32 *digits, u64 used, u64 offset, u64 padded,
                                       const u64 *candidates, u32 count, int stride,
                                       const u64 *decimal_digits, int needed, int *flag) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= count || *flag) return;
    u64 index = candidates[slot];
    u64 start = index > 4 ? index - 4 : 0;
    u64 suffix_start = start > 4 ? start - 4 : 0;
    int size = static_cast<int>(start - suffix_start);
    if (start < offset || start + 9 > offset + padded) {
        atomicOr(flag, 2);
        return;
    }
    u32 original[11]{};
    u32 suffix[7]{};
    for (int i = 0; i < 9; ++i) {
        u64 position = start + i;
        if (position < used && position >= offset && position < offset + padded)
            original[i] = digits[physical_index(position - offset)];
    }
    for (int i = 0; i < size; ++i) {
        u64 position = suffix_start + i;
        if (position < used && position >= offset && position < offset + padded)
            suffix[i] = digits[physical_index(position - offset)];
    }
    const u32 powers[9] = {1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
    for (int k = 0; k < stride && !(*flag); ++k) {
        u64 carry = suffix[size] + static_cast<u64>(suffix[size + 1]) * BASE +
                    static_cast<u64>(suffix[size + 2]) * BASE * BASE;
        u128 remainder = 0, modulus = 1;
        for (int i = size - 1; i >= 0; --i) {
            remainder = remainder * BASE + suffix[i];
            modulus *= BASE;
        }
        if (suffix_start > 0 && remainder + (1ULL << k) >= modulus) {
            atomicOr(flag, 2);
            return;
        }
        u32 window[11];
#pragma unroll
        for (int i = 0; i < 11; ++i) window[i] = original[i];
        multiply_window(window, k, carry);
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
            } else {
                if (run >= needed && run_start < decimal_digits[k]) {
                    atomicOr(flag, 1);
                    return;
                }
                run = 0;
            }
        }
        if (run >= needed && run_start < decimal_digits[k]) {
            atomicOr(flag, 1);
            return;
        }
        u64 next_carry = 0;
        for (int i = 0; i < size + 3; ++i) {
            u64 product = static_cast<u64>(suffix[i]) * 2 + next_carry;
            suffix[i] = product % BASE;
            next_carry = product / BASE;
        }
    }
}

static int local_prefilter(std::vector<DeviceState> &states, u64 sample_exponent,
                           u64 extra_backward) {
    auto started = Clock::now();
    Parameters p = gpu_parameters();
    u64 flagged_exponent = sample_exponent - extra_backward;
    std::vector<DeviceState> work = states;
    for (DeviceState &state : work) state.digits = states[&state - work.data()].scratch;
    if (extra_backward) {
        for (DeviceState &state : work) {
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(state.digits, states[state.id].digits,
                                  state.padded * sizeof(u32), cudaMemcpyDeviceToDevice));
        }
        for (u64 remaining = extra_backward; remaining;) {
            u64 step = std::min<u64>(remaining, 34ULL);
            divide_gpu(work, 1ULL << step);
            remaining -= step;
        }
    }
    if (std::getenv("TWOZEROS_DEBUG_LOCAL") && !extra_backward) {
        u64 used = (static_cast<u64>(std::floor(flagged_exponent * std::log10(2.0L))) + 9) / 9;
        verify_gpu_checkpoint(states, used, flagged_exponent);
    }
    auto candidates = sample_candidates(extra_backward ? work : states, flagged_exponent, p.threshold);
    size_t total = 0;
    for (const auto &list : candidates) total += list.size();
    bool verify = std::getenv("TWOZEROS_VERIFY_LOCAL");
    if (!total && !verify) {
        std::cerr << "local_backtrack exponent=" << flagged_exponent
                  << " candidates=0 flag=0 seconds=" << seconds(started) << "\n";
        return 1;
    }
    if (!extra_backward) {
        for (DeviceState &state : work) {
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaMemcpy(state.digits, states[state.id].digits,
                                  state.padded * sizeof(u32), cudaMemcpyDeviceToDevice));
        }
    }
    divide_gpu(work, 1ULL << p.forward);
    u64 first = flagged_exponent - p.forward;
    u64 decimal_digits = static_cast<u64>(std::floor(first * std::log10(2.0L))) + 1;
    u64 used = (decimal_digits + 8) / 9;
    std::vector<u64> lengths(p.stride);
    for (int k = 0; k < p.stride; ++k)
        lengths[k] = static_cast<u64>(std::floor((first + k) * std::log10(2.0L))) + 1;
    int flags = 0;
    for (DeviceState &state : work) {
        int d = &state - work.data();
        CUDA_CHECK(cudaSetDevice(state.id));
        if (candidates[d].size())
            CUDA_CHECK(cudaMemcpy(state.candidates, candidates[d].data(),
                                  candidates[d].size() * sizeof(u64), cudaMemcpyHostToDevice));
        u64 *device_lengths;
        CUDA_CHECK(cudaMalloc(&device_lengths, lengths.size() * sizeof(u64)));
        CUDA_CHECK(cudaMemcpy(device_lengths, lengths.data(), lengths.size() * sizeof(u64),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemsetAsync(state.filter_flag, 0, sizeof(int), state.stream));
        if (candidates[d].size()) {
            u32 blocks = static_cast<u32>((candidates[d].size() + 255) / 256);
            local_backtrack_kernel<<<blocks, 256, 0, state.stream>>>(
                state.digits, used, state.offset, state.padded, state.candidates,
                static_cast<u32>(candidates[d].size()), p.stride, device_lengths, 21,
                state.filter_flag);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        int flag;
        CUDA_CHECK(cudaMemcpy(&flag, state.filter_flag, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(device_lengths));
        flags |= flag;
    }
    std::cerr << "local_backtrack exponent=" << flagged_exponent << " candidates=" << total
              << " flag=" << flags << " seconds=" << seconds(started) << "\n";
    if (verify && (flags & 1)) throw std::runtime_error("local backtrack false positive");
    return flags == 0 && !verify;
}

#ifndef TWOZEROS_LOCAL_NO_MAIN
int main(int argc, char **argv) {
    try {
        graph_capture_override = tail_capture_graph;
        backtrack_prefilter = local_prefilter;
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_local scan CHECKPOINT [--end N] [--threads N]"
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
