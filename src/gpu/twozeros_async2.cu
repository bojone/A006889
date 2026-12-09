#define TWOZEROS_MGPU_NO_MAIN
#include "twozeros_mgpu.cu"

struct TopResult {
    u64 used;
    u64 decimal_digits;
    int error;
    int padding;
    u64 expected;
    u32 top;
    u32 overflow;
};

struct PeerPrefixes {
    const CarryFunction *prefix[8];
    u64 chunks[8];
};

__global__ void reset_flags(u32 *candidate_count, int *filter_flag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *candidate_count = 0;
        *filter_flag = 0;
    }
}

__global__ void cross_carry(PeerPrefixes peers, u64 *incoming, int device) {
    if (blockIdx.x || threadIdx.x) return;
    u64 carry = 0;
    for (int d = 0; d < device; ++d) {
        CarryFunction total = peers.prefix[d][peers.chunks[d] - 1];
        carry = total.carry + (carry >= total.threshold);
    }
    *incoming = carry;
}

__global__ void correct_async(u32 *digits, u64 padded_size, const CarryFunction *prefix,
                              const u64 *initial_carry, u64 digit_offset, u64 *candidates,
                              u32 *candidate_count, u32 threshold) {
    u64 chunk = static_cast<u64>(blockIdx.x) * blockDim.x + threadIdx.x;
    u64 chunks = padded_size / GPU_CHUNK;
    if (chunk >= chunks) return;
    u64 group = chunk / GPU_CHUNK;
    u64 lane = chunk % GPU_CHUNK;
    u64 incoming = chunk == 0 ? *initial_carry : prefix[chunk - 1].carry;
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

__global__ void filter_async(const u32 *digits, u64 used_bound, u64 digit_offset,
                             u64 local_padded, u64 decimal_digits, int needed,
                             const u64 *candidates, const u32 *candidate_count, int *flag) {
    u32 slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (*candidate_count > CANDIDATE_CAPACITY) {
        if (slot == 0) atomicOr(flag, 4);
        return;
    }
    if (slot >= *candidate_count || (*flag & 1)) return;
    u64 index = candidates[slot];
    if (index >= used_bound) return;
    bool near_left_boundary = digit_offset && index < digit_offset + 4;
    bool near_right_boundary = digit_offset + local_padded < used_bound &&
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
        if (mg_decimal_digit(digits, used_bound, digit_offset, position) == 0) {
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

__global__ void summarize_top(const u32 *digits, u64 local_start, u64 local_padded,
                              u64 digit_offset, u64 expected_digits, TopResult *result) {
    __shared__ u64 highest[256];
    u64 index = local_start + threadIdx.x;
    u64 found = 0;
    while (index < local_padded) {
        if (digits[physical_index(index)]) found = digit_offset + index + 1;
        index += blockDim.x;
    }
    highest[threadIdx.x] = found;
    __syncthreads();
    for (int offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset)
            highest[threadIdx.x] = max(highest[threadIdx.x], highest[threadIdx.x + offset]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        u64 used = highest[0];
        u64 top_index = physical_index(used - 1 - digit_offset);
        u32 top = digits[top_index];
        u64 decimal_digits = (used - 1) * 9 + 1;
        while (top >= 10) {
            ++decimal_digits;
            top /= 10;
        }
        result->used = used;
        result->decimal_digits = decimal_digits;
        result->error = decimal_digits != expected_digits;
    }
}

static void pipeline_scan(const std::string &path, u64 end, int threads, u64 checkpoint_interval,
                          double time_limit, int requested_devices) {
    Parameters p = gpu_parameters();
    auto [exponent, host_digits] = load(path);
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
    std::vector<u64 *> incoming(device_count);
    std::vector<TopResult *> device_results(device_count);
    int *pinned_flags = nullptr;
    TopResult *pinned_result = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pinned_flags, device_count * sizeof(int), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&pinned_result, sizeof(TopResult), cudaHostAllocPortable));
    for (int d = 0; d < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMalloc(&incoming[d], sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&device_results[d], sizeof(TopResult)));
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
    upload_balanced(states, host_digits, used, threads);
    if (gpu_backtrack(states, exponent, threads, path)) return;
    std::cerr << "pipeline gpus=" << device_count << " threads=" << threads << "\n";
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
        PeerPrefixes peers{};
        for (int d = 0; d < device_count; ++d) {
            DeviceState &state = states[d];
            u64 chunks = state.padded / GPU_CHUNK;
            u32 blocks = static_cast<u32>((chunks + 255) / 256);
            peers.prefix[d] = state.prefix;
            peers.chunks[d] = chunks;
            CUDA_CHECK(cudaSetDevice(d));
            reset_flags<<<1, 32, 0, state.stream>>>(state.candidate_count, state.filter_flag);
            local_multiply<<<blocks, 256, 0, state.stream>>>(state.digits, state.padded,
                                                             state.functions, GPU_MULTIPLIER);
            CUDA_CHECK(cub::DeviceScan::InclusiveScan(state.scan_storage, state.scan_bytes,
                                                       state.functions, state.prefix, compose,
                                                       static_cast<int>(chunks), state.stream));
            CUDA_CHECK(cudaEventRecord(state.event, state.stream));
        }
        for (int d = 0; d < device_count; ++d) {
            DeviceState &state = states[d];
            CUDA_CHECK(cudaSetDevice(d));
            for (int lower = 0; lower < d; ++lower)
                CUDA_CHECK(cudaStreamWaitEvent(state.stream, states[lower].event, 0));
            cross_carry<<<1, 32, 0, state.stream>>>(peers, incoming[d], d);
            u64 chunks = state.padded / GPU_CHUNK;
            u32 blocks = static_cast<u32>((chunks + 255) / 256);
            correct_async<<<blocks, 256, 0, state.stream>>>(state.digits, state.padded, state.prefix,
                                                             incoming[d], state.offset, state.candidates,
                                                             state.candidate_count, p.threshold);
        }
        u64 used_bound = (static_cast<u64>(std::floor((exponent + p.stride) *
                           std::log10(2.0L))) + 9) / 9;
        u64 decimal_digits = static_cast<u64>(std::floor((exponent + p.stride) *
                               std::log10(2.0L))) + 1;
        DeviceState &last = states.back();
        u64 local_copy_start = (used - 1) / GPU_GROUP * GPU_GROUP - last.offset;
        CUDA_CHECK(cudaSetDevice(last.id));
        summarize_top<<<1, 256, 0, last.stream>>>(last.digits, local_copy_start, last.padded,
                                                   last.offset, decimal_digits, device_results.back());
        CUDA_CHECK(cudaMemcpyAsync(pinned_result, device_results.back(), sizeof(TopResult),
                                   cudaMemcpyDeviceToHost, last.stream));
        for (DeviceState &state : states) {
            CUDA_CHECK(cudaSetDevice(state.id));
            filter_async<<<4096, 256, 0, state.stream>>>(state.digits, used_bound, state.offset,
                                                         state.padded, decimal_digits, p.filtered,
                                                         state.candidates, state.candidate_count,
                                                         state.filter_flag);
            CUDA_CHECK(cudaMemcpyAsync(pinned_flags + (&state - states.data()), state.filter_flag,
                                       sizeof(int), cudaMemcpyDeviceToHost, state.stream));
            CUDA_CHECK(cudaEventRecord(state.event, state.stream));
        }
        for (DeviceState &state : states) {
            CUDA_CHECK(cudaSetDevice(state.id));
            CUDA_CHECK(cudaEventSynchronize(state.event));
        }
        int flagged = 0;
        for (int d = 0; d < device_count; ++d) flagged |= pinned_flags[d];
        if (flagged & 4) throw std::runtime_error("GPU candidate buffer overflow");
        if (pinned_result->error) {
            std::cerr << "pipeline digit length mismatch at exponent=" << exponent + p.stride
                      << " expected=" << decimal_digits << " actual=" << pinned_result->decimal_digits
                      << " used=" << pinned_result->used << " old_used=" << used << "\n";
            throw std::runtime_error("pipeline digit length mismatch");
        }
        used = pinned_result->used;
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
                      << " digits=" << pinned_result->decimal_digits << " iterations=" << iterations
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
    double loop_seconds = seconds(start);
    if (!std::getenv("TWOZEROS_BENCHMARK")) {
        download_all(states, used, threads, host_digits);
        save(path, host_digits, exponent);
    }
    std::cerr << "stopped at exponent=" << exponent << " covered_through=" << exponent + p.backward
              << " after " << iterations << " iterations, " << backtracks << " backtracks and "
              << loop_seconds << " search seconds, " << seconds(start) << " total seconds\n";
}

#ifndef TWOZEROS_ASYNC2_NO_MAIN
int main(int argc, char **argv) {
    try {
        if (argc < 3 || std::string(argv[1]) != "scan") {
            std::cerr << "usage: twozeros_pipeline scan CHECKPOINT [--end N] [--threads N]"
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
        pipeline_scan(path, end, threads, checkpoint_interval, time_limit, devices);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}

#endif
