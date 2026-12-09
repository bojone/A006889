#include <functional>

#if !defined(TWOZEROS_ZERO_COPY_LENGTHS) || !defined(TWOZEROS_BATCH_RESULTS) || \
    !defined(TWOZEROS_BATCH_FLAGS) || !defined(TWOZEROS_DIRECT_FILTER)
#error "graph pipeline requires the production batch-result and zero-copy layout"
#endif

static void graph_scan_pipeline(const std::string &path, u64 end, int threads,
                                u64 checkpoint_interval, double time_limit,
                                int requested_devices) {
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
    constexpr u64 rebalance_capacity = (REBALANCE_INTERVAL + 31) / 32;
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
    GraphParams *host_params[2]{};
    int *pinned_flags[2]{};
    TopResult *pinned_result[2]{};
    u64 *host_lengths[2]{};
    std::vector<u64 *> history_lengths[2];
    for (int slot = 0; slot < 2; ++slot) {
        CUDA_CHECK(cudaHostAlloc(&host_params[slot], BATCH * 8 * sizeof(GraphParams),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&pinned_flags[slot], BATCH * device_count * sizeof(int),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&pinned_result[slot], BATCH * sizeof(TopResult),
                                 cudaHostAllocPortable));
        CUDA_CHECK(cudaHostAlloc(&host_lengths[slot], BATCH * p.stride * sizeof(u64),
                                 cudaHostAllocPortable | cudaHostAllocMapped));
        history_lengths[slot].assign(device_count, nullptr);
    }
    for (int d = 0; d < device_count; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMalloc(&incoming[d], sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&device_results[d], BATCH * sizeof(TopResult)));
        CUDA_CHECK(cudaMalloc(&device_params[d], BATCH * 8 * sizeof(GraphParams)));
        u64 status_size = ((states[d].capacity / GPU_CHUNK + FUSED_THREADS - 1) /
                           FUSED_THREADS + 1) * sizeof(u64) * BATCH;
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
        for (int slot = 0; slot < 2; ++slot) {
            void *mapped_lengths = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&mapped_lengths,
                                                host_lengths[slot] + (BATCH - 1) * p.stride, 0));
            history_lengths[slot][d] = static_cast<u64 *>(mapped_lengths);
        }
    }
    cudaEvent_t done[2], growth_event;
    CUDA_CHECK(cudaSetDevice(0));
    for (int slot = 0; slot < 2; ++slot)
        CUDA_CHECK(cudaEventCreateWithFlags(&done[slot], cudaEventDisableTiming));
    CUDA_CHECK(cudaSetDevice(states.back().id));
    CUDA_CHECK(cudaEventCreateWithFlags(&growth_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaSetDevice(0));
    upload_balanced(states, host_digits, used, threads);
    if (gpu_backtrack(states, exponent, threads, path, 0, fused_backtrack_step,
                      filter_initial_candidates)) return;
    CarryPeers peers{};
    for (int d = 0; d < device_count; ++d) {
        peers.carry[d] = states[d].division_remainders;
        peers.status[d] = fused_status[d];
#ifdef TWOZEROS_EARLY_CARRY
        peers.early_safe[d] = states[d].early_carry_safe;
#endif
    }
    GraphCapture captures[2] = {
        GraphCapture{states, peers, device_params, host_params[0], pinned_flags[0],
                     pinned_result[0], device_results, finish, incoming},
        GraphCapture{states, peers, device_params, host_params[1], pinned_flags[1],
                     pinned_result[1], device_results, finish, incoming},
    };
    cudaGraphExec_t exec[2]{};
    bool ready[2]{}, pending[2]{};
    u64 pending_exponents[2]{};
    std::cerr << "graph gpus=" << device_count << " threads=" << threads << " pipeline_slots=2\n";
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
    std::function<bool(int)> process;
    process = [&](int slot) -> bool {
        if (!pending[slot]) return false;
        CUDA_CHECK(cudaSetDevice(0));
#ifdef TWOZEROS_HOST_TIMING
        auto before_wait = Clock::now();
#endif
        CUDA_CHECK(cudaEventSynchronize(done[slot]));
        pending[slot] = false;
#ifdef TWOZEROS_HOST_TIMING
        host_graph_seconds += std::chrono::duration<double>(Clock::now() - before_wait).count();
        host_sync_time = Clock::now();
        host_have_sync = true;
#endif
        TopResult *results = pinned_result[slot];
        for (int step = 0; step < BATCH; ++step) {
            if (results[step].error) {
                if (process(1 - slot)) return true;
                std::cerr << "pipeline digit length mismatch at exponent="
                          << pending_exponents[slot] - (BATCH - 1 - step) * p.stride
                          << " actual=" << results[step].decimal_digits
                          << " expected=" << results[step].expected
                          << " used=" << results[step].used << " top=" << results[step].top
                          << " overflow=" << results[step].overflow << "\n";
                throw std::runtime_error("pipeline digit length mismatch");
            }
        }
        used = results[BATCH - 1].used;
        for (int step = 0; step < BATCH; ++step) {
            int flagged = 0;
            for (int d = 0; d < device_count; ++d)
                flagged |= pinned_flags[slot][d * BATCH + step];
            if (std::getenv("TWOZEROS_TEST_BATCH_BACKTRACK")) {
#ifdef TWOZEROS_TEST_FIRST_BACKTRACK
                flagged = step == 0;
#else
                flagged = 1;
#endif
            }
            if (flagged & 4) throw std::runtime_error("pipeline candidate buffer overflow");
            bool needs_backtrack = flagged & 1;
            if ((flagged & 2) && !needs_backtrack) {
                if (process(1 - slot)) return true;
                needs_backtrack = step + 1 == BATCH
                    ? boundary_has_filtered(states, used, exponent, p.filtered) : true;
            }
            if (needs_backtrack) {
                ++backtracks;
                if (process(1 - slot)) return true;
                u64 flagged_exponent = pending_exponents[slot] - (BATCH - 1 - step) * p.stride;
                if (gpu_backtrack(states, exponent, threads, path, exponent - flagged_exponent,
                                  fused_backtrack_step, filter_initial_candidates)) {
                    if (save_task.valid()) save_task.get();
                    return true;
                }
            }
        }
        return false;
    };
    auto drain = [&]() -> bool {
        int first = pending[0] && pending[1]
            ? (pending_exponents[0] < pending_exponents[1] ? 0 : 1) : (pending[0] ? 0 : 1);
        return process(first) || process(1 - first);
    };
    while (true) {
        int slot = (iterations / BATCH) & 1;
        if (process(slot)) return;
        bool time_up = time_limit > 0 && seconds(start) >= time_limit;
        bool save_checkpoint = checkpoint_interval && iterations &&
                               iterations % checkpoint_interval == 0;
        bool rebalance = iterations && iterations % REBALANCE_INTERVAL == 0;
        if (save_checkpoint || rebalance || time_up || exponent >= end || graph_stop_requested) {
            if (drain()) return;
            if (save_checkpoint) {
                if (save_task.valid()) save_task.get();
                download_all(states, used, threads, host_digits);
                verify_gpu_checkpoint(states, used, exponent);
                u64 saved_exponent = exponent;
                std::vector<u32> *save_digits = &host_digits;
                save_task = std::async(std::launch::async, [&, save_digits, saved_exponent] {
                    auto save_started = Clock::now();
#ifdef TWOZEROS_TEST_SAVE_DELAY
                    std::this_thread::sleep_for(std::chrono::milliseconds(TWOZEROS_TEST_SAVE_DELAY));
#endif
                    save(path, *save_digits, saved_exponent, true);
                    std::string message = "checkpoint saved at exponent=" +
                        std::to_string(saved_exponent) + " covered_through=" +
                        std::to_string(saved_exponent + p.backward) + " save_seconds=" +
                        std::to_string(seconds(save_started));
                    std::cerr << message << std::endl;
                });
            }
            if (rebalance) {
#ifndef TWOZEROS_SAVE_OVERLAP
                if (save_task.valid()) save_task.get();
#endif
                rebalance_direct(states, used);
#ifdef TWOZEROS_SAVE_OVERLAP
                std::cerr << "rebalance_direct completed exponent=" << exponent
                          << " iterations=" << iterations << "\n";
#endif
            }
            if (time_up || exponent >= end || graph_stop_requested) break;
        }
        u64 last_sample = exponent + BATCH * p.stride;
        u64 final_used = (pow2_decimal_digits(last_sample) + 8) / 9;
        u64 required = (final_used + 2 + GPU_GROUP - 1) / GPU_GROUP * GPU_GROUP;
        u64 padded = 0;
        for (const DeviceState &state : states) padded += state.padded;
        while (required > padded) {
            CUDA_CHECK(cudaSetDevice(states.back().id));
            CUDA_CHECK(cudaMemsetAsync(states.back().digits + states.back().padded, 0,
                                       GPU_GROUP * sizeof(u32), states.back().stream));
            CUDA_CHECK(cudaEventRecord(growth_event, states.back().stream));
            CUDA_CHECK(cudaStreamWaitEvent(states[0].stream, growth_event, 0));
            states.back().padded += GPU_GROUP;
            padded += GPU_GROUP;
        }
        if (!ready[slot]) {
            update_graph(exec[slot], captures[slot], ready[slot]);
            ++graph_updates;
        }
        for (int step = 0; step < BATCH; ++step) {
            u64 sample = exponent + (step + 1) * p.stride;
            u64 previous = exponent + step * p.stride;
            u64 used_bound = (pow2_decimal_digits(sample) + 8) / 9;
            u64 previous_used = (pow2_decimal_digits(previous) + 8) / 9;
            u64 decimal_digits = pow2_decimal_digits(sample);
            if (step + 1 == BATCH) {
                u64 first = sample - p.forward;
                for (int k = 0; k < p.stride; ++k)
                    host_lengths[slot][step * p.stride + k] = pow2_decimal_digits(first + k);
            }
            for (int d = 0; d < device_count; ++d) {
                int index = step * 8 + d;
                host_params[slot][index].padded = states[d].padded;
                host_params[slot][index].offset = states[d].offset;
                host_params[slot][index].used_bound = used_bound;
                host_params[slot][index].decimal_digits = decimal_digits;
                host_params[slot][index].local_start = d == device_count - 1
                    ? (previous_used - 1) / GPU_GROUP * GPU_GROUP - states[d].offset : 0;
                host_params[slot][index].generation = iterations + step + 1;
                host_params[slot][index].multiplier = GPU_MULTIPLIER;
                host_params[slot][index].history = nullptr;
                host_params[slot][index].decimal_lengths = nullptr;
                host_params[slot][index].history_used = 0;
                host_params[slot][index].history_padded = 0;
                host_params[slot][index].history_stride = 0;
                host_params[slot][index].history_shift = 0;
                int history_back = 0;
#ifdef TWOZEROS_FOURTH_HISTORY
                history_back = step % 4;
#elif defined(TWOZEROS_THIRD_HISTORY)
                history_back = step % 3;
#elif defined(TWOZEROS_ODD_HISTORY)
                history_back = (step & 1) && step + 1 < BATCH;
#endif
                host_params[slot][index].history_advance = history_back * p.stride;
#ifdef TWOZEROS_DIRECT_CANDIDATES
                host_params[slot][index].left_boundary = d
                    ? states[d - 1].boundary_digits + step * 32 : nullptr;
                host_params[slot][index].right_boundary = d == device_count - 1
                    ? nullptr : states[d + 1].boundary_digits + step * 32 + 16;
#elif defined(TWOZEROS_SPARSE_BACKTRACK)
                host_params[slot][index].left_boundary = d
                    ? states[d - 1].sparse_joined + step * 2 * GPU_GROUP : nullptr;
                host_params[slot][index].right_boundary = d == device_count - 1
                    ? nullptr : states[d + 1].sparse_joined + step * 2 * GPU_GROUP;
#else
                host_params[slot][index].left_boundary = d
                    ? states[d].boundary_digits + (step - history_back) * 2 * GPU_GROUP : nullptr;
                host_params[slot][index].right_boundary = d == device_count - 1
                    ? nullptr : states[d + 1].boundary_digits + (step - history_back) * 2 * GPU_GROUP;
#endif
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
                host_params[slot][index].history = histories[step - history_back];
#else
                host_params[slot][index].history = states[d].digits;
#endif
                host_params[slot][index].decimal_lengths = history_lengths[slot][d];
                host_params[slot][index].history_used = history_back
                    ? (pow2_decimal_digits(sample - history_back * p.stride) + 8) / 9
                    : used_bound;
                host_params[slot][index].history_padded = states[d].padded;
                host_params[slot][index].history_stride = p.stride;
                host_params[slot][index].history_shift = -p.forward + history_back * p.stride;
            }
        }
#ifdef TWOZEROS_HOST_TIMING
        auto host_before_launch = Clock::now();
        if (host_have_sync)
            host_between_seconds += std::chrono::duration<double>(host_before_launch - host_sync_time).count();
#endif
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaGraphLaunch(exec[slot], states[0].stream));
        CUDA_CHECK(cudaEventRecord(done[slot], states[0].stream));
        pending_exponents[slot] = last_sample;
        pending[slot] = true;
        exponent = last_sample;
        iterations += BATCH;
#ifdef TWOZEROS_HOST_TIMING
        host_launch_seconds += std::chrono::duration<double>(Clock::now() - host_before_launch).count();
        ++host_batches;
#endif
        auto now = Clock::now();
        if (seconds(last_report) >= 60) {
            double elapsed = seconds(start);
            std::cerr << "exponent=" << exponent << " covered_through=" << exponent + p.backward
                      << " digits=" << pinned_result[slot][BATCH - 1].decimal_digits
                      << " iterations=" << iterations << " backtracks=" << backtracks
                      << " graph_updates=" << graph_updates
                      << " iter/s=" << iterations / elapsed
                      << " elapsed_s=" << static_cast<u64>(elapsed) << std::endl;
            last_report = now;
        }
    }
    if (drain()) return;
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
