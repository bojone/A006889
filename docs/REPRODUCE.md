[English](REPRODUCE_EN.md) | 中文

# 复现指南

## 1. 依赖

本次实际验证的环境为 Ubuntu 22.04.5、g++ 11.4、CMake 3.22.1、OpenMP 4.5、GMP `libgmp.so.10` 和 Python 3.12。CUDA 构建使用 CUDA 12.8.93，目标为 `sm_90`。CPU 工具使用 C++17，CUDA 目标使用 C++20，以符合流水线 lambda 对结构化绑定的捕获。为兼容 CMake 3.22，CUDA 标准通过编译选项 `-std=c++20` 显式设置。

CPU 源码直接声明所需的 GMP C 接口，因此当前环境只需 GMP 运行库，不依赖 GMP 头文件。CMake 也会查找带版本号的 `libgmp.so.10`，以适应没有 `libgmp.so` 开发链接的系统。

除特别说明外，以下命令均在项目根目录执行，路径也以该目录为基准。

## 2. 快速验证与构建 CPU 工具

推荐先运行一条命令：

```bash
./scripts/quickstart.sh
```

它会构建 CPU 工具，检查 10 个标准/直接取余小样例、78 个十进制位数用例、2 个 Python 参考样例、4 个 Python 无效输入用例和 3 个 Python 小范围首次命中，并核对结果元数据、中英文文档及调度配置。其中 14 个十进制边界用例另用 100 位精度的 Python `Decimal` 独立复核，小范围搜索逐一检查 301 个真实幂。不需要 GPU 或大型检查点。若还要执行完整的 18 零直接取余证书，可运行：

```bash
./scripts/quickstart.sh --with-a18
```

项目也提供 `.github/workflows/ci.yml`，在普通 Ubuntu 环境执行同一条快速验证命令；大型 GPU 扫描和 a21 大证书不在托管 CI 中执行。

若只需要构建，可运行：

```bash
./scripts/build.sh
```

生成：

- `build/twozeros`：CPU 检查、转换和标准模幂证书；
- `build/twozeros_direct`：直接取余证书；
- `build/decimal_digits_test`：十进制位数回归测试。

可以用 `BUILD_DIR` 指定其他构建目录，用 `BUILD_JOBS` 指定并行编译任务数。

## 3. 核验紧凑结果文件

```bash
python3 scripts/verify_result.py
```

预期输出为：

```text
compact result metadata verified; no large checkpoint was read
```

这一步核对结果 JSON、零段、十进制位数、生产命中、CPU 检查输出、两次 a21 证书日志、第三次保存点复核、18 零回归、生产源码和小规模 GPU 记录，并逐文件检查原始证据清单。它不会重新计算大整数证书，也不会把保存点检查当成逐指数证明。

核对项目文件的完整性：

```bash
python3 scripts/checksums.py verify
```

如果修改了源码、文档或证据文件，可用 `python3 scripts/checksums.py update` 重新生成 `results/SHA256SUMS`，然后再次执行 `verify`。清单不包含 `build/`、`.git/`、Python 缓存和清单自身。

## 4. CPU 与小规模回归

### 小范围 Python 搜索

```bash
python3 src/a006889.py scan 0 1600 --zeros 1
```

应依次得到[首页](../README.md)表中的前 6 项，用于快速检查数列定义、最低位编号和最小指数判定，不需要 GPU 或检查点。

### 18 零 CPU 回归

```bash
./scripts/reproduce_a18_certificate.sh
```

脚本检查输出必须为 `true`。本次硬件上的参考耗时约为 41 秒。它验证：

$`a(18)=4627233991`$、位置 `7346572`、长度 18。

也可以用最初的 Python 实现检查同一个判定：

```bash
python3 src/a006889.py check 4627233991 7346572 18
```

输出应为 `True`。Python 标准库、C++ 模幂和 C++ 直接取余使用相同的数学条件，不是三套不同的定义。Python 版主要用于提供可读性，完整 18 零模幂验证在本任务中耗时 3650.140 秒，明显慢于 C++ 直接取余；首次 900 秒工具超时没有产生结果，随后以不限时任务完成。

## 5. 21 零直接取余证书

```bash
./scripts/reproduce_a21_certificate.sh
```

脚本执行：

```bash
./build/twozeros_direct certificate 113074005823 24190120868 21
```

预期最后输出 `true`。原始直接取余证书时间为 1821.38 秒；使用本开源包重新构建并复跑的时间为 1658.65 秒，结果同样为 `true`。运行时需要数十 GB 内存。标准模幂命令也保留在 `build/twozeros` 中，但大输入下更慢，不是首选复现路径。

证书只由三个整数参数确定，不需要原始 15 GB 检查点，因此这部分可以完全独立复现。

## 6. 构建 GPU 扫描器

```bash
CUDACXX=/usr/local/cuda-12.8/bin/nvcc ./scripts/build.sh -DENABLE_CUDA=ON
```

如果 `nvcc` 已在 `PATH` 中，可以省略 `CUDACXX`。也可以直接传入：

```bash
./scripts/build.sh -DENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
```

构建目标为 `twozeros_gpu` 和回归用 `twozeros_a18`。构建时启用 OpenMP 宿主编译和 `-fext-numeric-literals`，分别满足线程与 `__float128` 字面量需求。

### 无需大型输入的小规模 GPU 测试

```bash
./scripts/reproduce_small_gpu.sh
```

脚本从指数 0 构造初始检查点，使用一张 GPU、两个主机线程和每 16 步一次的保存，强制逐批执行回溯。请求结束指数为 1000；由于每批包含 16 个 42 步乘法，最终样本为 1344。脚本核验最终检查点、GPU 模校验和 CPU 检查，并用 Python 精确检查指数 0 到 1344 的每个实际幂。预期末行是：

```text
small_gpu_verification_passed exponent=1344 backtracks=32 exact_exponents=1345
```

这个测试同时覆盖生产乘法和回溯路径，但只有 21 零无命中场景；真实命中由下面的 18 零回归覆盖。历史输出保存在 `results/small-gpu-regression.log`，机器可读记录见 `results/small-gpu-validation.json`。测试文件默认写入 `build/small-gpu/`，不依赖外部大检查点。

## 7. 18 零 GPU 真实命中回归

回归输入约 619 MB，不放入 GitHub。准备原验证保存点 `a18-earlycarrySync-valid.chk` 后，先复制，避免扫描过程修改唯一原件：

```bash
cp /path/to/a18-earlycarrySync-valid.chk ./a18-work.chk
./scripts/reproduce_a18_gpu.sh ./a18-work.chk
```

脚本默认使用两张 GPU、四个主机线程，输出应包含：

```text
FOUND exponent=4627233991 zero_position=7346572 run_length=18 context_high_to_low=953926361813000000000000000000538532502922
```

生成的命中文件为 `a18-work.chk.found`。本次回归命中文件与原验证文件逐字节一致，日志见 `results/a18-regression.log`。

`twozeros_a18` 的候选容量为 $`2^{24}`$，因为初始候选数为 `15477779`，超过默认生产容量 $`2^{22}`$。生产 `twozeros_gpu` 不采用这个回归专用改动。

## 8. 检查原始大型检查点

若持有原始 15 GB 文件：

```bash
python3 scripts/verify_result.py --checkpoint /path/to/convert100.chk.found
./scripts/inspect_checkpoint.sh /path/to/convert100.chk.found 21
```

第一条验证文件大小和 SHA-256，第二条重新检查实际数字。两条命令都不改写文件。

## 9. 运行生产扫描

```bash
cp /path/to/input.chk ./input-work.chk
./scripts/reproduce_gpu_scan.sh ./input-work.chk 120000000000
```

脚本要求显式给出结束指数，默认使用 8 张 GPU、12 个主机线程和每 1200000 步保存一次。可用 `DEVICES`、`THREADS`、`CHECKPOINT_INTERVAL` 和 `SECONDS` 环境变量调整。扫描器会更新输入检查点，因此必须操作副本。

生产扫描固定查找 21 个零，不提供 `--target` 选项。`END` 不是本次命中的自动证明；命中后仍需执行 CPU 检查与数学证书。

## 10. 重建调度与复核工作流

`scripts/production/` 包含区间调度、双检、第三次复核、未来区间观察和元数据同步代码。准备工作目录：

```bash
python3 scripts/make_production_plan.py \
  --work /path/to/new-empty-workdir \
  --checkpoint /path/to/input.chk \
  --end 120000000000
```

该脚本复制输入检查点与 Python 模块，链接已构建的扫描器和 CPU 检查器，以起始检查点初始化 `a21.chk`，并生成 `interval-audit-plan.json`。为避免覆盖数据，目标目录必须为空。

先检查调度配置：

```bash
cd /path/to/new-empty-workdir
python3 shared_work_conserving.py interval-audit-plan.json --dry-run
```

实际启动 manager 和复核 watcher：

```bash
python3 /path/to/project/scripts/start_production.py /path/to/new-empty-workdir
```

启动器写入当前 manager PID 与二进制哈希，保留已有的验证元数据，启动四个 watcher，并在 manager 退出时清理自己启动的 watcher。它不会复用旧 PID 或启动第二个生产实例。候选文件出现后应停止自动切换，先执行独立 CPU 证书。不要依据未来区间的文件名推断覆盖已经完成。

## 11. 常见限制

- 没有 CUDA 时仍可构建并运行全部 CPU 验证功能。
- 其他 GPU 架构需要调整 `CMakeLists.txt` 中的 `CUDA_ARCHITECTURES` 和源码的共享内存假设，不能直接沿用性能数据。
- 原始大型检查点与中间快照不随仓库分发；完整生产日志、原始配置和验证记录已选入 `results/evidence/`，索引见 `docs/EVIDENCE.md`。
- 代码仓库已公开在 [bojone/A006889](https://github.com/bojone/A006889)；OEIS 扩展需按官方流程提交并审核，脚本不会自动修改该页面。
