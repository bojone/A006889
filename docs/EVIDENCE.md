[English](EVIDENCE_EN.md) | 中文

# 证据索引与阅读方法

本项目提供两类证据：可以独立重算的数学证书，以及记录实际计算过程的原始日志与元数据。二者用途不同，不应相互替代。

## 1. 首先独立重算证书

如果只想确认结果而不审查数月过程，先运行：

```bash
./scripts/quickstart.sh
./scripts/reproduce_a21_certificate.sh
```

第一条验证构建、小样例、参考实现、文档和证据元数据，第二条直接计算 a21 的精确整数证书并应返回 `true`。证书不需要原始检查点，因此读者不必信任仓库中的日志。它独立证明候选位置存在目标零段；最小性还依赖生产扫描覆盖证据。

## 2. 命中及原始文件

- `results/a21-validation.json`：候选参数、CPU 检查、直接取余证书、原文件哈希和覆盖范围说明。
- `results/a21-hit.log`：命中前后的关键生产日志。
- `results/a21-cpu-inspection.log`：最终复审重新读取原始候选检查点的完整 CPU 输出，不是从 GPU 命中行复制的字符串。
- `results/reproduction-validation.json`：使用本开源包重新构建并复算 a21 证书的结果。
- `results/a21-direct-certificate.log`：原始直接取余进程的输出，含 `certificate evaluated in 1821.38 s` 和 `true`。
- `results/a21-rebuild-certificate.log`：开源包重新构建后的实际输出，含 `certificate evaluated in 1658.65 s` 和 `true`。
- `results/a18-python-certificate.log` 与 `results/a18-quickstart-certificate.log`：Python 参考实现及一键 18 零验证的实际输出。
- `results/a18-validation.json`：18 零回归、容量设置、逐字节一致性和 Python 参考证书。
- `results/a18-regression.log` 与 `results/a18-final-regression.log`：两次真实 GPU 命中及其最终复核输出。
- `results/workflow-validation.json`：小规模调度、元数据同步和第三次复核结果。
- `results/small-gpu-validation.json` 与 `results/small-gpu-regression.log`：无需大型输入的生产扫描器实测、32 次强制回溯、模校验和 1345 个指数的精确参考核验。
- `results/final-quickstart.log` 与 `results/final-small-gpu-regression.log`：全新 CPU 构建、完整 18 零证书及 C++20 GPU 构建的实际输出。
- `results/final-review-validation.json`：最终复审的实际检查项和结果，不把未重跑的项目写成已完成。

原始候选检查点约 15 GB，未放入仓库。若持有原文件，可同时检查其 SHA-256 和实际数字，具体命令见[复现指南](REPRODUCE.md)。

## 3. 原始生产日志与状态

`results/evidence/` 中保留了未改写的原始记录：

- `shared-interval-0.log`：约 3 MB 的生产段日志，包含周期性的指数、吞吐量、重平衡、模校验、保存点和最终命中。命中前最后一个定期样本为 `113072540792`，随后报告 `113074005823`。
- `shared-interval-1.log`：较早的运行/复核段，结束于 `105812650616`，不是当前主线的实时位置，不能用于替代 `shared-interval-0.log`。
- `shared-interval-status.json`：最终的 `candidate` 状态，说明生产已因命中停止自动切换。
- `interval-audit-plan.json`：原始区间计划。文件中的未来区间是计划，不是已经完成的覆盖。
- `verified-status.json` 与 `boundary-audit-status.json`：当时验证器使用的元数据，含历史 `pending` 状态。它们不是对全部覆盖范围的最终独立证明。
- `shared600-production.json`：生产运行元数据，含优化记录、恢复记录和历史错误字段。保留这些信息是为了可审计，而不是把每一次中间状态都描述成成功状态。
- `watch_third_checkpoint.log`：第三次独立复核记录。早期日志包含一个已经修复的输出错误；后续保存点的成功复核不受该历史错误影响。
- `watch_verified_sync.log`：验证边界的同步记录。

“未改写”指所收录的日志文件没有为美化项目而删节，不表示保存了整个研发过程中每一次进程的输出。`shared-interval-0.log` 也交错包含试跑和正式推进：可以看到指数 `48085008250` 的十进制位数错误、显存分配失败，以及一次 occupancy8 试跑在 `100064792288` 附近的模校验失败。后一事件后从 `100039359104` 回退重启，以每 SM 6 块的配置重新扫描；不要把所有试跑段都当成最终配置的一次连续成功运行。

特别地，`verified-status.json` 保留了 `coverage_complete=false`，`boundary-audit-status.json` 保留了历史 `state=running` 和 `pending=true`。这些原始字段没有被改成 `true`，也不能单独充当覆盖证明。双检和第三次复核使用同一 CPU 检查器的独立进程，不是两套不同的检查器实现；不同计算路线由标准模幂和直接取余证书提供。

原始文件里的绝对路径、PID 和当时二进制哈希用于来源核验，不应直接作为新机器上的运行配置。新的工作流请使用 `make_production_plan.py` 和 `start_production.py`。

## 4. 正确性与性能复核记录

- `occupancy7-repro.log`、`occupancy7-repro-validation.json`：最终内核配置的复跑样本及记录。
- `occupancy7-a18-validation.json`：最终内核的已知 18 零命中验证。
- `warpcarryAudit-validation.json`：进位修复相关区间的逐段检查与字节一致性记录。
- `earlycarry-model-validation.json`：最后 chunk 的精确 CPU 大整数模型检查。
- `decimal_digits_test.cpp`、`decimal-fix-crossing.log`、`decimal-fix-a18.log`：原始十进制位数测试、跨边界扫描与真实命中记录。可独立构建的版本已加入 `src/decimal_digits_test.cpp`。
- `odd-short-candidate-validation.json`、`odd-short-reverse-validation.json`、`odd-short-real-hit-validation.json`：奇数历史压缩的正反测速和真实命中检查。
- `compactodd-validation.json`、`compactthird-validation.json` 及相应 partition、a18 文件：历史压缩与设备分区检查。
- `precandidate-validation.json`、`precandidate-a18-validation.json` 及 partition7 正反向记录：预计算候选路径及真实命中检查。
- `graphfilter42-candidate-validation.json` 与 `graphfilter42-prefilter-validation.json`：42 步图过滤的候选与预过滤检查。
- `zero-lengths-candidate-validation.json` 及 reverse、device、a18 记录：零拷贝长度表的结果检查。
- `device-rebalance-validation.json`、`device-rebalance-step-test-data/validation.json` 与 `full8-validation.json`：设备重平衡、各批次步骤及全 8 卡调度验证。
- `asyncsave-test-data/validation.json`、`asyncsave-step-test-data/validation.json`、`saveoverlap-test-data/validation.json`、`peerpipe-final-forced-validation.json`、`alwayspipe-test-data/validation.json`：异步保存、流水线、强制回溯和各批次步骤检查。
- `work-conserving-test-data/`、`work-conserving-gap-test-data/`、`work-conserving-nested-gap-test-data/`、`work-conserving-active-gap-test-data/`：顺序采用、缺口填补、设备池和恢复场景的调度测试。

这些文件只覆盖其声明的测试范围，不应解读为对每个生产指数都进行了独立 CPU 证明。源码身份另见 `results/source-manifest.json`：生产入口及 22 个递归依赖源文件、CPU 检查器源码均与原运行目录逐字节一致。这里证明的是源码身份，不要求不同构建产生的二进制哈希相同。

## 5. 未采用方案的原始记录

`results/evidence/` 还包含：

- `stride48O7Screen-validation.json`；
- `group8Micro-validation.json`；
- `doublebufferScreen-validation.json` 与 `doublebufferReverse-validation.json`；
- `third60-sustained-validation.json`；
- `noprepassScreen-validation.json`：禁用 prepass 后速度比为 `0.8858582807546541`，对应约 11.4% 的下降；
- `dualtileScreenR3-validation.json`、`regtail1Screen-validation.json`、`peeltail1Screen-validation.json` 与 `prepass6Screen-validation.json`；
- `peelcarryScreen-validation.json`、`peelcarryReverseCheck-validation.json` 与 `early-online-review-validation.json`；
- `base18-static-validation.json`、`fp64-static-validation.json` 与 `batch-unroll-static-validation.json`。

它们用于核对性能文档中的测量与放弃理由。base18、FP64 和 BATCH 展开的记录是静态或模型评价，不是完整生产 GPU 测速；文档没有将这些结论冒充为实测扫描加速比。

## 6. 证据清单与完整性核验

`results/evidence/manifest.json` 收录 103 份原始文件的相对来源路径、大小和 SHA-256，并与当前原工作目录逐字节核对。清单本身是后来生成的索引，不是历史记录。原始元数据引用的 `shared-pair-test-data/runtime-candidate-validation.json` 当前未能取得，已在 `unavailable_references` 中明确标出，没有以新测试冒充或补造。

运行：

```bash
python3 scripts/verify_result.py
python3 scripts/checksums.py verify
```

第一条核验关键日志、候选参数、证书输出、保存点复核、生产源码和小规模回归；第二条校验项目源码、文档、日志和结果文件的 SHA-256。原始证据文件没有为消除历史错误或警告而修改。遇到历史字段时，应结合文件时间、后续日志和独立证书判断，而不是只看一个孤立的 `state` 值。
