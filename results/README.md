[English](README_EN.md) | 中文

# 结果文件说明

## 核心证据

原始生产段日志、配置与复核记录另存于 `evidence/`，阅读入口为 `docs/EVIDENCE.md`。这些原始文件用于审计真实计算过程，不是供新机器直接执行的配置。项目审查与修订记录见 `docs/AUDIT.md`。文中项目相对路径均以仓库根目录为基准。

- `a21-validation.json`：候选指数、位置、零段长度、CPU 检查、直接取余证书、文件哈希与覆盖范围说明。
- `a21-hit.log`：生产命中前后的关键日志，保留最后一次定期报告和唯一一份生产命中。
- `a21-cpu-inspection.log`：最终复审时重新读取原始候选文件的完整 CPU 检查输出。
- `a18-regression.log`、`a18-final-regression.log`：使用开源构建执行的两次真实 18 零 GPU 命中日志。
- `a18-validation.json`：回归容量、实际候选数和逐字节一致性结果。
- `workflow-validation.json`：小规模 manager、元数据同步和第三次复核结果。
- `reproduction-validation.json`：使用本开源包重新构建并计算 a21 证书的实际结果。
- `a21-direct-certificate.log`：原始直接取余证书的实际输出。
- `a21-rebuild-certificate.log`：开源包重新构建后的实际证书输出。
- `a18-python-certificate.log`、`a18-quickstart-certificate.log`：Python 参考证书与一键回归的实际输出。
- `small-gpu-validation.json`、`small-gpu-regression.log`：无需大型输入的生产 GPU 小规模测试、强制回溯记录和精确参考核验。
- `final-quickstart.log`、`final-small-gpu-regression.log`：全新 CPU 构建、完整 18 零证书和 C++20 GPU 构建的实际输出。
- `final-review-validation.json`：最终复审的实际检查项、源码身份和新增验证结果。
- `source-manifest.json`：原生产二进制、证书源码及 22 个生产依赖源文件的哈希与比对记录。
- `hardware.json`：GPU、CPU、内存及软件版本。
- `timing.json`：整体过程、局部生产样本和证书耗时，区分不同计时口径。
- `evidence/manifest.json`：103 份原始证据文件的来源、大小和 SHA-256；该清单是后来生成的索引，不是历史运行记录。
- `SHA256SUMS`：项目源码、脚本、文档与结果文件的完整性校验。

## 为什么不包含完整大检查点

原始候选检查点大小为 `15128296684` 字节，远超 GitHub 普通文件限制，不适合直接提交。其 SHA-256 为：

```text
ce59ecb53eaa596213ac450356ce0de2e40ac632b1e7a6863c2dc947b0848b5f
```

仓库提供三种独立的使用方式：

1. 阅读紧凑结果和命中日志；
2. 用 `scripts/verify_result.py` 核对元数据，或在持有原文件时核对 SHA-256；
3. 用 `scripts/reproduce_a21_certificate.sh` 从指数、位置和零段长度重新计算数学证书，不需要原检查点。

如果需要检查实际数字，可在持有原文件时运行：

```bash
./scripts/inspect_checkpoint.sh /path/to/convert100.chk.found 21
```

## 覆盖范围

保存点的双检和第三次复核属于 checkpoint-only 检查，不表示独立 CPU 重新计算了区间内每个指数。双检和第三次复核以独立进程运行同一 CPU 检查器，不是两套不同的检查器实现；不同的计算路线由标准模幂与直接取余数学证书提供。

区间覆盖依据生产扫描和调度日志确定，预留的未来区间不算已完成。数学证书独立证明候选位置确实存在零段，但不单独证明最小性。原始 `verified-status.json` 中的 `coverage_complete=false` 以及历史 pending 状态没有被改写为成功，不能将其当作完整覆盖证书。

命中前的已验证保存点为 `113057723864`，候选为 `113074005823`。结果文件保留这一区别，避免把“保存点”“实时扫描位置”和“已验证覆盖”混为一谈。

## 小规模 GPU 回归

没有大型输入时，也可以实际运行生产扫描器，命令见[复现指南](../docs/REPRODUCE.md)。脚本从指数 0 开始，使用一张 GPU 和强制逐批回溯，请求扫描至 1000。每批有 16 步、每步推进 42 个指数，因此最终在样本指数 1344 停止。日志记录 32 次回溯、GPU 模校验和 CPU 检查；Python 另外逐一验证指数 0 到 1344，均无 21 零。结束于 1344 是批处理粒度，不是意外扩大搜索。

## 18 零回归

18 零输入文件约 619 MB，也不随仓库分发。项目提供 `scripts/reproduce_a18_gpu.sh`，可在持有该输入时重新执行真实 GPU 命中。两次回归命中文件都已经与原始验证文件逐字节比较一致。
