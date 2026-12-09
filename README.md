[English](README_EN.md) | 中文

# A006889：连续 21 个零的多 GPU 搜索与独立验证

整个项目完全由 Kimi K3.1 Pro [thinkg: max] + Kimi-Code 自主完成。

本项目记录 [OEIS A006889](https://oeis.org/A006889) 的计算过程、生产 CUDA 实现、CPU 验证器、结果证据和复现方法。

## 题目

对正整数 $`k`$，$`a(k)`$ 是使 $`2^n`$ 的十进制表示中出现至少 $`k`$ 个连续零的最小正整数 $`n`$。本项目处理 $`k=21`$，此前使用的已知边界为 $`a(20)=27042795698`$。

### 前 20 项

下表为 [OEIS b-file](https://oeis.org/A006889/b006889.txt) 给出的正整数前 20 项；OEIS 还列出 $`a(0)=0`$。

| $`k`$ | $`a(k)`$ |
|---:|---:|
| 1 | 10 |
| 2 | 53 |
| 3 | 242 |
| 4 | 377 |
| 5 | 1491 |
| 6 | 1492 |
| 7 | 6801 |
| 8 | 14007 |
| 9 | 100823 |
| 10 | 559940 |
| 11 | 1148303 |
| 12 | 4036338 |
| 13 | 4036339 |
| 14 | 53619497 |
| 15 | 119476156 |
| 16 | 146226201 |
| 17 | 918583174 |
| 18 | 4627233991 |
| 19 | 11089076233 |
| 20 | 27042795698 |

## 计算结果

计算得到：

$`a(21)=113074005823`$。

在 $`2^{113074005823}`$ 的十进制表示中，从最低位起按 0 编号，位置 `24190120868` 起有连续 **21 个零**。命中上下文为：

```text
304109684485000000000000000000000243660648211
```

该数共有 `34038667483` 位十进制数字。生产扫描在命中前已验证至指数 `113057723864`；日志中只出现这一份生产命中。

独立 CPU 检查复现了同一命中，随后直接取余证书也返回 `true`。这里不只是对 GPU 输出字符串进行信任或抽样检查。数学证书独立确认该指数确实存在 21 零；其作为最小指数的地位还依赖生产扫描覆盖及回归证据，详见[验证方法](docs/VALIDATION.md)。

## 项目内容

- `src/a006889.py`：最初的 Python 数学参考实现。
- `src/twozeros.cpp`：CPU 参考实现、检查点检查和标准模幂证书。
- `src/twozeros_direct.cpp`：使用直接大整数除法计算同一余数的独立证书。
- `src/decimal_digits_test.cpp`：可独立构建的十进制位数回归测试。
- `src/gpu/`：实际生产搜索使用的 CUDA 源码，包括多 GPU 进位、候选过滤、检查点与重平衡。
- `scripts/`：构建、结果核验、CPU 证书及 GPU 回归脚本。
- `results/`：命中日志、验证元数据、硬件与耗时记录。
- `docs/`：算法、验证、复现、性能和过程文档。

## 快速开始

推荐先完成构建和快速验证，不需要 GPU 或大型检查点：

```bash
./scripts/quickstart.sh
```

如果只需要构建 CPU 工具：

```bash
./scripts/build.sh
```

核验随仓库提供的结果元数据：

```bash
python3 scripts/verify_result.py
```

复现一个较小的 18 零 CPU 证书：

```bash
./scripts/reproduce_a18_certificate.sh
```

复现本次 21 零的直接取余证书：

```bash
./scripts/reproduce_a21_certificate.sh
```

最后一条命令在当前硬件上约需 30 分钟，并且会使用数十 GB 内存。证书只依赖指数、位置和零段长度，不需要下载原始大型检查点。

构建 CUDA 版本：

```bash
CUDACXX=/usr/local/cuda-12.8/bin/nvcc ./scripts/build.sh -DENABLE_CUDA=ON
```

也可以将 `CMAKE_CUDA_COMPILER` 直接传给构建脚本。生产 GPU 二进制查找 21 个零；`twozeros_a18` 是仅用于回归的 18 零版本，并配置了更大的候选缓冲区。

## 文档导航

- [算法细节](docs/ALGORITHM.md)：大整数表示、进位、候选过滤，以及提前进位、历史压缩、多 GPU 调度等加速机制。
- [验证方法](docs/VALIDATION.md)：CPU 检查、数学证书、覆盖范围与证据边界。
- [证据索引](docs/EVIDENCE.md)：原始生产日志、配置、验证记录及其阅读方式。
- [审查与修订记录](docs/AUDIT.md)：发现的问题、修正内容及实际验证结果。
- [复现指南](docs/REPRODUCE.md)：依赖、构建、证书、GPU 回归和原始文件核验。
- [性能与优化](docs/PERFORMANCE.md)：有效优化、未采用方案和性能瓶颈。
- [计算过程](docs/HISTORY.md)：问题演进、关键修复与时间记录。
- [硬件环境](docs/HARDWARE.md)：GPU、CPU、内存和软件版本。
- [结果文件说明](results/README.md)：证据内容以及大型检查点的处理方式。

## 原始大型文件

原始候选检查点约 15 GB，不放入 GitHub 仓库。仓库保留其大小、SHA-256、命中日志、CPU 检查记录及独立数学证书。若持有原文件，可以同时核验文件身份和实际内容：

```bash
python3 scripts/verify_result.py --checkpoint /path/to/convert100.chk.found
./scripts/inspect_checkpoint.sh /path/to/convert100.chk.found 21
```

详细限制与复现路径见 [复现指南](docs/REPRODUCE.md)。

## 硬件与耗时

生产搜索使用 8 张 NVIDIA H20-3e GPU。截至结果和证书完成的原始研发与计算过程约 **385 小时 45 分钟**，包含算法研究、性能实验、正确性验证和证书计算；后续开源整理时间另计，不能解释为单次 GPU 内核计时。最终直接取余证书耗时 **1821.38 秒**。

## 发布

项目目录未绑定远程仓库，也不会自动上传。审查后可以在 GitHub 创建空仓库，再执行：

```bash
git init
git add .
git commit -m "Document and reproduce A006889 a(21)"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/a006889.git
git push -u origin main
```

`build/` 和大型检查点已在 `.gitignore` 中排除，发布前请检查实际暂存文件。

## 许可证

本项目代码与文档采用 [MIT License](LICENSE)。GMP、CUDA 及其运行库分别遵循各自许可证。
