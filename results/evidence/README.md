[English](README_EN.md) | 中文

# 原始证据文件

本目录保存从实际计算工作目录复制的原始日志、配置和验证元数据，未对历史内容作删改。`manifest.json` 收录 103 份原始文件的相对来源路径、大小和 SHA-256；它是整理项目时生成的索引，不是历史运行记录。`graphfilter42-prefilter-validation.json` 是 `graphfilter42-prefilter-test-data/validation.json` 的未改写重命名副本，来源也在清单中标明。

文中脚本和项目路径均以仓库根目录为基准，而不是以当前证据子目录为基准。

## 使用顺序

1. 先读 `../a21-validation.json` 和 `../reproduction-validation.json`，确认命中和独立证书。
2. 再查看 `shared-interval-0.log` 中的生产推进、模校验、保存点和命中。
3. 结合 `shared-interval-status.json`、`verified-status.json` 和 `watch_third_checkpoint.log` 理解保存点验证。
4. 需要审查性能或修复过程时，阅读对应的验证 JSON；具体原始来源通过 `manifest.json` 查找。
5. 使用 `python3 scripts/verify_result.py` 核对关键日志、证书输出、保存点复核及证据清单，再用 `python3 scripts/checksums.py verify` 检查整个项目。

## 重要限制

- 这里的绝对路径、PID 和二进制路径属于原运行环境，不应直接复制为新机器配置。
- `interval-audit-plan.json` 中的未来区间是计划，不表示已扫描完成。
- `verified-status.json` 与 `shared600-production.json` 含历史状态和恢复信息，不应被解释为对每个指数的独立 CPU 证明。
- `verified-status.json` 保留了 `coverage_complete=false`，`boundary-audit-status.json` 保留了历史 `state=running` 和 `pending=true`；不得把这些字段改写为完整覆盖证明。
- 双检和第三次复核以独立进程运行同一 CPU 检查器，不是两套不同实现；独立数学证书是另一类证据。
- `shared-interval-1.log` 是较早的运行段，不是当前主线实时位置。
- `shared-interval-0.log` 也包含试跑错误、显存不足和回退重启记录，不是只有最终配置的单一无错误日志；应结合后续重扫与验证记录阅读。
- `watch_third_checkpoint.log` 保留早期输出错误及其后的成功复核，没有为美化项目而删除历史记录。
- `shared-pair-test-data/runtime-candidate-validation.json` 是原始元数据中的引用，但当前未能取得该文件，已列入 `manifest.json` 的 `unavailable_references`，没有用新测试冒充或补造。

完整说明见项目根目录下的 `docs/EVIDENCE.md`，修订记录见 `docs/AUDIT.md`。
