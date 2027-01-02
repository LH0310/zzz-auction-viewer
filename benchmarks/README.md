# 富豪场线索性能回归

使用已按项目 README 准备模型和 initial_stock.json 的运行目录，Python 环境需有 numpy 和 zstandard。所有输出放在源码目录以外，包含真实对局数据的文件仅保存在本机。以下示例在项目根目录用 POSIX shell 执行。将 rounds 换成日志结算目录，将 logs 换成含 zst 的目录。

```sh
export PYTHONPATH="$PWD/app"
out=$(mktemp -d)
python benchmarks/clue_perf.py generate "$out/cases.jsonl" rounds
python benchmarks/clue_perf.py run "$out/sample.jsonl" "$out/cases.jsonl" --workers 5 --per-group 5
python benchmarks/clue_perf.py audit "$out/display.jsonl" logs
python benchmarks/clue_perf.py run "$out/replay.jsonl" "$out/display.hard.jsonl"
python benchmarks/clue_perf.py check "$out/display.jsonl"
python benchmarks/clue_perf.py check "$out/sample.jsonl"
python benchmarks/clue_perf.py check "$out/replay.jsonl"
python -m pytest -q tests/test_clue_perf.py
```

每条 check 单独执行，超限返回 1。比较两版同一批题时执行 `check 新结果.jsonl 旧结果.jsonl`，仅适用于 run 输出。旧题丢失、从报齐变为缺失或耗时超过 2 秒且超过旧耗时的 1.5 倍均失败。对照时保持机器、并发、模型与样本一致。卡芙卡两个固定案例随 pytest 执行，保留格盘与线索，移除了原始日志标识和结算信息。

## 三种测量

- generate 从结算核验、物品编号完整且目录总价吻合的箱子反推均价。按物品和位置去重，原箱逐题复核约束。0 轮廓、部分标记和完整品类轮廓三类，混入 Z 件数和最高品质随机价格。每题独立，轮次和三张报价卡是压力测试参数，不代表游戏允许的发牌序列。按均价数量和可见类型分层，省略 --per-group 跑全部。
- run 使用当前程序、空个人历史、固定种子与 672 样本。主路和可用的分组初算各跑一次，独立计时，协作截止分别为 5 和 3 秒。取较早完整报价检查 2 秒目标。结果不包含识别、调度、界面和后续多批复核。error 为估计均值减真实货值，历史慢例不传真实货值。密集题测试买卡求解极限，不走终拍整数求解器。
- audit 按原版本日志还原省略的重复帧，从首次识别到该轮阶段开始，仅统计确实 shown 的帧。first 是首个数字，full 是三个数字，usable 允许已被同价更优卡覆盖的槽位留空，formal 为首次明确 go/pass，flips 记录后续明确动作变化。购买完成或二次购买时结束跟踪。首次卡名齐全的状态保存到慢例库供再跑。没有显示回执的菜单单列，提前退出且时长不足的不据此判超时。未观测到正式动作可能是玩家先操作或竞拍中保持观望。首个数字目标 1 秒，可比较卡报齐 2 秒，明确动作目标为 95% 在 3 秒内且 99% 在 5 秒内。该门槛用于诊断，不能驱动自动操作。
