# 可审计差分隐私训练执行台 · adc-022

Python 3.9.6 + NumPy 2.0.2，CPU，多进程真实 spawn。工程把 DP-SGD 的
抽样、逐样本梯度、跨参数裁剪、噪声、优化器提交和隐私账本拆成显式阶段，
并提供可独立对照的参考实现。

```sh
make check     # 编译检查 + unittest（含真实 2 进程）
make demo      # 8 步训练、保存检查点并审计
make bench     # 同语义负载基准（JSON）
```

```sh
python3 -m dptrain train --steps 8 --batch 64 --workers 1 --chunks 0 \
    --sigma 0.1 --clip 1.0 --lr 0.5 --seed 7 --save /tmp/dp.npz
python3 -m dptrain audit --checkpoint /tmp/dp.npz --delta 1e-5
python3 -m dptrain epsilon --q 0.125 --sigma 0.1 --steps 8 --delta 1e-5
```

## 训练语义

每个逻辑步是一单位隐私消耗。步内每条记录有一个显式身份
`(step, epoch, local_step, record, slot)`；物理微批只改变执行切分，不改变
样本集合与身份。当前采样器是“打乱后切批”的固定批采样，最后一批可能偏短。

逐样本梯度是固定布局的 float64 向量（权重矩阵按行展开，再接偏置）。跨参数
范数取整个向量的 L2 范数，裁剪系数为 `min(1, C/||g||)`，逻辑步贡献为被裁剪
样本梯度的均值。噪声按 `(seed, key)` 地址生成，同一 key 的同一参数位置在任意
分片布局下取值相同。

账户按 Poisson 采样高斯机制的整数阶 RDP 计算，`epsilon` 取各阶
`rho*steps + log(1/delta)/(alpha-1)` 的最小值；`epsilon` 是已记账步数的函数。

## 模块与所有权

| 模块 | 职责 | 状态 |
|---|---|---|
| `plan` | 逻辑步样本集合与身份 | 采样游标/epoch |
| `grads` | 线性模型前向、逐样本反向 | 参数只读 |
| `tied` | 共享参数模型前向、逐样本净梯度 | 参数只读 |
| `norms` | 跨参数范数与裁剪系数 | 无 |
| `clip` | 裁剪、物理微批累积 | 逻辑步暂存 |
| `noise` | 按地址生成噪声 | 无（由 key 决定） |
| `merge` | 跨进程贡献汇合 | 步骤版本 |
| `commit` | 动量与参数更新 | 模型版本 |
| `account` | RDP 入账与报告 | 账本 |
| `state` | 检查点持久化 | 快照版本 |

各模块只通过公开函数/不可变消息交接，CLI 与测试是调用方。真实 2 进程路径
由 `--workers 2`（数据并行）或 `--mode shard --workers 2`（参数分片）触发。

## 共享参数（tied）模型

`dptrain/tied.py` 实现输入词嵌入与输出投影复用同一张权重表 `W`
（`classes x dim`）的模型。前向为 `h = W[token]`（嵌入）、`z = W h + b`
（投影），损失为交叉熵。关键在于：同一张表在反向中被求导两次，引擎把
两次贡献**先按样本合成净梯度** `g_W = g_proj + g_emb`，再对整张表计一次
范数与裁剪。若按“每个参数出现一次”的旧布局把表存两份、分别计范数，裁剪
系数会偏小，训练与隐私账本随之对不上——净梯度布局从语义上避免了这一点。

扁平逐样本梯度为 `[g_W.ravel(), d]`，共享表恰好出现一次。因此参数分片只是
对**已合成**的净梯度做不相交切片：范数的跨分片平方和归约对整张表恰好计
一次，改变分片数不会把同一参数的净贡献切开重复计入。`dptrain/tied_engine.py`
复用与线性引擎完全相同的链路（抽样 → 逐样本梯度 → 跨参数范数 → 裁剪 →
跨进程汇合 → 加噪提交 → 隐私账本），`dptrain/reference.py` 提供独立的逐样本
循环参照与中心差分对照。

```sh
python3 -m dptrain train-tied --steps 8 --batch 64 --workers 1 \
    --sigma 0.1 --clip 1.0 --lr 0.5 --seed 7
python3 -m dptrain train-tied --steps 8 --batch 64 --mode shard --workers 3 \
    --sigma 0.1 --clip 1.0 --seed 7
```

在 16 类、8 维、256 条记录的固定种子负载上，验收探针（`tests/test_tied.py`）
断言：逐样本范数与参照差 ≤ 1e-10；裁剪后单步更新在单进程 / 2 分片 / 3 分片
之间差 ≤ 1e-12；单步耗时 ≤ 同规模线性基线的 3 倍；峰值工作集 ≤ 48 MiB。

## 数据与数值

合成数据由固定教师模型生成，不含现实个人数据。所有数值为 float64；参考实现
用中心差分和 Decimal 高精度 RDP 独立复算。多进程汇合的浮点求和允许末位差异，
测试以显式误差上界对照。

源码原创，MIT 许可。

## 真实多进程引擎（v2 重建中）

`dptrain/process_engine.py` 提供第二套执行路径：每个 worker 是独立进程，
通过管道持有自己的参数分片与优化器状态；一个逻辑步分两阶段（局部平方范数
收集、prepare/publish 两阶段提交），消息带步骤版本，协调者可淘汰陈旧回复、
在 worker 被杀后从最后已提交状态重启整组。检查点 v2 保存完整参数/动量/分片
与采样状态。

```sh
python3 -m dptrain train-ipc --steps 8 --batch 64 --workers 3 --beta 0.9 \
    --sigma 0.1 --clip 1.0 --seed 7
python3 -m dptrain train-ipc --steps 4 --workers 2 --kill-at 2 0   # 注入 worker 崩溃
```

该路径正处于重建期：它是后续 12 题的冻结基线候选，尚未冻结；旧的单进程
`train` 路径保留用于对照与回归。
