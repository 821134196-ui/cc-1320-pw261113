# 稀疏输入双路径本地训练任务执行器

一个本地训练任务执行器：稀疏批一部分适合**预展开为稠密矩阵后计算**（`expand`），
另一部分适合**直接以 CSR 条目送入计算**（`sparse`）。两条路径在**同一个有限工作槽池**
上竞争并发；路由器根据批的实测稀疏度在两条路径间切换，切换时**加权损失与梯度在浮点
精度内完全一致**。系统对**稀疏度突变、读取失败、批中取消**三类扰动做了端到端验证，
并用真实 numpy 内核给出**固定路径 vs 动态选路**在运行时槽位占用与完成时间上的定量差异。

所有数字均来自本仓库在当前容器内的实际运行，证据产物在 `artifacts/`。

---

## 1. 快速开始

```bash
# 首次运行会自动创建 .venv 并安装 numpy / matplotlib
./run.sh verify          # 正确性 + 三类故障验证（约 10~30s）
./run.sh test            # 10 个单元/集成测试
./run.sh bench --all    # 全量三策略对比（fixed_expand / dynamic / fixed_sparse）
./run.sh bench --quick --all   # 小尺度冒烟（约 10s）
./run.sh probe          # 全量维度交叉点实测探针，写 artifacts/crossover_check.json
```

也可以直接用虚拟环境：

```bash
.venv/bin/python verify.py
.venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmark.py --all
.venv/bin/python benchmark.py --report-only   # 用 artifacts/raw/*.json 重渲染报告/图
```

> 运行环境约束（已在代码与脚本中处理）：宿主机可见 12 个 CPU，但 cgroup v2
> `cpu.max = 200000 100000`（**2 CPU 配额**），`memory.max = 4294967296`（**4 GiB**）。
> 入口脚本与 `run.sh` 在导入 numpy 前把 `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB` 线程数
> 固定为 1——并发由执行器自己的 N 个共享槽提供，避免 BLAS 线程池超订配额导致计时
> 被 CFS 节流扭曲。全量基准单进程峰值 RSS 约 2.0–2.45 GB。

---

## 2. 目录结构

```
sparse_exec/
  sparse_data.py   # CSR 稀疏批、确定性 (seed,bid) 数据生成、6 相位突变日程、FaultPlan
  kernels.py       # expand（稠密 GEMM）与 sparse（扁平 bincount）两套等价加权多分类内核
  model.py        # WeightedLogistic(D, K=8)：W/b、apply、snapshot
  router.py       # FixedRouter 与 DynamicRouter（密度网格实测校准 d* 交叉点）
  ledger.py       # SampleLedger：每样本提交计数、幂等批提交、审计 audit()
  executor.py     # BatchExecutor：reader / 共享槽 worker / 有序 committer / 采样器 / 取消
  metrics.py      # 占用指标、CSV/JSON 落盘、中文 Markdown 报告、五面板对比图
  scenarios.py    # 尺度预设、验证场景、顺序 parity、等价扫描、单策略基准
verify.py         # 官方验证入口（退出码 0/1）
benchmark.py      # 基准入口：--one / --all / --quick / --report-only
probe_crossover.py# 全量维度路由交叉点实测探针
run.sh            # 统一入口（自动 venv + 线程固定）
tests/test_executor.py  # 10 个测试
artifacts/        # 报告、图、CSV 时序、raw 机器可读结果、验证证据
```

---

## 3. 执行器架构

```
                         BatchSource（确定性生成 CSR 批；可预加载缓存）
                                   │
        ┌──────────────────────────┴───────────────────────────┐
        │  2 个 reader 线程                                     │
        │  · io_delay 均匀分布模拟本地批文件介质延迟（可中断）    │
        │  · source.make_batch(bid) 确定性解码/生成             │
        │  · FaultPlan 按 (bid, attempt) 注入 ReadError → 退避重试│
        └──────────────────────────┬───────────────────────────┘
                                   ▼
                          bid_q（全部 bid + 哨兵）
                                   │
                                   ▼
                    _ready_q 有界队列（maxsize=8，满则背压）
                                   │
        ┌──────────────────────────┴───────────────────────────┐
        │  N=2 个共享 slot worker 线程（两条路径同一个池）        │
        │  1. _enter_slot()：忙槽计数 +1（带锁，记录峰值）        │
        │  2. router.route(batch) → expand / sparse             │
        │  3. 快照 W.copy()/b.copy()（与 committer 无竞争）      │
        │  4. run_path(...)：按 chunk_size 分块，块边界检查取消   │
        │  5. （验证时）影子执行另一条路径并比对梯度             │
        │  6. _exit_slot()；slot_total_s = 槽内占用墙钟          │
        └──────────────────────────┬───────────────────────────┘
                                   ▼
                          _commit_q（完成顺序任意）
                                   │
                                   ▼
              单 committer：按 bid 升序投递
                model.apply(grad_W, grad_b) → ledger.commit_batch（幂等）
                                   │
                                   ▼
              SampleLedger：sample_commit_count[B*bid+i] + audit()
        后台 sampler 每 4ms 采样 (t, busy_slots, ready_q_depth, reader_busy)
```

关键设计：

- **共享有限槽**：`expand` 与 `sparse` 都是从同一个 `_ready_q` 取作业的同一种槽作业，
  争用完全相同的 N=2 并发容量；不存在"某条路径有独立线程池"。
- **有序提交**：计算完成顺序与 batch id 无关，committer 缓冲乱序结果、严格按 bid
  顺序应用梯度与记账，保证训练更新顺序确定（与单线程参考实现可逐批对比）。
- **无竞争参数快照**：worker 在计算前复制 `W/b`，committer 同时更新模型不影响在途
  内核；交叉校验因此可以对同一快照跑两条路径。
- **占用度量**：`slot_busy_s = Σ slot_total_s`（每个作业从进入槽到退出的墙钟），
  `utilization = slot_busy_s / (N × makespan)`；另有采样平均/峰值忙槽数、队列深度
  时序、`wait_s`（读完成→进入槽，含有界队列反压等待）的均值/P95/最大值。

---

## 4. 两条路径的数学一致性

任务是带**逐样本权重**的多分类逻辑回归（K=8）。对批内样本 i：

```
Z = X W + b,  P = softmax(Z)
G = (P − onehot(y)) ⊙ w / Σ_j w_j
∇_W L = Xᵀ G + λ W,   ∇_b L = Σ_i G_i
```

- `expand`：`X = zeros(B,D); X[rows, cols] = vals` 显式稠密化，分块做 `Xc @ W`
  与 `Xc.T @ Gc`（BLAS GEMM）。
- `sparse`：不构造 `B×D` 矩阵；前向把 `(条目, 类别)` 展平后用一次
  `np.bincount` 累加 `v_e·W[col_e,k]`，反向用一次 `bincount` 累加
  `v_e·G[row_e,k]` 到 `(D,K)` 梯度。两者求和的是**同一个稀疏矩阵乘法**。
- 每条批都有两个权重为 0 的样本（`w[0]=0`、`w[B//2]=0`），专门验证零权重样本
  在两条路径下都被正确忽略（`weight_sum` 完全相同）。

一致性证据（`artifacts/verification_report.json`，本机实跑）：

| 校验 | 规模 | 结果 |
|---|---|---|
| 8 个密度极值等价扫描（d = 0.0005 … 0.85，含零权重） | D=2048, B≤48 | 梯度最大相对误差 **4.86e-16**，损失最大绝对差 1.78e-15 |
| 执行期影子双路径交叉校验（每批都跑另一条路径比对） | 验证场景 24 批 | 24 次校验，`max_grad_rel_err = 1.39e-16`，阈值 1e-7 |
| 顺序端到端 parity：动态选路 vs 全部 expand，各自独立训练 | 24 批 | 最终 `W` 最大相对差 **5.55e-17**，`b` 绝对差 2.08e-17，逐批损失最大差 2.22e-16 |
| 单元测试：分块 vs 整批、K=3/D=64 零权重、K=4/D=128 分块 | — | 全部 `np.allclose`（rtol 1e-9）通过 |

结论：路由在密度突变处切换路径时，**梯度与样本权重的处理在机器精度上一致**，
动态选路不会改变训练轨迹（parity 中两条顺序训练的最终损失同为 1.6850475617897465）。

---

## 5. 动态选路与校准

`DynamicRouter` 在一组密度网格上用**真实内核**（中位数，重复 4–5 次）计时
`T_expand(d)` 与 `T_sparse(d)`，对 `T_expand − T_sparse` 的符号变化线性插值得到
交叉点 `d*`：`d < d*` 走 sparse，否则 expand。决策是 `(密度, 固定校准表)` 的纯函数，
因此取消后用同一 router 重建/恢复时做出完全相同的选择。

全量基准（B=256, D=16384）所用校准在紧凑网格（B=128, D=4096, repeats=4）上完成，
基准运行记录 **d\* = 0.02477**（`artifacts/raw/dynamic.json` 的 `router.calibration`）：

| d | expand 中位 (s) | sparse 中位 (s) | 更优 |
|---|---|---|---|
| 0.002 | 0.00147 | 0.00042 | sparse |
| 0.006 | 0.00186 | 0.00059 | sparse |
| 0.015 | 0.00118 | 0.00087 | sparse |
| **0.040** | 0.00146 | 0.00194 | **expand（交叉区间）** |
| 0.08–0.80 | 0.0012–0.0045 | 0.0040–0.0884 | expand |

密度阈值是尺度无关的比值（两条路径成本都正比于 `B·D` 或 `nnz=d·B·D`）。
`./run.sh probe` 在**全量维度**的真实日程批上复核了这一迁移
（`artifacts/crossover_check.json`，本次探针 d\*=0.02609）：

| 批次 | 相位 | 实际 d | expand | sparse | 路由选择=实测更优 |
|---|---|---|---|---|---|
| bid 0 | dense-a | 0.619 | 25.2 ms | 390.8 ms | expand ✓（快 ~15×） |
| bid 20 | sparse-a | 0.0071 | 12.9 ms | **3.3 ms** | sparse ✓（快 ~4×） |
| bid 30 | dense-b | 0.746 | 27.7 ms | 452.2 ms | expand ✓ |
| bid 50 | sparse-b | 0.0077 | 13.8 ms | **3.8 ms** | sparse ✓ |
| bid 65 | dense-c | 0.562 | 37.0 ms | 368.9 ms | expand ✓ |
| bid 80 | sparse-c | 0.0046 | 13.9 ms | **2.9 ms** | sparse ✓ |

工作负载稀疏相实际密度 0.0046–0.0077、稠密相 0.56–0.75，与 d\*≈0.025 之间有
数量级裕量，因此 96 批的路由结果为 **44 批 expand（三个稠密相 14+16+14）+
52 批 sparse（三个稀疏相 14+16+22）**，无一错配。

---

## 6. 三类故障验证：不漏做任何样本

`./run.sh verify` 运行 `run_resilience_scenario`（24 批 × 64 样本 = **1536** 个样本，
D=2048，2 槽），证据写入 `artifacts/verification_report.json`：

### 6.1 稀疏度突变（路由翻转）
日程为 稠密(0.60)→超稀疏(0.004)→稠密(0.70)→超稀疏(0.006) 四个相位，密度在相位
边界突变数十倍。动态路由实际使用 `['expand','sparse']` 两条路径，相邻批路由切换
**3 次**；24 次影子双路径校验最大梯度误差 1.39e-16（见第 4 节）。

### 6.2 读取失败（重试）
`FaultPlan` 按 `(bid, attempt)` 脚本化注入可恢复 `ReadError`：
`{3:{1}, 7:{1,2}, 13:{1}, 22:{1,2,3}}`，失败后带退避重试，源记录由
`(seed,bid)` 确定性重建。本次端到端运行台账累计记录 **6 次读失败事件并全部重试
成功**（run1 中 bid3 1 次、bid7 2 次；resume 中 bid22 连续 3 次后成功）。
另有专门单测 `test_read_failures_actually_retry`：`{0:{1,2}}` 断言 2 次失败事件、
`read_attempts[0]==3`、台账审计 ok。

> 诚实说明：bid13 注入的第 1 次故障没有触发——run1 中取消信号在该批读完之前到达，
> 该读取在 IO 等待点就以 `CancelledError` 中断（取消优先于故障注入点）；其尝试计数
> 已递增，resume 时按新尝试号键控，脚本故障自然跳过。这是"取消 + 故障"并发时的
> 正确语义，不影响任何样本的完成。

### 6.3 批中取消 + 恢复（exactly-once 记账）
`CancelTrigger(10)` 在目标批 bid=10 的**第一个 chunk 边界**触发取消（`fired=true,
fired_at_chunk=0`）。run1 状态 `cancelled`：已有序提交 bid 0–9（640 样本），
bid 10–14 共 5 批被标记 interrupted（含在途与排队批），台账审计显示
`missing=896 samples`、`ok=false`（证明取消确实留下未完成状态）。

随后用**同一 ledger、同一 model、同一 router** 和全新 token/executor 对
`pending=[10..23]` 共 14 批恢复运行，run2 状态 `completed`。最终台账审计：

```
total_samples=1536  committed_samples=1536
missing_count=0     duplicated_count=0
committed_batch_count=24/24   ok=true
```

语义说明：取消时在途批可能已经完成了部分/全部计算但未提交，恢复时这些批会
**重新执行**（at-least-once 的计算）；而 `commit_batch` 按批幂等、
`sample_commit_count` 只在提交时递增，因此每个样本在台账中**恰好记账一次**
（exactly-once 的提交/核算）。单测 `test_cancel_readfail_resume_no_loss`
在临时目录完整复现并断言 512/512 样本、触发、取消批集合、双路径、≥1 次切换、
交叉误差与 parity 全部达标。

---

## 7. 固定路径 vs 动态选路：占用与完成时间（全量实测）

尺度 `FULL_SCALE`：96 批，每批 B=256 样本，D=16384，K=8，chunk=64，
**2 个共享槽 + 2 reader**，IO 延迟均匀 4–10ms，种子 1320，六相位突变日程。
数据集在计时区外预加载一次（4.6s，118.0M 非零元，峰值 RSS≈1.9GB）；
三个策略各跑一个独立子进程（避免相互干扰），`fault_plan=None`、关闭交叉校验。
产物：`artifacts/benchmark_report.md`、`artifacts/occupancy_comparison.png`、
`artifacts/comparison.json`、`artifacts/raw/<policy>.json`、
`artifacts/occupancy_<policy>.csv`、`artifacts/timeline_<policy>_timeline.csv`。

### 7.1 核心结果（本次实跑）

| 策略 | makespan (s) | 槽忙总秒数 | 利用率 | 采样平均忙槽 | 峰值 | 等待均值 (ms) | 等待 P95 (ms) | RSS 峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_expand`（固定全展开，主基线） | **1.392** | 2.749 | 0.987 | 1.95/2 | 2 | 127.8 | 206.8 | 1995 MB |
| `dynamic`（校准动态选路） | **0.951** | **1.879** | 0.988 | 1.93/2 | 2 | 86.1 | **176.2** | 2009 MB |
| `fixed_sparse`（固定全稀疏，参考） | 12.039 | 24.005 | 0.997 | 1.99/2 | 2 | 1236.5 | 3016.5 | 2449 MB |

**动态 vs 固定全展开**：

- 完成时间 **1.392s → 0.951s，缩短 0.442s（−31.7%）**；
- 槽位总占用（忙槽秒）**2.749s → 1.879s，减少 0.870 槽·秒（−31.7%）**；
  与 `makespan 降幅 ≈ 槽忙降幅/槽数` 完全自洽（0.870/2 ≈ 0.435s）。
- 排队等待均值 −32.7%（127.8→86.1ms）、P95 −14.8%（206.8→176.2ms）：
  稀疏批服务变快后队列排空更快。
- **利用率比值几乎不变（0.987→0.988）**：预加载 + 模拟 IO 下 reader 很快把
  有界队列填满，两个槽在三种策略下都近饱和。动态选路的收益不是"让槽闲置"，
  而是**把稀疏相上昂贵的全量 `B×D` 展开/GEMM 换成 O(nnz) 稀疏核**，同样的 2 个槽
  完成同样 96 批所需的总槽工作量下降近三分之一，于是整条流水线更早结束。
- `fixed_sparse` 在稠密相上用扁平 bincount 处理 d≈0.55–0.75 的批（单批
  354–452ms vs expand 22–37ms），总槽忙 24.0s、makespan 12.04s（比
  fixed_expand 慢 8.6×、比 dynamic 慢 12.7×），队列 P95 堆积到 3.0s——
  说明"一律直接送稀疏"在混合密度负载下是错误策略，动态选路取两者之长。

### 7.2 分相位槽位占用（Σ slot_total_s，来自 timeline CSV）

| 相位 | 类型 | 批数 | fixed_expand | dynamic | 变化 | dynamic 路径 |
|---|---|---:|---:|---:|---:|---|
| P0 | dense (d≈0.62) | 14 | 0.562 s | 0.556 s | −1% | expand |
| P1 | sparse (d≈0.007) | 14 | 0.269 s | **0.114 s** | **−58%** | sparse |
| P2 | dense (d≈0.72) | 16 | 0.714 s | 0.573 s | −20%* | expand |
| P3 | sparse (d≈0.008) | 16 | 0.301 s | **0.115 s** | **−62%** | sparse |
| P4 | dense (d≈0.55) | 14 | 0.479 s | 0.403 s | −16%* | expand |
| P5 | sparse (d≈0.005) | 22 | 0.424 s | **0.118 s** | **−72%** | sparse |

\* 稠密相两条策略都走 expand、内核相同；这些差异来自两个策略子进程先后运行时
容器内的调度/CFS 噪声与缓存状态（单测尺度下计时误差已消除，全量 run 为
repeats=1 的单次测量）。收益的主体（约 0.65 槽·秒）来自三个稀疏相的路径替换，
方向与第 5 节独立探针的单批计时完全一致。

逐批服务时长、占用时序与柱状对比见
`artifacts/occupancy_comparison.png`（五面板：① 两主策略占用时序与结束时刻；
② 96 批服务时间对数轴 + 相位底纹 + 动态路由形状编码；③ 分相位槽忙秒分组柱与
变化百分比；④ makespan；⑤ 利用率）。原始采样见
`artifacts/occupancy_<policy>.csv`（4ms 间隔）与
`artifacts/timeline_<policy>_timeline.csv`（每批 enqueue/read/slot/commit
时间戳、`expand_s/compute_s/slot_total_s/wait_s`、路由、密度、状态、损失）。

### 7.3 测量口径与可复现性

- 计时全部使用 `time.perf_counter()`；`slot_total_s` 覆盖路由+参数快照+内核+
  梯度范数，`expand_s+compute_s` 占其 70–93%（其余为路由/拷贝/记账开销），
  修复 BLAS 线程超订后采样最大间隔 ≈ 4.9ms（设定 4ms），无早期观察到的
  28–88ms 线程停顿。
- 数据生成是 `np.random.SeedSequence([seed, bid])` 的确定性函数，三个策略
  子进程看到的是**字节级相同**的 96 个批；预加载只发生在计时区外。
- reader 的 `io_delay` 是建模的本地批读取介质延迟（均匀 4–10ms），不是真实
  磁盘 IO；它使队列在启动后迅速填满，从而让槽位占用动力学可观测。去掉该延迟
  （`io_delay=(0,0)`，见单元测试冒烟尺度）流水线行为不变。
- 每次 `benchmark.py --all` 用独立子进程跑每个策略并各自落盘
  `raw/<policy>_<i>.json`（完整 RunReport）与最佳摘要 `raw/<policy>.json`；
  `--repeats N` 可取多次中 makespan 最小的摘要。

---

## 8. 测试与验证清单

```bash
./run.sh test
# Ran 10 tests ... OK
```

覆盖：双路径 8 密度等价扫描、零权重样本、分块/整批一致、路由在密度突变处翻转
（d\* 落在 (0.005, 0.1)）、固定路由、台账幂等与 pending、取消+读失败+恢复
端到端不漏样本、读失败重试次数、基准冒烟产物。

```bash
./run.sh verify   # 退出码 0 = VERIFICATION PASSED
```

验收阈值：台账 `ok=true`（0 missing / 0 duplicated）、执行期交叉梯度相对误差
≤ 1e-7（实测 1.39e-16）、顺序 parity W 相对差 < 1e-8（实测 5.55e-17）、
密度扫描最坏相对误差 < 1e-9（实测 4.86e-16）。

---

## 9. 设计边界（诚实说明）

- 这是**单机本地执行器**：线程级并发 + 有界队列 + 单 committer，不是分布式
  训练框架；数据与模型都在本机内存（4 GiB 配额内实测安全）。
- 取消恢复的可靠性边界是"提交恰好一次、计算至少一次"：取消点在 chunk 边界，
  未提交批恢复时重算；若需要计算也 exactly-once，可在 chunk 级持久化梯度，
  当前任务要求的"不漏做样本"由台账审计与恢复全量 pending 保证。
- 基准为单次运行（repeats=1）的端到端测量，绝对值受容器 CPU 配额与同机负载
  影响；但路由收益的**量级与方向**有独立的内核级探针、阶段汇总和数学等价证明
  三重支撑，且所有原始时序/JSON 均已落盘可复查。
