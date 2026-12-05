# 成员 B：PPO / DAPG 实现与实验记录

> 2026-12-01，分支 `feature/ppo-dapg`
> 记录阶段一（PPO 实现 + 离线自测 + 时间校准），供报告、PPT 和后续实验使用。
> 相关文件：`Homework2-Minecraft.md`、`docs/teamwork.png`、`WSL_SETUP.md`、`mc_rl/ppo.py`。

## 0. 结论速览

- `mc_rl/ppo.py` 的两个 TODO 已实现：`compute_gae`、`ppo_loss`。
- 离线测试全部通过：`tests.test_mc_rl.PPOMathTest` 3/3；`tests.test_mc_rl` 33 项 OK，4 项因 A/C 的 TODO 跳过。
- mock PPO、mock DAPG（含 BC 损失）和 4 环境真实短跑均正常，checkpoint / metrics / dashboard 都能生成。
- 4 环境真实校准：约 **77–101 ticks/s**，约 **14.4 ticks/决策步**；按 100k 决策步估算纯 PPO / DAPG 约 **4–6 小时**（4 环境），5 环境约 **3.5–5 小时**。
- DAPG 主实验仍在等 A 的 `runs/dagger/bc.pt` 和 `expert.py` 生存策略；纯 PPO 对照可以立即开跑。

## 1. 实现

### 1.1 GAE（`mc_rl/ppo.py: compute_gae`）

对每个环境的一段轨迹倒序递推：

```
delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
returns = A + V
```

- `dones[t] = 1` 表示第 t 步后这一局结束；截断时 `train_ppo` 已经把 `gamma * V(final_obs)` 加进奖励，这里按终止处理。
- 轨迹最后一步用 `last_value`（轨迹之后观测的价值）自举。
- 用 `numpy` 实现，返回 `float32` 的 `(advantages, returns)`。
- 对应测试：`test_gae_matches_hand_computation`，手算结果 `[0.59, -0.5, 2.4]`，已通过。

### 1.2 PPO 损失（`mc_rl/ppo.py: ppo_loss`）

```python
logp_new = log_softmax(logits).gather(action)
ratio    = exp(logp_new - logp_old)
pg_loss  = -mean(min(ratio * A, clip(ratio, 1-clip, 1+clip) * A))
vf_loss  = MSE(value, return)
entropy  = -sum(softmax(logits) * log_softmax(logits), 只对合法动作)
loss     = pg_loss + vf_coef * vf_loss - ent_coef * entropy
```

实现细节：

- **合法动作掩码**：`mask` 转 bool；熵只对合法动作求和（非法动作的 logits 已被压到很大的负数）。
- **优势标准化**：批量大于 1 时 `(A - mean(A)) / (std(A) + 1e-8)`；单样本时不除 std，避免 NaN/Inf。
- **可选 BC 交叉熵**：`labels >= 0` 的样本参与 `cross_entropy`，`loss += bc_coef * bc_loss`；同时记录 `bc_acc`。`labels == -1` 表示该样本没有专家标签。
- **统计量**：`pg_loss / vf_loss / entropy / approx_kl / clip_frac`，有 BC 时再加 `bc_loss / bc_acc`。
- `ppo_update` 用 `approx_kl > 1.5 * target_kl` 提前结束本轮更新；这里提供的 `approx_kl` 就是它读取的字段。

### 1.3 DAPG 的衔接

- `train_ppo` 的 `bc_coef > 0` 时，`_vec(args, expert=True)` 让子进程里的专家给出动作标签；`ppo_loss` 的 BC 项就是 DAPG 的持续模仿损失。
- `--bc-decay 0.98` 每个更新衰减一次，后期让任务奖励接管。
- `--init runs/dagger/bc.pt` 载入 A 的 BC/DAgger 权重；`critic_warmup=3` 的前几次更新只训练价值头，避免随机价值头把策略带偏。
- DAPG 的在线标签质量依赖 A 的 `Expert.survival_strategy`（TODO 5），不仅是 `bc.pt`。

## 2. 自测结果

### 2.1 单元测试

| 命令 | 结果 |
| --- | --- |
| `python -m unittest tests.test_mc_rl.PPOMathTest -v` | 3 tests OK，28.8 s |
| `python -m unittest tests.test_mc_rl -v` | 33 tests OK，4 skipped，49.2 s |

4 个跳过项及原因：

- `test_bc_then_ppo_smoke`：等 A 的 `bc_step`（`mc_rl/imitation.py`）。
- `test_policy_agent_matches_eval_interface`：等 C 的 `DaytimeScript`（`mc_rl/agents.py`）。
- `test_expert_survives_mock_day`：等 A 的 `Expert.survival_strategy`。
- `test_my_task_is_a_valid_score_table`：自创任务可选，不要求实现。

### 2.2 Mock PPO 冒烟

```bash
python scripts/mcrl.py ppo --env mock --run runs/mock_ppo_smoke \
    --num-envs 4 --total-ticks 50000 --device cpu
```

结果：4 次更新，4096 决策步，56944 ticks；`last.pt`、`metrics.jsonl`、`dashboard.html`、回放 npz 均生成。关键指标范围：

- `entropy` 2.79–2.85；`approx_kl` −0.0003–0.0048；`clip_frac` 0.0017–0.0278。
- `pg_loss` −0.0077–−0.0032；`vf_loss` 0.62–1.90；无 NaN/Inf。
- mock 的 `fps_ticks` 约 8500–9000，只说明代码路径通，**不代表真实 Minecraft 吞吐**。

### 2.3 Mock DAPG（含 BC 损失）冒烟

```bash
python scripts/mcrl.py ppo --env mock --run runs/mock_dapg_smoke \
    --num-envs 2 --total-ticks 20000 --rollout-steps 32 --bc-coef 0.5 --device cpu
```

结果：32 次更新，2048 决策步，20176 ticks；`bc_coef` 从 0.5 衰减到 0.189；`bc_acc` 约 0.27–0.45，`bc_loss` 正常出现；`last.pt` 和 dashboard 生成。说明 `ppo_loss` 的 BC 分支和 `ppo_update` 的训练路径都正常。

### 2.4 真实环境短跑校准

```bash
xvfb-run -a python scripts/mcrl.py ppo --run runs/calib_real --arch cnn \
    --num-envs 4 --total-steps 512 --total-ticks 1000000 --max-episodes 1000 \
    --rollout-steps 64 --replay-every 0 --device cpu --torch-threads 2
```

结果（2 次更新，512 决策步）：

| 指标 | 数值 |
| --- | --- |
| 总 ticks | 7395 |
| 总耗时（循环内） | 96.3 s |
| `fps_ticks` | 101.0（update 1）/ 76.8（update 2） |
| ticks / 决策步 | 7395 / 512 ≈ 14.4 |
| 完成局数 | 3（explore） |
| 产物 | `last.pt`、`metrics.jsonl`、`dashboard.html` |

说明：这是 stage 0（explore/wood）的短任务，重置较频繁；后续长任务（survive_day 24k ticks）会降低重置开销，但不同宏动作的 ticks/决策会变化。最终训练前建议用最终任务混合再跑一次 512 步校准。

### 2.5 一个已知的发布包自检失败

`tests.test_infrastructure.InfrastructureTest.test_repository_contains_exactly_five_assignment_todos` 会失败：

```
'mc_rl/ppo.py': 0  !=  'mc_rl/ppo.py': 2
```

这是发布包用来检查“初始仓库有 5 个 TODO”的自检；实现 TODO 后计数必然变化，**不是 PPO 实现错误**。最终提交不包含 `tests/`，不影响助教评测。团队可以二选一：把该测试的期望计数更新为当前值，或接受这条发布自检失败并在提交说明里注明。

### 2.6 实际夜间纯 PPO 运行（2026-12-01）

- 启动：2026-12-01 23:33，参数为 `--arch cnn --num-envs 4 --total-steps 100000 --max-episodes 100 --device cpu --torch-threads 2`。
- 结束：2026-12-02 00:05，约 32 分钟；进程已正常退出（`status` 显示未运行），不是崩溃。
- 结果：12 次更新，**14,243 / 100,000** 决策步，189,577 ticks，100 局；fps 99–108。
- 课程只到 **stage 1**：explore 38、wood 19、craft 5、shelter 38；没有 tools / hunt / eat / nightfall / survive_day。
- 停止原因：`max_episodes=100` 上限先到（`train_ppo` 的 `total_ticks` / `total_steps` / `max_episodes` 谁先到谁停），100k 决策步远未用完。
- checkpoint：`last.pt` 在 update 10 和结束时保存；**没有 `best.pt`**，因为 `selection_score` 要求 `survive_day` 至少打满 3 局，当前为 0。
- 结论：这是一次 stage-0/1 的训练，不能当作最终 `survive_day` 的纯 PPO 对照；需要和 A 对齐预算后重跑（例如 `--max-episodes 1000` 让 `total_steps` 生效，或固定 `--tasks survive_day`）。

### 2.7 A 交付与集成验证（2026-12-02）

- A 的代码分支 `feature/expert-imitation`（最新提交 `2ad7f47`）已合并进 `feature/ppo-dapg`，无冲突；`expert.py` / `imitation.py` 的 TODO 已清零。
- 权重放到 `runs/bc_v2/bc.pt`，SHA256 `a553b8e7a0873f9579e0ab20ee590651505880b4f8097bad112f36bad763fe5c`；配置为 CNN、`vec_dim=67`、`num_actions=33`、`pov_size=64`。
- A 的 v2 4 种子结果：中位存活 **23,907**，**3/4 活过一天**，唯一失败 seed 23 为 `drown`；v1 对照中位 16,687.5、1/4、2 次 `night_monster`。老师示范 v1/v2/v3 共 6000 + 8800 + 6000 步，v3 老师能活到 23,923 刻。
- 合并后离线测试：`tests.test_mc_rl` 33 项 OK，2 项跳过（C 的 `DaytimeScript`、可选自创任务）；`test_bc_then_ppo_smoke` 和 `test_expert_survives_mock_day` 均通过。
- mock DAPG（`--init runs/bc_v2/bc.pt --bc-coef 0.5`）：32 次更新，`bc_acc` 约 0.2–0.5，无崩溃。
- 真实短 DAPG（4 env、1024 决策步、`nightfall,survive_day`）：4 次更新、19,584 ticks、fps 85–96、`bc_acc 0.14`、`bc_loss 3.36`、生成 `last.pt`；0 局结束（长任务正常），无崩溃。
- 注意：带 `--init` 时前 3 次更新是 `critic_warmup`（只训价值头），第 4 次才进入 PPO+BC；短跑里的 `bc_acc` 只用于确认链路，不代表最终质量。

### 2.8 训练口径：聚焦 vs 全课程

| | 全课程（默认 staged） | 聚焦 `nightfall,survive_day`（`--staged 0`） |
| --- | --- | --- |
| 采样 | 从 stage 0 开始，按成功率逐阶段解锁；前沿阶段加权 | 只采夜晚庇护和生存一天，按任务权重/成功率自适应 |
| 预算分配 | 早期 explore/wood/craft 占掉大量步数；survive_day 只在解锁后才有样本 | 100k 决策步几乎全部用于目标任务 |
| 适合 | 方法上更完整，保留/复习全部里程碑技能；适合报告“技能链” | 直接优化最终评测指标，BC v2 已有技能时可做生存微调 |
| 风险 | 100 局就停在 stage 1（已实测）；100k 步也可能被早期阶段吃掉，目标任务样本少 | 可能遗忘早期技能；需要 BC 锚定/评测里程碑确认 |
| 预算建议 | `--max-episodes 1000` 让 `--total-steps 100000` 生效 | `--max-episodes 1000` 作为保险，实际由 `--total-steps` 先到 |

- 分工图里的 `--total-ticks 100000` 是游戏刻，约等于 7k 决策步、几局；建议统一用作业文档的 `--total-steps 100000`（决策步）。
- 当前建议：DAPG 主实验用聚焦口径（BC v2 已有技能，目标是生存）；纯 PPO 对照用同一任务/预算从零跑；全课程可作为第二个 DAPG 运行或报告里的失败案例。最终以和 A 对齐为准。

### 2.9 DAPG 主实验首夜结果（2026-12-02 23:30 → 12-03 02:52）

- 实际配置：**5 环境**、100k 决策步、聚焦 `nightfall,survive_day`、`bc_coef 0.5/decay 0.98`、`lr 1e-4`、`pov 64`、`action_repeat 8`；79 次更新、1,668,324 ticks、11,925 s（**3.31 h**），fps ~140。
- 训练指标（最近 50 局）：`survive_day` n=50、success 0.78、mean survival 20,306、score 69.0；`nightfall` n=41、success 0.68、mean 13,170、score 48.0；`bc_acc` 0.51。
- 全部 94 局：`survive_day` n=53、success 0.774、median 23,978；`nightfall` n=41、success 0.683、median 16,008。死因：drown 20、cave 3、night_monster 1、fall 1；`survive_day` 内没有 night_monster。
- checkpoint：`best.pt` 在 **update 16（20,480 步，select_score 77.5）** 保存；`last.pt` 在 update 79（100k 步，select 69.0）。后段 select_score 在 65–71.5 波动，**best 是早期模型，不能默认它比 last 好**，必须实测对比。
- 下一步：用 4 个官方种子（11/23/47/83）快速对比 DAPG `best.pt` / `last.pt` 与 A 的 BC v2（median 23,907，3/4）；再测 `policy_safe` / water_guard（主要死因是 drown）；胜者跑完整 10 种子。

**4 种子实测结果（2026-12-03）**

| 策略 | 中位存活 | 活过一天 | 死因 |
| --- | --- | --- | --- |
| A 的 BC v2（`policy`） | 23,907.0 | 3/4 | drown 1（seed 23） |
| DAPG `best.pt` | 23,942.0 | **4/4** | 无 |
| DAPG `last.pt` | **23,947.5** | **4/4** | 无 |
| BC v2 + `policy_safe`（water_guard） | 21,452.5 | 2/4 | cave 2（seed 47/83） |

- DAPG `best` 和 `last` 都 4/4，且 seed 23 不再溺水；`last` 的中位数和最小存活略好（seed 11：23,941 vs 23,898）。
- **water_guard 不建议用于 BC v2**：它救回了 seed 23，但让 seed 47/83 掉进洞穴，整体从 3/4 降到 2/4。DAPG 不用 water_guard 已经 4/4。
- 暂定最终候选：**`runs/dapg_main/last.pt`**；下一步跑 10 个官方种子，确认后写 `submission.py`。

**10 种子实测（`last.pt`，2026-12-03）**

- 中位存活 **23,939.5**，**9/10 活过一天**；唯一失败是 seed 23（存活 8,051，drown），其余 9 个种子存活 23,919–23,979，life/food 均为 20。
- 注意 CLI `--agent policy` 的 `PolicyAgent` 默认是**随机采样**；同一 seed 23 在 4 种子评测中活过（23,987），10 种子评测中溺水（8,051），存在采样方差。`submission.py` 使用 `deterministic=True`，官方 `evaluate(agent)` 的最终结果可能不同，必须实测。
- `submission.py` 已创建，`runs/dapg_main/last.pt` 复制到 `weights/best.pt`；接口自检通过（`callable(agent)=True`，pov 64，deterministic）。
- 下一步：官方 `evaluate(agent)` 10 种子（串行，约 1.5–2 小时）。

### 2.10 全课程 DAPG 结果（2026-12-03 夜 → 12-04 03:35）

- 配置：`runs/dapg_skills`，4 环境，全部 10 个任务，`staged=1`，`max_episodes=1000`，`total_steps=100000`，`bc_decay=0.995`；98 次更新、274 局、1,378,961 ticks、12,626 s（3.5 h），fps ~109。
- 课程：在 240 局时解锁到 **stage 4**（unlock_history `[45→1, 90→2, 188→3, 240→4]`），但主要是靠“每任务 12 局”的保底解锁，不是技能掌握。
- 各任务训练成功率：explore 0.18、wood 0.145、craft 0.071、tools **0**、hunt **0**、eat **0**、shelter 0.828、nightfall 0.60（n=10）、survive_day 0.667（n=27）；mean score 29.9。
- 里程碑：wood 只有 log1 24/62、log3 9/62；craft 仅 table 1/14；tools 只有 log3 1/18，没有 sword/pickaxe；hunt/eat 没有 meat；survive_day 中 t24000 18/27，但 log1 仅 6/27、table 4/27、shelter 11/27。每类任务里 `dirt` 采集量都远高于 log/plank。
- checkpoint：best.pt 在 update 88（90,112 步，select_score 66.59），last.pt 在 update 98（100k 步）。
- 结论：**全课程并没有修复技能塌缩**；策略仍然以挖土/封顶为主，只是把少量 log/table 带回了 `survive_day`，但 tools/hunt/eat 仍然为 0，survive_day 成功率也从聚焦版的 0.774 降到 0.667。说明问题不只是任务采样，PPO 的生存局部最优和 BC 锚定强度也有关。

### 2.11 BC v2 官方 10 种子（2026-12-04）

- 协议：`evaluate(agent)`，`action_repeat=1`，串行 10 个官方种子；`PolicyAgent(deterministic=False)`，未开 water_guard。
- 中位存活 **23,958.0**，**8/10 活过一天**。
- 失败：seed 23（6,305，生命 0，按历史大概率 drown）、seed 503（23,467，差 333 刻到 23,800，生命 0）。
- 其余 8 个种子全部 23,953–23,990；seed 11 虽然过关但 life 只剩 4.83、food 17，比较惊险。
- 对比：DAPG 聚焦版 CLI 10 种子（随机、action_repeat=8）是 9/10，但技能动作几乎消失；BC v2 的官方 10 种子是 8/10，同时回放里有砍树/合成/工具/战斗，技能分明显更好。
- 当前建议：如果 E1 不能产出一个技能更完整的 DAPG，最终提交优先考虑 A 的 BC v2；DAPG 的生存优势在官方 stochastic 口径下还需要单独验证（目前只有 prefix 3/4）。

### 2.12 E1 技能-only 结果（2026-12-04 夜 → 12-05 03:48）

- 配置：4 环境、100k 决策步、345 局、1,115,896 ticks、3.5 h、fps 88；任务 `explore,wood,craft,tools,hunt,eat,torch`，初始化 BC v2，`bc_decay=0.995`。
- 训练成功率：explore **0.50**、craft **0.406**、wood **0**（log1 只有 4/25）、tools **0**（log3 6/23，无 sword/pickaxe）、hunt **0**（无 meat）、eat **0**、torch **0**（只跑了 2 局）。
- 里程碑：craft 的 `table/placed` 52/128，explore `dist32` 54/108；但 wood 的 `log3`、tools 的 `sword/pickaxe`、hunt/eat 的 `meat1/ate`、torch 的 `coal/torch` 都没有出现。
- 采样：`staged=0` 仍然按成功率自适应，最终概率 explore 0.234、craft 0.490、wood/tools/hunt/eat 各 0.064、torch 0.019——**自适应采样又把难技能饿死了**。
- best.pt 在 update 96（98,304 步，select 20.04），last 在 update 98（100k 步）。
- 结论：去掉生存/庇护竞争后，explore/craft 这类简单技能明显变好（全课程时只有 0.18/0.07），但 `wood/tools/hunt/eat/torch` 仍然学不会；问题不只在 shelter/survival，**成功驱动的自适应采样 + 难技能的稀疏奖励**也是瓶颈。
- **不建议为 E1 跑完整官方评测**：它没有训练过生存，且硬技能仍为 0；最多做一次 4 种子 `survive_day` 快速诊断（验证第一天保护/死因），不值得花 1.5–2 小时跑官方 10 种子。
- 如果继续做技能向实验：把任务采样改成**固定等权**（例如 `--task-weights` 每个技能任务相同），或按任务单独训练，而不是继续用成功率自适应。
- **4 种子快速诊断（2026-12-05）**：中位存活 9,711.5，**1/4** 过一天；seed 47 以 23,893 过关，seed 11 `night_monster` 14,912、seed 23 `drown` 4,511、seed 83 `other` 987。证明“第一天保护期”不能依赖，E1 不作候选，也不值得跑完整官方 10 种子。

### 2.13 纯 PPO 聚焦对照（2026-12-05）

- 配置：`runs/ppo_target`，4 环境、`nightfall,survive_day`、`--staged 0`、cnn、无初始化、`bc_coef=0`、lr 3e-4。
- 实际：85 次更新、130 局、2,000,552 ticks、87,040 决策步、4.5 h、fps 127；因为 `total_ticks=2,000,000` 先到而停止（不是 100k 步）。
- 训练成功率：nightfall 0.667、survive_day **0.557**；survive_day 中位存活 23,975，`t24000` 39/70、`shelter` 43/70，`log1` 只有 4/70（只训练了生存任务，没有工具/打猎/进食任务）。
- checkpoint：best.pt 在 update 9（9,216 步，select 78.33），last.pt 在 update 85（87k 步）。best 很早，必须 best/last 都实测。
- 定位：纯 PPO 是报告消融，不是最终候选；它从零也能学到一定生存（训练 55.7%），说明对照不算弱，正好用来比较 BC/DAPG 初始化带来的提升。
- **4 种子评测（`last.pt`，CLI 随机、action_repeat=8）**：中位 **23,922.5**，**3/4**；seed 23 溺水 6,109，seed 11/47/83 全部过关。与 BC v2 的 3/4（23,907）几乎持平，DAPG 聚焦版是 4/4（23,947.5）——DAPG 的生存优势主要来自 seed 23，而 BC v2 的技能明显更完整。

### 2.14 最终 BC v2 官方评测（2026-12-05）

- `submission.py` 已切到 BC v2 权重（`weights/best.pt`，SHA 与 A 的 `bc.pt` 一致），`deterministic=False`。
- 原样执行官方 `evaluate(agent)`：10 个官方种子、`action_repeat=1`、串行；结果写入 `results/policy.json`。
- **中位存活 23,982，9/10 活过一天**；唯一失败是 seed 47（6,289 刻，生命 0）；其余 9 个种子 23,951–23,999，全部 life/food 20。
- 之前临时脚本的 BC v2 官方结果是 8/10（seed 23、503 失败）；这次最终入口是 9/10（seed 23 以 23,999 过关）；随机采样下存在一局左右的波动，但最终提交入口本身已核验。
- 结论：BC v2 作为最终提交，官方 10 种子 9/10；接下来只做打包和报告，不再改策略。

## 3. 训练时间估算

### 3.1 机器约束

- 22 核 CPU / 15 GB RAM / 无 GPU。
- 每个 Minecraft worker 约 2.3 GB；训练建议 `--num-envs 4`（稳）或 `5`（接近上限），评测 `--workers 5`。
- 不要同时跑训练和评测；资源缓存已把每个实例的资源复制降到约 8 秒（见 `WSL_SETUP.md`）。

### 3.2 估算

**重要修正（2026-12-02）**：如果保留作业示例的 `--max-episodes 100`，4 环境实际约 30 分钟就结束（实测 12 次更新、100 局、14,243 决策步），根本用不到 100k 决策步，也到不了 `survive_day`；下面的 4–6 小时估算只在把 `max_episodes` 调大（如 1000）让 `total_steps` 生效时成立。重跑前先和 A 统一预算。

以实测 4 环境 76.8–101 ticks/s、14.4 ticks/决策步为基准：

| 预算 | 总 ticks（估算） | 4 环境耗时 | 5 环境耗时（线性外推） |
| --- | --- | --- | --- |
| 100k 决策步 | ≈ 1.44M | **4.0–5.2 h**，加 DAPG/专家开销约 **4.5–6 h** | **3.5–5 h** |
| 100k ticks（分工图写法） | 100k | 约 0.3–0.4 h | 约 0.25–0.3 h |

注意：

- 训练循环同时受 `total_steps=100000`、`total_ticks=2,000,000`（默认）和 `max_episodes=100` 限制，谁先到谁停；实际耗时以 `metrics.jsonl` 的 `decision_steps` / `ticks` 为准。
- 上面第二行说明：如果按分工图的 `--total-ticks 100000` 跑，只有约 12.5k 决策步，时间很短但训练量大概率不够；建议按作业文档的 `--total-steps 100000`，等和 A 对齐后再最终确认。
- DAPG 的 cnn + 在线专家 + BC 损失会比纯 PPO 略慢，估算已留 10–20% 余量。
- 这是 stage 0 短任务的吞吐；长任务通常更接近 Minecraft 的 20 ticks/s/实例上限，估算属于保守范围。
- 训练前用最终配置跑一次 512 步校准，读 `fps_ticks` 再修正；估算表会更新到本文件。

### 3.3 评测时间

- CLI 10 种子、`--workers 5`：10 局分两批，每局最长约 20 分钟（24k ticks @ 20 tps），约 **20–40 分钟**；早死会更短。
- 官方 `evaluate(agent)` 串行 10 局：文档估计 **70–200 分钟**，建议夜间跑，留 2–3 小时。

## 4. 实验矩阵与命令

| 实验 | 初始化 | bc_coef | arch | 作用 |
| --- | --- | --- | --- | --- |
| DAPG 主实验 | `runs/dagger/bc.pt` | 0.5，decay 0.98 | cnn（跟随 checkpoint） | 主策略 |
| 纯 PPO 对照 | 无 | 0 | cnn | 与 DAPG 同架构，公平消融 |
| 可选：DAPG 无 BC 损失 | `runs/dagger/bc.pt` | 0 | cnn | 分离“初始化”和“在线 BC” |
| 可选：纯向量 PPO | 无 | 0 | mlp | 作业路线 2 官方配方 |
| BC-only | A 提供 | — | — | 直接用于对比 |

### 4.1 纯 PPO 对照（聚焦目标）

```bash
xvfb-run -a python scripts/mcrl.py ppo --run runs/ppo_target --arch cnn \
    --tasks nightfall,survive_day --staged 0 \
    --num-envs 4 --total-steps 100000 --max-episodes 1000 \
    --device cpu --torch-threads 2
```

- 和 DAPG 主实验同任务、同预算，用来隔离“BC 初始化 + 在线 BC 损失”的作用。
- 首夜全课程 `--max-episodes 100` 的结果保留为课程失败案例（见 2.6）；全课程重跑用 `--max-episodes 1000`。
- 作业文档的 mlp 版可把 `--arch mlp`，时间允许再补。

### 4.2 DAPG 主实验（聚焦目标）

```bash
xvfb-run -a python scripts/mcrl.py ppo --run runs/dapg_main \
    --init runs/bc_v2/bc.pt --pov-size 64 --action-repeat 8 \
    --tasks nightfall,survive_day --staged 0 \
    --num-envs 4 --total-steps 100000 --max-episodes 1000 \
    --bc-coef 0.5 --bc-decay 0.98 --lr 1e-4 --device cpu --torch-threads 2
```

可选消融（同初始化、不加在线 BC）：

```bash
xvfb-run -a python scripts/mcrl.py ppo --run runs/dapg_no_bc \
    --init runs/bc_v2/bc.pt --pov-size 64 --action-repeat 8 \
    --tasks nightfall,survive_day --staged 0 \
    --num-envs 4 --total-steps 100000 --max-episodes 1000 \
    --bc-coef 0 --lr 1e-4 --device cpu --torch-threads 2
```

### 4.3 评测

```bash
# DAPG 主策略
xvfb-run -a python scripts/mcrl.py eval \
    --agent policy --checkpoint runs/dapg_main/best.pt \
    --workers 5 --record --out runs/eval/dapg_main.json

# 纯 PPO 对照
xvfb-run -a python scripts/mcrl.py eval \
    --agent policy --checkpoint runs/ppo_target/best.pt \
    --workers 5 --record --out runs/eval/ppo_target.json
```

正式入口（`submission.py` 完成后）：

```bash
xvfb-run -a python -c "
from submission import agent
from survive_day.eval import evaluate, write_report
report = evaluate(agent)
write_report(report, 'results/policy.json')
"
```

### 4.4 checkpoint 行为（纯 PPO 也会保存）

- **`last.pt` 一定会保存**：`train_ppo` 在每次更新号是 `save_every`（默认 10）的倍数时写一次 `runs/<run>/last.pt`，训练正常结束时再写一次。
- 4 环境 × `rollout_steps=256` 时，一次更新约 1024 个决策步；按实测吞吐，`last.pt` 大约每 25–30 分钟保存一次。即使半夜崩了，最多丢约 10 次更新。
- **`best.pt` 是条件保存**：只有 `selection_score(...)` 非空且超过历史最佳时才写。对 `survive_day` 的要求是至少打满 3 局，所以课程还没解锁到该阶段时 `best.pt` 可能不存在。
- 纯 PPO 对照如果只生成了 `last.pt`，直接用 `last.pt` 做消融评测即可；如果一定要 `best.pt`，可以加 `--start-stage 3`（或 `--staged 0`）重跑，但这会改变训练分布，需要在报告里说明。
- 训练同时会生成 `config.json`、`metrics.jsonl`、`episodes.jsonl`、`log.txt`、`dashboard.html`；`replay_every=20` 时每 20 次更新给 0 号环境保存一局回放。
- 训练后先检查 `runs/dapg_main/best.pt` / `runs/ppo_target/best.pt` 是否存在；不存在时不要直接拿空路径去评测。

### 4.5 夜间启动脚本（DAPG / PPO）

`scripts/run_overnight.sh` 是通用启动器，两个 wrapper：

```bash
# 默认 DAPG 主实验：runs/dapg_main，init runs/bc_v2/bc.pt，
# tasks=nightfall,survive_day，staged=0，4 env，100k 步，bc .5/.98，lr 1e-4
bash scripts/run_dapg_overnight.sh

# 默认纯 PPO 对照：runs/ppo_target，cnn，同任务/预算，lr 3e-4，从零
bash scripts/run_ppo_overnight.sh

# 想用 5 环境（内存紧张慎用）
NUM_ENVS=5 bash scripts/run_dapg_overnight.sh

# 只打印将执行的命令
DRY_RUN=1 bash scripts/run_dapg_overnight.sh

# 第二天查看状态、日志、last.pt/best.pt
bash scripts/run_dapg_overnight.sh status
bash scripts/run_ppo_overnight.sh status

# 全课程（可选）
TASKS=explore,wood,craft,tools,hunt,eat,shelter,nightfall,survive_day,torch \
STAGED=1 MAX_EPISODES=1000 bash scripts/run_dapg_overnight.sh
```

注意：脚本只负责后台运行；锁屏可以，但 **Windows 不能进入睡眠/休眠**，否则 WSL 会暂停、训练停止。请在电源设置里把“接通电源时睡眠”设为“从不”，并保持电源适配器连接。

### 4.6 E1：技能-only DAPG（2026-12-04 准备，晚上运行）

目的：验证去掉 `shelter/nightfall/survive_day` 的竞争后，策略能否学到更多技能。

| 配置 | 值 |
| --- | --- |
| 任务 | `explore,wood,craft,tools,hunt,eat,torch`（不含 survival/shelter） |
| 课程 | `--staged 0`（不按阶段解锁，全部自适应采样） |
| 初始化 | `runs/bc_v2/bc.pt` |
| BC 锚定 | `bc_coef=0.5`、`bc_decay=0.995` |
| 环境/预算 | 4 env、100k 决策步、`max_episodes=1000` |
| run 目录 | `runs/dapg_skills_only` |
| 日志 | `logs/dapg_skills_only_overnight.log` |

```bash
# 启动（晚上）
bash scripts/run_skill_only_overnight.sh

# 查看状态
bash scripts/run_skill_only_overnight.sh status

# 只打印命令
DRY_RUN=1 bash scripts/run_skill_only_overnight.sh
```

注意：这个实验**完全不训练生存**，`survive_day` 评测可能因夜间死亡而失败；这正好可以验证“第一天保护期”是否成立。如果技能上来了但存活不行，再考虑加回低权重的 `shelter/survive_day` 或做奖励 shaping 实验。

## 5. 超参数表（报告可直接用）

| 参数 | 纯 PPO 对照 | DAPG 主实验 |
| --- | --- | --- |
| 初始化 | 无 | `runs/bc_v2/bc.pt` |
| 网络 | cnn（另可选 mlp） | cnn（跟随 checkpoint） |
| 任务 / 课程 | `nightfall,survive_day`，`--staged 0` | 同左 |
| `num_envs` | 4（内存允许可 5） | 4（内存允许可 5） |
| `rollout_steps` | 256 | 256 |
| `epochs` / `minibatch` | 4 / 256 | 4 / 256 |
| `gamma` / `lam` | 0.99 / 0.95 | 0.99 / 0.95 |
| `clip` | 0.2 | 0.2 |
| `lr` | 3e-4 | 1e-4 |
| `ent_coef` / `vf_coef` | 0.01 / 0.5 | 0.01 / 0.5 |
| `max_grad_norm` | 0.5 | 0.5 |
| `bc_coef` / `bc_decay` | 0 / — | 0.5 / 0.98 |
| `bc_min` | 0 | 0 |
| `critic_warmup` | — | 3 |
| `total_steps` | 100000 | 100000 |
| `max_episodes` | 1000（保险，实际由 `total_steps` 先到） | 1000 |
| `action_repeat` | 8 | 8 |
| 训练种子 | 1000–1999 | 1000–1999 |
| 评测种子 | 11,23,47,83,149,211,307,401,503,607 | 同左 |
| `pov_size` | 64（cnn） | 64 |
| 设备 | cpu | cpu |

训练种子与评测种子由代码强制不相交；不要用评测种子训练。

## 6. 依赖与协作

- **A**：`runs/dagger/bc.pt`（预计 12-02 或 12-03）和 `Expert.survival_strategy`。拿到后先验证：
  ```bash
  python - <<'PY'
  from mc_rl.models import load_checkpoint
  model, extra = load_checkpoint("runs/dagger/bc.pt", "cpu", upgrade=True)
  print(model.arch, model.pov_size, extra.get("update"), extra.get("ticks"))
  PY
  ```
- **C**：三基线 `runs/eval/{noop,daytime,random_macro}.json` 和 dashboard；B 提供 `runs/eval/dapg.json`、`runs/eval/ppo_pure.json`、`runs/*/metrics.jsonl`、replay HTML。
- **组长**：汇总最终 zip；B 提供 `submission.py`、`weights/best.pt`、`code/mc_rl/ppo.py`、results 和 replay。
- `runs/`、`weights/` 都在 `.gitignore` 里，检查点和权重通过共享盘/网盘交接，不要提交到 git。

## 7. 风险与待办

1. **A 的 bc.pt / expert 延迟**：DAPG 阻塞；先跑纯 PPO 对照，期间完成 `submission.py` 骨架和评测脚本。
2. **`--total-ticks` vs `--total-steps`**：分工图写 100k ticks，文档写 100k steps；建议按文档，等和 A 对齐后更新本文件。
3. **内存**：5 个环境约 11.5 GB + Python/torch，已接近 15 GB；先 4 个跑稳，再尝试 5 个；不要同时训练 + 评测。
4. **`best.pt` 可能不存在**：见 4.4。
5. **发布包 TODO 计数测试**：见 2.5。
6. **评测耗时长**：10 种子串行 70–200 分钟，提前排期。
7. **DAPG 标签质量**：依赖 A 的生存策略；如果 A 的策略不完整，在线 BC 的收益会变差，需要在报告中说明。

## 8. 报告 / PPT 可用的要点

- GAE 的推导：TD 误差、逆向累积、`dones` 截断和 `last_value` 自举。
- PPO 目标：概率比、裁剪、价值 MSE、合法动作熵、优势标准化和单样本保护。
- DAPG：BC 初始化 + 在线 BC 损失 + 衰减 + critic warmup；为什么不是单纯 BC 或单纯 PPO。
- 消融设计：DAPG vs 纯 PPO vs BC-only；可选 DAPG w/o BC loss。
- 时间预算：4–6 h/次训练，10 种子评测 20–40 min（CLI）/70–200 min（官方）。
- 失败分析维度：饥饿、摔落、夜间怪物、洞穴、溺水（由 C 汇总）。

## 9. 下一步

- [x] 2026-12-01：实现 `compute_gae` / `ppo_loss`；单元测试、mock PPO、mock DAPG、真实短跑校准完成。
- [x] 2026-12-01 夜间：纯 PPO 对照已启动并跑完，但 `--max-episodes 100` 在约 32 分钟、100 局时结束；只到 stage 1，`last.pt` 有、`best.pt` 无。结论见 2.6。
- [x] 2026-12-02：合并 A 的 `feature/expert-imitation`；`tests.test_mc_rl` 33 项 OK（2 跳过）；`bc.pt` 放到 `runs/bc_v2/bc.pt` 并校验 SHA；mock DAPG 与真实短 DAPG 冒烟均通过。见 2.7。
- [x] 2026-12-02：夜间脚本扩展为 `scripts/run_dapg_overnight.sh` / `scripts/run_ppo_overnight.sh`（共用 `run_overnight.sh`），默认聚焦方案，DRY_RUN 验证通过。
- [x] 2026-12-02 晚：`bash scripts/run_dapg_overnight.sh` 完成 DAPG 主实验（100k 步、5 环境、3.3 h），产出 `best.pt` / `last.pt`。见 2.9。
- [x] 2026-12-03：4 种子对比完成：DAPG best 4/4（23,942）、last 4/4（23,947.5）、BC v2 3/4（23,907）；BC v2 + water_guard 反而 2/4（cave）。暂定 `last.pt` 为最终候选。
- [x] 2026-12-03：DAPG `last.pt` 10 种子评测：中位 23,939.5，9/10 过一天，仅 seed 23 溺水；`submission.py` 已创建并通过接口自检。
- [x] 官方 deterministic 10 种子：6/10，中位 23,974.5；stochastic 前 4 种子 3/4。deterministic 策略明显更脆，官方最终口径需要再定。
- [x] 2026-12-03 夜：全课程 DAPG 完成（`runs/dapg_skills`）；技能没有恢复：tools/hunt/eat 成功率 0，survive_day 0.667，仍然以挖土/庇护为主。见 2.10。
- [x] 2026-12-04：准备 E1 技能-only DAPG 脚本 `scripts/run_skill_only_overnight.sh`，DRY_RUN 验证通过；今晚运行。见 4.6。
- [x] 2026-12-04 上午：BC v2 官方 10 种子（随机采样、action_repeat=1、串行）完成：**8/10，中位 23,958**；失败 seed 23、503。见 2.11。
- [x] 2026-12-04 晚：E1 技能-only 完成（100k 步、3.5 h）；explore 0.50、craft 0.406，但 wood/tools/hunt/eat/torch 仍为 0，不值得跑完整官方评测。见 2.12。
- [x] 2026-12-05：E1 4 种子快速诊断完成：1/4 过一天，中位 9,711.5；seed 11 night_monster、23 drown、83 other，证明没有第一天保护。
- [x] 2026-12-05：纯 PPO 聚焦对照完成（`runs/ppo_target`）：训练 survive_day 55.7%，2M ticks/4.5 h；best/last 已保存。见 2.13。
- [x] 纯 PPO 4 种子评测：中位 23,922.5，3/4（seed 23 溺水）；和 BC v2 持平，DAPG 4/4 的优势主要在 seed 23。见 2.13。
- [x] 最终提交已切到 BC v2：`weights/best.pt` 复制自 `runs/bc_v2/bc.pt`，`submission.py` 使用 `deterministic=False`；接口自检通过。
- [x] 2026-12-05：精确官方 `evaluate(agent)` 完成：**9/10，中位 23,982**，仅 seed 47 失败；`results/policy.json` 已生成。见 2.14。
- [ ] 打包：`submission.py` + `weights/best.pt` + `code/` + `results/policy.json` + 三基线 + BC v2 回放 + report/PPT。
- [ ] 当前决策：**BC v2 是技能+生存最稳的候选**（官方 8/10，中位 23,958）；纯 PPO 作为报告消融，不影响最终提交。
- [ ] 最终：确定提交权重 → 官方 `evaluate(agent)` → 打包 results/replay/report。
- [ ] 目标：2027-01-10 截止前完成，尽量一个月内收尾。
