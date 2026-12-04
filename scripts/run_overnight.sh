#!/usr/bin/env bash
# 夜间训练启动器（DAPG / PPO），成员 B。
#
# 一般通过 wrapper 调用：
#   bash scripts/run_dapg_overnight.sh [status]
#   bash scripts/run_ppo_overnight.sh  [status]
#
# 也可以直接：
#   ALGO=dapg bash scripts/run_overnight.sh
#   DRY_RUN=1 ALGO=dapg bash scripts/run_overnight.sh
#
# 默认口径（2026-12-02 与 A 对齐的聚焦方案）：
#   DAPG: runs/dapg_main，--init runs/bc_v2/bc.pt，
#         --tasks nightfall,survive_day --staged 0，
#         4 env、100k 决策步、max 1000 局，
#         --bc-coef 0.5 --bc-decay 0.98 --lr 1e-4 --pov-size 64 --action-repeat 8
#   PPO:  runs/ppo_target，cnn，同样任务/预算，lr 3e-4，从零
#
# 可覆盖：ALGO / RUN / INIT / TASKS / STAGED / NUM_ENVS / TOTAL_STEPS /
#         MAX_EPISODES / ARCH / LR / POV_SIZE / ACTION_REPEAT / BC_COEF / BC_DECAY / LOG
#
# 全课程（可选）：
#   TASKS=explore,wood,craft,tools,hunt,eat,shelter,nightfall,survive_day,torch \
#   STAGED=1 MAX_EPISODES=1000 bash scripts/run_dapg_overnight.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ALGO="${ALGO:-dapg}"
case "$ALGO" in
    dapg)
        RUN="${RUN:-runs/dapg_main}"
        INIT="${INIT:-runs/bc_v2/bc.pt}"
        LR="${LR:-1e-4}"
        ;;
    ppo)
        RUN="${RUN:-runs/ppo_target}"
        INIT="${INIT:-}"
        LR="${LR:-3e-4}"
        ;;
    *)
        echo "错误：ALGO 只能是 dapg 或 ppo（当前 $ALGO）。" >&2
        exit 1
        ;;
esac

TASKS="${TASKS:-nightfall,survive_day}"
STAGED="${STAGED:-0}"
NUM_ENVS="${NUM_ENVS:-4}"
TOTAL_STEPS="${TOTAL_STEPS:-100000}"
MAX_EPISODES="${MAX_EPISODES:-1000}"
ARCH="${ARCH:-cnn}"
POV_SIZE="${POV_SIZE:-64}"
ACTION_REPEAT="${ACTION_REPEAT:-8}"
BC_COEF="${BC_COEF:-0.5}"
BC_DECAY="${BC_DECAY:-0.98}"
LOG="${LOG:-logs/${ALGO}_overnight.log}"
PIDFILE="$RUN/overnight.pid"
CONDA_SH="${CONDA_SH:-/mnt/d/ENTER/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-mc}"

if [ "${1:-}" = "status" ]; then
    echo "== $ALGO | RUN=$RUN =="
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
        echo "[运行中] PID $(cat "$PIDFILE")"
    else
        echo "[未运行]（PID 文件不存在或进程已结束）"
    fi
    echo "--- 最近日志 ---"
    tail -n 15 "$LOG" 2>/dev/null || echo "(暂无)"
    echo "--- checkpoints ---"
    if compgen -G "$RUN/*.pt" >/dev/null; then
        ls -lh "$RUN"/*.pt
    else
        echo "(暂无 .pt)"
    fi
    if [ -f "$RUN/best.pt" ]; then
        echo "best.pt 已生成"
    else
        echo "best.pt 尚未生成：若训练任务不含 survive_day，选择指标会退化为任务平均分；没有 best 时用 last.pt"
    fi
    echo "--- 最近 metrics ---"
    tail -n 2 "$RUN/metrics.jsonl" 2>/dev/null || echo "(暂无)"
    exit 0
fi

if [ ! -f "$CONDA_SH" ]; then
    echo "错误：找不到 $CONDA_SH；用 CONDA_SH=/path/to/conda.sh 指定。" >&2
    exit 1
fi
# conda 的 activate.d（openjdk 等）不是 set -u 安全的，激活期间临时关闭
set +u
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u

export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONUNBUFFERED=1

for tool in xvfb-run xrandr java python; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "错误：缺少 $tool（xrandr 需要 sudo apt install -y x11-xserver-utils）" >&2
        exit 1
    fi
done
if ! java -version 2>&1 | grep -q '1\.8\.'; then
    echo "错误：java 不是 1.8（当前 JAVA_HOME=$JAVA_HOME）" >&2
    exit 1
fi
if [ "$ALGO" = "dapg" ] && [ ! -f "$INIT" ]; then
    echo "错误：DAPG 初始化权重不存在：$INIT" >&2
    exit 1
fi

CMD=(python scripts/mcrl.py ppo --run "$RUN" --arch "$ARCH"
     --pov-size "$POV_SIZE" --action-repeat "$ACTION_REPEAT"
     --tasks "$TASKS" --staged "$STAGED"
     --num-envs "$NUM_ENVS" --total-steps "$TOTAL_STEPS" --max-episodes "$MAX_EPISODES"
     --lr "$LR" --device cpu --torch-threads 2)
if [ -n "$INIT" ]; then
    CMD+=(--init "$INIT")
fi
if [ "$ALGO" = "dapg" ]; then
    CMD+=(--bc-coef "$BC_COEF" --bc-decay "$BC_DECAY")
fi

mkdir -p "$(dirname "$LOG")"
if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY_RUN: xvfb-run -a ${CMD[*]}"
    exit 0
fi

mkdir -p "$RUN"
if [ -e "$RUN/metrics.jsonl" ] || [ -e "$RUN/last.pt" ]; then
    echo "错误：$RUN 已有训练数据；换 RUN=... 或先移走旧目录。" >&2
    exit 1
fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "错误：已有训练在跑（PID $(cat "$PIDFILE")）。" >&2
    exit 1
fi
if pgrep -f "mcrl.py ppo --run $RUN" >/dev/null 2>&1; then
    echo "错误：进程里已有同一 run 的训练。" >&2
    exit 1
fi

echo "启动 $ALGO：RUN=$RUN，NUM_ENVS=$NUM_ENVS，TASKS=$TASKS，STAGED=$STAGED"
if [ -n "$INIT" ]; then
    echo "初始化权重：$INIT"
fi
echo "预算：TOTAL_STEPS=$TOTAL_STEPS，MAX_EPISODES=$MAX_EPISODES；预计 4–6 小时"
echo "提示：确保 Windows 接通电源时不会睡眠（锁屏可以），否则 WSL 会暂停。"
nohup xvfb-run -a "${CMD[@]}" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PIDFILE"
echo "PID $PID"
echo "日志 $LOG"
echo "查看状态：bash scripts/run_${ALGO}_overnight.sh status"
echo "停止：kill $PID"
