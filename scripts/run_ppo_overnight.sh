#!/usr/bin/env bash
# 夜间启动纯 PPO 对照（成员 B）。
#
# 用法：
#   bash scripts/run_ppo_overnight.sh                 # 后台启动，默认 4 环境
#   NUM_ENVS=5 bash scripts/run_ppo_overnight.sh      # 5 环境（内存紧张时慎用）
#   bash scripts/run_ppo_overnight.sh status          # 查看状态、日志、checkpoint
#   DRY_RUN=1 bash scripts/run_ppo_overnight.sh       # 只打印命令，不启动
#
# 可覆盖：RUN / NUM_ENVS / TOTAL_STEPS / MAX_EPISODES / ARCH / LOG
#
# 注意：MAX_EPISODES=100（作业示例）实测在 4 环境下约 30 分钟、只到 stage 1 就结束；
# 想跑满 100k 决策步并让课程推进到 survive_day，用 MAX_EPISODES=1000 左右。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN="${RUN:-runs/ppo_pure}"
NUM_ENVS="${NUM_ENVS:-4}"
TOTAL_STEPS="${TOTAL_STEPS:-100000}"
MAX_EPISODES="${MAX_EPISODES:-100}"
ARCH="${ARCH:-cnn}"
LOG="${LOG:-logs/ppo_pure_overnight.log}"
PIDFILE="$RUN/overnight.pid"
CONDA_SH="${CONDA_SH:-/mnt/d/ENTER/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-mc}"

if [ "${1:-}" = "status" ]; then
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
        echo "best.pt 尚未生成：需要 survive_day 至少打满 3 局；评测可先用 last.pt"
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

CMD=(python scripts/mcrl.py ppo --run "$RUN" --arch "$ARCH"
     --num-envs "$NUM_ENVS" --total-steps "$TOTAL_STEPS" --max-episodes "$MAX_EPISODES"
     --device cpu --torch-threads 2)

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

echo "启动纯 PPO 对照：NUM_ENVS=$NUM_ENVS ARCH=$ARCH TOTAL_STEPS=$TOTAL_STEPS"
echo "提示：确保 Windows 接通电源时不会睡眠（锁屏可以），否则 WSL 会暂停。"
nohup xvfb-run -a "${CMD[@]}" >> "$LOG" 2>&1 &
PID=$!
echo "$PID" > "$PIDFILE"
echo "PID $PID"
echo "日志 $LOG"
echo "查看状态：bash scripts/run_ppo_overnight.sh status"
echo "停止：kill $PID"
