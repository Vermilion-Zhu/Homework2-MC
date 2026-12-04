#!/usr/bin/env bash
# E1：技能-only DAPG 实验（排除 shelter / nightfall / survive_day）。
#
# 目的：验证“去掉生存/庇护任务的竞争后，策略能否学到更多技能”。
# 训练任务：explore, wood, craft, tools, hunt, eat, torch
# 初始化：A 的 BC v2；BC 锚定衰减更慢（0.995）
# 预算：4 环境、100k 决策步、max 1000 局；预计 3–4 小时
#
# 用法：
#   bash scripts/run_skill_only_overnight.sh
#   bash scripts/run_skill_only_overnight.sh status
#   DRY_RUN=1 bash scripts/run_skill_only_overnight.sh
#
# 今晚跑之前建议先 DRY_RUN 确认命令；该实验不包含生存任务，评估时再另测 survive_day。
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TASKS=explore,wood,craft,tools,hunt,eat,torch \
STAGED=0 \
RUN=runs/dapg_skills_only \
INIT=runs/bc_v2/bc.pt \
BC_DECAY=0.995 \
MAX_EPISODES=1000 \
TOTAL_STEPS=100000 \
NUM_ENVS=4 \
LOG=logs/dapg_skills_only_overnight.log \
ALGO=dapg exec bash "$DIR/run_overnight.sh" "$@"
