#!/usr/bin/env bash
# 夜间纯 PPO 对照（聚焦 nightfall,survive_day）。
# 用法：bash scripts/run_ppo_overnight.sh [status]
# 所有参数/覆盖方式见 scripts/run_overnight.sh。
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALGO=ppo exec bash "$DIR/run_overnight.sh" "$@"
