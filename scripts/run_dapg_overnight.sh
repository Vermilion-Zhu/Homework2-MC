#!/usr/bin/env bash
# 夜间 DAPG 主实验（聚焦 nightfall,survive_day）。
# 用法：bash scripts/run_dapg_overnight.sh [status]
# 所有参数/覆盖方式见 scripts/run_overnight.sh。
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ALGO=dapg exec bash "$DIR/run_overnight.sh" "$@"
