"""助教评测入口：加载 BC v2（A 的 DAgger 权重）并输出宏动作。

权重放在与本文件同级的 ``weights/best.pt``（打包时提供）。
评测环境使用 action_repeat=1，PolicyAgent/MacroAgent 会自动把训练时的 8 刻宏动作展开。
"""

from pathlib import Path

from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint

HERE = Path(__file__).resolve().parent
model, _ = load_checkpoint(str(HERE / "weights" / "best.pt"), device="cpu")
agent = PolicyAgent(model, device="cpu", deterministic=False, pov_size=int(model.pov_size))
