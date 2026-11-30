# WSL2 真实环境配置与排错

> 2026-11-30 排查记录，适用于 Windows + WSL2（Ubuntu 22.04 / 24.04）的 `mc` conda 环境。
> 补充 `Homework2-Minecraft.md` §0.3 / §0.9 没有覆盖的两个 WSL 坑。

## TL;DR

```bash
# 1) 必装：MineRL 自带的 LWJGL 需要外部 xrandr 命令
sudo apt update && sudo apt install -y x11-xserver-utils

# 2) 强烈建议：把 Minecraft 资源放进 WSL 本地盘，避免每个实例启动时复制 688 MB（见第 2 节）
```

装完第 1 条后，按 §0.9 用 `xvfb-run -a python ...` 跑即可；第一次启动会慢，见第 2 节。

---

## 1. §0.9 报 "MineRL could not detect an X Server"

### 现象

`env.reset()` 抛出：

```
RuntimeError: ERROR! MineRL could not detect an X Server, Monitor, or Virtual Monitor!
```

`logs/error.log` 里只有 MineRL 的这段提示，但在 Java 进程的启动日志里，真正的异常是：

```
java.lang.ArrayIndexOutOfBoundsException: 0
    at org.lwjgl.opengl.LinuxDisplay.getAvailableDisplayModes(LinuxDisplay.java:951)
    at org.lwjgl.opengl.LinuxDisplay.init(LinuxDisplay.java:738)
    at org.lwjgl.opengl.Display.<clinit>
```

MineRL 的 `_check_for_launch_errors()` 只匹配到 `Display.<clinit>` 这一行就抛出了上面那条误导性的“找不到 X server”，把真实异常盖掉了。

### 原因

MineRL 0.4.4 自带的 LWJGL 2.9.4-nightly 在初始化显示时，会通过 `Runtime.exec` 执行外部命令：

```text
xrandr -q
```

再解析输出来枚举显示模式。WSL 默认没有安装 `xrandr`（它在 Ubuntu 桌面版的 `x11-xserver-utils` 包里），于是 `XRandR.getScreenNames()` 返回空数组，紧跟其后的 `getScreenNames()[0]` 越界。**即使 X server 本身可用（WSLg 的 `DISPLAY=:0` 或 `xvfb-run`）也会报这个错**，所以 `xvfb-run` 单独并不能救。

### 修复

```bash
sudo apt update
sudo apt install -y x11-xserver-utils
```

验证：

```bash
xvfb-run -a xrandr -q
```

应看到类似：

```
Screen 0: minimum 1 x 1, current 1280 x 1024, maximum 1280 x 1024
...
   1280x1024     60.00*+
```

然后重新执行 §0.9 的命令（保留 `xvfb-run -a`）：

```bash
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
xvfb-run -a python - <<'PY'
from survive_day import make_env
env = make_env(11, action_repeat=8, strip_reward=True)
obs = env.reset()
print("REAL_ENV_RESET_OK", sorted(obs.keys()))
env.close()
PY
```

看到 `REAL_ENV_RESET_OK [...]` 即通过。

> 注：`scripts/mcrl.py` 会自动调用 `require_java8()` 和 `ensure_display()`（后者会检查 `DISPLAY` 并在需要时拉起 Xvfb），但 §0.9 的片段是直接调 `survive_day.make_env`，不经过这些检查，所以必须自己加 `xvfb-run -a`，并且装好 `xrandr`。

---

## 2. 实例启动时复制 688 MB（约 10 分钟）

### 现象

第一次 `env.reset()` 长时间没有输出，看起来像卡死；`logs/minerl_watchers/` 里能看到 watcher 已启动。实测完整一轮约 10 分钟才进入 Java 启动。

### 原因

conda 环境在 `/mnt/d`（DrvFs / 9p）。MineRL 每次创建一个 Minecraft 实例都会执行：

```python
shutil.copytree(<minerl>/Malmo/Minecraft, <临时实例目录>)
```

这份目录有 **688 MB、14242 个文件**。在 `/mnt/d` 上逐文件读取非常慢（实测约 1 MB/s，整份约 10 分钟）。并行训练时每个 worker 都要复制一份，会成倍放大。

**只把 `Minecraft` 目录做成指向 ext4 的符号链接没有用**：路径前缀仍然在 `/mnt/d` 上，每次打开文件都要重新走 9p 的目录查找。实测复制同一份 114 MB 的 `build`：

| 源路径 | 耗时 |
| --- | --- |
| 直接指向 ext4（`~/.cache/.../Minecraft/build`） | 0.57 s |
| 经 `/mnt/d/.../Minecraft` 符号链接 | 28 s |

所以必须让 `InstanceManager.MINECRAFT_DIR` **直接等于 ext4 路径**，而不是 `/mnt/d` 下的链接。

### 一次性配置（每位组员各做一次）

第 1 步：把资源复制到 WSL 本地盘（约 10 分钟，只需一次）：

```bash
if [ ! -d "$HOME/.cache/minerl/Minecraft" ]; then
  mkdir -p "$HOME/.cache/minerl"
  cp -a "$CONDA_PREFIX/lib/python3.8/site-packages/minerl/Malmo/Minecraft" "$HOME/.cache/minerl/"
fi
```

第 2 步：让 `minerl` 优先读取 `MINERL_MINECRAFT_DIR`（修改的是 env 内的 `malmo.py`，不在本仓库里；重装 `minerl` 后会丢失，需要重跑）：

```bash
python - <<'PY'
import os
from pathlib import Path

p = Path(os.environ["CONDA_PREFIX"]) / "lib/python3.8/site-packages/minerl/env/malmo.py"
s = p.read_text()
old = "    MINECRAFT_DIR = os.path.join(os.path.dirname(__file__), '..', 'Malmo', 'Minecraft')"
new = (
    "    _mc_override = os.environ.get('MINERL_MINECRAFT_DIR')\n"
    "    MINECRAFT_DIR = _mc_override if _mc_override and os.path.isdir(_mc_override) "
    "else os.path.join(os.path.dirname(__file__), '..', 'Malmo', 'Minecraft')"
)
if new in s:
    print("already patched")
elif old in s:
    p.write_text(s.replace(old, new, 1))
    print("patched", p)
else:
    raise SystemExit("pattern not found: " + str(p))
PY
```

第 3 步：激活 conda 环境时自动设置变量：

```bash
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
printf 'export MINERL_MINECRAFT_DIR="$HOME/.cache/minerl/Minecraft"\n' \
  > "$CONDA_PREFIX/etc/conda/activate.d/minerl_cache.sh"
```

重新激活后验证：

```bash
conda deactivate && conda activate mc
echo "$MINERL_MINECRAFT_DIR"          # 应为 /home/<你>/.cache/minerl/Minecraft

python - <<'PY'
import os, shutil, tempfile, time
from minerl.env.malmo import InstanceManager
print("MINECRAFT_DIR =", InstanceManager.MINECRAFT_DIR)
d = tempfile.mkdtemp()
t = time.time()
shutil.copytree(InstanceManager.MINECRAFT_DIR, os.path.join(d, "Minecraft"),
                ignore=shutil.ignore_patterns("**.lock"))
print("copy %.1f s" % (time.time() - t))
shutil.rmtree(d)
PY
```

整份 688 MB 的复制应从约 10 分钟降到 **约 8 秒**。

### 说明

- 缓存目录约 700 MB，可随时删除重建；删掉后补丁会自动回退到原来的 `/mnt/d` 路径（仍然能跑，只是慢）。
- 补丁只是多读一个环境变量，不影响其他逻辑；如果不想改 `malmo.py`，也可以每次启动前手动 `export MINERL_MINECRAFT_DIR=...`，但 conda 的 `activate.d` 方式最省心。
- 不要在仓库里创建这份缓存（`runs/`、`.cache/` 都在 `.gitignore` 里）；放在 `~/.cache` 最合适。

---

## 3. Java 8、JAVA_HOME 与 DISPLAY

- MineRL 0.4.4 必须用 **Java 8**。`mc` 环境自带 Zulu 8，位于 `$CONDA_PREFIX/bin/java`；按 §0.9 先执行：

  ```bash
  export JAVA_HOME="$CONDA_PREFIX"
  export PATH="$JAVA_HOME/bin:$PATH"
  java -version    # 应显示 1.8.0_xxx
  ```

- 在无桌面的 WSL 里，真实环境一律用 `xvfb-run -a` 包住命令。WSLg 即使提供了 `DISPLAY=:0`，也建议保持 `xvfb-run` 的习惯，避免图形环境差异。
- `scripts/mcrl.py` 自带 Java 8 检查与 Xvfb 自动启动；§0.9 的裸 `python` 片段没有，所以需要手动 `xvfb-run`。

---

## 4. 失败运行留下的临时文件

- MineRL 会把实例复制到 `/tmp/tmpXXXXXX`，异常退出时可能残留，每份约 700 MB：

  ```bash
  ls -ld /tmp/tmp*   # 确认没有 python/java 在跑后再删
  rm -rf /tmp/tmpXXXXXX
  ```

- 被 `timeout` / Ctrl-C 杀掉的 `xvfb-run` 可能留下孤儿 Xvfb：

  ```bash
  ps -eo pid,args | grep Xvfb
  # 确认是自己的测试进程后：kill <pid>
  ```

- MineRL 的 watcher 日志在 `logs/minerl_watchers/`（已被 `.gitignore` 忽略），可随时清理。

---

## 5. 最小检查清单

```bash
conda activate mc
export JAVA_HOME="$CONDA_PREFIX"; export PATH="$JAVA_HOME/bin:$PATH"
java -version                    # 1.8
command -v xrandr                # 有输出（否则 sudo apt install -y x11-xserver-utils）
xvfb-run -a xrandr -q            # 能打印 Screen 和模式
echo "$MINERL_MINECRAFT_DIR"     # 指向 ~/.cache/minerl/Minecraft（可选加速）
xvfb-run -a python -c "from survive_day import make_env; env = make_env(11); env.reset(); print('OK'); env.close()"
```
