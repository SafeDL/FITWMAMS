
Windows 远程 Colab 与 Google Drive 数据总线工作流

本文档记录 `META_LEARNING`（`risk-manifold-transfer`）在 **Windows 本机（免 WSL2）** 下使用 `rclone` 同步 Google Drive、并通过浏览器或 VS Code `Google.colab` 扩展运行远程实验的配置与操作规范。

## 1. 账号、GCP 与项目隔离配置

本项目与参考项目（`av-causal-risk`）共用同一 Google 账号与 GCP OAuth 客户端，但 **Drive 数据目录和 Colab 实验命名完全隔离**：

| 配置项                                       | 取值                                                                                                          | 备查链接 / 说明                                                                                                                                                          |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Google AI Pro / Colab / Drive 账号** | `jiangzm22@gmail.com`                                                                                       | https://colab.research.google.com/ · https://drive.google.com/                                                                                                          |
| **已建好的 GCP 项目**                  | `drivingvideo-460813`                                                                                       | https://console.cloud.google.com/home/dashboard?project=drivingvideo-460813                                                                                              |
| **可复用 rclone OAuth 客户端**         | `rclone-linux-crave`Client ID：`482905200846-revfo9q6tcs2qr79hk8s9s6bve6scrng.apps.googleusercontent.com` | 查看/复制 Client Secret：https://console.cloud.google.com/auth/clients?project=drivingvideo-460813                                                                       |
| **OAuth 受众 / Drive API（已配好）**   | 测试用户已含 `jiangzm22@gmail.com`                                                                          | https://console.cloud.google.com/auth/audience?project=drivingvideo-460813https://console.cloud.google.com/apis/library/drive.googleapis.com?project=drivingvideo-460813 |
| **本项目 Drive 根目录**                | `gdrive:meta-learning-av-testing`                                                                           | Colab 内挂载路径：`/content/drive/MyDrive/meta-learning-av-testing`                                                                                                    |
| **本项目实验命名前缀**                 | `rmt-win`（例如 `rmt-win-smoke`、`rmt-win-exp1`）                                                       | 区分项目与 Windows 工作站，严禁与另一台工作站混名                                                                                                                        |
| **隔离禁止目录**                       | `gdrive:av-causal-risk`                                                                                     | 脚本层已硬拦截，严禁在本仓库中读写该目录                                                                                                                                 |

> **安全边界**：本文档与仓库脚本仅保存非敏感的 `Client ID`。`Client Secret` 与长期 `refresh_token` 仅保存在本机 `%APPDATA%\rclone\rclone.conf` 中，**严禁贴入聊天、写入仓库文件或提交到 Git**（`.gitignore` 已忽略 `rclone.conf` 与 `*.rclone.conf`）。

## 2. 为什么本机暂不使用 `google-colab-cli`

官方 `google-colab-cli`（截至 `0.8.1`）在启动时直接导入 POSIX 专属模块 `termios`/`tty`，**不支持原生 Windows PowerShell 直接运行**。本机暂不安装 WSL2，因此采用：

- **本地数据总线**：Windows 原生 `rclone`（通过 `winget install --id Rclone.Rclone --exact` 安装）。
- **远程计算**：浏览器打开 Colab（https://colab.research.google.com/）或在 VS Code / Antigravity IDE 安装扩展 `Google.colab` 连接远程运行时。

## 3. 首次初始化授权（交互式）

在本仓库根目录的 PowerShell 终端运行：

```powershell
.\scripts\colab_auth_init.ps1
```

按提示操作：

1. 打开上方 GCP 凭证链接，点开 `rclone-linux-crave` 复制 **Client Secret**。
2. 粘贴回终端（输入不回显、不落盘到仓库）。
3. 浏览器弹出授权页后，使用 `jiangzm22@gmail.com` 登录 → **高级 / Advanced → 转至 ...（不安全）→ 允许**。
4. 脚本会自动在 `gdrive:meta-learning-av-testing` 下创建 `checkpoints`、`datasets`、`logs`、`metrics` 四个子目录并执行 `rclone lsd` 核验。

若本机无图形浏览器，可附加 `-NonInteractiveBrowser` 参数（传入 `config_is_local=false`）。

> 若直接从另一台受信任工作站加密拷贝 `rclone.conf` 到 `%APPDATA%\rclone\rclone.conf`，可跳过 OAuth 流程，直接执行 `.\scripts\colab_sync.ps1 -Action init` 确认目录。

## 4. Drive 目录结构与数据同步

### 4.1 目录映射

| Drive 子目录     | 用途说明                                                | 与本地仓库关系                                                        |
| ---------------- | ------------------------------------------------------- | --------------------------------------------------------------------- |
| `checkpoints/` | 策略权重、残差模型快照与续训状态                        | 按需对应 `results/` 或 `cache/` 中的权重文件（大型权重不入 Git）  |
| `datasets/`    | 预处理自然驾驶观测数组或共享实验输入包                  | 按需上传 `natural_dataset/` 的预处理子集，避免重复传 18 GB 原始航拍 |
| `logs/`        | Colab 冒烟回执与实验运行日志（按 `rmt-win-*` 分目录） | 拉取到本地临时或对应实验日志目录，不覆盖正式付费账本                  |
| `metrics/`     | 聚合指标 JSON、CSV 与评估摘要                           | 拉取后核对来源，正式报告按 `docs/CLEAN.md` 原位管理                 |

### 4.2 同步脚本用法

`scripts/colab_sync.ps1` **仅使用非破坏性的 `rclone copy`**，禁止 `sync --delete` 或 `move`，以保护本地 `results/` 下的原生真值库与付费查询账本。涉及实验子目录时强制要求 `-ExpName` 以 `rmt-win-` 开头：

```powershell
# 查看本机 rclone 状态与云端根目录
.\scripts\colab_sync.ps1 -Action status

# 查看某个实验的云端日志
.\scripts\colab_sync.ps1 -Action status -Subdir logs -ExpName rmt-win-smoke

# 演练上传（加 -DryRun 不实际传输）
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-exp1 -LocalPath .\cache\colab_bundle -DryRun

# 正式上传数据集 / 拉取指标
.\scripts\colab_sync.ps1 -Action push -Subdir datasets -ExpName rmt-win-exp1 -LocalPath .\cache\colab_bundle
.\scripts\colab_sync.ps1 -Action pull -Subdir metrics -ExpName rmt-win-exp1 -LocalPath .\cache\colab_pull\rmt-win-exp1
```

## 5. 在 Colab 中运行冒烟验证

1. 在浏览器或 VS Code（安装 `Google.colab` 扩展）新建 Notebook，命名以 `rmt-win-` 开头（如 `rmt-win-smoke.ipynb`），选择 GPU 运行时（如 T4）。
2. 在第一个代码单元挂载 Google Drive 并设置环境变量：

```python
import os
from google.colab import drive

drive.mount("/content/drive")
os.environ["COLAB_DRIVE_ROOT"] = "/content/drive/MyDrive/meta-learning-av-testing"
os.environ["COLAB_EXP_NAME"] = "rmt-win-smoke"
```

3. 上传或粘贴运行 [scripts/colab_smoke_test.py](../scripts/colab_smoke_test.py)，确认输出 `[OK] Drive 挂载与写入校验通过`，并检查 GPU 型号与显存。
4. 在本机 PowerShell 拉回回执验证双向通道：

```powershell
.\scripts\colab_sync.ps1 -Action pull -Subdir logs -ExpName rmt-win-smoke -LocalPath .\cache\colab_pull\rmt-win-smoke
```

## 6. 大规模实验四目标工程规范（算力分流、低通信、本机减压、防收回）

面向 `docs/current_exp.md` 的大规模零仿真与前瞻实验，采用“**GitHub 同步轻代码 + Drive 双只读底座一次上传 + 原子分片与贴顶软超时优雅自停 + 本机四道验核入库**”协同模式，同时实现：（1）充分利用云端算力；（2）将日常同步通信压至 MB 级；（3）释放本机计算压力；（4）消除 12h / 24h 自动收回导致的重跑损失。

### 6.1 算力分流与本机减压矩阵

| 任务类型 | 对应 `docs/current_exp.md` 模块 | 推荐运行端与配置 | 本机压力 |
|---|---|---|---|
| **PyTorch 密集重训** | `P0-3` 四臂重训与 5 维响应面、`P0-2` 平台 A 32 源端到端污染、`新 P3-1` RL 替补训练（`TD3 / PPO-Lag / SAC-Lag`）、`P0-4` 大矩阵 `float64` 加速 | Colab GPU（`L4 / A100 / T4`） | 零 |
| **大批量零仿真隔离重放** | `P0-1 (B0–B5)`、`P0-2` 四级门控/复制矩阵、`P0-4`、`Phase 2A (U1 v2 + U2-A/B)` 96 折、`P2-2` 回归 5 种子 | Colab High-RAM CPU / GPU 多进程分片（worker 强制 `OMP_NUM_THREADS=1`；同一对比表各臂尽量同端完成，防浮点临界分叉） | 近零 |
| **全新独立物理基准采集** | `P3-3`（12 维基准）、`新 P3-1`（全新自然池） | 先做 10 分钟 Linux Colab `MetaDrive 0.4.3` 确定性冒烟校验；若 `replay_identical` 误差 `< 1e-12` 且同基准全量在同镜像闭环（严禁与 Windows 混采）则可整体上云，否则回退本机低优先级夜间批跑 | 零或极低 |
| **必须留在本机的任务** | `P2-3` 全量锁线程固定硬件受控计时（严禁上云）、需与既有 Windows 老池同物理口径对比的 `P3-2` | Windows 本机固定硬件与锁定 `MetaDrive 0.4.3` 环境（可限制核数与 `BelowNormal` 优先级夜间执行） | 低（可控） |

### 6.2 双通道极限降通信（禁止整包上传工程）

- **GitHub 通道（仅传纯代码与核心文档）：** 仓库纯源码（`testing_methods/`、`experiments/`、`tests/`、`scripts/`、`controllers/`）仅约 `21 MB`。Colab 端直接通过 `git clone` / `git pull` 拉取（私有库 PAT 仅存 **Colab Secrets**，严禁明文入库或写入 Notebook）。推送前核验 `.gitignore` 并显式排除 `manuscript/`（约 `162 MB`）与 `docs/references/` 文献 PDF（约 `108 MB`）；若远端为公有库，严禁推送未发表稿件与内部计划。
- **Google Drive 通道（双只读底座一次上传，永久零重传）：** 严禁将 `18 GB` `natural_dataset/`、`7.2 GB` 全量 `results/`、`673 MB` `cache/` 或整工程目录传上 Drive。仅在 `gdrive:meta-learning-av-testing/datasets/` 下构建并上传一次两个精简只读底座：
  1. `rmt-win-base-history/`：仅含历史档案与冻结模型权重（**物理不含任何目标真值**，严格保障阶段 H 历史留一零目标泄露）；
  2. `rmt-win-base-targets/`：仅含精简目标真值表与必要冻结检查点（压为 `.npz` / `.json.gz`）。
- **云端高速盘计算与按需分层下行：** Colab 启动后一次性将底座与代码拷入容器本地 `/content/work` SSD 运行，严禁在 `/content/drive` FUSE 上高频读写小文件；每个原子分片本地压缩为单个 `.json.gz` 大块回写 Drive。本机先仅 `pull` MB 级 `metrics/rmt-win-<exp>/` 做闸门决策，确认有效后再按需 `pull` `checkpoints/` 归档。

### 6.3 防 12h / 24h 自动收回的“零白跑”机制（可配置贴顶软超时）

1. **声明式原子分片与幂等续跑：** 本机生成 `manifest.json`，将长实验拆为 `15–30 min/片` 的独立分片 `shard_000..shard_N`。云端启动时自动扫描 Drive `checkpoints/rmt-win-<exp>/` 下已带有效 `.done.json` 标记的分片并直接跳过，重连即续跑。
2. **原子提交防写坏半截文件：** 分片在 `/content/work/out/` 写完并计算 `sha256` → 拷至 Drive `*.tmp` → 校验一致后 `os.replace` 重命名为正式文件 → 最后落盘 `shard_k.done.json`（记录 `sha256`、`paid_feedback_hash`、硬件指纹与耗时）。断连残留 `.tmp` 下次自动忽略重跑。
3. **可配置贴顶软超时优雅自停：** 按运行时实际时长上限预留 `0.5–1.0 h` 安全落盘缓冲，避免浪费有效算力或触碰强杀线：
   - **12h 档运行时：** 建议 `--max-wall-hours 11.2`；
   - **Pro / Pro+ 24h 档运行时：** 建议 `--max-wall-hours 23.0`（支持按需自定义）。
   每完成一片检查剩余时间：一旦超限或不足以跑完下一片，立即停止派发、刷新 `progress.json`、调用 `drive.flush_and_unmount()` 强制落盘并输出 `[CHECKPOINT_STOP]` 提示可重连续跑。
4. **多实例无锁并发与 RL 滚动断点：** 超大任务支持多开实例传入 `--shard-mod 0/2`、`1/2` 无锁并发切分（写入互不重叠的 `shard_k`）；RL 替补训练每 15 分钟向 Drive `checkpoints/` 滚动原子保存权重与优化器状态，重启传入 `--resume-checkpoint` 无缝续训。

### 6.4 本机四道入库验核

云端产物严禁直接覆盖本地 `results/`，必须按以下四步通过后再迁入新建子目录（如 `results/manifold_transfer/p0_upgrade/`）：

1. 先 `rclone copy` 拉回至隔离暂存区 `cache/colab_pull/rmt-win-<exp>/`，核对 `git_manifest`、`inputs_sha256` 与 `paid_feedback_hash`；
2. 断言 `new_physical_calls == 0`、`nonfinite == 0`、纯二值通道 `RSS` 泄露为 `0`；
3. 本机独立 `NumPy` 逐步复算，核验最大绝对误差 `< 1e-12`（并留意跨平台浮点差异）；
4. 运行相关 `pytest` 契约测试并入库，随后按 `docs/CLEAN.md` 清理临时暂存包。

## 7. 多工作站共用账号注意事项

- 两台工作站共享 `jiangzm22@gmail.com` 的 Colab 算力单元，运行前留意配额余额，实验结束后及时在浏览器断开并删除不再使用的运行时。
- 所有本项目 Notebook、输出目录与环境变量均以 `rmt-win-` 开头，与另一台工作站的 `av-causal-risk` 数据目录完全隔离。

## 8. 未来扩展：切换至 WSL2 + `google-colab-cli`

若后续需要无浏览器命令行直调 Colab GPU：

1. 在 Windows 启用并安装 WSL2 Ubuntu（`wsl --install -d Ubuntu`）。
2. 在 WSL2 内安装 `uv`、`rclone` 与 `uv tool install --python 3.12 google-colab-cli`。
3. 继续复用同一套 Drive 根目录 `gdrive:meta-learning-av-testing`，创建持久会话时使用 `-s rmt-win-<exp>` 前缀（如 `colab new --gpu T4 -s rmt-win-exp1`），避免与另一台工作站会话冲突或误停。
