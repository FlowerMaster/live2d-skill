---
name: live2d-skill
description: 一张图或一句话生成浏览器里会动的 Live2D 风格角色（拆层、绑定、打包 .k2d、启动 WebGPU 舞台），只需 GEMINI_API_KEY。Use when 用户要把立绘/照片/自拍做成 Live2D、虚拟形象、会动的二次元角色、VTuber 形象，或说"用 Nano Banana 3 拆层"、"生成 live2d"、"让这张图动起来"。不用于：Cubism 编辑器精修、3D VRM 建模、视频生成。
---

# live2d-skill

把一张图（立绘、照片、自拍都行）或一句角色描述，变成浏览器里会转头、眨眼、张嘴、头发飘动的角色。全程只调 Gemini Nano Banana 3，不需要显卡。规范见 [references/规范.md](references/规范.md)。

## 前置检查（每次先做）

1. `GEMINI_API_KEY` 已在环境里：`test -n "$GEMINI_API_KEY" && echo ok`。没有就请用户自己在终端里 `export GEMINI_API_KEY=...`，**不要让用户把 key 发给你**。
2. 有 `uv`：`uv --version`。没有就让用户装（`curl -LsSf https://astral.sh/uv/install.sh | sh`），或改用 `pip install pillow numpy && python3 scripts/forge.py ...`。
3. 浏览器需支持 WebGPU（Chrome / Edge 113+，Safari 26+）。

## 跑起来

以下命令中的 `<skill>` 是本 skill 所在目录。

```bash
# 一张图（立绘、照片、自拍）
uv run <skill>/scripts/forge.py run --image 图片路径 --id myavatar --label "我的角色"

# 一句话从零生成
uv run <skill>/scripts/forge.py run --prompt "银发猫耳少女，穿白色卫衣，蓝色眼睛" --id nekogirl

# 输入已经是白底/透明底的正面半身立绘，不想重绘
uv run <skill>/scripts/forge.py run --image 立绘.png --keep-art
```

**有角色设定图时**：先写设定卡（照 `examples/gemini/角色设定.md`：保留什么、为拆层改什么、`> ` 开头的英文提示词段），再：
```bash
uv run <skill>/scripts/forge.py run --spec 设定卡.md --ref 参考图.png --id xxx
```

**花钱前必须先做**（用户在意费用时尤其要做）：
1. 加 `--dry-run` 跑一遍，把 `dry_run.txt` 里的请求次数和提示词给用户过目，提示词之间有矛盾先改。
2. 分段跑并让用户每段确认：`--until normalize`（1 次请求）→ 看 `portrait.png` → `--until perceive`（再 5 次）→ 看感知图 → 去掉 `--until` 跑完。

- 产物在 `./live2d_out/<id>/`；跑完自动在浏览器打开舞台。**舞台服务会一直运行，用后台方式启动它**，或加 `--no-serve` 只生成，之后再 `uv run <skill>/scripts/forge.py serve --out live2d_out/<id>`。
- 约 12–14 次 NB3 请求（定稿 1 + 感知 5 + 拆层 6–8），具体以 dry-run 为准。中途失败重跑同一命令会从断点继续；想重做某一步用 `--force <步>`（normalize / perceive / plan / split / assemble / rig / pack）。
- 舞台页面可以把任何 `.k2d` 文件直接拖进去播放。

## 跑完要向用户报告

1. 舞台地址和 `.k2d` 路径。
2. 终端里 `[5/8]` 那行的叠回色差和结论（≤8 合格；8–15 可能错位；>15 建议重拆），并打开 `qa_recomposite.png` 和 `portrait.png` 对比看一眼再下结论。
3. NB3 请求次数（最后一行）。
4. 有 `!` 开头的警告要转述。

## 出问题时

| 现象 | 处理 |
|---|---|
| `缺少环境变量 GEMINI_API_KEY` | 请用户 export 后重跑 |
| HTTP 400 / 404 | 模型名或接口变了：看 `calls.jsonl` 的报错；可用 `NB3_MODEL=...` 换模型 |
| HTTP 429 / 5xx | 限流或服务端问题，稍等后重跑同一命令（断点续跑） |
| 部件图里几乎没有脸 | 输入不合格：换正面、脸清楚的图，或用 `--prompt` |
| 叠回色差大 / 某部件错位 | `--force split` 重拆；仍不行先 `--force normalize` 换一版立绘 |
| 舞台空白 | 浏览器不支持 WebGPU；或看浏览器控制台报错 |
| 眼睛/嘴不动 | 检查 `layers.json` 是否有 白目R/L、瞳ベースR/L、閉口；缺了 `--force split` |

## 改动边界

- 想调拆层效果：改 `scripts/prompts.py` 和 `scripts/forge.py` 的 `TASKS`，同步更新 `references/规范.md`。
- 图层名（日文）是舞台引擎识别的键，不要改名。
- 离线自测（不花 API）：`uv run <skill>/tests/synthetic_selftest.py`（加 `--serve` 看玩具角色）；`uv run <skill>/tests/mock_pipeline_test.py`（模拟 NB3 跑全流程，验分段、续跑、视频素材）。
- 视频素材在 `<out>/video/`，计数在 `video/stats.json`，口径见规范第 8 节。
