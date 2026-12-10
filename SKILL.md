---
name: live2d-skill
description: 一张图或一句话生成浏览器里会动的 Live2D 风格角色（拆层、绑定、打包 .k2d、启动 WebGPU 舞台），只需 GEMINI_API_KEY。Use when 用户要把立绘/照片/自拍做成 Live2D、虚拟形象、会动的二次元角色、VTuber 形象，或说"用 Nano Banana 3 拆层"、"生成 live2d"、"让这张图动起来"、"播放这个 .k2d"。不用于：Cubism 编辑器精修、3D VRM 建模、视频生成。
---

# live2d-skill

把一张图（立绘、照片、自拍都行）或一句角色描述，变成浏览器里会转头、眨眼、张嘴、头发飘动的角色。全程只调 Gemini Nano Banana 3（NB3），不需要显卡、不需要 Cubism。完整约定见 [references/规范.md](references/规范.md)，改流程先改规范。

下文 `<skill>` 指本 skill 所在目录，所有命令都从用户的工作目录执行，产物默认落在 `./live2d_out/<id>/`。

## 1. 前置检查（每次先做，全部通过再往下）

1. **API key**：`test -n "$GEMINI_API_KEY" && echo ok || echo missing`。
   - 只说“有 / 没有”，**绝不打印、回显或写入文件**。
   - 没有就请用户自己在终端里 `export GEMINI_API_KEY=...`（想长期生效写进 `~/.zshrc` 或 `~/.bashrc`），**不要让用户把 key 发给你**。
2. **uv**：`uv --version`。没有就把安装命令给用户（`curl -LsSf https://astral.sh/uv/install.sh | sh`），由用户决定是否安装；或退回 `pip install pillow numpy && python3 <skill>/scripts/forge.py ...`。
3. **浏览器**：需支持 WebGPU（Chrome / Edge 113+，Safari 26+）。
4. 首次使用可先跑离线自测确认环境（不花钱）：`uv run <skill>/tests/synthetic_selftest.py`，看到 `SELFTEST OK` 即可。

## 2. 先判断输入属于哪种情况

| 用户给的 | 用法 | 说明 |
|---|---|---|
| 一张普通图片（照片、自拍、带背景的插画） | `--image 图片` | 先重绘成正面半身、透明底的标准立绘，再拆层 |
| 已经合格的立绘（正面、半身、白底/透明底、闭嘴睁眼） | `--image 立绘 --keep-art` | 不重绘，只抠底和居中，最省钱也最忠于原画 |
| 只有一句话描述 | `--prompt "描述"` | 从零画一个角色；描述越具体（发色、瞳色、服装、配饰）越稳 |
| 一句话 + 想参考的图 | `--prompt "描述" --ref 参考图`（可多次 `--ref`） | 参考图只作设计参考 |
| 完整的角色设定图（三视图、细节图） | 先写设定卡，再 `--spec 设定卡.md --ref 参考图` | 见下方“设定卡” |
| 已有 `.k2d` 文件 | 不用跑流程 | 打开任一舞台页面，把 `.k2d` 拖进去播放 |

输入不合格时先告诉用户：侧脸超过 15°、多人、脸太小、手挡脸、闭眼张嘴都会拉低拆层质量。可以建议换图，或者用 `--prompt` 重画。

**设定卡**：照 `examples/gemini/角色设定.md` 写，分三部分：要保留的辨识特征、为了满足拆层要求做的改动（例如改成正面半身、闭嘴、刘海不遮眼），以及 `> ` 开头的英文提示词段。脚本只读取 `> ` 开头的段落。

## 3. 花钱前必须做（省钱约定）

一次完整流程约 12–14 次 NB3 请求：定稿 1 次 + 感知 5 次 + 拆层 6–8 次。具体次数以 dry-run 的结果为准。

1. **dry-run**：命令末尾加 `--dry-run`，不调 API，把 `dry_run.txt` 里的请求次数和提示词给用户过目，提示词之间有矛盾就先改。
2. **分段跑，每段请用户确认**：
   ```bash
   uv run <skill>/scripts/forge.py run --image 图.png --id myavatar --until normalize   # 1 次请求
   ```
   → 打开 `live2d_out/myavatar/portrait.png` 给用户看定稿立绘；
   ```bash
   uv run <skill>/scripts/forge.py run --image 图.png --id myavatar --until perceive    # 再 5 次
   ```
   → 看 `perceive/` 里的部件图和 `plan.json`。部件图里的脸、头发、衣服分得对，再往下走；
   ```bash
   uv run <skill>/scripts/forge.py run --image 图.png --id myavatar                     # 拆层到打包
   ```
3. 用户明确说“直接跑完”时可以跳过分段，但 dry-run 的请求数仍要先告诉用户。
4. 400 / 401 / 402（余额不足）/ 403 / 404 会立即停止，不重试；429 / 5xx 最多重试 3 次。

## 4. 跑起来

```bash
# 一张图
uv run <skill>/scripts/forge.py run --image 图片路径 --id myavatar --label "我的角色"

# 一句话
uv run <skill>/scripts/forge.py run --prompt "银发猫耳少女，穿白色卫衣，蓝色眼睛" --id nekogirl

# 合格立绘，不重绘
uv run <skill>/scripts/forge.py run --image 立绘.png --keep-art

# 设定卡 + 参考图
uv run <skill>/scripts/forge.py run --spec 设定卡.md --ref 参考图.png --id xxx

# 只启动已生成角色的舞台
uv run <skill>/scripts/forge.py serve --out live2d_out/<id>
```

`run` 的参数：

| 参数 | 作用 |
|---|---|
| `--image` / `--prompt` / `--spec` | 三选一：图片、描述、设定卡 |
| `--ref` | 设计参考图，可多次给 |
| `--id` | 角色 ID（英文），决定产物目录名；默认取文件名 |
| `--label` | 舞台上显示的名字 |
| `--out` | 工作目录，默认 `./live2d_out/<id>` |
| `--keep-art` | 输入已是合格立绘，不重绘 |
| `--until normalize\|perceive` | 跑到这一步就停（分段确认用） |
| `--force <步>` | 从这一步起重跑：normalize / perceive / plan / split / assemble / rig / pack |
| `--dry-run` | 不调 API，只打印将发出的请求和提示词 |
| `--no-serve` | 只生成，不启动舞台 |
| `--port` | 舞台端口，默认 8798 |

- **舞台服务会一直运行**，必须用后台方式启动，或加 `--no-serve`，之后再单独 `serve`。
- **断点续跑**：中途失败时重跑同一条命令，已完成的步骤会自动跳过，不重复花钱。
- 流水线共 8 步：定稿 → 看懂（感知图）→ 排拆层任务 → 拆层 → 组装与叠回质检 → 绑定五官 → 打包 `.k2d` → 启动舞台。其中只有前两步和拆层会调用 API。

## 5. 产物

`live2d_out/<id>/` 下：

| 文件 | 用途 |
|---|---|
| `<id>.k2d` | 单文件角色包，可拖进任何舞台页面播放，适合分享 |
| `portrait.png` | 定稿立绘 |
| `qa_recomposite.png` | 所有图层叠回后的效果，用来和立绘对比 |
| `layers.json` | 图层清单与前后顺序 |
| `model/` | `model.json` + 各层图片；改完图层可 `--force pack` 重新打包 |
| `site/` | 舞台站点 |
| `calls.jsonl` | 每次 API 调用的记录，排错用 |
| `video/` | 做过程视频用的素材，计数在 `video/stats.json` |

## 6. 跑完要向用户报告

1. 舞台地址和 `.k2d` 路径。
2. 终端里 `[5/8]` 那行的叠回色差和结论：≤8 合格；8–15 可能有错位；>15 建议重拆。下结论前，先打开 `qa_recomposite.png` 和 `portrait.png` 自己对比看一眼。
3. NB3 请求次数（终端最后一行）。
4. 终端里以 `!` 开头的警告，原样转述给用户。
5. 效果不满意时，按下面的表格给出下一步建议，并说明大约要再花几次请求。

## 7. 出问题时

| 现象 | 处理 |
|---|---|
| `缺少环境变量 GEMINI_API_KEY` | 请用户 export 后重跑 |
| HTTP 400 / 404 | 模型名或接口变了：看 `calls.jsonl` 的报错；可用 `NB3_MODEL=...` 换模型 |
| HTTP 402 | 余额不足，请用户充值或换 key |
| HTTP 429 / 5xx | 限流或服务端问题，稍等后重跑同一命令（断点续跑） |
| 定稿立绘不像原图 | `--force normalize` 再出一版；原图已合格就改用 `--keep-art` |
| 部件图里几乎没有脸 | 输入不合格：换正面、脸清楚的图，或用 `--prompt` |
| 叠回色差大 / 某部件错位 | `--force split` 重拆；仍不行先 `--force normalize` 换一版立绘 |
| 转头时脸后露出头发或破洞 | `--force split` 重拆刘海和后发 |
| 眼睛/嘴不动 | 检查 `layers.json` 是否有 白目R/L、瞳ベースR/L、閉口；缺了就 `--force split` |
| 舞台空白 | 浏览器不支持 WebGPU；或看浏览器控制台报错 |
| 端口被占用 | 换 `--port`，或先停掉之前启动的舞台进程 |

## 8. 改动边界

- 想调拆层效果：改 `scripts/prompts.py` 和 `scripts/forge.py` 里的 `TASKS`，同时更新 `references/规范.md`。
- 图层名（日文）是舞台引擎识别用的键，不要改名。
- 只改了某个任务的提示词、层名没变时，要手动删掉 `split/<任务>__*.png` 才会重拆。
- 离线自测（不花 API）：
  - `uv run <skill>/tests/synthetic_selftest.py`：用合成的玩具角色跑完组装到打包；加 `--serve` 可以在舞台里看效果。
  - `uv run <skill>/tests/mock_pipeline_test.py`：模拟 NB3 跑全流程，验证分段、续跑和视频素材。
- 过程视频（可选，不调 API）：`uv run <skill>/scripts/video_compose.py --out live2d_out/<id>`。素材口径见规范第 8 节。

## 9. 安全与隐私

- 不索取、不回显 API key；用户的照片只发送给 Gemini 接口，不上传到别处。
- 用真人照片生成形象前，确认照片是用户本人的，或用户有权使用。
- 本项目与 Live2D Inc. 无关，不含 Cubism SDK；不要把产物说成官方 Live2D 模型。
