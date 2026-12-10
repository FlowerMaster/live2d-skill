↑ ↓ # live2d-skill

一张图，或者一句话，几分钟后浏览器里就有一个会转头、眨眼、张嘴、头发飘动的二次元角色。

https://github.com/user-attachments/assets/dd0cb91f-dba7-4943-9b55-a5aa3e496682

<p align="center">
  <img src="assets/stage.gif" width="360" alt="浏览器舞台里会动的角色">
  &nbsp;&nbsp;
  <img src="assets/cover.jpg" width="360" alt="一张图，直出 Live2D">
</p>
<p align="center">上：演示视频（22 秒）　下：浏览器舞台实时效果（动图）</p>

## 效果

只给一张角色设定图：

<p align="center"><img src="assets/input.jpg" width="720" alt="输入：角色设定图"></p>

一条命令后，得到上面那个能转头、眨眼、头发随动的角色，可以直接在浏览器里播放。

## 为什么好用：配置极简

- **只要一个 `GEMINI_API_KEY`**：不要显卡，不装 Cubism，不配编译工具链。
- **一条命令跑完**：依赖由 `uv` 自动安装，跑完自动在浏览器打开舞台。
- **什么图都能喂**：立绘、照片、自拍，或者只写一句角色描述。
- **装上就是 agent skill**：放进 skills 目录，在 Claude Code / Codex 里说一句"把这张图做成 Live2D"就行。
- **省心不怕断**：`--dry-run` 先看要发多少请求再花钱；中途失败重跑同一条命令，自动从断点继续。

## 快速开始

```bash
export GEMINI_API_KEY=你的key
uv run scripts/forge.py run --image 我的图.png
```

没有图，就用一句话：

```bash
uv run scripts/forge.py run --prompt "银发猫耳少女，白色卫衣"
```

生成的 `.k2d` 角色文件也可以直接拖进舞台页面播放。

## 作为 skill 安装

### 让 agent 自己装（推荐）

把下面这段话原样发给 Claude Code / Codex 等 agent：

```text
请帮我安装 live2d-skill：https://github.com/FlowerMaster/live2d-skill
1. 把仓库 clone 到你的 skills 目录（Claude Code 用 ~/.claude/skills/live2d-skill，Codex 用 ~/.codex/skills/live2d-skill；已存在就 git pull 更新）。
2. 检查 uv 是否可用（uv --version），没有就告诉我安装命令，不要自己用 sudo。
3. 检查环境变量 GEMINI_API_KEY 是否已设置，只回答“有”或“没有”，不要打印它的值，也不要让我把 key 发给你；没有的话告诉我在终端里怎么 export。
4. 运行离线自测 uv run <skill目录>/tests/synthetic_selftest.py（不花 API 额度），把结果告诉我。
5. 读一遍 SKILL.md，用一句话告诉我之后怎么用。
```

### 手动安装

```bash
git clone https://github.com/FlowerMaster/live2d-skill ~/.claude/skills/live2d-skill
```

装好后在对话里直接说“把这张图做成 Live2D”即可，其余步骤由 agent 按 [SKILL.md](SKILL.md) 完成。

## 环境要求

- Python 与 [uv](https://docs.astral.sh/uv/)
- 支持 WebGPU 的浏览器（Chrome / Edge 113+，Safari 26+）

完整流程约定见 [references/规范.md](references/规范.md)。

## 致谢

感谢以下开源项目，没有它们就没有这个仓库：

- [pengx17/live2d-forge](https://github.com/pengx17/live2d-forge)（MIT）：拆层思路和 `stage/` 下的 WebGPU 舞台都来自这里，本仓库只做了少量改动。原许可证见 [references/live2d-forge-LICENSE.txt](references/live2d-forge-LICENSE.txt)。
- [Keshin2D](https://github.com/rotejin/Keshin2D)（MIT）：3D 头部投影与发丝惯性的参考。
- Google Gemini：拆层与绘图能力的来源。

也感谢每一位试用、提 issue 和反馈的朋友。

本项目与 Live2D Inc. 无关，不含 Cubism SDK。

## License

MIT
