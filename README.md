<div align="center">

# live2d-skill

**一张图，或一句话，几分钟内生成浏览器里会转头、眨眼、张嘴、头发飘动的二次元角色。**

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Runtime](https://img.shields.io/badge/Stage-WebGPU-6e56cf.svg)
![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Claude%20Code%20%7C%20Codex-10b981.svg)

</div>

---

## 效果演示

https://github.com/user-attachments/assets/dd0cb91f-dba7-4943-9b55-a5aa3e496682

<p align="center"><sub>▲ 22 秒完整流程与成品演示视频</sub></p>

<p align="center">
  <img src="assets/stage.gif" width="380" alt="浏览器舞台实时效果">
  &nbsp;&nbsp;
  <img src="assets/cover.jpg" width="380" alt="一张图直出 Live2D 封面">
</p>
<p align="center"><sub>左：浏览器舞台实时效果（动图）　·　右：成品效果展示</sub></p>

### 输入 → 输出

只需提供一张角色设定图（或立绘、照片、自拍）：

<p align="center">
  <img src="assets/input.jpg" width="720" alt="输入：角色设定图">
</p>

运行一条命令后，即可得到上面可在浏览器中实时互动的 Live2D 风格角色。

---

## 核心特点

- **配置极简**：仅需一个 `GEMINI_API_KEY`，无需本地显卡、无需安装 Cubism、无需配置编译工具链。
- **一键跑通**：依赖由 `uv` 自动管理，生成完成后自动在浏览器打开舞台页面。
- **多种输入方式**：支持立绘、照片、自拍，或仅用一句话描述角色。
- **开箱即用的 Agent Skill**：放进 skills 目录后，在 Claude Code / Codex 中直接说「把这张图做成 Live2D」即可。
- **可控、可断点续跑**：支持 `--dry-run` 预估请求次数再调用 API；中途失败重跑同一条命令，自动从断点继续。

---

## 快速开始

### 1. 用一张图生成

```bash
export GEMINI_API_KEY=你的key
uv run scripts/forge.py run --image 我的图.png
```

### 2. 用一句话生成

```bash
uv run scripts/forge.py run --prompt "银发猫耳少女，白色卫衣"
```

> 生成的 `.k2d` 单文件角色包也可以直接拖进舞台页面播放。

---

## 作为 Agent Skill 安装

### 方式一：让 Agent 自动安装（推荐）

把下面这段话原样发给 Claude Code / Codex 等 Agent：

```text
请帮我安装 live2d-skill：https://github.com/FlowerMaster/live2d-skill
1. 把仓库 clone 到你的 skills 目录（Claude Code 用 ~/.claude/skills/live2d-skill，Codex 用 ~/.codex/skills/live2d-skill；已存在就 git pull 更新）。
2. 检查 uv 是否可用（uv --version），没有就告诉我安装命令，不要自己用 sudo。
3. 检查环境变量 GEMINI_API_KEY 是否已设置，只回答“有”或“没有”，不要打印它的值，也不要让我把 key 发给你；没有的话告诉我在终端里怎么 export。
4. 运行离线自测 uv run <skill目录>/tests/synthetic_selftest.py（不花 API 额度），把结果告诉我。
5. 读一遍 SKILL.md，用一句话告诉我之后怎么用。
```

### 方式二：手动安装

```bash
git clone https://github.com/FlowerMaster/live2d-skill ~/.claude/skills/live2d-skill
```

安装完成后，在对话里直接说「把这张图做成 Live2D」即可，其余步骤由 Agent 按 [SKILL.md](SKILL.md) 执行。

---

## 环境要求

- Python 与 [uv](https://docs.astral.sh/uv/)
- 支持 WebGPU 的浏览器（Chrome / Edge 113+，Safari 26+）

完整流程与拆层规范见 [references/规范.md](references/规范.md)。

---

## 致谢

感谢以下开源项目与平台：

- [pengx17/live2d-forge](https://github.com/pengx17/live2d-forge)（MIT）：拆层思路与 `stage/` 下的 WebGPU 舞台均来源于此，本仓库仅做了少量改动，原许可证见 [references/live2d-forge-LICENSE.txt](references/live2d-forge-LICENSE.txt)。
- [Keshin2D](https://github.com/rotejin/Keshin2D)（MIT）：3D 头部投影与发丝惯性的实现参考。
- **Google Gemini**：拆层与绘图能力的底层支持。

也感谢每一位试用、提 issue 和反馈的朋友。

> **免责声明**：本项目与 Live2D Inc. 无关，不含 Cubism SDK。

## License

[MIT](LICENSE)
