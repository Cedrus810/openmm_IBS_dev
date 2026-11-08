# website/ —— 静态站内容工作区

本目录存放项目静态站的全部新建文件。约束（2026-10-30 与用户约定）：

- 只修改本目录内的文件；仓库其余部分一律只读。
- 站点生成器为 Quarto 1.10.20，私有安装于 `.tools/`（不入库）。
- 正文语言英文（依据 `docs/WEBSITE_OUTLINE.md`）；维护文档用中文。
- 构建不运行模拟、不发布网站；公开发布是独立的后续阶段。
- 所有状态注记与 `[PENDING: …]` 均不代表已有链接、许可或公开承诺。

## 页面清单（七页）

| 文件 | 内容 | 主要来源 |
|---|---|---|
| `index.md` | 首页：项目介绍、去向列表、范围与状态 | 仓库 README、现行论文摘要 |
| `method.md` | 方法：热力学循环、四对象、诊断、联合重加权 | 论文 §1–2、`docs/METHODS.md` |
| `results.md` | 结果：比较设计、诊断发现、等预算对照、局限 | 论文 §3–4 |
| `getting-started.md` | 上手：环境、配置、运行、读输出 | `docs/GETTING_STARTED.md` 等 |
| `reference.md` | 参考：命令行、全部配置键、输出文件、仓库布局 | `tools/gen_reference.py` 生成 |
| `api.md` | API：逐模块公开函数 / 类一条目 | `tools/gen_reference.py` 生成 |
| `reproducibility.md` | 复现：版本对应、来源文档、引用 | 仓库 README、METHODS |

`reference.md` 与 `api.md` 均由 `python3 tools/gen_reference.py` 生成；代码改动后重跑该脚本同步，不手抄。

## 维护入口

- 构建与预览：[BUILDING.md](BUILDING.md)（`./build.sh render` / `preview` / `check`）。
- 施工计划与阶段定义：[CONSTRUCTION_PLAN.md](CONSTRUCTION_PLAN.md)；选型依据：[SITE_OPTIONS.md](SITE_OPTIONS.md)。
- 内容缺口与完成条件：[reports/CONTENT_TODO.md](reports/CONTENT_TODO.md)；验收记录：[reports/QA.md](reports/QA.md)。
- 历史轮次：[CHANGELOG.md](CHANGELOG.md)；11-01 前的旧验收材料在 `reports/archive/`（已 gitignore）。

## 当前状态（2026-11-08）

- 结构整理轮完成：reports 归档、Reference/API 拆页、getting-started 去重、交叉链接补齐（详见 CHANGELOG）。
- **论文 2026-11-07 整篇重写尚未同步**（12 图、Table 1 重排、§3.x 重构），为 [CONTENT_TODO](reports/CONTENT_TODO.md) 头号待办；同步前每次 render 后 check 预期两条红灯（manuscript changed + uncertainty table），属设计行为。
- 站点未发布，预览默认关闭；启动方法见 BUILDING.md。
