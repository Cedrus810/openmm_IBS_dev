# 静态站选型：ABFE-IBS / AIBS

日期：2026-10-31；施工更新：2026-11-01。用户已选定 **Quarto**，已完成本地五页构建与检查，尚未公开发布。比较依据保留如下，执行见 [施工计划](CONSTRUCTION_PLAN.md)，维护见 [BUILDING.md](BUILDING.md)。

> 2026-11-08 注：站点现为七页（Reference 拆出 API 页），本文的「五页」为选型当时口径；结论不变。

## 1. 先选网站形态

| 形态 | 适合的用途 | 对本项目的判断 |
|---|---|---|
| 论文展示型 | 一篇论文的介绍、方法图、结果与下载入口 | 首页适合这种形态，但单页难以容纳完整教程 |
| 文档型 | 安装、方法、配置、教程和故障排查，强调目录与搜索 | 方法和使用部分适合，但默认首页通常偏说明书 |
| 项目主页＋文档 | 首页展示贡献，内部页面提供详细解释和可复现步骤 | **推荐**：对应当前五页内容，也方便以后扩展 |

视觉建议：白底、清楚的学术图表、一种主色；首页用总览图和少量主要结果，内部页提供侧栏与页内目录。技术方案与视觉风格可以分别调整。

## 2. 再选生成器

以下是针对本项目的判断，不是通用排名。

补充 Quarto 后，推荐条件更明确：**科研内容与长期写作优先选 Quarto；首页设计与组件交互优先选 Astro + Starlight。** 当前五页内容以方法、结果和复现说明为主，用户现已采用 Quarto 方案。

| 方案 | 内容怎么维护 | 本项目的优势 | 主要代价 | 建议 |
|---|---|---|---|---|
| **Quarto** | Markdown / QMD、站点配置与样式；可按需接入计算文档 | 公式、文献引用、图表引用与科研写作契合；可复用现有 Markdown | 需要 Quarto CLI；高度定制布局仍需 CSS/模板，计算文档另需执行环境 | **当前科研内容优先的首选** |
| **Astro + Starlight** | Markdown 正文，必要时用组件做首页和图文布局 | 项目展示与详细文档可以共用一套工程；正文仍可用 Markdown 维护 | 需要 Node 构建环境；首页样式与公式渲染需配置 | 若首页设计和交互成为重点，优先考虑 |
| **Hugo + 文档主题** | Markdown、配置与主题模板 | Markdown 路线清楚；可配置公式；适合偏简单的站点 | 主题能力要逐项核对；自定义布局需要学习模板 | 若更重视简单构建流程，作为备选 |
| **Zensical** | Markdown 与文档配置 | 值得评估的文档优先路线，可承接部分 Material for MkDocs 工作流 | 项目仍在向 1.0 演进；需先验证公式、主题和所需扩展的兼容性 | 若偏爱 Material 风格，做小范围试建后再定 |
| **Docusaurus** | Markdown / MDX，定制时使用 React | 文档版本管理明确，适合以后维护较大的多版本软件文档站 | 当前五页尚无多版本需求，初期配置与组件体系会增加工作 | 等出现明确需求再考虑 |
| **手写 HTML/CSS** | 直接维护页面与公共样式 | 可以精细设计少量页面，部署文件直观 | Markdown 更新、导航、搜索与样式一致性要另做维护方案 | 只做一页论文展示时可考虑 |

能力依据：

- Quarto 可将 `.md` / `.qmd` 等文件构建为静态网站，配置导航、侧栏与搜索：[网站](https://quarto.org/docs/websites/)、[导航](https://quarto.org/docs/websites/website-navigation.html)。公式、文献和图表引用有专门支持：[公式](https://quarto.org/docs/output-formats/html-basics.html#latex-equations)、[文献引用](https://quarto.org/docs/authoring/citations.html)、[交叉引用](https://quarto.org/docs/authoring/cross-references.html)。
- Astro 面向内容网站并提供 Markdown 内容组织能力：[Why Astro](https://docs.astro.build/en/concepts/why-astro/)。
- Starlight 支持 Markdown、页面元数据、导航和自定义页面：[内容写作](https://starlight.astro.build/guides/authoring-content/)、[页面](https://starlight.astro.build/guides/pages/)、[侧栏](https://starlight.astro.build/guides/sidebar/)。
- Hugo 支持 Markdown，并提供公式渲染配置：[内容格式](https://gohugo.io/content-management/formats/)、[数学公式](https://gohugo.io/content-management/mathematics/)。
- Zensical 的阶段与迁移方向以官方说明为准：[项目计划与 Material 维护安排](https://zensical.org/upcoming-changes/)。计划中的版本不视为已发布能力。
- Docusaurus 是静态站生成器，支持文档与定制页面；其官方文档也提示版本管理会增加维护复杂度：[介绍](https://docusaurus.io/docs)、[版本管理](https://docusaurus.io/docs/versioning)。

## 3. 为什么不直接默认选 Material for MkDocs

**Material for MkDocs 已进入维护阶段，功能开发转向 Zensical。** 官方公告将关键修复和安全维护延长到 2027-05-05。这个状态针对 Material for MkDocs，不等于所有 MkDocs 主题都不能使用。

已有站可以安排迁移；本项目还未绑定生成器，建议先比较继续使用 Material 与采用其他方案的维护成本。见[维护公告](https://github.com/squidfunk/mkdocs-material/issues/8523)。

## 4. 本项目推荐的具体组合

**Quarto website，采用静态输出；首页做项目介绍，详细页面保留 Markdown 写作方式。** Astro + Starlight 保留为偏重设计和交互时的备选。

| 现有内容 | 建站后的呈现 |
|---|---|
| `index.md` | 项目首页：总览图、主要发现、范围、论文/代码/数据入口 |
| `method.md` | 文档页：术语、采样流程、公式、诊断和不确定度 |
| `results.md` | 图文结果页：比较设计、证据、等预算对照和局限 |
| `getting-started.md` | 教程页：完整命令、配置与输出解读 |
| `reproducibility.md` | 复现页：版本、数据、分析脚本和引用 |

Quarto 可直接收录现有 `.md`，不要求将所有页面改写为 `.qmd`；需要更多计算文档功能时再逐页调整。HTML 默认用 MathJax 渲染公式，也可配置 KaTeX。宽表、公式和代码块仍需检查手机显示。

现有页面的主要迁移工作是站点配置、元数据、图片布局及引用整理。第一版直接展示已经生成的图表和静态代码示例；如果以后接入 Python 分析，单独管理执行环境与更新规则。`freeze` 仅控制全项目构建中的执行，不能视为所有单页构建都不执行代码的保证，见[执行管理](https://quarto.org/docs/projects/code-execution.html)。

转换现有内容需要做的小调整：

1. 添加 `_quarto.yml`，配置站点名称、首页、导航、主题、目录和搜索；按页面布局需要整理标题元数据。
2. 保留源文件形式的页间链接，由 Quarto 解析到站点输出，构建后验证部署路径。
3. 把维护者状态、数字来源登记和工作清单留在维护文档中，公开页面只显示必要状态。
4. 将拟公开的图件整理到站点资产目录；为现有 `docs/` 路径配置可访问入口。
5. 用明确的 `project.render` 清单只构建五个读者页面，避免本选型文件进入网站；Quarto 默认排除 README，但仍需控制其余维护材料的构建范围。

文献可从拟公开的文献集合整理，图表引用按网站页面结构设置并验证。网站维护不改变当前论文 Markdown → Word 的既有导出流程。

## 5. 托管最后选

**生成器负责把内容做成网页；托管负责提供访问地址。** GitHub Pages 是托管服务，不是 Astro、Hugo 的同类替代品。

如果最终发布流程围绕 GitHub 仓库，GitHub Pages 是可选入口：它托管静态 HTML/CSS/JavaScript，也支持自定义域名。见[官方说明](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)。其他能托管静态文件的服务也可以承接同一构建产物，具体账号和公开范围在发布阶段落实。

## 6. 选定后先验收一版

第一版用同一套五页内容，重点检查：

- 首页是否像项目介绍，主要贡献和证据能否快速找到。
- 方法公式、宽表、代码块与图注在桌面和手机上是否可读。
- 导航、搜索、站内跳转和部署子路径是否正常。
- 生成结果是否只包含拟公开材料，并且可以重复构建。
- 修改 Markdown 后能否用简短、明确的流程更新网页。

当前已选择 **Quarto**，依据是本项目以公式、方法、图表、引用和复现说明为主。Astro + Starlight 保留为未来高度定制首页或组件交互需求的备选；当前不需要为五页内容引入多版本文档或服务端功能。
