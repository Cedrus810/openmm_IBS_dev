# 站点验收记录（现行）

更新：2026-11-08（结构整理轮）。11-01 各轮的旧验收记录整体归档在 [archive/QA-2026-11-01.md](archive/QA-2026-11-01.md)；本文件只记当前状态。

## 工具链

Quarto **1.10.20** 私有安装于 `.tools/`（Linux x86_64，官方发行包，SHA256 核验），入口 `./build.sh`。详见 [toolchain.json](toolchain.json) 与 [BUILDING.md](../BUILDING.md)。

## 本轮结构整理后的验收（2026-11-08）

**静态检查**（`./build.sh render`，记录在 [site-check.json](site-check.json)）：

- 七页完整构建（index / method / results / getting-started / reference / api / reproducibility），根目录 HTML 集合与预期一致。
- 405 项本地链接与锚点检查全部通过，含本轮新增的 method→results、reproducibility→getting-started、getting-started→reference 锚点链接。
- MathML 公式、搜索索引、六张登记图件的来源 SHA256 一致性均通过。
- **两条预期红灯**（论文 11-07 整篇重写未同步，属设计行为，见 [CONTENT_TODO](CONTENT_TODO.md) 头号待办）：
  1. `Manuscript changed since asset refresh` — 站上资产仍为 11-01 版。
  2. `Uncertainty table differs from the current manuscript` — 论文 Table 1 已重排为 5 列 15 行，`results.md` 转录的旧 6 列表不再匹配；`check_site.py` 的转录逻辑待内容同步轮一并重写。
  - 绑定基准表四行（AIBS 0.5/2 ns、OpenFE、Published GROMACS）仍与现行论文逐格一致。

**浏览器检查**（`node tools/browser_check.mjs`，预览 127.0.0.1:8765，记录在 [browser-check.json](browser-check.json)）：

- **PASS**。Firefox 140.10.2（WebDriver BiDi，独立临时配置，调试端口 9235）。
- 七页 × 1440/390 双视口共 14 组：每页单 h1、无坏图、54 张表格全部在滚动容器内、无横向溢出；移动导航展开正常。
- 站内搜索三个抽查词（generator / deletion / resume）均有结果，导航落点锚点有效。
- 截图（本轮当前版证据）：`screenshots/`（14 张视口截图 + 公式/表格特写 + 搜索）；`screenshots/` 与 `*.log` 已 gitignore。
- 本轮修复：`browser_check.mjs` 移除了 v2 首页残留的 `.evidence-layout` 选择器（对 v3 纯文字首页必报 null），并把 reference / api 两页补进检查清单。

**人工视觉复核**：本轮未做；reference / api 新页的版式仅由上述自动检查覆盖（单 h1、表格容器化、无溢出）。截图已生成，可在需要时人工查看。预览验收后已关闭。

## 已知限制

- 站内科学内容（results / method 的图表编号、§引用、转录表格）对应论文 **11-01 版**；论文 11-07 重写后的同步是独立工作轮。
- 检查是站点与转录验收，不证明科学收敛、采样分配优势或端到端教程可运行。
- 公开材料缺口（论文/代码/数据入口、示例包、图件公开范围、作者信息）见 [CONTENT_TODO](CONTENT_TODO.md)。
