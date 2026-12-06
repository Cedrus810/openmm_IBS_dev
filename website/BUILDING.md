# Quarto 网站维护与本地预览

当前工程是本地预览版。只修改 `website/`，不改变 ABFE 模拟环境或论文导出流程。

## 首次准备

Linux x86_64 使用固定的 Quarto **1.10.20**，来源是官方 release。发行包已对照官方 SHA256 清单和 GitHub release asset digest 核验，记录在 `reports/toolchain.json`。

```bash
cd /home/ruigengji/ABFE_IBS/ABFE_IBS/website
python3 tools/install_quarto.py
./build.sh version
```

安装脚本需要 Python 3.12+ 和下载网络。它下载约 140 MiB 的官方 tarball，校验后解压到 `.tools/`，不修改系统 PATH、用户 shell 配置或 Conda 环境。其他平台可自行安装对应 Quarto，并设置 `QUARTO_BIN` 为其可执行文件的绝对路径。

`build.sh` 同时将 Quarto 的 XDG 缓存与数据目录限定到本工作区 `.tools/`，避免写入用户目录。首次解压和构建在 NFS 上可能较慢。

## 日常构建

```bash
./build.sh render
./build.sh preview
```

`render` 构建七页并运行 `tools/check_site.py`；结果在 `_site/`，检查记录在 `reports/site-check.json`。`preview` 在当前执行主机的 `127.0.0.1:8765` 启动预览，按 Ctrl+C 停止。

远端主机上的回环地址不是读者本机地址。App 没有提供转发时，可从自己的电脑建立 SSH 本地转发，再用电脑浏览器打开同一端口。例如内网连接：

```bash
ssh -N -L 8765:127.0.0.1:8765 kasuga01
```

外网使用当前可连接的 SSH 入口 `kasuga01_out`，不更换项目工作区。网站不会因启动本地预览而自动公开。

## 内容与资源

- 七个 `.md` 是正文源；不要同时维护相同内容的 `.qmd`。其中 `reference.md` 与 `api.md` 由 `python3 tools/gen_reference.py` 生成，不要手改（下次生成会覆盖）。
- `_quarto.yml` 明确列出七页，首页用普通文档版式，内部页使用侧栏与页内目录。增删页面时同步 `_quarto.yml`（render / navbar / sidebar）、`tools/check_site.py` 的 `PAGES` 与两个 `.mjs` 的页面清单。
- `styles.css` 和 `theme.scss` 控制视觉；`site.js` 为宽表和长公式增加可键盘操作的滚动容器。
- HTML 公式使用构建时生成的 MathML，现代浏览器直接渲染，不需要外部公式 CDN。以后切换 MathJax/KaTeX 时需重验公式与离线资源。
- 命令块是静态示例，配置了 `execute.eval: false`。构建不启动分子模拟或分析。
- 文献集合来自既有论文的五条实际引用，未新增未经核对的引用键或元数据。

论文或源文档更新时，先核对内容差异，然后显式刷新资源：

```bash
python3 tools/prepare_assets.py
./build.sh render
```

`prepare_assets.py` 按现行正文的图片链接映射图件（2026-11-15 起为 13 张，断言同步改为 13），复制图件和选定源文档，更新 `assets/sources.json` 中的来源和真实 SHA256。源图保持原样；该脚本不会自动改正文数值。图数或映射变化时需先修改脚本并检查正文引用，不能跳过校验。

**2026-11-15 内容同步已完成**：站内叙事、表格转录（Table 1/2/5/6 由 `check_site.py` 钉死）与 13 张图已对齐论文 11-13 版；`check_site.py` 的转录断言按新表格式重写。

`assets/sources.json` 和 `assets/references.bib` 用于维护与渲染，不作为下载文件公开。只有图件及明确选定的源文档进入网站资源。下载的源 Markdown 内部相对链接仍指向原始仓库结构；网站页面通过自己的导航提供阅读入口。

## 检查范围

```bash
./build.sh check
node tools/browser_check.mjs http://127.0.0.1:8765/
```

第二条需先启动预览，并要求 Node 提供内置 WebSocket、PATH 中有 Firefox。它使用独立临时配置、Firefox 原生 WebDriver BiDi 和回环调试端口 9235，完成后关闭自己的浏览器；不读取日常浏览器资料。截图在 `reports/screenshots/`，浏览器结果在 `reports/browser-check.json`。

静态检查覆盖七页、资源与锚点、搜索索引、图件来源和两张论文数值表的转录；浏览器检查覆盖七页在 1440 与 390 像素视口下的图片加载、横向溢出、表格容器、移动导航和实际搜索。人工查看截图另记入 `reports/QA.md`。整页截图可用 `node tools/fullpage_shots.mjs`（BiDi 端口 9236），输出到 `reports/screenshots/fullpage/`。

`reports/archive/` 存放已失效的历史验收材料（旧日志、旧截图、11-01 版 QA），已 gitignore，不参与构建与检查。

这些检查是站点与转录验收，不证明科学收敛、采样分配优势或端到端模拟教程可运行。

## 完整重建与发布

日常直接执行全站 `render` 即可。若需核查从空输出重建，先将 `_site/` 改名留作临时备份，再执行 `render`，核验后处理该备份；不要清理原始论文或数据。

当前未配置托管账号、公开域名或自动发布。P5 发布前需明确图件公开范围、论文和数据入口、许可与联系信息；是否具备完整复现交付按实际示例包和归档验收，不由网页构建成功推断。

官方依据：[Quarto 网站](https://quarto.org/docs/websites/)、[HTML 公式](https://quarto.org/docs/output-formats/html-basics.html)、[Linux 发行包安装](https://quarto.org/docs/download/tarball.html)、[Firefox BiDi](https://developer.mozilla.org/en-US/docs/Web/WebDriver/How_to/Create_BiDi_connection)。
