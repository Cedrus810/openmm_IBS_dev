# website/ 变更记录

## 2026-11-08 结构整理轮

- **reports/ 归档**：11-01 各轮的一次性日志、过时 JSON 记录与两套截图移入 `reports/archive/`（gitignore）；`.tools/content-before-20261101/` 备份同移；`tools/__pycache__/` 删除。现行件只剩 QA.md、CONTENT_TODO.md、toolchain.json、site-check.json。
- **Reference 拆页**：`tools/gen_reference.py` 改为双输出 —— `reference.md` 留策划性参考（命令行 / 配置键 / 输出文件 / 仓库布局 / 协议版本常量），新增 `api.md` 放逐模块函数目录（约 700 行）；`_quarto.yml`、`check_site.py`、两个 `.mjs` 的页面清单同步为七页。
- **工具修复**：`browser_check.mjs` 移除 v2 首页残留的 `.evidence-layout` 选择器（对 v3 首页必报 null）并补 `reference` / `api` 页；`fullpage_shots.mjs` 输出目录 `design-v2/` 更名 `fullpage/`。
- **内容去重与链接**：getting-started 的完整配置 / AIBS 参数 / 输出全表改为摘要 + 指向 reference 页锚点；三页 `## Reference(s)` 参考文献标题统一为 `## Bibliography`；在既有文字提及处补 method→results、reproducibility→getting-started、getting-started→reference 链接；downloads 的 `README.md` 孤儿资产加入链接。
- **维护文档**：README 瘦身为维护入口，历史移入本文件；QA.md 重写为当前状态；CONTENT_TODO / BUILDING 更新为七页口径。
- **论文 11-07 整篇重写未同步**（12 图、Table 1 重排、§3.x 重构），登记为 CONTENT_TODO 头号待办；本轮起每次 render 后 check 预期两条红灯（manuscript changed + uncertainty table），属设计行为。

## 2026-11-01 Quarto 建站与三轮设计往复

- P0–P4 完成：Quarto 1.10.20 校验后私有安装于 `.tools/`，五页构建、导航 / 搜索 / MathML 公式、静态与浏览器检查全部打通，交付本地预览版（未发布）。
- **v2 视觉修订（被否）**：重画 workflow.svg（λ 端点标注、generator 卡片、T 型汇流）、重写 styles.css 设计 token、首页统计条与大数字证据区；用户评价「taste 很差」。
- **v3 朴素文档风（用户定调「普普通通，不要花里胡哨」）**：首页重写为与内页一致的普通版式，styles.css 从约 160 行砍到功能性十余行；随后首页示意图也按用户要求移除，workflow.svg 连登记项一并删除。
- 为释放约定预览端口 8765，终止一个占用该端口 19 天的无关进程（`python3 -m http.server 8765 --directory site`，PID 283627）。
- **新增 Reference 页**：`gen_reference.py` AST 提取 19 个主线模块 449 个公开函数与带 docstring 的类，逐条释义（docstring 首行原文）；同日「补一补」轮扩充为完整软件参考：配置键全表（六组）、输出文件全表、仓库目录表、可选功能状态表、协议版本常量表。
- 论文当日两次改版（11:59、16:51），各按流程 `prepare_assets.py` 刷新后 check 回 PASS（6 页 337 链接）。

## 2026-10-31 内容修订轮

- 五页英文初稿完成主要修订：更正 0.5→2 ns 为四倍段长且仅复合物腿 Stage 2 加长；删除「任意冻结偏移保证 MBAR 无偏」的绝对表述；区分固定布局 AIBS 与自动 Fisher 路径配置；补齐 §3.6 追加段与等预算前缀比较；共同 overbinding 限定为提示性解释；同步跨重复诊断与含准备阶段的积分步数成本口径。

## 2026-10-30 立项

- 与用户约定工作区约束：只动 `website/`，仓库其余只读。用户选定 Quarto（比较见 SITE_OPTIONS.md）。`docs/WEBSITE_OUTLINE.md` 定五页内容框架与材料来源映射。
