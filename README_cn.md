# ABFE-IBS:绝对结合自由能工作流

🌐 [**English →**](README.md)　·　[文档站](website/index.md)

ABFE-IBS 是基于 OpenMM 的绝对结合自由能(ABFE)工作流。它读取 GROMACS
`.gro/.top` 体系,分别计算配体在蛋白复合物腿和体相溶剂腿的去耦自由能,并以
MBAR 分析、Boresch 约束账目和解析长程校正闭合热力学循环:

```text
Delta G_bind = Delta G_solvent - Delta G_complex + Delta G_APBS
```

复合物腿的范德华阶段可以用**自适应积分玻尔兹曼采样(AIBS)**采样——IBS 的
分段式重构:每个采样势能整段冻结,完成的段之间可以互相比较,段间分歧进入
报告的不确定度。配套论文把 AIBS 用作研究 ABFE 重复间散射成因的受控诊断
框架,而非标准生产协议的替代品。

## 去哪读什么

[website/](website/index.md) 目录是文档面(Quarto 源码,公开发布后补 URL)。从那里进:

| 主题 | 页面 |
|---|---|
| 方法:窗口、生成器、段、诊断、估计器 | [website/method.md](website/method.md) |
| 结果:34 体系中性基准、对比、局限 | [website/results.md](website/results.md) |
| 安装、配置、首次运行、读输出 | [website/getting-started.md](website/getting-started.md) |
| 参考:命令行、全部配置键、输出文件、目录、协议版本 | [website/reference.md](website/reference.md) |
| API:公开函数与类 | [website/api.md](website/api.md) |
| 可复现性与引用 | [website/reproducibility.md](website/reproducibility.md) |

分步实现说明与中文用户指南在 [docs/](docs/README.md)。

## 快速开始

发布模型是 **clone-and-run**;Python 3.12、OpenMM 8.5.2、PyMBAR 钉在
`pymbar-core=4.2.0`(两个钉子是有意的——报告的不确定度不能随重解的环境漂移)。

```bash
conda env create -f environment.yml
python runabfe.py doctor                                # 只读环境自检
python runabfe.py config-template > my_config.json      # 填 gro/top/ligand/gmx_path
python runabfe.py validate-config --config my_config.json
python runabfe.py --config my_config.json --ligand LIG \
  --gro sys.gro --top topol.top --gmx-path /opt/gromacs \
  --output ./runs/run-01 --boresch --boresch-source simple
```

`--resume` 复用缓存与检查点;`--analyze-only` 只重分析不跑动力学。细节、AIBS
启用键与输出文件语义见 [website/getting-started.md](website/getting-started.md)
和 [website/reference.md](website/reference.md)。**绝不复用一个体系的检查点给另一个体系。**

## 一次运行记录了什么

每次运行写出 `final_binding_results.json`(汇总)、`run_provenance.json`
(配置快照、输入指纹、生效的协议版本常量)和 `checkpoints/`(`--resume` 的依据)。
完成的运行是一次计算,不是已验证的结果:引用数值前查收敛性,更重要的是做
独立重复——告诉你数字是否安定的是重复间散布,不只是报告的 σ。

## 测试

```bash
./tests/run_offline_tests.sh    # 除 needs_gpu 外全部
```

测试通过确立的是软件契约;不等于验证了新的科学结果。

## 引用与数据

使用本代码请引用论文(在写):

> *Origins of Repeat Scatter in Absolute Binding Free-Energy Calculations: Slow
> λ-State and Configurational Transitions Diagnosed with Adaptive Integrated
> Boltzmann Sampling* —— 引用信息后补。

以及 IBS 原始方法:Lin, Xia, Zhang, Gao, *J. Chem. Theory Comput.* **2026**, 22(2)。
基准数据归档与分析包发布后从
[website/reproducibility.md](website/reproducibility.md) 链接。

## 许可

[MIT](LICENSE),Copyright (c) 2026 Ruigeng Ji。第三方署名见 [NOTICE](NOTICE)
——注意 **OpenMM 是双许可**(API 与 CPU/参考平台为 MIT,CUDA/HIP/OpenCL 平台为
LGPL,可选的 local-residual 插件构建于后者之上)。
