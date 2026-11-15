"""IBS–OPES / CIBS–OPES:opes 分支新方法包。

上游研究文件:``IBS_OPES_v2_Research_Design.md``(研究稿 v2.0)、
``IBS_OPES_v2_CONSTRUCTION.md``(施工文档)。本包是施工文档 §3 定义的
新增代码区——与主线巨石模块的挂接一律 keyword-only、缺省=旧行为。

边界纪律(施工文档 §0 红线,违反即停):
- openmm-ES / molink / ABFE_IBS 本地目录一律只读;任何适配需求立即找用户;
- 不引入主线环境没有的依赖(不装 openmm-torch 等);
- 数值诚实:训练/在线期非平衡片段默认不进主要 MBAR;所有生成势能量逐帧可复算;
  对错误 CV fail-closed,不输出虚假 ΔG。
"""

from __future__ import annotations

IBS_OPES_VERSION = "0.1.0"

# 本包自身的偏置子协议版本(独立于 ibs_engine.IBS_BIAS_PROTOCOL_VERSION)。
# 任何改变"冻结偏置能量定义"的改动——表语义、kernel 语义、gauge 约定、
# 插值行为——都必须 bump 本版本,并使旧 snapshot manifest 失效(fail-closed,
# 不猜测兼容性)。缓存兼容集规则与主线一致:只允许最新的自己。
OPES_BIAS_PROTOCOL_VERSION = 1
OPES_BIAS_CACHE_COMPATIBLE_PROTOCOL_VERSIONS = frozenset((1,))
