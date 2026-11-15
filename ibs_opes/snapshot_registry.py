"""冻结偏置快照账本(内容寻址、不可变、指针最后写)。

施工文档 D4 的实现。惯例镜像主线 `lambda_path_versions.py`:
- 每份快照一个**不可变**内容寻址文件(`snapshots/<id>.json`),id = 物理内容
  的 sha256 前 16 位(带 `opes_` 前缀);同内容重复登记不产生第二条账目;
- **只追加**账本 `ledger.jsonl`(登记历史,重启后可审计"哪一轮训练产生了哪张表");
- **原子**指针 `pointer.json` 指向当前有效快照,**最后**写
  (`_atomic_write_json` 同款:tmp + fsync + os.replace + 父目录 fsync)。

身份口径:
- **哈希只覆盖物理载荷**(窗口键、kernel 状态、超参、表、CV 定义)——时间戳、
  env 指纹等易变元数据随文件存储但不进哈希,同物理内容跨 env 重放仍是同一 id;
- 窗口键持久化口径与主线一致:**λ 按 8 位小数量化**(`LAMBDA_DECIMALS=8`
  同款,−0.0 归一 0.0),避免浮点尾数让同一状态在两次运行里算成两个身份;
  内存里的工厂查找与持久化身份共用 `bias_injection.window_key`(2026-11-14 统一;此前前者用精确浮点)。

完整性不变量(register 与 load 都强制):**表值 == 由 kernel 状态在表网格上
确定性重建的 `grid_values`(逐位相等)**——把 A1 的"冻结表=能量定义本身"与
A2 的"同 state ⇒ 同表"焊死;任何一端被篡改都过不了账本。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from . import OPES_BIAS_PROTOCOL_VERSION
from .bias_injection import WINDOW_KEY_LAMBDA_DECIMALS, FrozenBiasTable, window_key
from .opes_kernels import OPESHyperparameters, OPESKernelBank1D

SNAPSHOT_REGISTRY_PROTOCOL_VERSION = 1
# 与 abfe_pipeline._lambda_signature / lambda_path_versions 同口径。
SNAPSHOT_LAMBDA_DECIMALS = WINDOW_KEY_LAMBDA_DECIMALS  # == 8

_SNAPSHOTS_DIRNAME = "snapshots"
_LEDGER_FILENAME = "ledger.jsonl"
_POINTER_FILENAME = "pointer.json"


def canonical_window_key(lc_win, lv_win) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """持久化身份用的窗口键:λ 按 8 位小数量化(主线同口径,−0.0 → 0.0)。

    [2026-11-14] 与内存查表共用 ``bias_injection.window_key``(此前两处口径不一)。
    """
    return window_key(lc_win, lv_win)


def _canonical_json(payload: Dict[str, Any]) -> str:
    """确定性 JSON:键排序、紧凑分隔符、禁 NaN。同内容 ⇒ 同字节 ⇒ 同哈希。"""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _atomic_write_json(filepath: str, payload: Dict[str, Any]) -> None:
    """tmp + fsync + os.replace + 父目录 fsync(镜像 ibs_engine._atomic_write_json)。"""
    dirpath = os.path.dirname(filepath)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    tmp_file = filepath + ".tmp"
    with open(tmp_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_file, filepath)
    if os.name == "posix":
        parent = dirpath or "."
        dir_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


@dataclass(frozen=True)
class BiasSnapshot:
    """一份冻结偏置的完整定义:kernel 状态 + 冻结表 + CV 定义 + 超参。"""

    window_key: tuple[tuple[float, ...], tuple[float, ...]]
    opes_state: Dict[str, Any]           # OPESKernelBank1D.state() 输出
    hyperparameters: Dict[str, Any]      # dataclasses.asdict(OPESHyperparameters)
    table_s_min: float
    table_s_max: float
    table_values: tuple[float, ...]
    table_id: str
    cv_definition: Dict[str, Any]        # {"kind", "spec", ...},进哈希
    metadata: Dict[str, Any]             # 时间戳/env/训练配置等,不进哈希

    def physics_payload(self) -> Dict[str, Any]:
        """进哈希的物理载荷(字段顺序无关,canonical JSON 会排序)。"""
        return {
            "registry_protocol_version": SNAPSHOT_REGISTRY_PROTOCOL_VERSION,
            "opes_protocol_version": OPES_BIAS_PROTOCOL_VERSION,
            "window_key": [list(self.window_key[0]), list(self.window_key[1])],
            "opes_state": self.opes_state,
            "hyperparameters": self.hyperparameters,
            "table": {
                "s_min": self.table_s_min,
                "s_max": self.table_s_max,
                "values": list(self.table_values),
                "table_id": self.table_id,
            },
            "cv_definition": self.cv_definition,
        }

    @property
    def table(self) -> FrozenBiasTable:
        return FrozenBiasTable(
            s_min=self.table_s_min,
            s_max=self.table_s_max,
            values=tuple(float(v) for v in self.table_values),
            table_id=self.table_id,
        )

    def rebuild_bank(self) -> OPESKernelBank1D:
        params = OPESHyperparameters(**self.hyperparameters)
        bank = OPESKernelBank1D(params)
        bank.load(self.opes_state)
        return bank

    def verify_table_invariant(self) -> None:
        """表值必须与 kernel 状态的确定性重建逐位相等(A1/A2 焊接点)。"""
        bank = self.rebuild_bank()
        rebuilt = bank.grid_values(self.table_s_min, self.table_s_max, len(self.table_values))
        stored = np.asarray(self.table_values, dtype=np.float64)
        if not np.array_equal(stored, rebuilt):
            n_bad = int(np.sum(stored != rebuilt))
            raise ValueError(
                f"BiasSnapshot: 表与 kernel 状态不一致({n_bad}/{len(stored)} 个节点不等)—— "
                "冻结表必须就是 grid_values(state) 的逐位副本"
            )


def snapshot_from_bank(
    bank: OPESKernelBank1D,
    window_key: tuple,
    cv_definition: Dict[str, Any],
    *,
    s_min: float,
    s_max: float,
    n_points: int,
    table_id: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> BiasSnapshot:
    """从训练完毕的 bank 冻结出快照:表 = grid_values 的逐位副本。

    表范围由调用方给(应来自 M0 无偏轨迹的 s 分布普查 + margin,施工文档 §6.2-3);
    bank 本身不持有网格。空 kernel bank(没训练过)不允许冻结。
    """
    if not bank.kernels:
        raise ValueError("snapshot_from_bank: 空 kernel bank 不允许冻结(没有训练就没有偏置)")
    values = bank.grid_values(s_min, s_max, n_points)
    return BiasSnapshot(
        window_key=canonical_window_key(window_key[0], window_key[1]),
        opes_state=bank.state(),
        hyperparameters=dataclasses.asdict(bank.params),
        table_s_min=float(s_min),
        table_s_max=float(s_max),
        table_values=tuple(float(v) for v in values),
        table_id=table_id,
        cv_definition=cv_definition,
        metadata=dict(metadata or {}),
    )


def _snapshot_id(physics_payload: Dict[str, Any]) -> str:
    digest = hashlib.sha256(_canonical_json(physics_payload).encode("utf-8")).hexdigest()
    return f"opes_{digest[:16]}"


class SnapshotRegistry:
    """磁盘账本:register / load / latest / list。目录布局:

        <registry_dir>/snapshots/<id>.json   不可变内容寻址记录
        <registry_dir>/ledger.jsonl          只追加登记(id + 时间 + 窗口)
        <registry_dir>/pointer.json          原子指针,最后写
    """

    def __init__(self, registry_dir: str) -> None:
        self.registry_dir = registry_dir
        os.makedirs(os.path.join(registry_dir, _SNAPSHOTS_DIRNAME), exist_ok=True)

    def register(self, snapshot: BiasSnapshot) -> str:
        snapshot.verify_table_invariant()
        payload = snapshot.physics_payload()
        snap_id = _snapshot_id(payload)
        path = os.path.join(self.registry_dir, _SNAPSHOTS_DIRNAME, f"{snap_id}.json")
        record = {"snapshot_id": snap_id, "payload": payload, "metadata": snapshot.metadata}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
            if existing.get("payload") != payload:
                raise ValueError(f"SnapshotRegistry: id 碰撞但内容不同: {snap_id}(sha256 前缀冲突,拒绝)")
        else:
            _atomic_write_json(path, record)
        self._append_ledger(snap_id, snapshot.window_key)
        _atomic_write_json(
            os.path.join(self.registry_dir, _POINTER_FILENAME),
            {"snapshot_id": snap_id, "registry_protocol_version": SNAPSHOT_REGISTRY_PROTOCOL_VERSION},
        )
        return snap_id

    def _append_ledger(self, snap_id: str, window_key: tuple) -> None:
        ledger_path = os.path.join(self.registry_dir, _LEDGER_FILENAME)
        last_id = None
        if os.path.exists(ledger_path):
            with open(ledger_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        last_id = json.loads(line).get("snapshot_id")
        if last_id == snap_id:
            return  # 同内容重复登记:不产生第二条账目
        entry = {
            "snapshot_id": snap_id,
            "registered_utc": _utc_now(),
            "window_key": [list(window_key[0]), list(window_key[1])],
        }
        with open(ledger_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _snapshot_path(self, snap_id: str) -> str:
        if not snap_id.startswith("opes_") or not snap_id[5:].isalnum():
            raise ValueError(f"非法 snapshot_id: {snap_id!r}")
        return os.path.join(self.registry_dir, _SNAPSHOTS_DIRNAME, f"{snap_id}.json")

    def load(self, snap_id: str) -> BiasSnapshot:
        path = self._snapshot_path(snap_id)
        if not os.path.exists(path):
            raise FileNotFoundError(f"SnapshotRegistry: 快照不存在: {snap_id}")
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        payload = record["payload"]
        actual = _snapshot_id(payload)
        if actual != snap_id:
            raise ValueError(
                f"SnapshotRegistry: 快照被篡改或损坏(期望 {snap_id},实际内容哈希 {actual}),fail-closed"
            )
        table = payload["table"]
        snapshot = BiasSnapshot(
            window_key=(tuple(payload["window_key"][0]), tuple(payload["window_key"][1])),
            opes_state=payload["opes_state"],
            hyperparameters=payload["hyperparameters"],
            table_s_min=float(table["s_min"]),
            table_s_max=float(table["s_max"]),
            table_values=tuple(float(v) for v in table["values"]),
            table_id=str(table["table_id"]),
            cv_definition=payload["cv_definition"],
            metadata=record.get("metadata", {}),
        )
        snapshot.verify_table_invariant()
        return snapshot

    def latest(self) -> Optional[tuple[str, BiasSnapshot]]:
        pointer_path = os.path.join(self.registry_dir, _POINTER_FILENAME)
        if not os.path.exists(pointer_path):
            return None
        with open(pointer_path, "r", encoding="utf-8") as handle:
            pointer = json.load(handle)
        snap_id = pointer["snapshot_id"]
        return snap_id, self.load(snap_id)

    def list_ids(self) -> list[str]:
        snapshots_dir = os.path.join(self.registry_dir, _SNAPSHOTS_DIRNAME)
        ids = []
        for name in os.listdir(snapshots_dir):
            if name.endswith(".json"):
                ids.append(name[: -len(".json")])
        return sorted(ids)


def _utc_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
