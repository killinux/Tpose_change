"""Tpose_change — 无骨骼、任意姿势的人形网格一键转 T-pose。

双引擎：
- AI 引擎（推荐）：外部进程跑 Make-It-Animatable，任意输入姿势 →
  Mixamo 52 骨 + 神经蒙皮权重 + pose-to-rest，全部落回原始多部件网格；
- 几何引擎（零依赖兜底）：z 分层估关节 + 体素测地蒙皮 + aim 摆 T，
  仅近直立站姿。
共用 Mysteryem 算法烘焙 rest pose（shape keys / drivers 安全）。
调研依据见 docs/任意姿势转Tpose调研.md。
"""

bl_info = {
    "name": "Tpose Change",
    "author": "ble_work",
    "version": (0, 2, 1),
    "blender": (3, 6, 0),
    "location": "3D 视图 > N 面板 > Tpose",
    "description": "无骨骼任意姿势人形网格转 T-pose（AI 引擎 + 几何兜底）",
    "category": "Rigging",
}

import importlib

from . import (core, bones, skin, pose, bake, qc, fixes, refine, engine_geo,
               engine_mia, ui)

_MODULES = (core, bones, skin, pose, bake, qc, fixes, refine, engine_geo,
            engine_mia, ui)

if "bpy" in locals():
    for _m in _MODULES:
        importlib.reload(_m)

import bpy  # noqa: E402


def register():
    ui.register()


def unregister():
    ui.unregister()
