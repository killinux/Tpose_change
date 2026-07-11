"""Tpose_change.engine_geo — 几何兜底引擎（零外部依赖）。

继承 nr_assemble/rig_ta.py v1 的已验证管线：z 分层估关节 → 19 骨模板 →
体素测地蒙皮 → aim 摆 T（live 预览）。适用边界：近直立站姿；
坐/蹲/手贴身请用 MIA 引擎或分步 + 人工辅助。
"""

from .core import _log, duplicate_to_work
from .bones import estimate_landmarks, build_template_armature
from .skin import voxel_skin, rigid_skin
from .pose import pose_to_t


def build_rig(context, objs, log=None):
    """R1：工作副本 + 关节估计 + 模板骨架（不蒙皮）。返回 (rig, meshes)。
    关节不准可在编辑模式拖动后再跑 R2。"""
    import numpy as np
    log = log or _log
    meshes = duplicate_to_work(objs, log)
    if not meshes:
        raise RuntimeError("没有可处理的网格（先选中人形模型的网格对象）")
    J, H, cx, zmin, zmax = estimate_landmarks(meshes, np)
    rig = build_template_armature(J, context)
    rig["tp_H"] = H
    log("模板骨架已建: %d 骨, 身高 %.2f" % (len(rig.data.bones), H))
    return rig, meshes


def skin_meshes(context, rig, meshes, method='VOXEL', res=112,
                protect_cloth=False, shoulder_relax=True, log=None):
    """R2：按当前骨骼位置蒙皮（拖过关节后重跑即可）。

    shoulder_relax：蒙皮后自动柔化肩部权重带（手臂/锁骨组定向平滑），
    把肩臂交界的硬过渡摊宽——抬臂旋转后不出折痕。"""
    import numpy as np
    from mathutils import Vector
    log = log or _log
    H = float(rig.get("tp_H", 0.0)) or Vector(rig.dimensions).length
    if method == 'VOXEL':
        try:
            voxel_skin(meshes, rig, H, np, res=res, log=log)
        except Exception as e:
            log("体素蒙皮失败 (%s) → 欧氏回退" % e)
            rigid_skin(meshes, rig, H, np, protect_cloth)
    else:
        rigid_skin(meshes, rig, H, np, protect_cloth)
    if shoulder_relax:
        from .bones import bones_by_role
        from .fixes import smooth_groups
        roles = bones_by_role(rig)
        groups = [roles[r] for r in
                  ('L_arm', 'R_arm', 'L_clavicle', 'R_clavicle') if r in roles]
        n = smooth_groups(meshes, groups, context, factor=0.5, repeat=5,
                          expand=0.1)
        log("肩部权重柔化: %d (网格,组)" % n)


def run_geo(context, objs, method='VOXEL', res=112, protect_cloth=False,
            arm_deg=0.0, straighten_legs=False, shoulder_relax=True, log=None):
    """一键几何引擎：R1+R2+R3（T-pose live 预览，不烘焙）。返回 (rig, meshes)。"""
    log = log or _log
    rig, meshes = build_rig(context, objs, log)
    skin_meshes(context, rig, meshes, method, res, protect_cloth,
                shoulder_relax, log)
    pose_to_t(rig, arm_deg=arm_deg, straighten_legs=straighten_legs,
              clavicle_share=(0.25 if shoulder_relax else 0.0),
              context=context)
    log("已摆 T-pose（live 预览）— 检查变形，必要时用人工辅助修正，然后烘焙")
    return rig, meshes
