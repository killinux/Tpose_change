"""Tpose_change.pose — 把当前骨架姿势"瞄准"到 T/A 目标方向（live 预览，不烘焙）。

继承 rig_ta.py 的逐骨 aim 法：每根链骨用 rotation_difference 把当前世界方向
转到目标方向，父先子后——弯着的肘/腕一并拉直（固定角度转肩对弯曲手臂做不出 T）。
改动：
- 通过 bones.bones_by_role 同时支持模板骨架与 MIA 的 Mixamo 骨架；
- 手臂方向的左右侧不再写死 ±X，而是按"肩相对骨盆的 x 侧"自动判定，
  避免导入朝向不同时手臂穿过身体。
"""

import math

import bpy
from mathutils import Matrix, Vector

from .bones import bones_by_role


def clear_pose(rig):
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix()
    bpy.context.view_layer.update()


def aim_bone(rig, name, tdir):
    """把 pose bone 的世界方向转到 tdir，head 原地不动。"""
    pb = rig.pose.bones.get(name)
    if not pb:
        return
    d = pb.tail - pb.head
    if d.length < 1e-9:
        return
    q = d.normalized().rotation_difference(tdir.normalized())
    head = pb.head.copy()
    pb.matrix = (Matrix.Translation(head) @ q.to_matrix().to_4x4()
                 @ Matrix.Translation(-head) @ pb.matrix)
    bpy.context.view_layer.update()


def rotate_bone(rig, name, quat):
    """绕 pose bone 自己的 head 施加世界空间旋转 quat。"""
    pb = rig.pose.bones.get(name)
    if not pb:
        return
    head = pb.head.copy()
    pb.matrix = (Matrix.Translation(head) @ quat.to_matrix().to_4x4()
                 @ Matrix.Translation(-head) @ pb.matrix)
    bpy.context.view_layer.update()


def pose_limbs(rig, arm_deg, leg_deg=0.0, straighten_legs=False,
               clavicle_share=0.25, context=None):
    """摆手臂（和可选的腿）到目标角。arm_deg: 与竖直方向的夹角
    （T≈82~90，A≈38）；leg_deg: 腿与竖直的外张角。live 预览，可反复运行。

    clavicle_share: 抬臂旋转量中由锁骨分担的比例（真实绑定师的"耸肩"惯例，
    把肩头一起带起来，肩臂交界的剪切不再全压在肩关节一条缝上）。0=不分担。"""
    ctx = context or bpy.context
    ctx.view_layer.objects.active = rig
    if ctx.object and ctx.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='POSE')
    clear_pose(rig)

    roles = bones_by_role(rig)
    px = None
    if 'pelvis' in roles:
        pb = rig.pose.bones.get(roles['pelvis'])
        if pb:
            px = pb.head.x

    def side_sign(chain_root_role, default):
        """链根相对骨盆的 x 侧决定目标方向的 x 符号。"""
        nm = roles.get(chain_root_role)
        if nm and px is not None:
            h = rig.pose.bones[nm].head.x
            if abs(h - px) > 1e-6:
                return 1.0 if h > px else -1.0
        return default

    if arm_deg:
        a = math.radians(arm_deg)
        for side, default in (('L', -1.0), ('R', 1.0)):
            s = side_sign('%s_arm' % side, default)
            tdir = Vector((s * math.sin(a), 0.0, -math.cos(a)))
            arm_role = '%s_arm' % side
            clav_role = '%s_clavicle' % side
            if clavicle_share and arm_role in roles and clav_role in roles:
                pb = rig.pose.bones[roles[arm_role]]
                d = pb.tail - pb.head
                if d.length > 1e-9:
                    q = d.normalized().rotation_difference(tdir.normalized())
                    if q.angle > 1e-4:
                        from mathutils import Quaternion
                        rotate_bone(rig, roles[clav_role],
                                    Quaternion(q.axis, q.angle * clavicle_share))
            for role in (arm_role, '%s_forearm' % side, '%s_hand' % side):
                if role in roles:
                    aim_bone(rig, roles[role], tdir)

    if leg_deg or straighten_legs:
        g = math.radians(leg_deg)
        for side, default in (('L', -1.0), ('R', 1.0)):
            s = side_sign('%s_thigh' % side, default)
            tdir = Vector((s * math.sin(g), 0.0, -math.cos(g)))
            chain = ['%s_thigh' % side]
            if straighten_legs:
                chain.append('%s_shin' % side)
            for role in chain:
                if role in roles:
                    aim_bone(rig, roles[role], tdir)

    bpy.ops.object.mode_set(mode='OBJECT')


def normalize_pose(rig, context=None):
    """T 姿态精修（烘焙前最后一步）：手臂链水平 ±X、腿链竖直 -Z、
    颈/头 +Z；脚不动（高跟鞋俯仰是模型固有形态，拉平会毁鞋）。

    与 pose_limbs 的区别：不 clear_pose——在 MIA 预测姿势的基础上
    逐骨 rotation_difference 做最小旋转精修（不引入 twist），把
    QC 里的臂角/肘弯残余收到 0。"""
    ctx = context or bpy.context
    ctx.view_layer.objects.active = rig
    if ctx.object and ctx.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='POSE')
    roles = bones_by_role(rig)
    px = None
    if 'pelvis' in roles:
        pb = rig.pose.bones.get(roles['pelvis'])
        if pb:
            px = pb.head.x

    def side_sign(role, default):
        nm = roles.get(role)
        if nm and px is not None:
            h = rig.pose.bones[nm].head.x
            if abs(h - px) > 1e-6:
                return 1.0 if h > px else -1.0
        return default

    for side, default in (('L', -1.0), ('R', 1.0)):
        s = side_sign('%s_arm' % side, default)
        tdir = Vector((s, 0.0, 0.0))
        for role in ('%s_arm' % side, '%s_forearm' % side, '%s_hand' % side):
            if role in roles:
                aim_bone(rig, roles[role], tdir)
        for role in ('%s_thigh' % side, '%s_shin' % side):
            if role in roles:
                aim_bone(rig, roles[role], Vector((0.0, 0.0, -1.0)))
    for role in ('neck', 'head'):
        if role in roles:
            aim_bone(rig, roles[role], Vector((0.0, 0.0, 1.0)))
    bpy.ops.object.mode_set(mode='OBJECT')


def pose_to_t(rig, arm_deg=0.0, straighten_legs=False, clavicle_share=0.25,
              context=None):
    """T-pose：手臂水平（默认 82°——完全水平的 90° 在多数模型上会顶进肩部，
    v1 实测 82° 是安全默认，可调）。"""
    pose_limbs(rig, arm_deg or 82.0, leg_deg=0.0,
               straighten_legs=straighten_legs,
               clavicle_share=clavicle_share, context=context)


def pose_to_a(rig, arm_deg=0.0, clavicle_share=0.25, context=None):
    """A-pose：手臂 ~38° 下垂 + 腿微张 4°（MMD 惯例）。"""
    pose_limbs(rig, arm_deg or 38.0, leg_deg=4.0,
               clavicle_share=clavicle_share, context=context)
