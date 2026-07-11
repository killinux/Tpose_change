"""Tpose_change.bones — 骨架模板、语义角色映射与几何引擎的关节估计。

两个骨架来源共用同一套"语义角色"（role）：
- 几何引擎：内置 19 骨模板（TP_* 命名），关节由 z 分层统计估计；
- MIA 引擎：Mixamo 52 骨（mixamorig:*），按 MIXAMO_ROLE 映射到同一 role。
下游（摆姿势/质检/人工辅助）只认 role，不关心骨名来源。
"""

import bpy
from mathutils import Vector

from .core import RIG_NAME

# ---- 语义角色 → 几何引擎模板骨名 ----
# (name, head_landmark, tail_landmark, parent)
TEMPLATE_BONES = [
    ('pelvis', 'pelvis', 'spine', None),
    ('spine', 'spine', 'chest', 'pelvis'),
    ('chest', 'chest', 'neck', 'spine'),
    ('neck', 'neck', 'head', 'chest'),
    ('head', 'head', 'head_top', 'neck'),
    ('L_thigh', 'L_thigh', 'L_knee', 'pelvis'),
    ('L_shin', 'L_knee', 'L_ankle', 'L_thigh'),
    ('L_foot', 'L_ankle', 'L_toe', 'L_shin'),
    ('R_thigh', 'R_thigh', 'R_knee', 'pelvis'),
    ('R_shin', 'R_knee', 'R_ankle', 'R_thigh'),
    ('R_foot', 'R_ankle', 'R_toe', 'R_shin'),
    ('L_clavicle', 'L_clav', 'L_sh', 'chest'),
    ('L_arm', 'L_sh', 'L_elb', 'L_clavicle'),
    ('L_forearm', 'L_elb', 'L_wr', 'L_arm'),
    ('L_hand', 'L_wr', 'L_hand', 'L_forearm'),
    ('R_clavicle', 'R_clav', 'R_sh', 'chest'),
    ('R_arm', 'R_sh', 'R_elb', 'R_clavicle'),
    ('R_forearm', 'R_elb', 'R_wr', 'R_arm'),
    ('R_hand', 'R_wr', 'R_hand', 'R_forearm'),
]

# 手臂/手骨（蒙皮半径帽与 protect-cloth 用）
LIMB_ROLES = {"L_arm", "L_forearm", "L_hand", "R_arm", "R_forearm", "R_hand"}

# ---- Mixamo 骨名 → 语义角色（MIA 引擎产物用）----
MIXAMO_ROLE = {
    'mixamorig:Hips': 'pelvis',
    'mixamorig:Spine': 'spine',
    'mixamorig:Spine1': 'spine',
    'mixamorig:Spine2': 'chest',
    'mixamorig:Neck': 'neck',
    'mixamorig:Head': 'head',
    'mixamorig:LeftUpLeg': 'L_thigh', 'mixamorig:RightUpLeg': 'R_thigh',
    'mixamorig:LeftLeg': 'L_shin', 'mixamorig:RightLeg': 'R_shin',
    'mixamorig:LeftFoot': 'L_foot', 'mixamorig:RightFoot': 'R_foot',
    'mixamorig:LeftShoulder': 'L_clavicle', 'mixamorig:RightShoulder': 'R_clavicle',
    'mixamorig:LeftArm': 'L_arm', 'mixamorig:RightArm': 'R_arm',
    'mixamorig:LeftForeArm': 'L_forearm', 'mixamorig:RightForeArm': 'R_forearm',
    'mixamorig:LeftHand': 'L_hand', 'mixamorig:RightHand': 'R_hand',
}


def role_of(bone_name):
    """骨名 → 语义角色；模板骨名本身就是角色，Mixamo 名查表；其余 None。"""
    if bone_name in {b[0] for b in TEMPLATE_BONES}:
        return bone_name
    # Mixamo 名可能带 'mixamorig:'、'mixamorig1:' 等变体前缀
    if ':' in bone_name:
        key = 'mixamorig:' + bone_name.split(':', 1)[1]
        return MIXAMO_ROLE.get(key)
    return MIXAMO_ROLE.get(bone_name)


def bones_by_role(rig):
    """{role: bone_name}。同 role 多骨（mixamo Spine/Spine1）保留链上最后一根之外的首个。"""
    out = {}
    for b in rig.data.bones:
        r = role_of(b.name)
        if r and r not in out:
            out[r] = b.name
    return out


def limb_bone_names(rig):
    """rig 中属于手臂/手的骨名集合（含 mixamo 手指骨）。"""
    names = set()
    for b in rig.data.bones:
        r = role_of(b.name)
        if r in LIMB_ROLES:
            names.add(b.name)
        elif 'Hand' in b.name and ':' in b.name:      # mixamo 手指骨
            names.add(b.name)
    return names


# ---- Mixamo 标准层级（52 骨；无前缀名 → 父无前缀名）----

def _mixamo_parents():
    # 与 MIA util/dataset_mixamo.py 的 MIXAMO_JOINTS（65 骨，含末端骨）对齐
    p = {'Hips': None, 'Spine': 'Hips', 'Spine1': 'Spine', 'Spine2': 'Spine1',
         'Neck': 'Spine2', 'Head': 'Neck', 'HeadTop_End': 'Head'}
    for s in ('Left', 'Right'):
        p['%sShoulder' % s] = 'Spine2'
        p['%sArm' % s] = '%sShoulder' % s
        p['%sForeArm' % s] = '%sArm' % s
        p['%sHand' % s] = '%sForeArm' % s
        for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
            p['%sHand%s1' % (s, f)] = '%sHand' % s
            for k in (2, 3, 4):
                p['%sHand%s%d' % (s, f, k)] = '%sHand%s%d' % (s, f, k - 1)
        p['%sUpLeg' % s] = 'Hips'
        p['%sLeg' % s] = '%sUpLeg' % s
        p['%sFoot' % s] = '%sLeg' % s
        p['%sToeBase' % s] = '%sFoot' % s
        p['%sToe_End' % s] = '%sToeBase' % s
    return p


MIXAMO_PARENT = _mixamo_parents()


def _strip_prefix(name):
    return name.split(':', 1)[1] if ':' in name else name


def build_mixamo_armature(names, heads, tails, context=None):
    """按 MIA 预测的关节位置建 Mixamo 骨架。

    names: 带前缀骨名列表（与 heads/tails 行序对应）；heads/tails: (K,3)
    Blender 世界坐标。层级按 MIXAMO_PARENT（名字对不上的骨挂到 Hips）。
    返回 rig 对象。
    """
    ctx = context or bpy.context
    old = bpy.data.objects.get(RIG_NAME)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    arm = bpy.data.armatures.new(RIG_NAME)
    rig = bpy.data.objects.new(RIG_NAME, arm)
    ctx.scene.collection.objects.link(rig)
    ctx.view_layer.objects.active = rig
    if ctx.object and ctx.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones
    made = {}
    for i, nm in enumerate(names):
        b = eb.new(nm)
        b.head = Vector(heads[i])
        b.tail = Vector(tails[i])
        if (b.tail - b.head).length < 1e-8:
            b.tail = b.head + Vector((0, 0, 0.01))
        made[_strip_prefix(nm)] = b
    for i, nm in enumerate(names):
        short = _strip_prefix(nm)
        par = MIXAMO_PARENT.get(short)
        if par is None and short != 'Hips':
            par = 'Hips'
        if par and par in made:
            made[short].parent = made[par]
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


# ---- 几何引擎：z 分层统计估计关节（继承 rig_ta.py v1，近直立站姿假设）----

def estimate_landmarks(objs, np):
    """从网格顶点云估计人形关节位置。

    分层统计（沿 z 高度切片，逐区取中位数）——对近直立站姿稳健；
    坐/蹲/大幅动作姿势不适用（那是 MIA 引擎的场景）。
    返回 (J: {landmark: (x,y,z)}, H 身高, cx 中线, zmin, zmax)。
    """
    P = []
    for o in objs:
        P.extend([tuple(o.matrix_world @ v.co) for v in o.data.vertices])
    P = np.asarray(P, dtype=float)
    zmin = float(np.percentile(P[:, 2], 0.2))
    zmax = float(np.percentile(P[:, 2], 99.5))
    H = zmax - zmin
    cx = float(np.median(P[:, 0]))

    def zsl(a, b):
        m = (P[:, 2] >= zmin + H * a) & (P[:, 2] < zmin + H * b)
        return P[m]

    def ymed(sl, fallback):
        # 逐区取 y 中位数：角色很少跨 y=0，写死 y=0 会把关节放到背面外
        return float(np.median(sl[:, 1])) if len(sl) else fallback

    cy = ymed(P, 0.0)

    lo = zsl(0.12, 0.30)
    legL = lo[lo[:, 0] < cx]; legR = lo[lo[:, 0] >= cx]
    legL_x = float(np.median(legL[:, 0])) if len(legL) else cx - 0.09 * H
    legR_x = float(np.median(legR[:, 0])) if len(legR) else cx + 0.09 * H
    leg_y = ymed(lo, cy)

    def side_med(sl, left, fx, fy):
        # 每条腿的关节用它自己 z 带的中位 x/y：contrapposto 站姿两腿角度不同
        pts = sl[sl[:, 0] < cx] if left else sl[sl[:, 0] >= cx]
        if len(pts) > 10:
            return float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        return fx, fy

    th = zsl(0.38, 0.50); kn = zsl(0.23, 0.31); an = zsl(0.03, 0.10)
    thL = side_med(th, True, legL_x, leg_y); thR = side_med(th, False, legR_x, leg_y)
    knL = side_med(kn, True, legL_x, leg_y); knR = side_med(kn, False, legR_x, leg_y)
    anL = side_med(an, True, legL_x, leg_y); anR = side_med(an, False, legR_x, leg_y)

    mid = zsl(0.55, 0.75)
    armL_x = float(np.percentile(mid[:, 0], 2)) if len(mid) else cx - 0.18 * H
    armR_x = float(np.percentile(mid[:, 0], 98)) if len(mid) else cx + 0.18 * H
    torso_y = ymed(mid, cy)
    up = zsl(0.78, 0.90)
    head_y = ymed(up, cy)

    def Z(f):
        return zmin + H * f

    # ---- 手臂：不再假设竖直下垂 ----
    # 手尖 = 上半身该侧离中线最远的一小撮点的质心；肩 = 人体比例半宽 (~0.115H)。
    # 手臂有伸出（手尖离中线 > 0.16H）时用 肩→手尖 直线取肘(50%)/腕(80%)，
    # 伸展/斜垂/平举统一适用；没伸出（贴身下垂）回退 v1 的竖直链。
    band = P[(P[:, 2] > zmin + 0.28 * H) & (P[:, 2] < zmin + 0.98 * H)]

    def arm_side(left):
        sgn = -1.0 if left else 1.0
        sh = np.array([cx + sgn * 0.115 * H, torso_y, Z(0.80)])
        pts_s = band[(band[:, 0] - cx) * sgn > 0] if len(band) else band
        if len(pts_s) > 20:
            d = (pts_s[:, 0] - cx) * sgn
            k = max(int(len(pts_s) * 0.005), 8)
            tip = pts_s[np.argsort(d)[-k:]].mean(0)
            if (tip[0] - cx) * sgn > 0.16 * H:
                v = tip - sh
                return sh, sh + 0.5 * v, sh + 0.8 * v, tip
        ax = cx + sgn * abs((armL_x if left else armR_x) - cx) * 1.0
        sh_v = np.array([cx + sgn * abs((armL_x if left else armR_x) - cx) * 0.82,
                         torso_y, Z(0.80)])
        return (sh_v, np.array([ax, torso_y, Z(0.60)]),
                np.array([ax, torso_y, Z(0.44)]),
                np.array([ax, torso_y, Z(0.37)]))

    shL, elbL, wrL, haL = arm_side(True)
    shR, elbR, wrR, haR = arm_side(False)

    J = {'pelvis': (cx, torso_y, Z(0.50)), 'spine': (cx, torso_y, Z(0.60)),
         'chest': (cx, torso_y, Z(0.72)), 'neck': (cx, head_y, Z(0.83)),
         'head': (cx, head_y, Z(0.88)), 'head_top': (cx, head_y, Z(0.98)),
         'L_thigh': (thL[0], thL[1], Z(0.50)), 'L_knee': (knL[0], knL[1], Z(0.27)),
         'L_ankle': (anL[0], anL[1], Z(0.055)), 'L_toe': (anL[0], anL[1] - 0.06 * H, zmin),
         'R_thigh': (thR[0], thR[1], Z(0.50)), 'R_knee': (knR[0], knR[1], Z(0.27)),
         'R_ankle': (anR[0], anR[1], Z(0.055)), 'R_toe': (anR[0], anR[1] - 0.06 * H, zmin),
         'L_clav': (cx + 0.02 * H, torso_y, Z(0.815)), 'L_sh': tuple(shL),
         'L_elb': tuple(elbL), 'L_wr': tuple(wrL), 'L_hand': tuple(haL),
         'R_clav': (cx - 0.02 * H, torso_y, Z(0.815)), 'R_sh': tuple(shR),
         'R_elb': tuple(elbR), 'R_wr': tuple(wrR), 'R_hand': tuple(haR)}
    return J, H, cx, zmin, zmax


def build_template_armature(J, context=None):
    """按关节字典落一套 19 骨模板骨架，返回 rig 对象。"""
    ctx = context or bpy.context
    old = bpy.data.objects.get(RIG_NAME)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    arm = bpy.data.armatures.new(RIG_NAME)
    rig = bpy.data.objects.new(RIG_NAME, arm)
    ctx.scene.collection.objects.link(rig)
    ctx.view_layer.objects.active = rig
    if ctx.object and ctx.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones
    made = {}
    for name, h, t, par in TEMPLATE_BONES:
        b = eb.new(name)
        b.head = Vector(J[h])
        b.tail = Vector(J[t])
        made[name] = b
    for name, h, t, par in TEMPLATE_BONES:
        if par:
            made[name].parent = made[par]
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig
