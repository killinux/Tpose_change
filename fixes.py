"""Tpose_change.fixes — 人工辅助修正（自动化处理不了的接触/粘连留给人）。

移植自 nr_assemble/rig_ta.py 三件套，经 roles 泛化到 Mixamo 骨架：
- assign_selection：编辑模式框选问题区 → 强制归给某条骨链（或"去手臂化"）；
- fix_smears：拉伸远超静置边长的面 = 接触粘连拉出的"膜"，自动从手臂骨剥离；
- smooth_weights：全权重平滑，缝合修正后的硬边界。
"""

import bpy

from .bones import bones_by_role, limb_bone_names
from .skin import seg_dists

CHAIN_ITEMS = [
    ('L_ARM', "左臂", "锁骨+上臂+前臂+手"),
    ('R_ARM', "右臂", "锁骨+上臂+前臂+手"),
    ('L_LEG', "左腿", "大腿+小腿+脚"),
    ('R_LEG', "右腿", "大腿+小腿+脚"),
    ('HEAD', "头/颈", "颈+头"),
    ('TORSO', "躯干", "骨盆+脊柱+胸"),
    ('UNARM', "非手臂（布料）", "从手臂骨剥离，归给最近的非手臂骨"),
]

_CHAIN_ROLES = {
    'L_ARM': ['L_clavicle', 'L_arm', 'L_forearm', 'L_hand'],
    'R_ARM': ['R_clavicle', 'R_arm', 'R_forearm', 'R_hand'],
    'L_LEG': ['L_thigh', 'L_shin', 'L_foot'],
    'R_LEG': ['R_thigh', 'R_shin', 'R_foot'],
    'HEAD': ['neck', 'head'],
    'TORSO': ['pelvis', 'spine', 'chest'],
}


def _chain_bone_names(rig, target):
    """目标链 → rig 中实际骨名列表。"""
    roles = bones_by_role(rig)
    if target == 'UNARM':
        limb = limb_bone_names(rig)
        return [b.name for b in rig.data.bones if b.name not in limb]
    return [roles[r] for r in _CHAIN_ROLES[target] if r in roles]


def assign_selection(ob, rig, sel, target, np):
    """把顶点 sel 强制归给目标骨链：先从所有骨组清除，再在链内按
    最近 2 骨混合。返回 {骨名: 顶点数}。"""
    from collections import defaultdict
    names = _chain_bone_names(rig, target)
    if not names:
        return {}
    segs = [(np.asarray(rig.data.bones[nm].head_local, dtype=float),
             np.asarray(rig.data.bones[nm].tail_local, dtype=float)) for nm in names]
    co = np.asarray([tuple(ob.data.vertices[i].co) for i in sel], dtype=float)
    D = seg_dists(co, segs, np)
    order = np.argsort(D, axis=1)
    b0 = order[:, 0]
    b1 = order[:, 1] if D.shape[1] > 1 else order[:, 0]
    r = np.arange(len(sel))
    d0 = D[r, b0]; d1 = D[r, b1]
    w0 = 1.0 / (d0 + 0.01)
    w1 = np.where((d1 < 1.5 * d0) & (b1 != b0), 1.0 / (d1 + 0.01), 0.0)
    s = w0 + w1
    w0 = w0 / s; w1 = w1 / s
    vgs = {g.name: g for g in ob.vertex_groups}
    bset = {b.name for b in rig.data.bones}
    for nm, g in vgs.items():
        if nm in bset:
            g.remove(sel)
    buckets = defaultdict(list)
    for k in range(len(sel)):
        buckets[(int(b0[k]), round(float(w0[k]), 2))].append(sel[k])
        if w1[k] > 0:
            buckets[(int(b1[k]), round(float(w1[k]), 2))].append(sel[k])
    counts = defaultdict(int)
    for (bi, wq), idxs in buckets.items():
        if wq > 0:
            nm = names[bi]
            if nm not in vgs:
                vgs[nm] = ob.vertex_groups.new(name=nm)
            vgs[nm].add(idxs, wq, 'REPLACE')
            counts[nm] += len(idxs)
    return dict(counts)


def fix_smears(rig, meshes, context, np, ratio=2.5, log=None):
    """剥离"接触粘连膜"：拉伸超 ratio 的边上、仍带手臂权重的顶点，
    改归最近的非手臂骨；循环到收敛（≤6 轮）。返回处理顶点总数。"""
    log = log or (lambda m: None)
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    limb = limb_bone_names(rig)
    grand = 0
    for it in range(6):
        deps = context.evaluated_depsgraph_get()
        total = 0
        for o in meshes:
            gi = {g.index for g in o.vertex_groups if g.name in limb}
            if not gi:
                continue
            me = o.data
            n = len(me.vertices)
            ne = len(me.edges)
            if not ne:
                continue
            rest = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", rest)
            rest = rest.reshape(-1, 3)
            oe = o.evaluated_get(deps)
            pm = oe.to_mesh()
            if len(pm.vertices) != n:
                oe.to_mesh_clear()
                continue
            posed = np.empty(n * 3, np.float32)
            pm.vertices.foreach_get("co", posed)
            oe.to_mesh_clear()
            posed = posed.reshape(-1, 3)
            ev = np.empty(ne * 2, np.int32)
            me.edges.foreach_get("vertices", ev)
            ev = ev.reshape(-1, 2)
            r0 = np.linalg.norm(rest[ev[:, 0]] - rest[ev[:, 1]], axis=1) + 1e-9
            r1 = np.linalg.norm(posed[ev[:, 0]] - posed[ev[:, 1]], axis=1)
            bad = ev[(r1 / r0) > ratio]
            if not len(bad):
                continue
            aw = np.zeros(n)
            for v in me.vertices:
                for ge in v.groups:
                    if ge.group in gi:
                        aw[v.index] += ge.weight
            mask = np.zeros(n, bool)
            mask[bad.reshape(-1)] = True
            mask &= aw > 0.02
            sel = np.nonzero(mask)[0].tolist()
            if not sel:
                continue
            assign_selection(o, rig, sel, 'UNARM', np)
            total += len(sel)
            log("  pass %d: %s 剥离 %d 粘连顶点" % (it + 1, o.name, len(sel)))
        grand += total
        if total < 40:
            break
    return grand


def smooth_groups(meshes, group_names, context, factor=0.5, repeat=4, expand=0.1):
    """对指定顶点组做定向平滑（肩部柔化用）。

    旋转烘焙前先把"要转的骨"与邻骨的权重过渡带摊宽，肩臂交界的剪切
    就不会集中成折痕——Convert_to_MMD5 align.py _smooth_group_weights
    的同一经验，这里做成蒙皮后的自动步骤。返回处理的 (网格,组) 数。"""
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    n = 0
    for o in meshes:
        idx = {g.name: g.index for g in o.vertex_groups}
        todo = [nm for nm in group_names if nm in idx]
        if not todo:
            continue
        bpy.ops.object.select_all(action='DESELECT')
        o.select_set(True)
        context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        try:
            for nm in todo:
                o.vertex_groups.active_index = idx[nm]
                bpy.ops.object.vertex_group_smooth(
                    group_select_mode='ACTIVE', factor=factor,
                    repeat=repeat, expand=expand)
                n += 1
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
    return n


def smooth_weights(meshes, context, factor=0.5, repeat=3):
    """全部骨权重平滑（vertex_group_smooth），返回处理网格数。"""
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    n = 0
    for o in meshes:
        if not o.vertex_groups:
            continue
        bpy.ops.object.select_all(action='DESELECT')
        o.select_set(True)
        context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        try:
            bpy.ops.object.vertex_group_smooth(
                group_select_mode='ALL', factor=factor, repeat=repeat, expand=0.0)
            n += 1
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
    return n
