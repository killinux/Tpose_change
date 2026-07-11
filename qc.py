"""Tpose_change.qc — T-pose 结果质检打分。

三个互补指标（都不需要外部依赖）：
1. 手臂几何：上臂/前臂与水平面的夹角、肘部共线度（骨架层面"摆没摆平"）；
2. 左右对称性：镜像采样点的最近邻距离（网格层面"两边像不像"——
   任意姿势输入若归一化失败，最先体现为不对称）；
3. 拉伸面比率：posed/rest 边长比超阈值的边占比（蒙皮层面"有没有把肉拉破"，
   与 fixes.fix_smears 同源指标）。
质检是"建议"性质：不达标 → UI 提示换姿势帧 / 走人工辅助，不阻断流程。
"""

import math

import bpy

from .bones import bones_by_role

# 阈值（经验值，可在 UI 调）
ARM_HORIZ_TOL_DEG = 12.0      # 上臂偏离水平超过此角 → 警告
ELBOW_BEND_TOL_DEG = 15.0     # 肘部残余弯曲超过此角 → 警告
SYM_TOL = 0.03                # 对称误差 / 身高 超过此比 → 警告
STRETCH_RATIO = 2.5           # 计为"拉破"的边长比
STRETCH_TOL = 0.005           # 拉破边占比阈值


def _dir(pb):
    d = pb.tail - pb.head
    return d.normalized() if d.length > 1e-9 else None


def check_arms(rig):
    """返回 {side: {'horiz_dev': deg, 'elbow_bend': deg}}（骨架姿势层面）。"""
    roles = bones_by_role(rig)
    out = {}
    for side in ('L', 'R'):
        arm = rig.pose.bones.get(roles.get('%s_arm' % side, ""))
        fore = rig.pose.bones.get(roles.get('%s_forearm' % side, ""))
        if not (arm and fore):
            continue
        da, df = _dir(arm), _dir(fore)
        if da is None or df is None:
            continue
        horiz_dev = abs(math.degrees(math.asin(max(-1.0, min(1.0, da.z)))))
        elbow_bend = math.degrees(da.angle(df))
        out[side] = {'horiz_dev': horiz_dev, 'elbow_bend': elbow_bend}
    return out


def _posed_points(meshes, context, np, max_total=60000):
    """所有网格 depsgraph 求值后的世界空间顶点（均匀抽样到 max_total）。"""
    context.view_layer.update()
    dg = context.evaluated_depsgraph_get()
    chunks = []
    for o in meshes:
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        n = len(me.vertices)
        if n == 0:
            eo.to_mesh_clear()
            continue
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        eo.to_mesh_clear()
        co = co.reshape(-1, 3)
        mw = np.asarray(o.matrix_world, dtype=np.float32)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        chunks.append(co)
    if not chunks:
        return np.zeros((0, 3), np.float32)
    P = np.concatenate(chunks, 0)
    if len(P) > max_total:
        idx = np.linspace(0, len(P) - 1, max_total).astype(np.int64)
        P = P[idx]
    return P


def check_symmetry(meshes, context, np, n_sample=2000):
    """左右镜像最近邻误差（/身高）。返回 (score, H)。"""
    P = _posed_points(meshes, context, np)
    if len(P) < 100:
        return None, 0.0
    H = float(P[:, 2].max() - P[:, 2].min())
    if H <= 0:
        return None, 0.0
    cx = float(np.median(P[:, 0]))
    left = P[P[:, 0] < cx]
    right = P[P[:, 0] >= cx].copy()
    if len(left) < 50 or len(right) < 50:
        return None, H
    right[:, 0] = 2.0 * cx - right[:, 0]      # 镜像到左侧

    def sub(A):
        if len(A) <= n_sample:
            return A
        idx = np.linspace(0, len(A) - 1, n_sample).astype(np.int64)
        return A[idx]

    a, b = sub(left), sub(right)
    # 分块暴力最近邻（无 scipy 依赖）
    d_min = np.full(len(a), np.inf, np.float32)
    step = 512
    for i in range(0, len(b), step):
        d = np.linalg.norm(a[:, None, :] - b[None, i:i + step, :], axis=2)
        d_min = np.minimum(d_min, d.min(1))
    return float(np.median(d_min)) / H, H


def check_stretch(meshes, context, np, ratio=STRETCH_RATIO):
    """posed/rest 边长比超阈值的边占比（全网格合计）。"""
    context.view_layer.update()
    dg = context.evaluated_depsgraph_get()
    n_bad = 0
    n_all = 0
    for o in meshes:
        me = o.data
        ne = len(me.edges)
        if not ne:
            continue
        n = len(me.vertices)
        rest = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", rest)
        rest = rest.reshape(-1, 3)
        eo = o.evaluated_get(dg)
        pm = eo.to_mesh()
        if len(pm.vertices) != n:
            eo.to_mesh_clear()
            continue
        posed = np.empty(n * 3, np.float32)
        pm.vertices.foreach_get("co", posed)
        eo.to_mesh_clear()
        posed = posed.reshape(-1, 3)
        ev = np.empty(ne * 2, np.int32)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        r0 = np.linalg.norm(rest[ev[:, 0]] - rest[ev[:, 1]], axis=1) + 1e-9
        r1 = np.linalg.norm(posed[ev[:, 0]] - posed[ev[:, 1]], axis=1)
        n_bad += int(((r1 / r0) > ratio).sum())
        n_all += ne
    return (n_bad / n_all) if n_all else 0.0


def check_strain_vs_source(meshes, context, np):
    """对源网格（"X.tp"→"X"）的边应变：求值后边长 vs 源边长。

    烘焙后 rest 已经变成 T-pose，posed/rest 比对（check_stretch）恒为 0
    ——只有源边长是不变基准，烘焙前后通用。忽略 <1mm 退化边（未焊接
    重合点假报）。返回 (均值, 最大, >50% 边数, 总边数) 或 None（无源）。"""
    context.view_layer.update()
    dg = context.evaluated_depsgraph_get()
    s_sum = 0.0
    s_cnt = 0
    s_max = 0.0
    n_bad = 0
    n_all = 0
    for o in meshes:
        src = (bpy.data.objects.get(o.name[:-3])
               if o.name.endswith(".tp") else None)
        n = len(o.data.vertices)
        if (src is None or src.type != 'MESH'
                or len(src.data.vertices) != n or not len(o.data.edges)):
            continue
        co0 = np.empty(n * 3, np.float32)
        src.data.vertices.foreach_get("co", co0)
        mw0 = np.asarray(src.matrix_world, dtype=np.float64)
        p0 = co0.reshape(-1, 3) @ mw0[:3, :3].T + mw0[:3, 3]
        eo = o.evaluated_get(dg)
        pm = eo.to_mesh()
        if len(pm.vertices) != n:
            eo.to_mesh_clear()
            continue
        co1 = np.empty(n * 3, np.float32)
        pm.vertices.foreach_get("co", co1)
        eo.to_mesh_clear()
        mw1 = np.asarray(o.matrix_world, dtype=np.float64)
        p1 = co1.reshape(-1, 3) @ mw1[:3, :3].T + mw1[:3, 3]
        ne = len(o.data.edges)
        ev = np.empty(ne * 2, np.int32)
        o.data.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        l0 = np.linalg.norm(p0[ev[:, 0]] - p0[ev[:, 1]], axis=1) + 1e-12
        valid = l0 > 0.001
        if not valid.any():
            continue
        st = np.abs(np.linalg.norm(p1[ev[:, 0]] - p1[ev[:, 1]], axis=1) - l0) / l0
        sv = st[valid]
        s_sum += float(sv.sum())
        s_cnt += int(valid.sum())
        s_max = max(s_max, float(sv.max()))
        n_bad += int((sv > 0.5).sum())
        n_all += int(valid.sum())
    if not s_cnt:
        return None
    return s_sum / s_cnt, s_max, n_bad, n_all


def qc_report(rig, meshes, context=None):
    """综合质检。返回 (ok: bool, lines: [str])。"""
    import numpy as np
    ctx = context or bpy.context
    lines = []
    ok = True

    arms = check_arms(rig) if rig else {}
    for side, m in arms.items():
        bad_h = m['horiz_dev'] > ARM_HORIZ_TOL_DEG
        bad_e = m['elbow_bend'] > ELBOW_BEND_TOL_DEG
        ok = ok and not (bad_h or bad_e)
        lines.append("%s臂: 水平偏差 %.1f°%s, 肘残余弯曲 %.1f°%s"
                     % ("左" if side == 'L' else "右",
                        m['horiz_dev'], " ⚠" if bad_h else "",
                        m['elbow_bend'], " ⚠" if bad_e else ""))
    if not arms:
        lines.append("骨架手臂检查: 无可识别手臂骨（跳过）")

    sym, H = check_symmetry(meshes, ctx, np)
    if sym is not None:
        bad = sym > SYM_TOL
        ok = ok and not bad
        lines.append("左右对称误差: %.1f%% 身高%s" % (sym * 100.0, " ⚠" if bad else ""))

    stretch = check_stretch(meshes, ctx, np)
    bad = stretch > STRETCH_TOL
    ok = ok and not bad
    lines.append("拉伸破面边占比: %.2f%%%s" % (stretch * 100.0, " ⚠" if bad else ""))

    ss = check_strain_vs_source(meshes, ctx, np)
    if ss is not None:
        s_mean, s_max, n_bad, n_all = ss
        bad = s_mean > 0.05 or (n_all and n_bad / n_all > 0.01)
        ok = ok and not bad
        lines.append("对源边应变: 均值 %.2f%% 最大 %.2f, >50%%边 %d%s"
                     % (s_mean * 100.0, s_max, n_bad, " ⚠" if bad else ""))

    lines.append("质检结论: %s" % ("通过" if ok else "不达标 → 建议换姿势帧或用人工辅助工具修正"))
    return ok, lines
