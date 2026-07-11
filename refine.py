"""Tpose_change.refine — 原理版精修：全局权重正则化、CS 增量、回正、
弹性松弛、二遍重绑。

第 4/5 样本实测定型的"从原理上"路线：不再逐病灶打补丁，而是
- 权重侧：一个全局最小二乘 min Σ|w-ŵ|² + λΣ边|wi-wj|²（λ=8）取代
  肩部柔化/腋窝平滑/撕裂平滑等全部局部规则；
- 几何侧：烘焙前算 Corrective Smooth（delta mush）增量、烘焙后叠加，
  再用"恢复原始边长"的约束投影（弹性松弛）收残余应变——
  实测应变均值 1.72%→1.36%、>50% 坏边 111→44（CS 单用不如松弛，
  100 迭代过度平滑直接崩坏，1.0/30/LENGTH_WEIGHTED 是验证甜点）；
- 二遍重绑：T-pose 成品喂回 MIA 重出权重。输入在分布内时权重天生
  干净（实测躯干区手臂渗漏 0 顶点、饰带自然归髋），再过一遍正则化
  修掉残余噪声即为动画级权重（应力测试优于一遍权重）。
"""

import json
import os
import shutil
import tempfile

import bpy

from .bones import bones_by_role
from .core import _log


def _eval_world(o, context, np):
    """经 depsgraph 求值后的世界空间顶点坐标 (N,3)；顶点数变化返回 None。"""
    context.view_layer.update()
    dg = context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    if n != len(o.data.vertices):
        ev.to_mesh_clear()
        return None
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    mw = np.array(o.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def apply_world_displacement(o, disp, np):
    """把世界空间位移 (N,3) 加到基础顶点与全部 shape keys 上。

    只动基础顶点会让 shape key 的绝对坐标停留在旧基面——播放表情时
    等于把位移又减回去。"""
    mw = np.array(o.matrix_world, dtype=np.float64)
    ld = disp @ np.linalg.inv(mw[:3, :3]).T
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_set("co", (co.reshape(-1, 3) + ld).astype(np.float32).ravel())
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            kc = np.empty(n * 3, np.float32)
            kb.data.foreach_get("co", kc)
            kb.data.foreach_set("co", (kc.reshape(-1, 3) + ld).astype(np.float32).ravel())
    me.update()


def compute_cs_deltas(meshes, context, np, factor=1.0, iterations=30, log=None):
    """烘焙前计算每个网格的 Corrective Smooth 增量（世界空间）。

    直接把 CS 修改器留在栈里烘焙不行：bake 只应用 armature，之后
    ORCO 静置面变了，CS 增量归零。所以在 live 状态下求 增量 =
    eval(armature+CS) - eval(armature)，烘焙后手动叠加。
    返回 {对象名: (N,3)}；增量为零的网格不入表。"""
    log = log or _log
    out = {}
    for o in meshes:
        if not any(m.type == 'ARMATURE' for m in o.modifiers):
            continue
        for m in list(o.modifiers):
            if m.type == 'CORRECTIVE_SMOOTH':
                o.modifiers.remove(m)
        pa = _eval_world(o, context, np)
        if pa is None:
            log("  %s: 求值顶点数变化（有改拓扑修改器？），跳过 CS 增量" % o.name)
            continue
        cs = o.modifiers.new("TP_CS", 'CORRECTIVE_SMOOTH')
        cs.rest_source = 'ORCO'
        cs.factor = factor
        cs.iterations = iterations
        cs.smooth_type = 'LENGTH_WEIGHTED'
        pc = _eval_world(o, context, np)
        o.modifiers.remove(cs)
        if pc is None:
            continue
        d = pc - pa
        dmax = float(np.linalg.norm(d, axis=1).max())
        log("  %s: CS 增量 均值 %.2fmm 最大 %.2fmm"
            % (o.name, float(np.linalg.norm(d, axis=1).mean()) * 1000, dmax * 1000))
        if dmax > 1e-4:
            out[o.name] = d
    return out


def upright(rig, meshes, context, np, min_deg=1.0, log=None):
    """烘焙后回正：绕踝中点 X 轴把"颈在踝正上方"转出来（前后倾）。

    θ=atan2(neck.dy, neck.dz)，旋转角就是 θ 本身——取负会把倾角翻倍
    （第五样本 -12.9°→-25.8° 的教训）。返回矫正角度（度）。"""
    import math
    from mathutils import Matrix, Vector
    log = log or _log
    roles = bones_by_role(rig)
    if 'neck' not in roles:
        return 0.0
    feet = [roles[r] for r in ('L_foot', 'R_foot') if r in roles]
    if not feet:
        return 0.0
    mwr = rig.matrix_world
    neck = mwr @ rig.data.bones[roles['neck']].head_local
    ankle = sum((mwr @ rig.data.bones[nm].head_local for nm in feet),
                Vector()) / len(feet)
    theta = math.atan2(neck.y - ankle.y, neck.z - ankle.z)
    if abs(theta) < math.radians(min_deg):
        return 0.0
    piv = Vector((0.0, ankle.y, 0.0))
    M = (Matrix.Translation(piv) @ Matrix.Rotation(theta, 4, 'X')
         @ Matrix.Translation(-piv))
    for o in meshes:
        o.data.transform(o.matrix_world.inverted() @ M @ o.matrix_world,
                         shape_keys=True)
        o.data.update()
    context.view_layer.objects.active = rig
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    MA = rig.matrix_world.inverted() @ M @ rig.matrix_world
    for eb in rig.data.edit_bones:
        eb.matrix = MA @ eb.matrix
    bpy.ops.object.mode_set(mode='OBJECT')
    log("回正 %.1f°（绕踝中点 X 轴）" % math.degrees(theta))
    return math.degrees(theta)


def elastic_relax(meshes, context, np, log=None, sweeps=30, rounds=3,
                  strain_lo=0.06, strain_hi=0.26, step_cap=0.003, total_cap=0.04):
    """弹性松弛：约束投影恢复原始边长，只动畸变区，权重不碰。

    源网格按 "X.tp"→"X" 命名找（duplicate_to_work 的复制保持顶点序，
    边长又旋转不变，原件即静置基准）。护栏：忽略 L0<1mm 退化边
    （未焊接重合点会假报 11475% 应变）、步长/总位移限幅。
    多轮：每轮重算畸变区并重新锚定总位移限幅（实测第 2/3 轮把均值
    1.47%→1.30%、坏边 125→46，位移逐轮衰减是收敛不是漂移）；
    均值相对改善 <3% 或整轮位移 <2mm 提前停。"""
    log = log or _log
    for o in meshes:
        src = (bpy.data.objects.get(o.name[:-3])
               if o.name.endswith(".tp") else None)
        me1 = o.data
        n = len(me1.vertices)
        if src is None or src.type != 'MESH' or len(src.data.vertices) != n:
            log("  %s: 无同顶点数源网格，跳过弹性松弛" % o.name)
            continue
        ne = len(me1.edges)
        if not ne:
            continue
        co0 = np.empty(n * 3, np.float32)
        src.data.vertices.foreach_get("co", co0)
        mw0 = np.array(src.matrix_world, dtype=np.float64)
        p0 = co0.reshape(-1, 3) @ mw0[:3, :3].T + mw0[:3, 3]
        co1 = np.empty(n * 3, np.float32)
        me1.vertices.foreach_get("co", co1)
        mw1 = np.array(o.matrix_world, dtype=np.float64)
        p = (co1.reshape(-1, 3) @ mw1[:3, :3].T + mw1[:3, 3]).astype(np.float64)
        p_orig = p.copy()
        ed = np.empty(ne * 2, np.int32)
        me1.edges.foreach_get("vertices", ed)
        ed = ed.reshape(-1, 2)
        a = ed[:, 0].astype(np.int64)
        b = ed[:, 1].astype(np.int64)
        l0 = np.linalg.norm(p0[a] - p0[b], axis=1) + 1e-12
        valid = l0 > 0.001
        deg = np.bincount(np.concatenate([a, b]), minlength=n).astype(np.float64)
        deg[deg < 1] = 1

        def strain(pc):
            st = np.abs(np.linalg.norm(pc[a] - pc[b], axis=1) - l0) / l0
            st[~valid] = 0.0
            return st

        for rd in range(rounds):
            st = strain(p)
            sv = st[valid]
            mean0 = float(sv.mean())
            if rd == 0:
                log("  %s 弛前: 应变均值 %.4f 最大 %.2f >50%%边 %d"
                    % (o.name, mean0, float(sv.max()), int((sv > 0.5).sum())))
            dv = np.zeros(n)
            np.maximum.at(dv, a, st)
            np.maximum.at(dv, b, st)
            t = np.clip((dv - strain_lo) / (strain_hi - strain_lo), 0.0, 1.0)
            mob = t * t * (3 - 2 * t)
            mob2 = mob.copy()                   # 1 环膨胀：畸变区边缘也可动
            np.maximum.at(mob2, a, 0.6 * mob[b])
            np.maximum.at(mob2, b, 0.6 * mob[a])
            mob = mob2
            if not (mob > 0.01).any():
                if rd == 0:
                    log("  %s: 无畸变区，跳过" % o.name)
                break
            p_start = p.copy()                  # 每轮重新锚定总位移限幅
            for _ in range(sweeps):
                e = p[b] - p[a]
                length = np.linalg.norm(e, axis=1) + 1e-12
                diff = length - l0
                diff[~valid] = 0.0
                c = (0.5 * diff)[:, None] * (e / length[:, None])
                acc = np.zeros_like(p)
                np.add.at(acc, a, c)
                np.add.at(acc, b, -c)
                step = 0.8 * (acc / deg[:, None]) * mob[:, None]
                sn = np.linalg.norm(step, axis=1)
                big = sn > step_cap
                if big.any():
                    step[big] *= (step_cap / sn[big])[:, None]
                p += step
                d = p - p_start
                dn = np.linalg.norm(d, axis=1)
                over = dn > total_cap
                if over.any():
                    p[over] = p_start[over] + d[over] * (total_cap / dn[over])[:, None]
            st = strain(p)
            sv = st[valid]
            mean1 = float(sv.mean())
            disp = float(np.linalg.norm(p - p_start, axis=1).max())
            log("  %s 第%d轮弛后: 应变均值 %.4f 最大 %.2f >50%%边 %d, 位移 %.1fmm"
                % (o.name, rd + 1, mean1, float(sv.max()),
                   int((sv > 0.5).sum()), disp * 1000))
            if disp < 0.002 or (mean0 - mean1) < 0.03 * max(mean0, 1e-9):
                break
        d_total = p - p_orig
        if float(np.abs(d_total).max()) > 1e-9:
            apply_world_displacement(o, d_total, np)


def reground(rig, meshes, context, np, log=None):
    """全体网格世界最低点贴 z=0（网格挂在 rig 下，动 rig 即整体动）。"""
    log = log or _log
    zmin = None
    for o in meshes:
        n = len(o.data.vertices)
        if not n:
            continue
        co = np.empty(n * 3, np.float32)
        o.data.vertices.foreach_get("co", co)
        mw = np.array(o.matrix_world, dtype=np.float64)
        z = float((co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])[:, 2].min())
        zmin = z if zmin is None else min(zmin, z)
    if zmin is not None and abs(zmin) > 1e-6:
        rig.location.z -= zmin
        context.view_layer.update()
        log("落地: 整体下移 %.4f" % zmin)


def _read_weight_matrix(o, np):
    """(W (N,G) 全组权重矩阵, vgs 列表)。"""
    vgs = list(o.vertex_groups)
    n = len(o.data.vertices)
    W = np.zeros((n, len(vgs)), np.float32)
    for v in o.data.vertices:
        for ge in v.groups:
            W[v.index, ge.group] = ge.weight
    return W, vgs


def _write_col_diff(o, vgs, cols, B, B0, np):
    """把骨骼列子矩阵 B 与 B0 的差异写回顶点组（0.001 分桶批量）。"""
    from collections import defaultdict
    diff = np.abs(B - B0).max(1) > 1e-4
    idxs = np.nonzero(diff)[0]
    if not len(idxs):
        return 0
    removes = defaultdict(list)
    buckets = defaultdict(list)
    for i in idxs:
        i = int(i)
        for k in range(B.shape[1]):
            nv = float(B[i, k])
            if abs(nv - float(B0[i, k])) < 1e-4:
                continue
            if nv < 1e-4:
                removes[k].append(i)
            else:
                buckets[(k, round(nv, 3))].append(i)
    for k, ii in removes.items():
        vgs[cols[k]].remove(ii)
    for (k, wq), ii in buckets.items():
        vgs[cols[k]].add(ii, wq, 'REPLACE')
    return int(len(idxs))


def regularize_weights(rig, meshes, np, lam=8.0, iters=80, log=None):
    """全局权重正则化：min Σ|w-ŵ|² + λΣ边|wi-wj|²，阻尼 Jacobi 迭代解。

    逐顶点神经权重的高频噪声（腋窝瓦楞、肩部折痕的根因）被边图平滑项
    吃掉，而数据项保住整体分布——取代所有局部平滑补丁。只用网格边图，
    不用 KD 空间邻近（合并网格上会把贴髋的手和髋皮肤耦合）。
    返回重写顶点数。"""
    log = log or _log
    bone_names = {b.name for b in rig.data.bones}
    total = 0
    for o in meshes:
        me = o.data
        n = len(me.vertices)
        ne = len(me.edges)
        if not n or not ne:
            continue
        W, vgs = _read_weight_matrix(o, np)
        cols = [i for i, g in enumerate(vgs) if g.name in bone_names]
        if not cols:
            continue
        B = W[:, cols].copy()
        s = B.sum(1, keepdims=True)
        s[s < 1e-9] = 1.0
        B /= s
        B0 = B.copy()
        ed = np.empty(ne * 2, np.int32)
        me.edges.foreach_get("vertices", ed)
        ed = ed.reshape(-1, 2)
        und = np.concatenate([ed, ed[:, ::-1]])
        und = und[np.argsort(und[:, 0], kind='stable')]
        counts = np.bincount(und[:, 0], minlength=n)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        starts = np.minimum(starts, max(len(und) - 1, 0))   # 尾部孤立点越界护栏
        okc = counts > 0
        target = B.copy()
        for it in range(iters):
            S = np.add.reduceat(B[und[:, 1]], starts, axis=0)
            mean_n = B.copy()
            mean_n[okc] = S[okc] / counts[okc, None]
            B = (target + lam * mean_n) / (1.0 + lam)
            if it % 10 == 9:
                B = np.clip(B, 0.0, None)
        B = np.clip(B, 0.0, None)
        s = B.sum(1, keepdims=True)
        s[s < 1e-9] = 1.0
        B /= s
        nw = _write_col_diff(o, vgs, cols, B, B0, np)
        total += nw
        log("  %s: w_solve λ=%g %d 迭代, 重写 %d 顶点" % (o.name, lam, iters, nw))
    return total


def limit_influences(rig, meshes, np, k=4, log=None):
    """每顶点只留 top-k 骨骼影响并重归一（MMD/游戏格式导出前用）。"""
    log = log or _log
    bone_names = {b.name for b in rig.data.bones}
    total = 0
    for o in meshes:
        W, vgs = _read_weight_matrix(o, np)
        cols = [i for i, g in enumerate(vgs) if g.name in bone_names]
        if len(cols) <= k:
            continue
        B = W[:, cols].copy()
        B0 = B.copy()
        part = np.argpartition(B, -k, axis=1)[:, :-k]
        np.put_along_axis(B, part, 0.0, axis=1)
        s = B.sum(1, keepdims=True)
        s[s <= 0] = 1.0
        B /= s
        nw = _write_col_diff(o, vgs, cols, B, B0, np)
        total += nw
        log("  %s: 限 %d 影响, 重写 %d 顶点" % (o.name, k, nw))
    return total


def rebind_weights(context, rig, meshes, prefs, opts, np, lam=8.0, log=None):
    """二遍重绑：把烘焙好的 T-pose 成品再喂 MIA 一次，只取权重原地替换。

    骨架/网格/姿势全不动——第二遍的关节预测被丢弃（一遍骨架+二遍权重
    的组合经应力测试验证）。T-pose 输入在 MIA 分布内，权重干净得多；
    再过一遍全局正则化修掉残余噪声。要求 rig 无姿势偏移（先烘焙）。"""
    from .engine_mia import (_gltf_to_blender_pts, _match_weights,
                             _write_vertex_groups, export_glb, run_runner)
    log = log or _log
    for pb in rig.pose.bones:
        m = np.abs(np.array(pb.matrix_basis) - np.eye(4)).max()
        if m > 1e-3:
            raise RuntimeError("rig 仍有姿势偏移（%s）——先烘焙 rest pose 再重绑"
                               % pb.name)
    job = tempfile.mkdtemp(prefix="tpose_rebind_")
    glb = os.path.join(job, "input.glb")
    npz = os.path.join(job, "predict.npz")
    export_glb(meshes, glb, context)
    ok, msg = run_runner(prefs, glb, npz, opts, log)
    if not ok:
        raise RuntimeError(msg)
    data = np.load(npz)
    meta = json.load(open(npz + ".json", encoding="utf-8"))
    names = [str(n) for n in meta["bone_names"]]
    log("二遍预测: %d 骨 %d 顶点 (err_verts %.4f)"
        % (meta["n_bones"], meta["n_verts"], meta["err_verts"]))
    if meta["err_verts"] > 0.01:
        raise RuntimeError("MIA 空间反变换自检未过（err_verts=%.4f），权重未动"
                           % meta["err_verts"])
    missing = [nm for nm in names if nm not in rig.data.bones]
    if missing:
        raise RuntimeError("骨名不匹配（rig 缺 %s 等 %d 根），权重未动"
                           % (missing[0], len(missing)))
    ref_verts = _gltf_to_blender_pts(data["verts"].astype(np.float64), np)
    matched = []
    t_miss = 0
    t_verts = 0
    for o in meshes:
        # GLB 导出的是世界坐标，而匹配读的是网格本地坐标——工作网格挂在
        # rig 下、落地后带 z 偏移，必须把参考点变换回该网格的本地空间
        # （恒等变换下 ×1+0 位级不变，精确匹配不受影响）
        mwi = np.array(o.matrix_world.inverted(), dtype=np.float64)
        ref_local = ref_verts @ mwi[:3, :3].T + mwi[:3, 3]
        W, miss = _match_weights(o, ref_local, data["bw"], np, log)
        matched.append((o, W))
        t_miss += miss
        t_verts += len(o.data.vertices)
    if t_verts and t_miss / t_verts > 0.5:
        raise RuntimeError("权重移植精确匹配率过低（%d/%d 兜底），权重未动"
                           % (t_miss, t_verts))
    for o, W in matched:
        _write_vertex_groups(o, rig, names, W, np)
    log("二遍权重已替换 (%d 网格, 兜底 %d/%d)" % (len(meshes), t_miss, t_verts))
    regularize_weights(rig, meshes, np, lam=lam, log=log)
    shutil.rmtree(job, ignore_errors=True)
