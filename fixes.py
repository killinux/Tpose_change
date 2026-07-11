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


def debleed_torso(rig, meshes, context, np, radius_scale=1.0, log=None):
    """躯干净化（图连通版）：剥掉"够不着真手臂"的手臂权重泄漏。

    针对"手贴身姿势（叉腰/手按髋）导致神经权重把髋部的肉分给手骨"的
    经典泄漏。判据是**网格连通性**——手的肉沿手臂图路径连到肩、髋的肉
    连到躯干，而接触只是穿插并不焊接顶点：
      1. 种子 = 确定是手臂的顶点（臂权重>0.6 且离躯干轴 > 0.14×身高）；
      2. 在"带臂权重"的顶点子图上从种子做 BFS；
      3. 可达 = 真手臂（保留）；不可达且在躯干圆柱内 = 泄漏（剥给最近
         非手臂骨）。
    位置版/拉伸版判据都会误伤真手（实测教训：叉腰的手在静置时就在
    躯干圆柱里）。返回处理顶点总数。"""
    from .skin import seg_dists
    log = log or (lambda m: None)
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    roles = bones_by_role(rig)
    if 'pelvis' not in roles:
        return 0
    pel = np.asarray(rig.data.bones[roles['pelvis']].head_local, dtype=float)
    top_role = roles.get('neck') or roles.get('chest') or roles['pelvis']
    top = np.asarray(rig.data.bones[top_role].head_local, dtype=float)
    H = float(rig.dimensions.z) or float(np.linalg.norm(top - pel)) * 3.0
    R = 0.14 * H * radius_scale
    neck_z = float(top[2])
    seg = [(pel, top)]
    limb = limb_bone_names(rig)
    total = 0
    for o in meshes:
        gi = {g.index for g in o.vertex_groups if g.name in limb}
        if not gi:
            continue
        me = o.data
        n = len(me.vertices)
        ne = len(me.edges)
        if not n or not ne:
            continue
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(float)
        d_axis = seg_dists(co, seg, np)[:, 0]
        aw = np.zeros(n)
        for v in me.vertices:
            for ge in v.groups:
                if ge.group in gi:
                    aw[v.index] += ge.weight
        domain = aw > 0.02                       # 带臂权重的子图
        # 种子=确定是手臂：离躯干轴够远，或高过颈根（举手/托腮的前臂
        # 整条都在躯干圆柱内，只有"颈上高位"能把它认出来）
        seeds = (aw > 0.6) & ((d_axis > R) | (co[:, 2] > neck_z + 0.02))
        suspect = domain & (d_axis < R)          # 圆柱内的可疑区
        if not suspect.any():
            continue
        if not seeds.any():
            continue                             # 没有安全种子，不动
        ev = np.empty(ne * 2, np.int32)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        # 只保留两端都在 domain 里的边，做多源 BFS
        em = domain[ev[:, 0]] & domain[ev[:, 1]]
        e0, e1 = ev[em, 0], ev[em, 1]
        reach = seeds.copy()
        for _ in range(600):                     # 上限护栏（臂长的图跳数）
            m0 = reach[e0] & ~reach[e1]
            m1 = reach[e1] & ~reach[e0]
            if not (m0.any() or m1.any()):
                break
            reach[e1[m0]] = True
            reach[e0[m1]] = True

        # 无种子的独立岛（手/手镯常被拆成单独岛，整岛都在圆柱内够不着种子）：
        # 按整岛臂权重占比裁决——纯臂权重岛是手臂附件（保留），
        # 臂权重只占小头的混合岛才是泄漏补丁（剥）。
        strip = suspect & ~reach
        if strip.any():
            cand = np.nonzero(strip)[0]
            # 岛屿标记：在全边图上从 strip 顶点扩散出各自的岛
            island = np.full(n, -1, np.int64)
            nid = 0
            cand_set = strip.copy()
            for s in cand:
                if island[s] >= 0:
                    continue
                fr = np.zeros(n, bool)
                fr[s] = True
                seen = fr.copy()
                island[s] = nid
                for _ in range(2000):
                    m0 = seen[ev[:, 0]] & ~seen[ev[:, 1]]
                    m1 = seen[ev[:, 1]] & ~seen[ev[:, 0]]
                    if not (m0.any() or m1.any()):
                        break
                    seen[ev[m0, 1]] = True
                    seen[ev[m1, 0]] = True
                island[seen & (island < 0)] = nid
                nid += 1
            for k in range(nid):
                mask = island == k
                if seeds[mask].any() or reach[mask].any():
                    continue                     # 岛内够得着手臂 → reach 已裁决
                if float(aw[mask].mean()) > 0.5:
                    strip[mask] = False          # 纯臂权重岛=手臂附件，保留
        # 大块保护：单个剥离连通块到肢体级体量（>800 顶点）大概率是判据
        # 失明的真肢体（贴脸前臂 1913 顶点差点被剥给头的教训），放弃该块
        if strip.any():
            em2 = strip[ev[:, 0]] & strip[ev[:, 1]]
            f0, f1 = ev[em2, 0], ev[em2, 1]
            comp = np.full(n, -1, np.int64)
            nc = 0
            for s0 in np.nonzero(strip)[0]:
                if comp[s0] >= 0:
                    continue
                fr = np.zeros(n, bool)
                fr[s0] = True
                for _ in range(2000):
                    m0 = fr[f0] & ~fr[f1]
                    m1 = fr[f1] & ~fr[f0]
                    if not (m0.any() or m1.any()):
                        break
                    fr[f1[m0]] = True
                    fr[f0[m1]] = True
                comp[fr] = nc
                nc += 1
            for kk in range(nc):
                mk = comp == kk
                cnt = int(mk.sum())
                if cnt > 800:
                    strip[mk] = False
                    log("  %s: 放弃 %d 顶点剥离大块（肢体级体量）" % (o.name, cnt))
        sel = np.nonzero(strip)[0].tolist()
        if not sel:
            continue
        assign_selection(o, rig, sel, 'UNARM', np)
        total += len(sel)
        log("  %s: 剥离 %d 个够不着手臂的泄漏顶点（可疑 %d，保留真手 %d）"
            % (o.name, len(sel), int(suspect.sum()),
               int((suspect & reach).sum())))
    return total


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


def fix_islands(rig, meshes, context, np, log=None):
    """撕裂坏边岛统一修复（live 摆姿势后、烘焙前）——第 3/4 样本定型规则：
    ① 小件坏边岛（<0.13m）→ 整岛刚体化钉主导单骨（护甲片/扣环/指甲盖，
       部件相对位置自动保持）；
    ② 高核心坏边岛（发丝/布条沾臂权重）→ 剥臂归核，两道护栏：核心主导骨
       是头/颈 且 沾臂顶点 <300（合并网格的全身大岛曾整岛触发剥光双臂）；
    ③ 其余坏边岛 → 撕裂边邻域权重 Laplacian 平滑（3 圈膨胀×6 迭代），
       平滑后臂权重 <10% 的顶点再去臂（防平滑把臂权重蹭回被剥顶点）。
    坏边 = 比值 >2.5 且绝对伸长 >1cm（未焊接重合点的退化边会假报）。
    返回 (rigid, strip, smooth) 顶点数。"""
    from collections import deque, defaultdict
    from .refine import _read_weight_matrix, _write_col_diff
    log = log or (lambda m: None)
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bone_names = {b.name for b in rig.data.bones}
    limb = limb_bone_names(rig)
    roles = bones_by_role(rig)
    head_neck = {roles.get('head'), roles.get('neck')} - {None}
    dg = context.evaluated_depsgraph_get()
    tot = [0, 0, 0]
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
        arm_k = [k for k, ci in enumerate(cols) if vgs[ci].name in limb]
        core_k = [k for k in range(len(cols)) if k not in set(arm_k)]
        if not arm_k or not core_k:
            continue
        wA = B[:, arm_k].sum(1)
        co0 = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co0)
        co0 = co0.reshape(-1, 3)
        eo = o.evaluated_get(dg)
        pm = eo.to_mesh()
        if len(pm.vertices) != n:
            eo.to_mesh_clear()
            continue
        co1 = np.empty(n * 3, np.float32)
        pm.vertices.foreach_get("co", co1)
        eo.to_mesh_clear()
        co1 = co1.reshape(-1, 3)
        ed = np.empty(ne * 2, np.int32)
        me.edges.foreach_get("vertices", ed)
        ed = ed.reshape(-1, 2)
        l0 = np.linalg.norm(co0[ed[:, 0]] - co0[ed[:, 1]], axis=1)
        l1 = np.linalg.norm(co1[ed[:, 0]] - co1[ed[:, 1]], axis=1)
        bad = (l1 / (l0 + 1e-9) > 2.5) & ((l1 - l0) > 0.01)
        if not bad.any():
            continue
        adj = defaultdict(list)
        for ea, eb in ed:
            adj[int(ea)].append(int(eb))
            adj[int(eb)].append(int(ea))
        comp = np.full(n, -1, np.int32)
        nc = 0
        for i0 in range(n):
            if comp[i0] >= 0:
                continue
            comp[i0] = nc
            dq = deque([i0])
            while dq:
                i = dq.popleft()
                for j in adj[i]:
                    if comp[j] < 0:
                        comp[j] = nc
                        dq.append(j)
            nc += 1
        bad_pc = np.zeros(nc, np.int32)
        np.add.at(bad_pc, comp[ed[bad][:, 0]], 1)
        smooth_isl = set()
        for c in np.where(bad_pc >= 3)[0]:
            m = comp == c
            idx = np.where(m)[0]
            ext = float((co0[m].max(0) - co0[m].min(0)).max())
            af = float(wA[m].mean())
            if ext < 0.13:
                dom = int(np.argmax(B[idx].sum(0)))
                B[idx] = 0.0
                B[idx, dom] = 1.0
                tot[0] += len(idx)
            elif (af < 0.5 and float(wA[m].max()) > 0.3
                  and int((wA[m] > 0.3).sum()) < 300):
                core_sum = B[np.ix_(idx, core_k)].sum(0)
                dom_core = core_k[int(np.argmax(core_sum))]
                if vgs[cols[dom_core]].name not in head_neck:
                    smooth_isl.add(int(c))
                    continue
                for i in idx:
                    B[i, arm_k] = 0.0
                    ssum = float(B[i].sum())
                    if ssum < 1e-6:
                        B[i, dom_core] = 1.0
                    else:
                        B[i] /= ssum
                tot[1] += len(idx)
                smooth_isl.add(int(c))
            else:
                smooth_isl.add(int(c))
        if smooth_isl:
            region = np.zeros(n, bool)
            for k in np.where(bad)[0]:
                ea, eb = int(ed[k, 0]), int(ed[k, 1])
                if int(comp[ea]) in smooth_isl:
                    region[ea] = True
                    region[eb] = True
            for _ in range(3):
                nxt = region.copy()
                for i in np.where(region)[0]:
                    for j in adj[int(i)]:
                        nxt[j] = True
                region = nxt
            ridx = np.where(region)[0]
            tot[2] += len(ridx)
            for _ in range(6):
                Bn = B.copy()
                for i in ridx:
                    nb = adj[int(i)]
                    if nb:
                        Bn[i] = 0.5 * B[i] + 0.5 * B[nb].mean(0)
                B = Bn
            wA2 = B[:, arm_k].sum(1)
            for i in ridx:
                if 0 < wA2[i] < 0.10:
                    B[i, arm_k] = 0.0
            s2 = B[ridx].sum(1, keepdims=True)
            s2[s2 < 1e-9] = 1.0
            B[ridx] /= s2
        nw = _write_col_diff(o, vgs, cols, B, B0, np)
        log("  %s: rigid %d, strip %d, smooth %d（坏边岛 %d，重写 %d 顶点）"
            % (o.name, tot[0], tot[1], tot[2], int((bad_pc >= 3).sum()), nw))
    return tuple(tot)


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
