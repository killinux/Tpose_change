"""Tpose_change.skin — 体素测地蒙皮（solid-statue BFS）与欧氏最近骨回退。

移植自 nr_assemble/rig_ta.py（已实战验证），改动：手臂骨集合由
bones.limb_bone_names(rig) 提供（兼容模板骨与 Mixamo 骨），其余算法不动。
原理与商业 voxel-heat 插件同源：实心化后骨骼作源做 BFS 测地距离，
"空间近、实体远"的悬垂布料不再被手臂骨隔空抓走。
已知边界：真正接触的部位（手按髋）体素桥接，泄漏靠 fixes.py 人工辅助。
"""

from .bones import limb_bone_names


def seg_dists(co, segs, np):
    """点到线段的欧氏距离矩阵：(N verts, n bones)。"""
    D = np.empty((len(co), len(segs)), np.float32)
    for j, (a, b) in enumerate(segs):
        ab = b - a
        L2 = float(ab @ ab) + 1e-9
        t = np.clip(((co - a) @ ab) / L2, 0, 1)
        proj = a[None, :] + t[:, None] * ab[None, :]
        D[:, j] = np.linalg.norm(co - proj, axis=1)
    return D


def apply_weights(o, rig, bnames, b0, b1, w0, w1):
    """把每顶点 top-2 (骨, 权重) 写入顶点组并绑定到 rig（armature modifier + parent）。
    只清与骨名冲突的顶点组，不动 shape key 掩码等无关组。"""
    from collections import defaultdict
    bone_set = set(bnames)
    for g in list(o.vertex_groups):
        if g.name in bone_set:
            o.vertex_groups.remove(g)
    vgs = {nm: o.vertex_groups.new(name=nm) for nm in bnames}
    buckets = defaultdict(list)
    for i in range(len(b0)):
        buckets[(int(b0[i]), round(float(w0[i]), 2))].append(i)
        if w1[i] > 0:
            buckets[(int(b1[i]), round(float(w1[i]), 2))].append(i)
    for (bi, wq), idxs in buckets.items():
        if wq > 0:
            vgs[bnames[bi]].add(idxs, wq, 'REPLACE')
    for m in o.modifiers:
        if m.type == 'ARMATURE':
            m.object = rig
            m.use_deform_preserve_volume = True   # 双四元数：抗大角度肩部塌陷
            break
    else:
        md = o.modifiers.new("Armature", "ARMATURE")
        md.object = rig
        md.use_deform_preserve_volume = True
    o.parent = rig


def rigid_skin(objs, rig, H, np, protect_cloth=False):
    """欧氏最近骨蒙皮（快速回退）。手臂骨有半径帽；protect_cloth 把
    "大部分顶点离手臂很远"的独立网格（披风/裙）整体禁入手臂骨。"""
    bnames = [bn.name for bn in rig.data.bones]
    segs = [(np.asarray(bn.head_local, dtype=float), np.asarray(bn.tail_local, dtype=float))
            for bn in rig.data.bones]
    limb = limb_bone_names(rig)
    islimb = np.array([nm in limb for nm in bnames])
    limbidx = np.where(islimb)[0]
    Rlimb = 0.055 * H
    GATE = 0.50
    for o in objs:
        if not len(o.data.vertices):
            continue
        Vv = np.asarray([tuple(v.co) for v in o.data.vertices], dtype=float)
        N = len(Vv)
        D = seg_dists(Vv, segs, np)
        frac = float((D[:, limbidx].min(1) < Rlimb).mean()) if len(limbidx) else 0.0
        Dm = D.copy()
        if protect_cloth and frac < GATE:
            Dm[:, limbidx] = 1e9
        else:
            for j in limbidx:
                Dm[D[:, j] > Rlimb, j] = 1e9
        order = np.argsort(Dm, axis=1)
        b0 = order[:, 0]; b1 = order[:, 1]
        d0 = Dm[np.arange(N), b0]; d1 = Dm[np.arange(N), b1]
        eps = 0.01
        w0 = 1.0 / (d0 + eps); w1 = 1.0 / (d1 + eps)
        w1 = np.where(d1 < 1.5 * d0, w1, 0.0)
        s = w0 + w1
        w0 /= s; w1 /= s
        apply_weights(o, rig, bnames, b0, b1, w0, w1)


def voxel_skin(objs, rig, H, np, res=112, log=None):
    """体素测地蒙皮（"实心雕像"法）：

    1. 表面点（顶点+三角质心+边中点）栅格化 → 从边界灌水 → 内部=实心雕像，
       重叠的游戏网格自然融成一个体积（bone heat 处理不了的输入）；
    2. 每根骨骼栅格化为源，BFS 距离只在实体内传播（布料"空间近实体远"）；
    3. 每顶点 top-2 测地骨按 1/(d+1)² 混合；欧氏半径帽作护栏；
       体素孤岛（漂浮饰品）回退欧氏最近骨。
    """
    import time
    log = log or (lambda m: None)
    t0 = time.time()
    objs = [o for o in objs if len(o.data.vertices)]
    if not objs:
        return
    bnames = [bn.name for bn in rig.data.bones]
    segs = [(np.asarray(bn.head_local, dtype=float), np.asarray(bn.tail_local, dtype=float))
            for bn in rig.data.bones]
    limb = limb_bone_names(rig)
    islimb = np.array([nm in limb for nm in bnames])
    limbidx = np.where(islimb)[0]
    Rlimb = 0.055 * H

    # ---- 1. 表面栅格化 ----
    pts, vco = [], {}
    for o in objs:
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        vco[o.name] = co
        pts.append(co)
        me.calc_loop_triangles()
        if len(me.loop_triangles):
            t = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", t)
            t = t.reshape(-1, 3)
            a, b, c = co[t[:, 0]], co[t[:, 1]], co[t[:, 2]]
            pts.extend([(a + b + c) / 3.0, (a + b) / 2.0, (b + c) / 2.0, (a + c) / 2.0])
    P = np.concatenate(pts, 0)
    mn = P.min(0); mx = P.max(0)
    cell = float((mx - mn).max()) / float(res)
    origin = mn - 1.5 * cell
    nx, ny, nz = [int(v) for v in np.ceil((mx - origin) / cell).astype(int) + 2]

    def vox(p):
        ijk = np.floor((p - origin) / cell).astype(np.int32)
        ijk[:, 0] = np.clip(ijk[:, 0], 0, nx - 1)
        ijk[:, 1] = np.clip(ijk[:, 1], 0, ny - 1)
        ijk[:, 2] = np.clip(ijk[:, 2], 0, nz - 1)
        return ijk

    G = np.zeros((nx, ny, nz), bool)
    ijk = vox(P)
    G[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    bone_vox = []
    for a, b in segs:                       # 骨骼也是雕像的一部分
        k = max(int(np.linalg.norm(b - a) / (cell * 0.5)), 1) + 1
        bp = a[None, :] + np.linspace(0.0, 1.0, k)[:, None] * (b - a)[None, :]
        bv = vox(bp.astype(np.float32))
        G[bv[:, 0], bv[:, 1], bv[:, 2]] = True
        bone_vox.append(bv)

    def grow6(m):
        g = m.copy()
        g[1:, :, :] |= m[:-1, :, :]; g[:-1, :, :] |= m[1:, :, :]
        g[:, 1:, :] |= m[:, :-1, :]; g[:, :-1, :] |= m[:, 1:, :]
        g[:, :, 1:] |= m[:, :, :-1]; g[:, :, :-1] |= m[:, :, 1:]
        return g

    # ---- 外部灌水；实心 = 其余 ----
    out = np.zeros_like(G)
    out[0, :, :] = ~G[0, :, :]; out[-1, :, :] = ~G[-1, :, :]
    out[:, 0, :] |= ~G[:, 0, :]; out[:, -1, :] |= ~G[:, -1, :]
    out[:, :, 0] |= ~G[:, :, 0]; out[:, :, -1] |= ~G[:, :, -1]
    n_prev = int(out.sum())
    while True:
        out = grow6(out) & ~G | out
        n = int(out.sum())
        if n == n_prev:
            break
        n_prev = n
    solid = ~out
    log("voxel grid %dx%dx%d cell=%.3f solid=%d (%.1fs)"
        % (nx, ny, nz, cell, int(solid.sum()), time.time() - t0))

    # ---- 2. 逐骨 BFS 测地距离 ----
    INF16 = np.int16(32000)
    Dvox = np.empty((len(segs), nx, ny, nz), np.int16)
    cap = int(res)
    for bi, bv in enumerate(bone_vox):
        dist = np.full((nx, ny, nz), INF16, np.int16)
        fr = np.zeros((nx, ny, nz), bool)
        fr[bv[:, 0], bv[:, 1], bv[:, 2]] = True
        fr &= solid
        dist[fr] = 0
        seen = fr.copy()
        for d in range(1, cap):
            fr = grow6(fr) & solid & ~seen
            if not fr.any():
                break
            dist[fr] = d
            seen |= fr
        Dvox[bi] = dist
    log("bone BFS done (%.1fs)" % (time.time() - t0))

    # ---- 3. 逐网格写权重 ----
    for o in objs:
        co = vco[o.name]
        N = len(co)
        vi = vox(co)
        D = Dvox[:, vi[:, 0], vi[:, 1], vi[:, 2]].T.astype(np.float32)
        D[D >= 31000] = 1e9
        if len(limbidx):
            Deu = seg_dists(co, [segs[j] for j in limbidx], np)
            for j, li in enumerate(limbidx):
                D[Deu[:, j] > Rlimb, li] = 1e9
        order = np.argsort(D, axis=1)
        b0 = order[:, 0]; b1 = order[:, 1]
        d0 = D[np.arange(N), b0]; d1 = D[np.arange(N), b1]
        bad = d0 >= 1e8                      # 体素孤岛 → 欧氏回退
        if bad.any():
            Dall = seg_dists(co[bad], segs, np)
            o2 = np.argsort(Dall, 1)
            b0[bad] = o2[:, 0]; b1[bad] = o2[:, 1]
            r = np.arange(len(Dall))
            d0[bad] = Dall[r, o2[:, 0]] / max(cell, 1e-9)
            d1[bad] = Dall[r, o2[:, 1]] / max(cell, 1e-9)
        w0 = 1.0 / (d0 + 1.0) ** 2
        w1 = 1.0 / (d1 + 1.0) ** 2
        w1 = np.where(d1 < 1.5 * d0 + 2.0, w1, 0.0)
        s = w0 + w1
        w0 /= s; w1 /= s
        apply_weights(o, rig, bnames, b0, b1, w0, w1)
        log("  skinned %-18s %d verts%s" % (o.name, N,
            " (%d Euclidean fallback)" % int(bad.sum()) if bad.any() else ""))
    log("voxel skin total %.1fs" % (time.time() - t0))
