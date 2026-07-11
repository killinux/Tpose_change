"""Tpose_change.engine_mia — AI 主引擎：外部进程跑 Make-It-Animatable，
只消费其预测数据（关节 + 蒙皮权重 + pose-to-rest 矩阵），骨架与权重由本模块
落到原始多部件网格上（材质/UV/shape keys 全程不动）。

流程：
  工作副本 → 导出合并 GLB → 子进程 runner.py（MIA 环境）→ 读回 npz/json
  → glTF 轴系转 Blender → 建 Mixamo 骨架 → 权重按顶点位置对应移植
  → 应用 pose-to-rest 矩阵（live 预览 T-pose）→（用户确认后）bake。

为什么不吃 MIA 的 FBX：其 FBX 是归一化空间里被 trimesh 拍平的单网格，
尺寸变了、多部件/材质结构没了（见 docs/MIA无头集成规格.md §D/F-6）。
"""

import json
import os
import subprocess
import tempfile

import bpy
from mathutils import Matrix

from .core import _log, duplicate_to_work, get_rig
from .bones import build_mixamo_armature

# glTF(Y-up) → Blender(Z-up)：bx=gx, by=-gz, bz=gy（纯 ±1 交换，无浮点误差）
_C3 = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
_C4 = _C3.to_4x4()


def _gltf_to_blender_pts(a, np):
    out = a.copy()
    out[:, 1], out[:, 2] = -a[:, 2], a[:, 1]
    return out


def export_glb(meshes, path, context):
    try:
        bpy.ops.export_scene.gltf.get_rna_type()
    except Exception:
        # glTF 导出插件未启用（个别安装如此）——自动启用
        import addon_utils
        addon_utils.enable("io_scene_gltf2", default_set=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    context.view_layer.objects.active = meshes[0]
    bpy.ops.export_scene.gltf(
        filepath=path, use_selection=True, export_format='GLB',
        export_apply=True, export_materials='NONE', export_animations=False,
        export_skins=False, export_morph=False, export_yup=True)


def run_runner(prefs, glb_path, npz_path, opts, log=None):
    """子进程跑 mia_runner/runner.py。返回 (ok, message)。"""
    log = log or _log
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "mia_runner", "runner.py")
    mia_python = bpy.path.abspath(prefs.mia_python)   # 解析 Blender 的 // 前缀
    mia_root = bpy.path.abspath(prefs.mia_root)
    cmd = [mia_python, runner,
           "--mia-root", mia_root,
           "--input", glb_path, "--output", npz_path,
           "--pose-prior", opts.get("pose_prior", "NO")]
    if opts.get("ignore_parts"):
        cmd += ["--ignore-parts", opts["ignore_parts"]]
    if opts.get("no_fingers"):
        cmd.append("--no-fingers")
    if opts.get("input_normal"):
        cmd.append("--input-normal")
    log("MIA 子进程: %s" % " ".join(cmd))
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"              # 路径含中文时 runner 的 print 不会
    env["PYTHONIOENCODING"] = "utf-8"    # 因 cp1252 管道编码炸掉
    try:
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8",
                           errors="replace", env=env,
                           timeout=float(prefs.mia_timeout))
    except FileNotFoundError:
        return False, "MIA Python 不存在: %s（先在插件偏好设置里配置）" % mia_python
    except subprocess.TimeoutExpired:
        return False, "MIA 推理超时（%ss）" % prefs.mia_timeout
    if r.returncode != 0:
        err = ""
        errf = npz_path + ".err.json"
        if os.path.isfile(errf):
            try:
                err = json.load(open(errf, encoding="utf-8")).get("error", "")
            except Exception:
                pass
        tail = (r.stderr or "").strip().splitlines()[-8:]
        return False, "MIA 推理失败:\n%s\n%s" % (err or "\n".join(tail), "")
    if not os.path.isfile(npz_path):
        return False, "MIA 正常退出但未产出 npz（stdout: %s）" % (r.stdout or "")[-300:]
    return True, "ok"


def _orient_rotation(names, heads, np):
    """从输入姿势的关节算"转正"旋转（3x3）。

    身体坐标系：u=颈-髋（竖直）、l=左腿根-右腿根（左右）、f=l×u（正面，
    与 Mixamo/glTF 手性一致）。目标：l→+X, u→+Z, f→-Y（MMD 惯例）。
    已经站正（偏差 <3°）返回 None。"""
    idx = {}
    for i, nm in enumerate(names):
        for key in ("Hips", "Neck", "LeftUpLeg", "RightUpLeg"):
            if nm.endswith(":" + key) or nm == key:
                idx[key] = i
    if len(idx) < 4:
        return None
    u = heads[idx["Neck"]] - heads[idx["Hips"]]
    l = heads[idx["LeftUpLeg"]] - heads[idx["RightUpLeg"]]
    nu = np.linalg.norm(u)
    nl = np.linalg.norm(l)
    if nu < 1e-8 or nl < 1e-8:
        return None
    u = u / nu
    f = np.cross(l / nl, u)
    nf = np.linalg.norm(f)
    if nf < 1e-8:
        return None
    f = f / nf
    l = np.cross(u, f)                     # 正交化
    S = np.stack([l, u, f], axis=1)        # 列 = 当前身体轴
    T = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # 列 = +X,+Z,-Y
    R = T @ S.T
    ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 3.0:
        return None
    return R


def _match_weights(o, ref_verts, bw, np, log, top_k=4):
    """按顶点位置把 bw (V_ref, K) 移植到网格 o。

    GLB 轴变换是纯 ±1 交换 → 位置数值往返 bit 级一致，先做精确匹配
    （float32 四舍五入 5 位小数做键），漏网的少数顶点走分块暴力最近邻。
    返回 (weights (N,K), 未匹配数)。
    """
    n = len(o.data.vertices)
    co = np.empty(n * 3, np.float32)
    o.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    ref = ref_verts.astype(np.float32)
    key = np.round(ref, 5) + 0.0         # +0.0 把 -0.0 归一成 +0.0（字节级一致）
    lut = {}
    for i in range(len(key)):
        lut[key[i].tobytes()] = i
    qk = np.round(co, 5) + 0.0
    idx = np.full(n, -1, np.int64)
    for i in range(n):
        j = lut.get(qk[i].tobytes())
        if j is not None:
            idx[i] = j
    miss = np.nonzero(idx < 0)[0]
    if len(miss):
        # 分块暴力最近邻——查询/参照两侧都分块，精确匹配大面积失效时内存不爆
        q = co[miss]
        best = np.full(len(q), -1, np.int64)
        bestd = np.full(len(q), np.inf, np.float32)
        QS, RS = 1024, 8192
        for qs in range(0, len(q), QS):
            qc = q[qs:qs + QS]
            for s in range(0, len(ref), RS):
                d = np.linalg.norm(qc[:, None, :] - ref[None, s:s + RS, :], axis=2)
                m = d.min(1)
                am = d.argmin(1) + s
                sl = slice(qs, qs + len(qc))
                upd = m < bestd[sl]
                bd = bestd[sl]; bi = best[sl]
                bd[upd] = m[upd]; bi[upd] = am[upd]
                bestd[sl] = bd; best[sl] = bi
        idx[miss] = best
        log("  %s: 精确匹配 %d/%d, 最近邻兜底 %d (中位距 %.5f)"
            % (o.name, n - len(miss), n, len(miss), float(np.median(bestd))))
    W = bw[idx]                              # (N,K)
    if top_k and W.shape[1] > top_k:
        # 只留每顶点 top-k，重归一
        part = np.argpartition(W, -top_k, axis=1)[:, :-top_k]
        np.put_along_axis(W, part, 0.0, axis=1)
        s = W.sum(1, keepdims=True)
        s[s <= 0] = 1.0
        W = W / s
    return W, len(miss)


def _write_vertex_groups(o, rig, names, W, np):
    # 只清与骨名冲突的组：不动 shape key vertex_group 掩码等无关顶点组
    bone_set = set(names)
    for g in list(o.vertex_groups):
        if g.name in bone_set:
            o.vertex_groups.remove(g)
    vgs = [o.vertex_groups.new(name=nm) for nm in names]
    nz = W > 1e-4
    for k in range(W.shape[1]):
        rows = np.nonzero(nz[:, k])[0]
        if not len(rows):
            continue
        # 权重按 0.01 分桶批量写（与 skin.apply_weights 同思路，减少 API 调用）
        wq = np.round(W[rows, k], 2)
        for val in np.unique(wq):
            if val <= 0:
                continue
            vgs[k].add([int(i) for i in rows[wq == val]], float(val), 'REPLACE')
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


def _apply_rest_pose_matrices(rig, names, pose_b, ignore_keys, context, np):
    """按层级序把每根骨的世界矩阵设为 P @ rest（P 含 twist）。
    命中 ignore 关键字的骨保持原样。"""
    context.view_layer.objects.active = rig
    if context.object and context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='POSE')
    for pb in rig.pose.bones:
        pb.matrix_basis = Matrix()
    context.view_layer.update()

    name_to_i = {nm: i for i, nm in enumerate(names)}

    def depth(b):
        d = 0
        while b.parent:
            d += 1
            b = b.parent
        return d

    for pb in sorted(rig.pose.bones, key=lambda b: depth(b.bone)):
        i = name_to_i.get(pb.name)
        if i is None:
            continue
        if any(k in pb.name for k in ignore_keys):
            continue
        P = Matrix([list(r) for r in pose_b[i]])
        pb.matrix = P @ pb.bone.matrix_local
        context.view_layer.update()
    bpy.ops.object.mode_set(mode='OBJECT')




def run_mia(context, objs, prefs, opts, log=None):
    """完整 MIA 引擎：返回 (rig, meshes)。姿势为 live 预览（未烘焙）。"""
    import numpy as np
    from .core import ensure_object_mode
    log = log or _log
    ensure_object_mode(context)

    meshes = duplicate_to_work(objs, log)
    if not meshes:
        raise RuntimeError("没有可处理的网格（先选中人形模型的网格对象）")

    job = tempfile.mkdtemp(prefix="tpose_mia_")
    glb = os.path.join(job, "input.glb")
    npz = os.path.join(job, "predict.npz")
    export_glb(meshes, glb, context)
    log("导出 GLB: %s" % glb)

    ok, msg = run_runner(prefs, glb, npz, opts, log)
    if not ok:
        raise RuntimeError(msg)

    data = np.load(npz)
    meta = json.load(open(npz + ".json", encoding="utf-8"))
    names = [str(n) for n in meta["bone_names"]]
    ignore = [k for k in meta.get("pose_ignore", [])]
    log("MIA 预测: %d 骨 %d 顶点, pose_valid=%s (verts误差 %.4f, 对称误差 %.4f)"
        % (meta["n_bones"], meta["n_verts"], meta["pose_valid"],
           meta["err_verts"], meta.get("err_symmetry", -1)))
    if meta["err_verts"] > 0.01:
        raise RuntimeError(
            "MIA 空间反变换自检未过（err_verts=%.4f）——预测数据不在输入空间，"
            "中止以免产出错位结果。请把该模型的 %s 目录发给开发排查"
            % (meta["err_verts"], job))

    heads = _gltf_to_blender_pts(data["joints"].astype(np.float64), np)
    tails = _gltf_to_blender_pts(data["joints_tail"].astype(np.float64), np)
    rest_heads = _gltf_to_blender_pts(data["joints_rest"].astype(np.float64), np)
    rest_tails = _gltf_to_blender_pts(data["joints_rest_tail"].astype(np.float64), np)
    ref_verts = _gltf_to_blender_pts(data["verts"].astype(np.float64), np)
    # 姿态矩阵先统一转到 Blender 轴系（后续转正共轭也在同一空间做）
    C = np.asarray(_C4, dtype=np.float64)
    Ci = np.asarray(_C4.inverted(), dtype=np.float64)
    pose_b = np.einsum("ij,kjl,lm->kim", C, data["pose"].astype(np.float64), Ci)

    if opts.get("orient", True):
        # 自动转正：预测关节就是现成的身体坐标系——颈-髋=竖直轴、
        # 左右腿=左右轴，叉乘得正面。躺倒/歪斜/背对的模型统一转到
        # MMD 惯例朝向（上=+Z、正面=-Y、左=+X）。网格数据一并旋转。
        R = _orient_rotation(names, heads, np)
        if R is not None:
            for arr in (heads, tails, rest_heads, rest_tails, ref_verts):
                arr[:] = arr @ R.T
            R4 = np.eye(4)
            R4[:3, :3] = R
            pose_b = np.einsum("ij,kjl,lm->kim", R4, pose_b, np.linalg.inv(R4))
            from mathutils import Matrix as _M
            MR = _M([[R[0][0], R[0][1], R[0][2], 0],
                     [R[1][0], R[1][1], R[1][2], 0],
                     [R[2][0], R[2][1], R[2][2], 0],
                     [0, 0, 0, 1]])
            for o in meshes:
                o.data.transform(MR, shape_keys=True)
                o.data.update()
            log("已按关节坐标系转正（上=+Z 正面=-Y）")

    rig = build_mixamo_armature(names, heads, tails, context)
    log("骨架已建: %d 骨" % len(rig.data.bones))

    total_miss = 0
    total_verts = 0
    for o in meshes:
        W, miss = _match_weights(o, ref_verts, data["bw"], np, log)
        _write_vertex_groups(o, rig, names, W, np)
        total_miss += miss
        total_verts += len(o.data.vertices)
    if total_verts and total_miss / total_verts > 0.5:
        raise RuntimeError(
            "权重移植精确匹配率过低（%d/%d 顶点走了最近邻兜底）——工作网格与 MIA "
            "输入不在同一坐标空间，结果不可信，已中止。请反馈该模型排查"
            % (total_miss, total_verts))
    log("权重移植完成 (%d 网格, 兜底顶点 %d/%d)"
        % (len(meshes), total_miss, total_verts))

    if opts.get("shoulder_relax", True):
        # 肩部柔化（与几何引擎同一经验）：摆 T 前把肩臂过渡带摊宽，
        # 大角度旋转的剪切不集中成折痕
        from .bones import bones_by_role
        from .fixes import smooth_groups
        roles = bones_by_role(rig)
        groups = [roles[r] for r in
                  ('L_arm', 'R_arm', 'L_clavicle', 'R_clavicle') if r in roles]
        ns = smooth_groups(meshes, groups, context, factor=0.4, repeat=3,
                           expand=0.05)
        log("肩部权重柔化: %d (网格,组)" % ns)

    if meta.get("pose_valid"):
        _apply_rest_pose_matrices(rig, names, pose_b, ignore, context, np)
        log("已按预测 pose 矩阵摆到 T-pose（live 预览，含 twist）")
    else:
        # 预测 rest 不可信时不再 aim 向它（它同样出自可疑数据）——
        # 改用几何引擎的 canonical aim：绝对目标方向 + MIA 神经权重
        from .pose import pose_to_t
        pose_to_t(rig, context=context)
        log("pose 矩阵自检未过（t_score=%.3f）→ 已用 canonical aim 摆 T"
            % meta.get("t_score", -1))

    import shutil
    shutil.rmtree(job, ignore_errors=True)   # 成功后清理临时 GLB/npz
    return rig, meshes
