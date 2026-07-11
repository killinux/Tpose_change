# -*- coding: utf-8 -*-
"""Tpose_change MIA runner — 在 Make-It-Animatable 的 Python 3.11 环境里跑，
Blender 插件以子进程方式调用（见 docs/MIA无头集成规格.md）。

只跑到 vis 阶段（不进 vis_blender，规避其 Windows 坑），从 db 取预测数据，
用 db.global_transform 的逆把关节/姿态矩阵带回输入 GLB 的原始空间后落盘 npz+json。
顶点权重 bw 的行序 == 输入网格顶点行序（prepare_input 后被就地归一化，但行序不变），
所以额外导出 prepare_input 后、归一化前的顶点副本 verts 作对应参照。

用法（由插件生成命令行；也可手动跑）：
  python runner.py --mia-root <MIA仓库根> --input <abs.glb> --output <out.npz>
                   [--pose-prior NO|T|A|BIG] [--ignore-parts Fingers,Arms,Legs,Head]
                   [--no-fingers] [--input-normal]
成功：exit 0，stdout 末行 "OK <npz路径>"；失败：exit 1，<output>.err.json 存 traceback。
"""
import argparse
import json
import os
import sys
import traceback

POSE_PRIOR = {"NO": "No", "T": "T-pose", "A": "A-pose", "BIG": "大-pose"}


def fail(out_path, msg):
    err = {"error": msg}
    try:
        with open(out_path + ".err.json", "w", encoding="utf-8") as f:
            json.dump(err, f, ensure_ascii=False, indent=1)
    except Exception:
        pass
    print(msg, file=sys.stderr)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mia-root", required=True)
    ap.add_argument("--input", required=True, help="绝对路径 GLB")
    ap.add_argument("--output", required=True, help="输出 npz 绝对路径")
    ap.add_argument("--pose-prior", default="NO", choices=list(POSE_PRIOR))
    ap.add_argument("--ignore-parts", default="",
                    help="逗号分隔: Fingers,Arms,Legs,Head")
    ap.add_argument("--no-fingers", action="store_true")
    ap.add_argument("--input-normal", action="store_true")
    args = ap.parse_args()

    in_path = os.path.abspath(args.input)
    out_path = os.path.abspath(args.output)
    mia_root = os.path.abspath(args.mia_root)
    if not os.path.isfile(os.path.join(mia_root, "app.py")):
        fail(out_path, "mia-root 不对（找不到 app.py）: %s" % mia_root)
    if not os.path.isfile(in_path):
        fail(out_path, "输入不存在: %s" % in_path)
    # .ply 劫持防御（app.py L547–549）
    stem = os.path.splitext(in_path)[0]
    if not in_path.lower().endswith(".ply") and os.path.isfile(stem + ".ply"):
        fail(out_path, "输入旁存在同名 .ply 会被 MIA 劫持，请清理: %s" % (stem + ".ply"))

    sys.path.insert(0, mia_root)
    os.chdir(mia_root)

    try:
        import spaces  # noqa: F401
    except Exception:
        # app.py 仅用 @spaces.GPU 装饰器 → 透传 stub
        import types

        stub = types.ModuleType("spaces")

        def _gpu(fn=None, **kw):
            if fn is None:
                return lambda f: f
            return fn

        stub.GPU = _gpu
        sys.modules["spaces"] = stub

    try:
        import numpy as np
        import torch
        import app

        # 无头补丁：app.py 对 gr.Info/Warning 的猴补丁在无 Gradio 请求上下文时
        # `LocalContext.blocks.get()` 会 LookupError（实测）。整体替换为 print，
        # 并给 ContextVar 设默认值双保险。
        import gradio as _gr

        def _plain(msg=None, *a, **k):
            if msg:
                print("[gr]", str(msg)[:200])

        _gr.Info = _plain
        _gr.Warning = _plain
        try:
            from gradio.route_utils import LocalContext
            LocalContext.blocks.set(None)
        except Exception:
            pass

        app.init_models()          # 权重进 GPU；会 chdir 仓库根
        app.init_blocks()          # 无头也必须（输出组件全局变量）

        db = app.DB()
        app.prepare_input(input_path=in_path, is_gs=False, db=db, export_temp=True)
        verts_orig = np.asarray(db.mesh.vertices, dtype=np.float32).copy()  # 原始 glTF 空间
        app.preprocess(db=db)
        app.infer(input_normal=args.input_normal, db=db)
        app.vis(bw_fix=True, bw_vis_bone="LeftArm", no_fingers=args.no_fingers, db=db)

        parts = [p for p in args.ignore_parts.split(",") if p]
        ignore = app.get_pose_ignore_list(POSE_PRIOR[args.pose_prior], parts)

        def npy(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy()
            return np.asarray(x)

        joints_n = npy(db.joints).astype(np.float64)        # (K,3) 归一化空间
        tails_n = npy(db.joints_tail).astype(np.float64)    # (K,3)
        bw = npy(db.bw).astype(np.float32)                  # (V,K)
        pose_n = npy(db.pose).astype(np.float64)            # (K,4,4) 全局 rest 化矩阵
        idx_dict = dict(app.bones_idx_dict_joints)
        names = [None] * len(idx_dict)
        for nm, i in idx_dict.items():
            names[int(i)] = str(nm)
        K = len(joints_n)

        # ---- 归一化空间 → 原始空间（相似变换的逆）----
        gt = db.global_transform            # pytorch3d Transform3d（行向量约定）
        M_row = npy(gt.get_matrix())[0]     # (4,4)，p' = [p,1] @ M_row
        M_col = M_row.T                     # 列向量约定
        Minv = np.linalg.inv(M_col)

        def to_orig(pts):
            h = np.concatenate([pts, np.ones((len(pts), 1))], 1)
            r = (Minv @ h.T).T
            return r[:, :3] / r[:, 3:4]

        # 自检 1：归一化网格顶点反变换 ≈ 原始顶点
        Vn = np.asarray(db.mesh.vertices, dtype=np.float64)
        scale = float(np.linalg.norm(verts_orig.max(0) - verts_orig.min(0))) or 1.0
        err_v = float(np.median(np.linalg.norm(to_orig(Vn) - verts_orig, axis=1))) / scale
        if err_v > 0.01:
            # 行/列约定不符 → 换一种再试
            M_col2 = M_row
            Minv2 = np.linalg.inv(M_col2)

            def to_orig2(pts):
                h = np.concatenate([pts, np.ones((len(pts), 1))], 1)
                r = (Minv2 @ h.T).T
                return r[:, :3] / r[:, 3:4]

            err_v2 = float(np.median(np.linalg.norm(to_orig2(Vn) - verts_orig, axis=1))) / scale
            if err_v2 < err_v:
                to_orig, Minv, M_col, err_v = to_orig2, Minv2, M_col2, err_v2
        if err_v > 0.01:
            # 两种约定都对不上 → 产物必然错位，硬中止而不是静默流出
            fail(out_path, "global_transform 反变换自检失败 (err=%.4f)，"
                           "预测数据无法带回输入空间" % err_v)

        # rest 关节（归一化空间）：pose 全局矩阵作用于 input 关节
        def apply_pose(P, pts):
            h = np.concatenate([pts, np.ones((len(pts), 1))], 1)
            r = np.einsum("kij,kj->ki", P, h)
            w = r[:, 3:4]
            w = np.where(np.abs(w) < 1e-9, 1.0, w)   # 齐次除 w（转置误判时 w≠1）
            return r[:, :3] / w

        def t_score(rest):
            """rest 是不是"T 形"的绝对检验：归一化空间为 Y-up，
            标准 rest 里 肩→手 应当水平（|Δy|/臂长 → 0）。
            不同于对称性判据，它不会被"输入姿势本身对称"骗过
            （实测教训：宽 A 站姿下两种矩阵约定的 rest 都近似对称）。"""
            s = []
            for L, R in (("mixamorig:LeftArm", "mixamorig:LeftHand"),
                         ("mixamorig:RightArm", "mixamorig:RightHand")):
                if L in idx_dict and R in idx_dict:
                    v = rest[int(idx_dict[R])] - rest[int(idx_dict[L])]
                    n = np.linalg.norm(v)
                    if n > 1e-6:
                        s.append(abs(float(v[1])) / n)
            return float(np.mean(s)) if s else 1e9

        def sym_err(rest):
            errs = []
            for i, nm in enumerate(names):
                if "Left" not in nm:
                    continue
                rn = nm.replace("Left", "Right")
                if rn not in idx_dict:
                    continue
                j = int(idx_dict[rn])
                l, r = rest[i], rest[j]
                errs.append(np.linalg.norm([-l[0] - r[0], l[1] - r[1], l[2] - r[2]]))
            return float(np.median(errs)) if errs else 1e9

        cand = []
        for P in (pose_n, np.transpose(pose_n, (0, 2, 1))):
            rest = apply_pose(P, joints_n)
            cand.append((t_score(rest), P, rest, apply_pose(P, tails_n)))
        cand.sort(key=lambda c: c[0])
        t_sc, pose_n, rest_n, rest_tails_n = cand[0]
        err_sym = sym_err(rest_n)
        # 骨长仍作 sanity（不用于选约定）
        len_in = np.linalg.norm(tails_n - joints_n, axis=1)
        len_rest = np.linalg.norm(rest_tails_n - rest_n, axis=1)
        err_len = float(np.median(np.abs(len_rest - len_in) / (len_in + 1e-9)))
        # T 形（手臂水平度）是硬条件；对称/骨长是宽松 sanity
        pose_ok = t_sc < 0.25 and err_sym < 0.10 and err_len < 0.10

        # 原始空间产物
        joints_o = to_orig(joints_n)
        tails_o = to_orig(tails_n)
        rest_o = to_orig(rest_n)
        rest_tails_o = to_orig(rest_tails_n)
        # pose 共轭到原始空间：P_orig = Minv @ P @ M_col
        pose_o = np.einsum("ij,kjl,lm->kim", Minv, pose_n, M_col)
        # 自检 3：P_orig 作用于原始空间 input 关节 ≈ 原始空间 rest 关节
        chk = apply_pose(pose_o, joints_o)
        err_p = float(np.median(np.linalg.norm(chk - rest_o, axis=1))) / scale
        pose_ok = pose_ok and err_p < 0.01

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.savez_compressed(
            out_path if out_path.endswith(".npz") else out_path + ".npz",
            verts=verts_orig,                       # (V,3) 原始 glTF 空间（bw 行序参照）
            bw=bw,                                  # (V,K)
            joints=joints_o.astype(np.float32),     # (K,3) 输入姿势关节（原始空间）
            joints_tail=tails_o.astype(np.float32),
            joints_rest=rest_o.astype(np.float32),  # (K,3) T-pose 关节（原始空间）
            joints_rest_tail=rest_tails_o.astype(np.float32),
            pose=pose_o.astype(np.float32),         # (K,4,4) 列向量约定，原始空间
        )
        meta = {
            "bone_names": names,
            "pose_ignore": list(ignore),
            "pose_valid": bool(pose_ok),
            "err_verts": err_v,
            "t_score": t_sc,
            "err_symmetry": err_sym,
            "err_bone_len": err_len,
            "err_pose_joints": err_p,
            "n_verts": int(len(verts_orig)),
            "n_bones": int(K),
        }
        with open(out_path + ".json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print("OK %s" % out_path)
    except SystemExit:
        raise
    except Exception:
        fail(out_path, traceback.format_exc())


if __name__ == "__main__":
    main()
