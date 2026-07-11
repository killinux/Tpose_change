# -*- coding: utf-8 -*-
"""Tpose_change 纯数值单测（无 Blender 环境可跑）。

stub 掉 bpy/mathutils 后按文件路径加载插件模块，验证：
1. glTF↔Blender 轴变换：点变换与矩阵共轭的一致性；
2. engine_mia._match_weights：精确匹配 + 最近邻兜底 + top-k 重归一；
3. skin.seg_dists：点到线段距离的已知用例；
4. runner 的 pose 约定自检思路：相似变换共轭保骨长。

用法：python test/test_numeric.py   （在任意装了 numpy 的 Python 下）
"""
import importlib.util
import os
import sys
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------- bpy / mathutils 最小 stub ----------

class _FakeMatrix:
    def __init__(self, rows):
        self.a = np.array([list(r) for r in rows], dtype=np.float64)

    def to_4x4(self):
        m = np.eye(4)
        m[:3, :3] = self.a[:3, :3]
        return _FakeMatrix(m)

    def inverted(self):
        return _FakeMatrix(np.linalg.inv(self.a))

    def __matmul__(self, other):
        if isinstance(other, _FakeMatrix):
            return _FakeMatrix(self.a @ other.a)
        return self.a @ np.asarray(other)

    def __array__(self, dtype=None):
        return self.a.astype(dtype) if dtype else self.a

    def __iter__(self):
        return iter(self.a.tolist())


def _install_stubs():
    bpy = types.ModuleType("bpy")
    bpy.data = types.SimpleNamespace(objects={}, collections={}, texts={},
                                     armatures={})
    bpy.context = types.SimpleNamespace()
    bpy.types = types.ModuleType("bpy.types")
    bpy.props = types.ModuleType("bpy.props")
    sys.modules["bpy"] = bpy
    mu = types.ModuleType("mathutils")
    mu.Matrix = _FakeMatrix
    mu.Vector = lambda v: np.asarray(v, dtype=np.float64)
    sys.modules["mathutils"] = mu


def _load(name):
    """按路径加载 Tpose_change.<name>，相对导入经假包解析，不跑真 __init__。"""
    if "Tpose_change" not in sys.modules:
        pkg = types.ModuleType("Tpose_change")
        pkg.__path__ = [ROOT]
        sys.modules["Tpose_change"] = pkg
    spec = importlib.util.spec_from_file_location(
        "Tpose_change.%s" % name, os.path.join(ROOT, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["Tpose_change.%s" % name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_axis_conversion(em):
    """点变换 C·p 与矩阵共轭 C·P·C⁻¹ 必须一致：C(Px) == (CPC⁻¹)(Cx)。"""
    rng = np.random.default_rng(7)
    C = np.asarray(em._C4)[ :3, :3]
    # 随机相似变换 P（旋转+均匀缩放+平移，齐次 4x4）
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0],
                  [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
    P = np.eye(4)
    P[:3, :3] = 1.3 * R
    P[:3, 3] = (0.2, -0.5, 1.1)
    C4 = np.eye(4)
    C4[:3, :3] = C
    Pb = C4 @ P @ np.linalg.inv(C4)
    x = rng.normal(size=(50, 3))
    # 途径1：先 P 后 C
    y1 = (P[:3, :3] @ x.T).T + P[:3, 3]
    y1 = em._gltf_to_blender_pts(y1, np)
    # 途径2：先 C 后 Pb
    xb = em._gltf_to_blender_pts(x, np)
    y2 = (Pb[:3, :3] @ xb.T).T + Pb[:3, 3]
    err = np.abs(y1 - y2).max()
    assert err < 1e-9, "轴共轭不一致 err=%g" % err
    # 点变换本身 = C @ p
    p = rng.normal(size=(10, 3))
    assert np.abs(em._gltf_to_blender_pts(p, np) - (C @ p.T).T).max() < 1e-12
    print("[ok] 轴变换：点变换与矩阵共轭一致")


class _FakeVerts:
    def __init__(self, co):
        self._co = np.asarray(co, np.float32)

    def __len__(self):
        return len(self._co)

    def foreach_get(self, attr, buf):
        buf[:] = self._co.reshape(-1)


class _FakeObj:
    def __init__(self, co, name="m"):
        self.name = name
        self.data = types.SimpleNamespace(vertices=_FakeVerts(co))


def test_match_weights(em):
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(200, 3)).astype(np.float32) * 10
    bw = rng.random((200, 8)).astype(np.float32)
    bw /= bw.sum(1, keepdims=True)
    # 查询 = 打乱的 ref + 3 个扰动点（走最近邻兜底）
    perm = rng.permutation(200)
    q = ref[perm].copy()
    q[:3] += 0.001
    o = _FakeObj(q)
    logs = []
    W, miss = em._match_weights(o, ref, bw, np, lambda m: logs.append(m), top_k=4)
    assert miss == 3, "期望 3 个兜底顶点，得到 %d" % miss
    # 精确匹配的行应与 bw 对应行 top-4 归一后一致
    Wexp = bw[perm].copy()
    part = np.argpartition(Wexp, -4, axis=1)[:, :-4]
    np.put_along_axis(Wexp, part, 0.0, axis=1)
    Wexp /= Wexp.sum(1, keepdims=True)
    err = np.abs(W[3:] - Wexp[3:]).max()
    assert err < 1e-6, "精确匹配行权重不一致 err=%g" % err
    s = W.sum(1)
    assert np.abs(s - 1.0).max() < 1e-5, "top-k 后权重未归一"
    print("[ok] 权重移植：197 精确 + 3 兜底，top-4 归一正确")


def test_match_weights_negzero(em):
    """-0.0 与 0.0 的字节不同——确认实现对含 ±0 的坐标仍能匹配。"""
    ref = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], np.float32)
    q = ref.copy()
    q[0, 0] = -0.0                      # bit 不同、数值相同
    bw = np.eye(2, dtype=np.float32)
    o = _FakeObj(q)
    W, miss = em._match_weights(o, ref, bw, np, lambda m: None, top_k=4)
    assert np.argmax(W[0]) == 0 and np.argmax(W[1]) == 1, "±0 情形匹配错行"
    print("[ok] 权重移植：-0.0/0.0 情形不匹配错行（兜底=%d）" % miss)


def test_seg_dists(sk):
    segs = [(np.array([0.0, 0, 0]), np.array([1.0, 0, 0]))]
    co = np.array([[0.5, 1.0, 0.0],    # 垂足在段内 → 1
                   [2.0, 0.0, 0.0],    # 超出端点 → 1
                   [-3.0, 4.0, 0.0]])  # 到端点 (0,0,0) → 5
    D = sk.seg_dists(co, segs, np)
    exp = np.array([1.0, 1.0, 5.0])
    assert np.abs(D[:, 0] - exp).max() < 1e-6, D[:, 0]
    print("[ok] seg_dists：点到线段距离用例通过")


def test_similarity_conjugation_preserves_length():
    """runner 自检逻辑依据：相似变换共轭后的 pose 仍保骨长。"""
    rng = np.random.default_rng(11)
    th = 0.5
    R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)],
                  [0, np.sin(th), np.cos(th)]])
    M = np.eye(4)
    M[:3, :3] = 2.0 * R                 # 相似变换（含缩放）
    M[:3, 3] = (1, 2, 3)
    P = np.eye(4)                       # 刚体 pose
    P[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    P[:3, 3] = (0.3, 0, -0.2)
    Po = np.linalg.inv(M) @ P @ M
    a = rng.normal(size=3)
    b = a + (0.7, 0, 0)
    ah = np.append(a, 1.0)
    bh = np.append(b, 1.0)
    la = np.linalg.norm((Po @ ah)[:3] - (Po @ bh)[:3])
    assert abs(la - 0.7) < 1e-9, "共轭后骨长变了: %g" % la
    print("[ok] 相似变换共轭保骨长（runner 自检依据成立）")


def main():
    _install_stubs()
    em = _load("engine_mia")
    sk = _load("skin")          # 依赖 .bones → bpy stub
    test_axis_conversion(em)
    test_match_weights(em)
    test_match_weights_negzero(em)
    test_seg_dists(sk)
    test_similarity_conjugation_preserves_length()
    print("ALL PASS")


if __name__ == "__main__":
    main()
