"""Tpose_change.core — 常量、日志与共享工具。

插件目标：无骨骼、任意姿势的人形网格 → T-pose（附标准骨架与蒙皮权重）。
双引擎：engine_mia（AI 主路线，外部进程跑 Make-It-Animatable）
      + engine_geo（几何兜底，继承 nr_assemble/rig_ta.py 已验证资产）。
"""

import bpy

ADDON_NAME = "Tpose_change"
RIG_NAME = "TP_Rig"
WORK_COLL = "TP_Work"        # 工作副本集合（原网格不动，所有操作在副本上）
LOG_NAME = "Tpose_change.log"

_log_lines = []


def _log(msg):
    """写入内嵌文本日志（Blender 文本编辑器可查），同时打印到控制台。"""
    print("[Tpose] %s" % msg)
    _log_lines.append(str(msg))
    txt = bpy.data.texts.get(LOG_NAME)
    if txt is None:
        txt = bpy.data.texts.new(LOG_NAME)
    txt.write(str(msg) + "\n")


def _log_step(title):
    _log("=" * 8 + " " + title + " " + "=" * 8)


def ensure_object_mode(context=None):
    ctx = context or bpy.context
    if ctx.object and ctx.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')


def bbox_diag(o):
    """世界空间包围盒对角线长度。"""
    from mathutils import Vector
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    mn = Vector((min(p[i] for p in pts) for i in range(3)))
    mx = Vector((max(p[i] for p in pts) for i in range(3)))
    return (mx - mn).length


def get_work_collection(create=True):
    coll = bpy.data.collections.get(WORK_COLL)
    if coll is None and create:
        coll = bpy.data.collections.new(WORK_COLL)
        bpy.context.scene.collection.children.link(coll)
    return coll


def clear_work_collection():
    """清空工作集合与既有 rig（可重复运行）。"""
    coll = bpy.data.collections.get(WORK_COLL)
    if coll:
        for ob in list(coll.all_objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(coll)
    rig = bpy.data.objects.get(RIG_NAME)
    if rig:
        bpy.data.objects.remove(rig, do_unlink=True)


def duplicate_to_work(objs, log=None):
    """把选中网格复制进工作集合，世界变换烘进顶点（原件不动）。

    返回副本列表。跳过"又大又稀"的场景横跨碎带（散点债务会在摆姿势时被
    随机骨骼抻成大片——与 nr_assemble 的散点守卫同一经验）。
    """
    import statistics
    log = log or (lambda m: None)
    ensure_object_mode()
    clear_work_collection()
    coll = get_work_collection()
    meshes = [o for o in objs if o.type == 'MESH']
    skip = set()
    if len(meshes) >= 4:
        diags = {o: bbox_diag(o) for o in meshes}
        dens = {o: len(o.data.vertices) / max(diags[o], 1e-6) for o in meshes}
        md = statistics.median(diags.values())
        dd = statistics.median(dens.values())
        if md > 0:
            skip = {o for o in meshes if diags[o] > 3.0 * md and dens[o] < dd / 10.0}
    copies = []
    for o in meshes:
        if o in skip:
            log("跳过场景横跨稀疏碎带: %s (%d verts)" % (o.name, len(o.data.vertices)))
            continue
        nd = o.data.copy()
        # shape_keys=True：不带它时只动基础顶点、shape key 数据留在旧空间，
        # 带形态键的模型会在导出/权重匹配处错位
        nd.transform(o.matrix_world, shape_keys=True)
        no = bpy.data.objects.new(o.name + ".tp", nd)
        coll.objects.link(no)
        copies.append(no)
    return copies


def merge_fragments(context, objs, dist=0.0005, log=None):
    """碎片提取件合并为单网格：复制(世界变换烘入)→join→焊接重合顶点。

    碎片边界是成对重合顶点——MIA 逐顶点赋权两侧不一致，连通性修复
    跨不过未焊接边界（第五样本肩臂交界撕裂的根因）。合并+焊接（0.5mm）
    后交界结构性闭合，权重平滑/弹性松弛都能跨过去。原件不动，
    返回新对象 <激活对象名>_merged（已选中并激活，可直接跑引擎）。"""
    import bmesh
    log = log or (lambda m: None)
    ensure_object_mode(context)
    meshes = [o for o in objs if o.type == 'MESH']
    if len(meshes) < 2:
        raise RuntimeError("至少选中 2 个网格才需要合并")
    base = context.view_layer.objects.active
    base_name = base.name if (base and base in meshes) else meshes[0].name
    # 合并件放专用集合（放场景根会渲染排除不掉、也碍视线）
    src_coll = bpy.data.collections.get("TP_Src")
    if src_coll is None:
        src_coll = bpy.data.collections.new("TP_Src")
        context.scene.collection.children.link(src_coll)
    copies = []
    for o in meshes:
        nd = o.data.copy()
        nd.transform(o.matrix_world, shape_keys=True)
        no = bpy.data.objects.new(o.name + ".mg", nd)
        src_coll.objects.link(no)
        copies.append(no)
    bpy.ops.object.select_all(action='DESELECT')
    for c in copies:
        c.select_set(True)
    context.view_layer.objects.active = copies[0]
    bpy.ops.object.join()
    merged = copies[0]
    merged.name = base_name + "_merged"
    merged.data.name = merged.name
    bm = bmesh.new()
    bm.from_mesh(merged.data)
    nv0 = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=dist)
    bm.to_mesh(merged.data)
    bm.free()
    merged.data.update()
    log("合并 %d 件 → %s: 焊接 %d 重合顶点 (%d→%d)"
        % (len(meshes), merged.name, nv0 - len(merged.data.vertices),
           nv0, len(merged.data.vertices)))
    bpy.ops.object.select_all(action='DESELECT')
    merged.select_set(True)
    context.view_layer.objects.active = merged
    return merged


def work_meshes():
    coll = bpy.data.collections.get(WORK_COLL)
    if not coll:
        return []
    return [o for o in coll.all_objects if o.type == 'MESH']


def get_rig():
    return bpy.data.objects.get(RIG_NAME)
