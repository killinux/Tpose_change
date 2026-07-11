"""Tpose_change.bake — 把当前姿势烘焙为新 rest pose（shape keys 安全）。

实现业内当前最优的 Mysteryem 算法（Cats PR#438 / Apply Pose as Rest Pose Plus 同源）：
对每个 shape key 用 show_only_shape_key 钉住，经 depsgraph 求值 armature 变形，
foreach_get/set 回写绝对坐标，最后 pose.armature_apply 落盘 rest pose。

为什么不用旧路子：
- "把姿势存成临时 shape key 再反转"（旧 Cats）：旋转姿势下 shape keys 全毁；
- "备份删除 → 烘焙 → 按原始偏移复原"（Convert_to_MMD5 align.py 现行）：
  旋转区域的 delta 不跟随变换，靠"表情 key 集中在脸部"侥幸成立；
- "逐 key 复制对象再合并"（przemir 系）：慢，且重建 key 会丢 drivers。
本算法原地改写 co，drivers / 滑条范围 / relative_key 关系天然全保留。

实现细节坑（源自对 Plus 插件的源码调研）：
- 带 vertex_group 掩码的 key：钉住求值时掩码已生效，回放时还会再掩一次
  （双重掩码）——捕获期间临时摘掉掩码，捕获后恢复；
- 非 armature 的修改器在捕获期间全部关 viewport（改拓扑的修改器会破坏
  顶点数一致性），捕获后恢复；
- 多用户 mesh data 先 single-user 化，否则烘焙会波及共享者。

结构：两阶段。阶段 1 只捕获（capture_mesh，零写入），任一网格失败则整体
中止、场景无任何改动；阶段 2 统一写回 + armature_apply。
"""

import bpy

from .core import _log


def _armature_mods(o, rig):
    return [m for m in o.modifiers if m.type == 'ARMATURE' and m.object == rig]


def _capture_eval_co(o, context, np):
    """当前状态下经 depsgraph 求值，返回顶点坐标数组 (N,3)。"""
    context.view_layer.update()
    dg = context.evaluated_depsgraph_get()
    eval_ob = o.evaluated_get(dg)
    me = eval_ob.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    eval_ob.to_mesh_clear()
    return co.reshape(-1, 3)


def capture_mesh(o, rig, context, np):
    """阶段 1：捕获 rig 当前姿势对网格 o（及其全部 shape keys）的变形结果。

    只读不写。返回 {key_name 或 None(无键网格): (N,3)}；
    网格无指向 rig 的 armature modifier 时返回 None（跳过）。
    顶点数不一致时抛 RuntimeError。"""
    mods_arm = _armature_mods(o, rig)
    if not mods_arm:
        return None
    if o.name not in context.view_layer.objects:
        # 集合被排除出 view layer 的对象 depsgraph 不求值，且 hide_set 会抛错
        raise RuntimeError("%s 不在当前 view layer（所在集合被排除），无法求值烘焙"
                           % o.name)
    n_verts = len(o.data.vertices)

    # 捕获期间：只留指向 rig 的 armature modifier 开 viewport；
    # 隐藏对象不进 depsgraph（会静默捕获到未变形坐标），临时取消隐藏
    saved_vis = {m.name: m.show_viewport for m in o.modifiers}
    for m in o.modifiers:
        m.show_viewport = m in mods_arm
    saved_hide_vp = o.hide_viewport
    saved_hide = o.hide_get()
    o.hide_viewport = False
    o.hide_set(False)

    try:
        sk = o.data.shape_keys
        if not sk or not sk.key_blocks:
            baked = _capture_eval_co(o, context, np)
            if len(baked) != n_verts:
                raise RuntimeError("%s: 求值后顶点数变化（%d→%d）"
                                   % (o.name, n_verts, len(baked)))
            return {None: baked}

        saved_show_only = o.show_only_shape_key
        saved_active = o.active_shape_key_index
        saved_vg = {kb.name: kb.vertex_group for kb in sk.key_blocks}
        saved_mute = {kb.name: kb.mute for kb in sk.key_blocks}
        captured = {}
        try:
            o.show_only_shape_key = True
            for i, kb in enumerate(sk.key_blocks):
                if kb.vertex_group:
                    kb.vertex_group = ""      # 防双重掩码
                if kb.mute:
                    kb.mute = False           # muted key 钉住求值会回退 basis，
                                              # 直接毁掉该 key 的数据
                o.active_shape_key_index = i
                baked = _capture_eval_co(o, context, np)
                if len(baked) != n_verts:
                    raise RuntimeError("%s: shape key '%s' 求值后顶点数变化"
                                       % (o.name, kb.name))
                captured[kb.name] = baked
        finally:
            for kb in sk.key_blocks:
                vg = saved_vg.get(kb.name)
                if vg:
                    kb.vertex_group = vg
                if saved_mute.get(kb.name):
                    kb.mute = True
            o.show_only_shape_key = saved_show_only
            o.active_shape_key_index = saved_active
        return captured
    finally:
        for m in o.modifiers:
            if m.name in saved_vis:
                m.show_viewport = saved_vis[m.name]
        o.hide_viewport = saved_hide_vp
        o.hide_set(saved_hide)


def write_mesh(o, captured):
    """阶段 2：把捕获结果写进网格。返回写入的 shape key 数。"""
    real_users = o.data.users - (1 if o.data.use_fake_user else 0)
    if real_users > 1:
        o.data = o.data.copy()          # single-user 化，避免波及共享 mesh 的对象
    sk = o.data.shape_keys
    if None in captured:                # 无 shape keys 网格
        o.data.vertices.foreach_set("co", captured[None].reshape(-1))
        o.data.update()
        return 0
    for kb in sk.key_blocks:
        if kb.name in captured:
            kb.data.foreach_set("co", captured[kb.name].reshape(-1))
    ref = sk.reference_key
    if ref and ref.name in captured:    # 基础网格顶点对齐 reference key
        o.data.vertices.foreach_set("co", captured[ref.name].reshape(-1))
    o.data.update()
    return len(captured)


def apply_pose_as_rest(rig, meshes, context=None, log=None):
    """当前姿势 → 新 rest pose。

    阶段 1 全量捕获（任一失败整体中止，场景零改动）；
    阶段 2 统一写回 + pose.armature_apply。"""
    import numpy as np
    ctx = context or bpy.context
    log = log or _log

    if ctx.object and ctx.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    all_captured = []
    for o in meshes:
        captured = capture_mesh(o, rig, ctx, np)
        if captured is None:
            log("  %s: 无指向 rig 的 armature modifier，跳过" % o.name)
            continue
        all_captured.append((o, captured))

    # 先确认 rig 可进 pose mode（可见/可激活），再动网格——
    # 避免网格写完后 armature_apply 环节才失败，破坏"失败即零改动"
    if rig.name not in ctx.view_layer.objects:
        raise RuntimeError("骨架 %s 不在当前 view layer（所在集合被排除），无法应用 rest pose"
                           % rig.name)
    rig.hide_viewport = False
    rig.hide_set(False)
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True)
    ctx.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.object.mode_set(mode='OBJECT')

    total_keys = 0
    for o, captured in all_captured:
        nkeys = write_mesh(o, captured)
        total_keys += nkeys
        log("  baked %s%s" % (o.name, " (%d shape keys)" % nkeys if nkeys else ""))

    ctx.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    log("rest pose applied (%d meshes, %d shape keys preserved)"
        % (len(all_captured), total_keys))
