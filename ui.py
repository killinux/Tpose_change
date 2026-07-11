"""Tpose_change.ui — 属性、偏好设置、操作符与 N 面板。"""

import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       StringProperty)
from bpy.types import AddonPreferences, Operator, Panel

from . import bake, engine_geo, engine_mia, fixes, qc, refine
from .core import _log, _log_step, get_rig, merge_fragments, work_meshes
from .pose import normalize_pose, pose_to_a, pose_to_t


def _addon_prefs(context):
    return context.preferences.addons[__package__].preferences


class TposePreferences(AddonPreferences):
    bl_idname = __package__

    mia_python: StringProperty(
        name="MIA Python", subtype='FILE_PATH', default="",
        description="Make-It-Animatable 推理环境的 python.exe"
                    "（安装见 mia_runner/INSTALL.md）")
    mia_root: StringProperty(
        name="MIA 仓库根目录", subtype='DIR_PATH', default="",
        description="Make-It-Animatable 仓库路径（含 app.py 与 output/best/new 权重）")
    mia_timeout: IntProperty(
        name="推理超时(秒)", default=1800, min=60, max=7200)

    def draw(self, context):
        col = self.layout.column()
        col.label(text="AI 引擎（Make-It-Animatable）：不配置则只能用几何引擎")
        col.prop(self, "mia_python")
        col.prop(self, "mia_root")
        col.prop(self, "mia_timeout")


def _selected_meshes(context):
    return [o for o in context.selected_objects if o.type == 'MESH']


def _report_qc(op, context):
    rig = get_rig()
    meshes = work_meshes()
    if not meshes:
        return
    ok, lines = qc.qc_report(rig, meshes, context)
    _log_step("质检")
    for ln in lines:
        _log("  " + ln)
    op.report({'INFO' if ok else 'WARNING'}, lines[-1])


class TPOSE_OT_merge(Operator):
    bl_idname = "tpose.merge_fragments"
    bl_label = "0. 合并碎片件"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("多部件提取件复制合并为单网格并焊接重合顶点——碎片"
                      "边界结构性闭合，肩臂交界不再撕裂（原件不动）。"
                      "合并结果自动选中，直接跑引擎即可")

    weld_dist: FloatProperty(name="焊接距离", default=0.0005, min=0.00005,
                             max=0.01, precision=5, subtype='DISTANCE',
                             description="碎片边界成对重合顶点的焊接阈值")

    def execute(self, context):
        objs = _selected_meshes(context)
        if len(objs) < 2:
            self.report({'ERROR'}, "至少选中 2 个网格")
            return {'CANCELLED'}
        _log_step("合并碎片件")
        try:
            merged = merge_fragments(context, objs, self.weld_dist, _log)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, "已合并为 %s（%d 顶点）"
                    % (merged.name, len(merged.data.vertices)))
        return {'FINISHED'}


class TPOSE_OT_run_full(Operator):
    bl_idname = "tpose.run_full"
    bl_label = "一键原理版 (MIA 全流程)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("实测定型配方：合并碎片→MIA→躯干净化→全局权重正则化→"
                      "姿态归一→烘焙+精修收尾（CS 增量/回正/弹性松弛/落地）。"
                      "肩部柔化自动跳过（正则化取代）。做动画再点\"二遍重绑\"")

    def execute(self, context):
        import numpy as np
        sc = context.scene
        objs = _selected_meshes(context)
        if not objs:
            self.report({'ERROR'}, "先选中人形模型的网格对象")
            return {'CANCELLED'}
        prefs = _addon_prefs(context)
        if not prefs.mia_python or not prefs.mia_root:
            self.report({'ERROR'}, "先在 编辑>偏好设置>插件 里配置 MIA Python 与仓库路径")
            return {'CANCELLED'}
        _log_step("一键原理版")
        try:
            if len(objs) > 1 and sc.tp_merge_first:
                objs = [merge_fragments(context, objs, log=_log)]
            opts = {"pose_prior": sc.tp_pose_prior,
                    "no_fingers": sc.tp_no_fingers,
                    "input_normal": sc.tp_input_normal,
                    "orient": sc.tp_orient,
                    "shoulder_relax": False}   # w_solve 取代肩部柔化
            engine_mia.run_mia(context, objs, prefs, opts, _log)
            rig = get_rig()
            meshes = work_meshes()
            n = fixes.debleed_torso(rig, meshes, context, np, 1.0, _log)
            _log("躯干净化: %d 顶点" % n)
            if sc.tp_fix_islands:
                fixes.fix_islands(rig, meshes, context, np, _log)
            refine.regularize_weights(rig, meshes, np, log=_log)
            normalize_pose(rig, context)
            _log("姿态归一完成（臂±X/腿-Z/颈头+Z，脚不动）")
            res = bpy.ops.tpose.bake_finish()
            if 'FINISHED' in res and sc.tp_auto_rebind:
                res = bpy.ops.tpose.rebind_weights()
        except Exception as e:
            _log("FAILED: %s" % e)
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        return {'FINISHED'} if 'FINISHED' in res else {'CANCELLED'}


class TPOSE_OT_run_mia(Operator):
    bl_idname = "tpose.run_mia"
    bl_label = "AI 一键转 T-pose (MIA)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("选中网格 → 外部进程跑 Make-It-Animatable → Mixamo 骨架+"
                      "神经蒙皮权重落回原网格 → 按预测摆 T-pose（live 预览）。"
                      "任意输入姿势可用。需先在插件偏好设置里配置 MIA 环境")

    def execute(self, context):
        sc = context.scene
        objs = _selected_meshes(context)
        if not objs:
            self.report({'ERROR'}, "先选中人形模型的网格对象")
            return {'CANCELLED'}
        prefs = _addon_prefs(context)
        if not prefs.mia_python or not prefs.mia_root:
            self.report({'ERROR'}, "先在 编辑>偏好设置>插件 里配置 MIA Python 与仓库路径")
            return {'CANCELLED'}
        _log_step("MIA 引擎")
        opts = {"pose_prior": sc.tp_pose_prior,
                "no_fingers": sc.tp_no_fingers,
                "input_normal": sc.tp_input_normal,
                "orient": sc.tp_orient,
                "shoulder_relax": sc.tp_shoulder_relax}
        try:
            engine_mia.run_mia(context, objs, prefs, opts, _log)
        except Exception as e:
            _log("FAILED: %s" % e)
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        _report_qc(self, context)
        if sc.tp_auto_bake:
            try:
                bpy.ops.tpose.bake_rest()
            except RuntimeError as e:
                self.report({'WARNING'}, "自动烘焙失败（预览已保留）: %s" % e)
        return {'FINISHED'}


class TPOSE_OT_run_geo(Operator):
    bl_idname = "tpose.run_geo"
    bl_label = "几何一键转 T-pose (兜底)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("零依赖几何引擎：z 分层估关节 + 体素测地蒙皮 + aim 摆 T。"
                      "仅适合近直立站姿；手贴身/坐蹲请用 MIA 或分步+人工辅助")

    def execute(self, context):
        sc = context.scene
        objs = _selected_meshes(context)
        if not objs:
            self.report({'ERROR'}, "先选中人形模型的网格对象")
            return {'CANCELLED'}
        _log_step("几何引擎（一键）")
        try:
            engine_geo.run_geo(context, objs, method=sc.tp_skin_method,
                               res=sc.tp_voxel_res,
                               protect_cloth=sc.tp_protect_cloth,
                               arm_deg=sc.tp_arm_deg,
                               straighten_legs=sc.tp_straighten_legs,
                               shoulder_relax=sc.tp_shoulder_relax, log=_log)
        except Exception as e:
            _log("FAILED: %s" % e)
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        _report_qc(self, context)
        if sc.tp_auto_bake:
            try:
                bpy.ops.tpose.bake_rest()
            except RuntimeError as e:
                self.report({'WARNING'}, "自动烘焙失败（预览已保留）: %s" % e)
        return {'FINISHED'}


class TPOSE_OT_geo_build(Operator):
    bl_idname = "tpose.geo_build"
    bl_label = "G1. 建骨架(估关节)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("几何引擎分步 1：复制工作副本并按统计落模板骨架（不蒙皮）。"
                      "关节不准就进编辑模式拖，再跑 G2")

    def execute(self, context):
        objs = _selected_meshes(context)
        if not objs:
            self.report({'ERROR'}, "先选中人形模型的网格对象")
            return {'CANCELLED'}
        _log_step("G1 建骨架")
        try:
            rig, meshes = engine_geo.build_rig(context, objs, _log)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        bpy.ops.object.select_all(action='DESELECT')
        rig.select_set(True)
        context.view_layer.objects.active = rig
        self.report({'INFO'}, "骨架已建（%d 骨）— 拖关节后跑 G2" % len(rig.data.bones))
        return {'FINISHED'}


class TPOSE_OT_geo_skin(Operator):
    bl_idname = "tpose.geo_skin"
    bl_label = "G2. 蒙皮"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = "几何引擎分步 2：按当前骨骼位置蒙皮（拖过关节后重跑即可）"

    def execute(self, context):
        from .core import ensure_object_mode
        ensure_object_mode(context)   # 提交骨架编辑模式的关节改动，避免用旧位置蒙皮
        sc = context.scene
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "先跑 G1")
            return {'CANCELLED'}
        _log_step("G2 蒙皮 (%s)" % sc.tp_skin_method)
        try:
            engine_geo.skin_meshes(context, rig, meshes, sc.tp_skin_method,
                                   sc.tp_voxel_res, sc.tp_protect_cloth,
                                   sc.tp_shoulder_relax, _log)
        except Exception as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'INFO'}, "蒙皮完成 — 下一步 G3 摆姿势预览")
        return {'FINISHED'}


class TPOSE_OT_geo_pose(Operator):
    bl_idname = "tpose.geo_pose"
    bl_label = "G3. 摆姿势(预览)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("几何引擎分步 3：手臂链逐骨 aim 到目标角（弯肘一并拉直），"
                      "live 预览不烘焙——看着变形修权重，可反复跑")

    pose: EnumProperty(name="Pose", items=[
        ('T', "T-pose", "手臂水平"),
        ('A', "A-pose", "手臂 ~38° 下垂")], default='T')

    def execute(self, context):
        sc = context.scene
        rig = get_rig()
        if not rig:
            self.report({'ERROR'}, "先跑 G1/G2")
            return {'CANCELLED'}
        _log_step("G3 摆 %s-pose（live）" % self.pose)
        share = 0.25 if sc.tp_shoulder_relax else 0.0
        if self.pose == 'T':
            pose_to_t(rig, arm_deg=sc.tp_arm_deg,
                      straighten_legs=sc.tp_straighten_legs,
                      clavicle_share=share, context=context)
        else:
            pose_to_a(rig, clavicle_share=share, context=context)
        _report_qc(self, context)
        return {'FINISHED'}


class TPOSE_OT_bake_rest(Operator):
    bl_idname = "tpose.bake_rest"
    bl_label = "烘焙为 Rest Pose"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("把当前预览姿势烘焙为新 rest pose（Mysteryem 逐 shape key "
                      "depsgraph 求值算法——任意旋转姿势下 shape keys / drivers 安全）")

    def execute(self, context):
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有可烘焙的骨架/网格（先跑引擎）")
            return {'CANCELLED'}
        _log_step("烘焙 rest pose")
        try:
            bake.apply_pose_as_rest(rig, meshes, context, _log)
        except Exception as e:
            _log("FAILED: %s" % e)
            self.report({'ERROR'}, "烘焙失败（已保持原状）: %s" % e)
            return {'CANCELLED'}
        if context.scene.tp_ground:
            import numpy as np
            zmin = None
            for o in meshes:
                n = len(o.data.vertices)
                if not n:
                    continue
                co = np.empty(n * 3, np.float32)
                o.data.vertices.foreach_get("co", co)
                z = co.reshape(-1, 3)[:, 2].min()
                zmin = z if zmin is None else min(zmin, z)
            if zmin is not None and abs(zmin) > 1e-6:
                rig.location.z -= float(zmin)   # 网格挂在 rig 下，一起落地
                _log("落地: 整体下移 %.4f（脚底贴 z=0）" % float(zmin))
        self.report({'INFO'}, "T-pose 已固化为 rest pose")
        return {'FINISHED'}


class TPOSE_OT_qc(Operator):
    bl_idname = "tpose.qc"
    bl_label = "质检"
    bl_description = "对当前结果打分：手臂水平度/肘残余弯曲/左右对称性/拉伸破面"

    def execute(self, context):
        if not work_meshes():
            self.report({'ERROR'}, "没有工作网格")
            return {'CANCELLED'}
        _report_qc(self, context)
        return {'FINISHED'}


class TPOSE_OT_assign(Operator):
    bl_idname = "tpose.assign_selection"
    bl_label = "选中顶点归给…"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("人工辅助：编辑模式框选问题区（手按髋粘连、被手臂带飞的裙摆），"
                      "强制归给某条骨链或\"非手臂\"")

    target: EnumProperty(name="目标", items=fixes.CHAIN_ITEMS, default='UNARM')

    def execute(self, context):
        import numpy as np
        rig = get_rig()
        ob = context.active_object
        if not rig or not ob or ob.type != 'MESH' or ob not in work_meshes():
            self.report({'ERROR'}, "先让工作副本网格处于激活状态并选中顶点")
            return {'CANCELLED'}
        was_edit = (ob.mode == 'EDIT')
        if was_edit:
            ob.update_from_editmode()
        sel = [v.index for v in ob.data.vertices if v.select]
        if not sel:
            self.report({'ERROR'}, "没有选中的顶点（编辑模式先框选问题区）")
            return {'CANCELLED'}
        if was_edit:
            bpy.ops.object.mode_set(mode='OBJECT')
        counts = fixes.assign_selection(ob, rig, sel, self.target, np)
        if was_edit:
            bpy.ops.object.mode_set(mode='EDIT')
        _log_step("人工修正 %s: %d 顶点 → %s" % (ob.name, len(sel), self.target))
        _log("  " + ", ".join("%s:%d" % kv for kv in sorted(counts.items())))
        self.report({'INFO'}, "已归 %d 顶点 → %s" % (len(sel), self.target))
        return {'FINISHED'}


class TPOSE_OT_debleed_torso(Operator):
    bl_idname = "tpose.debleed_torso"
    bl_label = "躯干净化"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("躯干轴心区（腰/髋/胸核心）的顶点剥掉手臂权重——专治"
                      "叉腰/手按髋姿势下神经权重把髋部的肉分给手骨的泄漏。"
                      "按静置位置判定，不会误伤真手臂（建议先于'剥离拉伸粘连'使用）")

    radius_scale: FloatProperty(name="半径系数", default=1.0, min=0.5, max=2.0,
                                description="躯干圆柱半径 = 0.14×身高×系数")

    def execute(self, context):
        import numpy as np
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有已绑定的工作网格")
            return {'CANCELLED'}
        _log_step("躯干净化 (scale=%.2f)" % self.radius_scale)
        n = fixes.debleed_torso(rig, meshes, context, np, self.radius_scale, _log)
        self.report({'INFO'}, "躯干带剥离 %d 个顶点的手臂权重" % n)
        return {'FINISHED'}


class TPOSE_OT_fix_smears(Operator):
    bl_idname = "tpose.fix_smears"
    bl_label = "剥离拉伸粘连"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("摆姿势后被接触粘连拉出的\"膜\"（按髋的手拖起髋肉），"
                      "自动从手臂骨剥离，循环到收敛")

    ratio: FloatProperty(name="拉伸比阈值", default=2.5, min=1.5, max=8.0)

    def execute(self, context):
        import numpy as np
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有已绑定的工作网格")
            return {'CANCELLED'}
        _log_step("剥离拉伸粘连 (ratio>%.1f)" % self.ratio)
        n = fixes.fix_smears(rig, meshes, context, np, self.ratio, _log)
        self.report({'INFO'}, "已从手臂骨剥离 %d 个粘连顶点" % n)
        return {'FINISHED'}


class TPOSE_OT_fix_islands(Operator):
    bl_idname = "tpose.fix_islands"
    bl_label = "撕裂岛修复"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("摆姿势后出现坏边的岛统一修复：小件整岛刚体化钉主导骨、"
                      "沾臂发丝/布条剥臂归核（头/颈主导+<300 顶点双护栏）、"
                      "大岛撕裂边邻域权重平滑。可迭代重跑到收敛")

    def execute(self, context):
        import numpy as np
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有已绑定的工作网格")
            return {'CANCELLED'}
        _log_step("撕裂岛修复")
        r, s, m = fixes.fix_islands(rig, meshes, context, np, _log)
        self.report({'INFO'}, "刚体化 %d, 剥臂 %d, 平滑 %d 顶点" % (r, s, m))
        return {'FINISHED'}


class TPOSE_OT_smooth(Operator):
    bl_idname = "tpose.smooth_weights"
    bl_label = "平滑权重"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = "全部骨权重平滑，缝合修正后的硬边界"

    factor: FloatProperty(name="强度", default=0.5, min=0.0, max=1.0)
    repeat: IntProperty(name="迭代", default=3, min=1, max=10)

    def execute(self, context):
        meshes = work_meshes()
        if not meshes:
            self.report({'ERROR'}, "没有工作网格")
            return {'CANCELLED'}
        n = fixes.smooth_weights(meshes, context, self.factor, self.repeat)
        _log("平滑了 %d 个网格的权重 (%.2f x%d)" % (n, self.factor, self.repeat))
        self.report({'INFO'}, "平滑了 %d 个网格" % n)
        return {'FINISHED'}


class TPOSE_OT_solve_weights(Operator):
    bl_idname = "tpose.solve_weights"
    bl_label = "全局权重正则化"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("min Σ|w-ŵ|²+λΣ边|wi-wj|² 全局求解：边图平滑项吃掉"
                      "逐顶点神经权重噪声（腋窝瓦楞/肩部折痕根因），"
                      "取代所有局部平滑补丁")

    lam: FloatProperty(name="λ 平滑强度", default=8.0, min=0.5, max=50.0)
    iters: IntProperty(name="迭代", default=80, min=10, max=300)

    def execute(self, context):
        import numpy as np
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有已绑定的工作网格")
            return {'CANCELLED'}
        _log_step("全局权重正则化 (λ=%g, %d 迭代)" % (self.lam, self.iters))
        n = refine.regularize_weights(rig, meshes, np, self.lam, self.iters, _log)
        self.report({'INFO'}, "重写 %d 顶点的权重" % n)
        return {'FINISHED'}


class TPOSE_OT_normalize(Operator):
    bl_idname = "tpose.normalize_pose"
    bl_label = "姿态归一 (T 精修)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("在 MIA 预测姿势基础上逐骨最小旋转精修：手臂链水平 ±X、"
                      "腿链竖直 -Z、颈/头 +Z；脚不动（保留高跟鞋俯仰）。"
                      "把 QC 的臂角/肘弯残余收到 0")

    def execute(self, context):
        rig = get_rig()
        if not rig:
            self.report({'ERROR'}, "没有骨架（先跑引擎）")
            return {'CANCELLED'}
        _log_step("姿态归一")
        normalize_pose(rig, context)
        _report_qc(self, context)
        return {'FINISHED'}


class TPOSE_OT_bake_finish(Operator):
    bl_idname = "tpose.bake_finish"
    bl_label = "烘焙 + 精修收尾"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("原理版收尾：CS 增量（烘焙前求、烘焙后叠，消权重噪声"
                      "折痕）→ 烘焙 rest pose → 绕踝回正 → 弹性松弛（恢复"
                      "原始边长收残余拉伸）→ 落地。各步可用上方开关控制")

    def execute(self, context):
        import numpy as np
        sc = context.scene
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有可烘焙的骨架/网格（先跑引擎）")
            return {'CANCELLED'}
        _log_step("烘焙 + 精修收尾")
        deltas = {}
        if sc.tp_cs_delta:
            deltas = refine.compute_cs_deltas(meshes, context, np, log=_log)
        try:
            res = bpy.ops.tpose.bake_rest()
        except RuntimeError as e:
            self.report({'ERROR'}, "烘焙失败: %s" % e)
            return {'CANCELLED'}
        if 'FINISHED' not in res:
            return {'CANCELLED'}
        for o in meshes:
            d = deltas.get(o.name)
            if d is not None:
                refine.apply_world_displacement(o, d, np)
        if deltas:
            _log("CS 增量已叠加 (%d 网格)" % len(deltas))
        if sc.tp_upright:
            refine.upright(rig, meshes, context, np, log=_log)
        if sc.tp_relax:
            refine.elastic_relax(meshes, context, np, log=_log)
        refine.reground(rig, meshes, context, np, log=_log)
        _report_qc(self, context)
        return {'FINISHED'}


class TPOSE_OT_rebind(Operator):
    bl_idname = "tpose.rebind_weights"
    bl_label = "二遍重绑 (动画级权重)"
    bl_options = {'REGISTER', 'UNDO'}
    bl_description = ("烘焙好的 T-pose 成品再喂 MIA 重出权重并原地替换"
                      "（骨架/几何/姿势全不动）：T-pose 输入在分布内，权重"
                      "天生干净（实测躯干零臂渗漏），自动接全局正则化。"
                      "要做动画/导出 MMD 时用")

    lam: FloatProperty(name="正则化 λ", default=8.0, min=0.5, max=50.0,
                       description="越大越平滑；应变随 λ 单调降但有过平滑陷阱"
                                   "（权重趋于均匀=准刚体），8 是双样本验证默认")

    def execute(self, context):
        import numpy as np
        sc = context.scene
        rig = get_rig()
        meshes = work_meshes()
        if not (rig and meshes):
            self.report({'ERROR'}, "没有已烘焙的工作网格")
            return {'CANCELLED'}
        prefs = _addon_prefs(context)
        if not prefs.mia_python or not prefs.mia_root:
            self.report({'ERROR'}, "先在 编辑>偏好设置>插件 里配置 MIA Python 与仓库路径")
            return {'CANCELLED'}
        _log_step("二遍重绑")
        opts = {"pose_prior": 'NO',
                "no_fingers": sc.tp_no_fingers,
                "input_normal": sc.tp_input_normal}
        try:
            refine.rebind_weights(context, rig, meshes, prefs, opts, np,
                                  self.lam, _log)
        except Exception as e:
            _log("FAILED: %s" % e)
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        if sc.tp_limit4:
            refine.limit_influences(rig, meshes, np, 4, _log)
        self.report({'INFO'}, "二遍权重已替换（含全局正则化%s）"
                    % ("，已限 4 影响" if sc.tp_limit4 else ""))
        return {'FINISHED'}


class TPOSE_PT_main(Panel):
    bl_label = "Tpose Change"
    bl_idname = "TPOSE_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Tpose"

    def draw(self, context):
        sc = context.scene
        layout = self.layout

        box = layout.box()
        box.label(text="AI 引擎（任意姿势）", icon='SHADERFX')
        box.prop(sc, "tp_pose_prior")
        row = box.row(align=True)
        row.prop(sc, "tp_no_fingers")
        row.prop(sc, "tp_input_normal")
        box.prop(sc, "tp_orient")
        box.prop(sc, "tp_merge_first")
        box.operator("tpose.merge_fragments", icon='AUTOMERGE_ON')
        box.operator("tpose.run_full", icon='SHADERFX')
        box.operator("tpose.run_mia", icon='PLAY')

        box = layout.box()
        box.label(text="几何引擎（近直立姿势）", icon='OUTLINER_OB_ARMATURE')
        box.prop(sc, "tp_skin_method", text="蒙皮")
        if sc.tp_skin_method == 'VOXEL':
            box.prop(sc, "tp_voxel_res")
        else:
            box.prop(sc, "tp_protect_cloth")
        box.prop(sc, "tp_arm_deg")
        box.prop(sc, "tp_straighten_legs")
        box.operator("tpose.run_geo", icon='PLAY')
        col = box.column(align=True)
        col.operator("tpose.geo_build")
        col.operator("tpose.geo_skin")
        row = col.row(align=True)
        op = row.operator("tpose.geo_pose", text="G3: T")
        op.pose = 'T'
        op = row.operator("tpose.geo_pose", text="G3: A")
        op.pose = 'A'

        box = layout.box()
        box.label(text="修正与收尾", icon='TOOL_SETTINGS')
        box.operator("tpose.qc", icon='CHECKMARK')
        box.operator("tpose.debleed_torso", icon='OUTLINER_OB_META')
        box.operator("tpose.fix_smears", icon='SCULPTMODE_HLT')
        box.operator("tpose.fix_islands", icon='STICKY_UVS_DISABLE')
        box.operator_menu_enum("tpose.assign_selection", "target",
                               text="选中顶点归给…", icon='GROUP_VERTEX')
        box.operator("tpose.smooth_weights", icon='MOD_SMOOTH')
        box.operator("tpose.solve_weights", icon='MOD_VERTEX_WEIGHT')
        box.operator("tpose.normalize_pose", icon='CON_ROTLIKE')
        layout.prop(sc, "tp_shoulder_relax")
        layout.prop(sc, "tp_ground")
        layout.prop(sc, "tp_auto_bake")
        layout.operator("tpose.bake_rest", icon='ARMATURE_DATA')

        box = layout.box()
        box.label(text="精修收尾 / 动画", icon='MODIFIER')
        row = box.row(align=True)
        row.prop(sc, "tp_cs_delta")
        row.prop(sc, "tp_upright")
        row.prop(sc, "tp_relax")
        box.operator("tpose.bake_finish", icon='ARMATURE_DATA')
        row = box.row(align=True)
        row.prop(sc, "tp_auto_rebind")
        row.prop(sc, "tp_fix_islands")
        box.prop(sc, "tp_limit4")
        box.operator("tpose.rebind_weights", icon='MOD_VERTEX_WEIGHT')


CLASSES = (TposePreferences, TPOSE_OT_merge, TPOSE_OT_run_full,
           TPOSE_OT_run_mia, TPOSE_OT_run_geo,
           TPOSE_OT_geo_build, TPOSE_OT_geo_skin, TPOSE_OT_geo_pose,
           TPOSE_OT_bake_rest, TPOSE_OT_qc, TPOSE_OT_debleed_torso,
           TPOSE_OT_assign, TPOSE_OT_fix_smears, TPOSE_OT_fix_islands,
           TPOSE_OT_smooth,
           TPOSE_OT_solve_weights, TPOSE_OT_normalize, TPOSE_OT_bake_finish,
           TPOSE_OT_rebind, TPOSE_PT_main)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    sc = bpy.types.Scene
    sc.tp_pose_prior = EnumProperty(
        name="姿势先验", default='NO',
        description="已知输入大致姿势时给 MIA 提示，可提高 pose-to-rest 稳定性",
        items=[('NO', "未知/任意", "不给先验"),
               ('T', "近 T-pose", ""), ('A', "近 A-pose", ""),
               ('BIG', "近 大-pose", "手臂高举")])
    sc.tp_no_fingers = BoolProperty(
        name="不要手指骨", default=False,
        description="手指权重并回手骨（手指姿势混乱的提取件建议勾选）")
    sc.tp_input_normal = BoolProperty(
        name="法线增强", default=False,
        description="MIA 的法线增强模式（网格法线干净时可提高权重质量）")
    sc.tp_skin_method = EnumProperty(
        name="蒙皮", default='VOXEL',
        items=[('VOXEL', "体素测地", "实心雕像 BFS；重叠游戏网格最优"),
               ('RIGID', "欧氏最近骨", "快速回退")])
    sc.tp_voxel_res = IntProperty(name="体素分辨率", default=112, min=48, max=192)
    sc.tp_protect_cloth = BoolProperty(
        name="保护布料", default=True,
        description="RIGID 蒙皮时把独立披风/裙网格整体禁入手臂骨")
    sc.tp_arm_deg = FloatProperty(
        name="T 手臂角", default=0.0, min=0.0, max=95.0,
        description="与竖直的夹角；0=自动(82°——完全水平的 90° 常顶进肩部)")
    sc.tp_straighten_legs = BoolProperty(
        name="拉直腿", default=False,
        description="把大腿/小腿 aim 到竖直（contrapposto 站姿矫正）")
    sc.tp_shoulder_relax = BoolProperty(
        name="肩部柔化", default=True,
        description="蒙皮后柔化手臂/锁骨权重过渡带 + 锁骨分担 25% 抬臂旋转，"
                    "消除肩头折痕/塌陷")
    sc.tp_orient = BoolProperty(
        name="自动转正", default=True,
        description="按预测关节把躺倒/歪斜/背对的模型旋到标准朝向"
                    "（上=+Z、正面=-Y、左=+X，MMD 惯例）；已站正则不动")
    sc.tp_ground = BoolProperty(
        name="烘焙后落地", default=True,
        description="烘焙 rest pose 后整体下移，让脚底贴 z=0")
    sc.tp_auto_bake = BoolProperty(
        name="完成后自动烘焙 rest pose", default=False,
        description="不勾选则停在 live 预览，检查/修正后手动烘焙（推荐）")
    sc.tp_merge_first = BoolProperty(
        name="多件先合并", default=True,
        description="一键原理版流程中，多个选中网格先合并焊接为单网格"
                    "（碎片提取件推荐——交界不撕裂；分件模型要保持独立可关）")
    sc.tp_cs_delta = BoolProperty(
        name="CS 增量", default=True,
        description="烘焙时叠加 Corrective Smooth(1.0/30/长度加权) 形变增量，"
                    "消权重噪声折痕（实测应变均值再降 ~20%）")
    sc.tp_upright = BoolProperty(
        name="回正", default=True,
        description="烘焙后绕踝中点把身体前后倾转正（颈回到踝正上方）")
    sc.tp_relax = BoolProperty(
        name="弹性松弛", default=True,
        description="恢复原始边长的约束投影，收掉摆姿势残余拉伸（只动畸变区，"
                    "权重不碰）")
    sc.tp_limit4 = BoolProperty(
        name="限 4 影响 (MMD)", default=False,
        description="二遍重绑后每顶点只留 top-4 骨骼影响并重归一——"
                    "MMD/游戏格式(BDEF4)导出必需")
    sc.tp_auto_rebind = BoolProperty(
        name="自动二遍重绑", default=False,
        description="一键原理版烘焙后自动跑二遍重绑（动画级权重一步到位）")
    sc.tp_fix_islands = BoolProperty(
        name="撕裂岛自动修复", default=False,
        description="一键原理版在净化后自动跑撕裂岛修复"
                    "（多部件/碎件模型建议开；合并路线一般用不上）")


def unregister():
    sc = bpy.types.Scene
    for p in ("tp_pose_prior", "tp_no_fingers", "tp_input_normal",
              "tp_skin_method", "tp_voxel_res", "tp_protect_cloth",
              "tp_arm_deg", "tp_straighten_legs", "tp_shoulder_relax",
              "tp_orient", "tp_ground", "tp_auto_bake", "tp_merge_first",
              "tp_cs_delta", "tp_upright", "tp_relax", "tp_limit4",
              "tp_auto_rebind", "tp_fix_islands"):
        delattr(sc, p)
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
