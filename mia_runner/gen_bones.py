# -*- coding: utf-8 -*-
"""生成 MIA 需要的模板 FBX（bones.fbx / bones_vroid.fbx）。

背景：官方模板在门控数据集 jasongzy/Mixamo 里（需要人工批准）。经源码核实
（dataset_mixamo.py build_skeleton L380-396），import 期只从模板读取
**骨名 + 父子关系**（不读位置/矩阵），因此按 MIXAMO_JOINTS 清单程序化生成
的骨架完全等价。用 mia_env 的 bpy 4.3 运行：
  E:\\tools\\mia_env\\Scripts\\python.exe gen_bones.py E:\\tools\\Make-It-Animatable\\data\\Mixamo
"""
import sys

import bpy

PREFIX = "mixamorig:"


def parents_map(additional=False):
    # 注意：MIXAMO_JOINTS 恰好 52 骨（HeadTop_End / 指尖4 / Toe_End 在源码里
    # 是被注释掉的）；模板里也绝不能有字典外的骨——build_skeleton 对
    # "在字典的兄弟骨旁边出现字典外骨"会 KeyError（vroid 版兔耳挂 Head 时
    # HeadTop_End 就炸了，实测教训）。
    p = {"Hips": None, "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1",
         "Neck": "Spine2", "Head": "Neck"}
    for s in ("Left", "Right"):
        p["%sShoulder" % s] = "Spine2"
        p["%sArm" % s] = "%sShoulder" % s
        p["%sForeArm" % s] = "%sArm" % s
        p["%sHand" % s] = "%sForeArm" % s
        for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            p["%sHand%s1" % (s, f)] = "%sHand" % s
            for k in (2, 3):
                p["%sHand%s%d" % (s, f, k)] = "%sHand%s%d" % (s, f, k - 1)
        p["%sUpLeg" % s] = "Hips"
        p["%sLeg" % s] = "%sUpLeg" % s
        p["%sFoot" % s] = "%sLeg" % s
        p["%sToeBase" % s] = "%sFoot" % s
    if additional:
        # dataset_mixamo_additional.py 的 ADDITIONAL_JOINTS
        p["LRabbitEar2"] = "Head"
        p["RRabbitEar2"] = "Head"
        p["FoxTail1"] = "Hips"
        for k in (2, 3, 4, 5):
            p["FoxTail%d" % k] = "FoxTail%d" % (k - 1)
    return p


# 与 MIXAMO_JOINTS 相同的枚举顺序（Hips…Head 链、左手、右手、左腿、右腿）
def ordered_names(additional=False):
    names = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
    for s in ("Left", "Right"):
        names += ["%sShoulder" % s, "%sArm" % s, "%sForeArm" % s, "%sHand" % s]
        for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            names += ["%sHand%s%d" % (s, f, k) for k in (1, 2, 3)]
    for s in ("Left", "Right"):
        names += ["%sUpLeg" % s, "%sLeg" % s, "%sFoot" % s, "%sToeBase" % s]
    if additional:
        names += ["LRabbitEar2", "RRabbitEar2",
                  "FoxTail1", "FoxTail2", "FoxTail3", "FoxTail4", "FoxTail5"]
    return names


def build_and_export(path, additional):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    arm = bpy.data.armatures.new("Armature")
    rig = bpy.data.objects.new("Armature", arm)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    par = parents_map(additional)
    names = ordered_names(additional)
    made = {}

    def depth(n):
        d = 0
        while par.get(n):
            d += 1
            n = par[n]
        return d

    for i, n in enumerate(names):
        b = arm.edit_bones.new(PREFIX + n)
        # 位置无语义（import 只读层级），给个不重叠的布局即可
        b.head = (0.05 * i, 0.0, 0.2 * depth(n))
        b.tail = (0.05 * i, 0.1, 0.2 * depth(n))
        made[n] = b
    for n in names:
        if par.get(n):
            made[n].parent = made[par[n]]
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.export_scene.fbx(filepath=path, use_selection=False,
                             add_leaf_bones=False, bake_anim=False)
    print("WROTE", path, len(names), "bones")


if __name__ == "__main__":
    import os
    outdir = sys.argv[-1]
    os.makedirs(outdir, exist_ok=True)
    build_and_export(os.path.join(outdir, "bones.fbx"), additional=False)
    build_and_export(os.path.join(outdir, "bones_vroid.fbx"), additional=True)
    print("DONE")
