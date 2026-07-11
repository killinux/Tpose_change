# Make-It-Animatable 无头子进程集成规格

> 来源：对 `jasongzy/Make-It-Animatable@main`（2026-07 抓取）的逐文件源码调研。
> 行号为 main 分支当前行号，允许 ±2 漂移。本插件的 `mia_runner/runner.py` 按本规格实现。

## 0. 总体结论

1. **核心编排是 `app.py::_pipeline`（L1128–1165），生成器**，依次 yield：
   `prepare_input → preprocess → infer → vis → vis_blender → finish`。
2. **可脱离 Gradio 服务器，不能脱离 gradio 包**：各阶段函数返回值以 Gradio 组件对象
   为 key（组件是 `init_blocks()` L1274–1640 建的模块级全局变量）。无头调用前必须
   依次 `init_models()` + `init_blocks()`（只建 Blocks，不 launch，无端口监听）。
   作者在 app.py L1647–1663 留有注释掉的无头示例，即此用法。
3. **结果从传入的 `db = DB()` 数据对象取**（字段定义 L108–141），不从返回值取。
4. **`import app` 本身就有重依赖**：级联导入 `util.dataset_mixamo`（L410–412 导入期
   用 bpy 加载 `data/Mixamo/bones.fbx`）与 `util.dataset_mixamo_additional`
   （L44–46 加载 `bones_vroid.fbx`）。bpy/torch/pytorch3d/gradio/spaces 装好 +
   两个模板 FBX 就位是 import 成功的前提。
5. **auto_rig_pro：只做绑定 + reset_to_rest、不传 animation/retarget 时完全不被
   import**（惰性 import 链逐级核对过），`git clone` 不带 `--recursive` 即可。

## A. 推理环境安装（Windows + RTX 4090 / CUDA 12.x）

Python **必须 3.11**（`bpy==4.3.0` 只有 cp311 轮子）。torch cu121 轮子自带 CUDA
运行时，支持 sm_89，无需装 CUDA Toolkit。

```bat
git clone https://github.com/jasongzy/Make-It-Animatable --single-branch
cd Make-It-Animatable

conda create -n mia python=3.11 -y
conda activate mia

pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.1.2+cu121.html
:: pytorch3d 预编译轮子（MiroPsota 索引，实测存在 pt2.1.2cu121-cp311-win_amd64）
pip install pytorch3d==0.7.7+pt2.1.2cu121 --extra-index-url https://miropsota.github.io/torch_packages_builder
pip install bpy==4.3.0 "gradio>=5.25.0" "numpy~=1.26.4" einops timm PyMCubes matplotlib plyfile potpourri3d shapely spaces "tensorboard~=2.11.2" tqdm trimesh

pip install "huggingface_hub[cli]"
huggingface-cli download jasongzy/Make-It-Animatable --include "output/best/new/*" --local-dir .
huggingface-cli download jasongzy/Make-It-Animatable --include "data/*" --local-dir .
huggingface-cli download jasongzy/Mixamo --repo-type dataset --include bones.fbx bones_vroid.fbx --local-dir data/Mixamo

:: Windows 垫片：app.py L1093–1098 硬编码检查 util/FBX2glTF 存在（只损失 GLB 预览）
type nul > util\FBX2glTF
```

装完目录必须有：`output/best/new/{bw,bw_normal,joints,joints_coarse,pose}.pth`
（≈2.2GB，加载相对路径基准=仓库根，因 `init_models()` L1171 会 `os.chdir` 到仓库根）、
`data/Mixamo/bones.fbx`、`data/Mixamo/bones_vroid.fbx`（import 期必需）、
`data/examples/`（`init_blocks()` L1416 的 gr.Examples 需要）。

## B. 无头调用（本插件采用"方案 1 变体"）

跑完 `vis` 阶段即止（**不进 `vis_blender`**——其 Windows 坑见 F 节，且本插件不需要
它的 FBX 产物），直接从 db 取预测并反变换回原始空间：

```python
import app
app.init_models()      # 5 个权重进 GPU，≈2.2GB 显存起步
app.init_blocks()      # 无头也必须调（输出组件全局变量）
db = app.DB()
app.prepare_input(input_path=ABS_GLB, is_gs=False, db=db, export_temp=True)
# export_temp=True：中间产物写 %TEMP% 而不是输入文件旁（本插件的 job 目录
# 虽是专用目录，但仍选 True 少一层清理负担）
app.preprocess(db=db)
app.infer(input_normal=..., db=db)
app.vis(bw_fix=True, bw_vis_bone="LeftArm", no_fingers=..., db=db)
ignore = app.get_pose_ignore_list(rest_pose_type, ignore_pose_parts)
# 此后（全 numpy，归一化空间）：db.joints (52,3) / db.joints_tail (52,3)
#   / db.bw (V,52) / db.pose (52,4,4 全局 rest 化矩阵) / db.mesh (trimesh)
#   / db.global_transform (pytorch3d Transform3d：原始→归一化)
#   / app.bones_idx_dict_joints (骨名→索引)
```

`_pipeline` 完整签名（如需全程）：`_pipeline(input_path, is_gs=False,
opacity_threshold=0.0, no_fingers=False, rest_pose_type=None,
ignore_pose_parts=None, input_normal=False, bw_fix=True, bw_vis_bone="LeftArm",
reset_to_rest=False, animation_file=None, retarget=True, inplace=True, db=None,
export_temp=False)`，生成器必须耗尽。

姿势先验：`rest_pose_type ∈ {"T-pose","A-pose","大-pose","No"}`（注意"大"是
全角汉字，L979）；`ignore_pose_parts ⊆ {"Fingers","Arms","Legs","Head"}`；
`get_pose_ignore_list` 的基础忽略表必含 `["Hips","Ear","Tail"]`（按"骨名包含
关键字"匹配）。

## C. app_blender.py 参数表（本插件不用，留档备查）

| 参数 | 类型/默认 | 作用 |
|---|---|---|
| `--input_path` | str, required | npz（进程内可直接 dict） |
| `--output_path` | str, required | 只认 .fbx / .blend |
| `--template_path` | str, 默认 None **实际必传** | `data/Mixamo/bones.fbx` |
| `--keep_raw` | flag | 保留模板变换/跳过换轴（app.py 恒 False） |
| `--rest_path` | str | 非空则额外导出 rest GLB |
| `--pose_local` | flag | pose 按局部四元数解释（当前模型恒 False） |
| `--reset_to_rest` | flag | 预测 pose 摆 T → 逐 mesh apply 首个 modifier → armature_apply |
| `--remove_fingers` | flag | 剔除 30 根手指骨（权重并回 Hand），52→22 骨 |
| `--animation_path` / `--retarget` / `--inplace` | | 动画/重定向（触发 auto_rig_pro，本插件不用） |

npz 键：`mesh`（pickled trimesh，归一化空间）、`gs`、`joints`、`joints_tail`、
`bw`、`pose`、`bones_idx_dict`、`pose_ignore_list`。

## D. 输出骨架规格

- 骨名：`mixamorig:` 前缀，Mixamo 标准 52 骨（`MIXAMO_JOINTS`，dataset_mixamo.py
  L31–101）：Hips, Spine, Spine1, Spine2, Neck, Head, L/R Shoulder→Arm→ForeArm→
  Hand→{Thumb,Index,Middle,Ring,Pinky}1-3, L/R UpLeg→Leg→Foot→ToeBase。
  无 HeadTop_End/Toe_End 等末端骨。
- 层级：标准 Mixamo（运行时从模板 bones.fbx 读）。
- 空间：管线内部为 Y-up、Hips 居中、朝向对齐、尺寸归一到约 [-1,1]
  （`get_normalize_transform(keep_ratio=True)` = 相似变换）。**预测产物均在
  归一化空间，与输入原始尺度无关**；原始→归一化的完整变换在
  `db.global_transform`，反变换由 runner 负责。

## E. auto_rig_pro 剥离结论

只做绑定（含 reset_to_rest）时完全不被 import。链条：`enable_arp()`
（blender_utils.py L533–544，惰性）← `retarget()`（L547–560）←
`load_mixamo_anim(do_retarget=True)`（L599）← 仅 `args.animation_path` 非空时。

## F. 已知坑（runner.py 实现须知）

1. import 期加载模板 FBX，缺文件报错误导性强（见 §0.4）。
2. `init_models()` 会 chdir 仓库根 → **一切输入路径用绝对路径**。
3. `util/FBX2glTF` 硬编码 assert（走 vis_blender 才触发；本插件不走）。
4. 非主线程 `vis_blender` 在 Windows 必挂（os.system + POSIX 语法）——runner
   必须主线程（本插件不走 vis_blender，双保险）。
5. **同名 `.ply` 劫持输入**（L547–549）：投喂前确保工作目录干净。
6. 输出在归一化空间（本插件用 global_transform 反变换解决）。
7. 产物写在输入文件旁（L597–601）→ 输入先复制进专用 job 目录。
8. `import spaces` Windows 可用性未确认 → runner 先尝试 import，失败塞 stub
   （app.py 仅用 `@spaces.GPU` 装饰器）。
9. npz 里 None 经 pickle 成 0 维 object 数组，`is not None` 判断恒真（上游 bug，
   本插件自定义产物格式，不受影响）。
10. `_pipeline` 是生成器（@Timing 已适配），全程调用时必须迭代耗尽。
11. `init_blocks()` 需要 `data/examples` 目录存在且非空。
12. 显存：权重 ≈2.2GB + 推理分块（10 万顶点/块）；**每个任务独立子进程，跑完即退**
    （规避 bpy 全局状态残留）。
13. "大-pose" 全角字符：子进程传参统一 UTF-8（本插件 runner 用 ASCII 别名映射）。
14. pytorch3d `Transform3d` 是行向量约定（`p' = p @ M`，translation 在最后一行）；
    转 Blender 列向量约定需转置。runner 内置数值自检（矩阵作用于关节点后与
    预期位置比对），自检不过则降级导出"仅关节位置"让 Blender 侧走 aim 模式。

## 未确认清单

模板 bones.fbx 内部逐骨数值、最终 FBX 绝对单位（本插件不消费 FBX，无影响）、
`spaces` 包 Windows 可导入性（runner 有 stub 兜底）、gradio_client 端点名（不走）。
