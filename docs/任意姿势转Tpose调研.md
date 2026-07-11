# 任意姿势模型 → T-pose：深度调研与技术选型（2026-07）

> 目标：为新 Blender 插件 **Tpose_change** 选定"行业最优"方案——输入**无骨骼、任意姿势**的人形网格
> （游戏提取件 / XPS / 扫描 / 雕刻），一键输出 **T-pose** 网格（附标准骨架与蒙皮权重）。
>
> 调研方法：两路多 agent 深度调研（共 207 个检索/抓取/对抗验证 agent，每条结论
> 3 票对抗核验，未过验证的论断已剔除）+ 对两个头部开源项目（Make-It-Animatable、
> UniRig）的仓库级尽调（含 issues 实测反馈与源码级集成规格）+ 对既有代码资产
> （`nr_assemble/rig_ta.py`、`Convert_to_MMD5/convert/align.py`）的源码对照。

---

## 0. TL;DR 选型结论

| 定位 | 方案 | 理由 |
|---|---|---|
| **主路线** | **Make-It-Animatable（MIA，CVPR 2025 Highlight）本地推理，外部进程调用** | 目前**唯一**把"任意输入姿势 → 标准 rest pose（T/A）+ Mixamo 52 骨 + 蒙皮权重"做成**模型直接输出**的开源方案；代码 MIT + 权重 Apache-2.0，许可干净；Windows + 16GB 4090 可跑，核心推理秒级 |
| **兜底路线** | **纯几何启发式引擎（继承 rig_ta.py v1 资产并升级）** | 无 GPU / 推理环境未装 / MIA 翻车时可用；z 分层关节估计 + 体素测地蒙皮 + aim 摆姿势已实战验证，缺点是仅适合近直立姿势 |
| **烘焙环节**（两条路线共用） | **Mysteryem 逐 shape key depsgraph 求值算法**（Cats PR#438 / Apply Pose as Rest Pose Plus 同源） | 业内当前最优：任意旋转姿势下保住 shape keys；替换现有"备份删除→按原偏移复原"的近似做法 |
| **不推荐** | UniRig / SkinTokens、Mixamo / AccuRig、SMPL 拟合、skeleton-free 论文法 | 见 §4 逐条排除理由 |

**一句话**：AI 时代确实出现了"全自动银弹"的候选——MIA 的 pose-to-rest 是网络直接预测的，
恰好补上 2026-07-04 旧调研（`ninja_ripper/docs/tpose-rigging.md`）里"业界没有全自动银弹"的缺口；
但它有明确的失败面（极端姿势翻车实例、裙/发无专属骨、项目停更），所以插件必须做成
**"AI 主引擎 + 几何兜底 + 人工辅助修正"三层**，而不是赌单一方案。

---

## 1. 问题定义与约束

- **输入**：无骨骼的人形网格。典型来源是 Ninja Ripper 抓帧装配件（`.nr` 的
  BLENDINDICES/BLENDWEIGHTS 是退化的 2 骨调色板，等于没有骨架）、XPS 静态件、扫描件。
  常见脏数据：**多个分离部件**（头/身/发/配件各一个 mesh）、非流形、三角汤、重复顶点、
  重叠网格（衣服叠皮肤叠护甲）、任意姿势（含手贴身、坐蹲、持械）。
- **输出**：T-pose 网格；**最好同时得到标准命名骨架 + 蒙皮权重**（下游 Convert_to_MMD5
  转 MMD、或导出 XPS 都直接受益）。
- **运行环境**：Blender 3.6.15（Windows 11，i9-14900HX / RTX 4090 Laptop 16GB）。
  → **本地 GPU 推理可行**；插件采用"Blender 内 UI + 外部推理进程"架构即可隔离依赖。
- **既有资产**（可继承，不重造轮子）：
  - `nr_assemble/rig_ta.py`：z 分层统计估关节 → 19 骨模板 → 体素测地蒙皮（solid-statue
    BFS，免费的 voxel-heat 等价物，0.5s/模型）→ aim 旋转摆 T/A → 烘焙；外加
    Assign-selection / Fix-smears / Smooth 三件人工修正工具。**能力边界已实测**：
    只适合近直立站姿，手贴身帧必翻车。
  - `Convert_to_MMD5/convert/align.py`：姿态旋转→烘焙 rest pose 的成熟代码
    （复制 armature modifier 置顶 → modifier_apply → armature_apply），
    但 shape keys 处理是"备份删除→按**原始偏移**复原"——旋转区域的 delta 不会跟着变换，
    面部 morph 碰巧不受手臂旋转影响才没出事（§5 给出正解）。

---

## 2. 四条技术路线总览

| 路线 | 代表 | 解决什么 | 对"任意姿势"输入 | 结论 |
|---|---|---|---|---|
| ① AI 自动绑定 + 内置姿势归一化 | **Make-It-Animatable** | 骨架+权重+**pose-to-rest 变换**一次出 | **核心卖点**（论文明确对比 Mixamo/Anything World 只支持近 T/A 输入） | ✅ **主路线** |
| ② AI 自动绑定（就地绑定，不归一化） | UniRig、SkinTokens、RigNet | 骨架+权重（**绑定姿势=输入姿势**） | 姿势增强训练，但 repose 完全靠下游自己解 | ❌ 缺关键一环（§4.1） |
| ③ 商业自动绑定工具 | Mixamo、AccuRig、Anything World | 云端/GUI 自动绑定 | **要求近 T/A 输入**，任意姿势翻车或需手动标记 | ❌ 不可嵌入且姿势要求本末倒置（§4.2） |
| ④ 参数化模板拟合 | SMPL/SMPL-X + SMPLify 系、R3DS Wrap | 拟合人体模板后 zero-pose 重摆 | 扫描界标准流程 | ❌ 对动漫/着装/风格化角色不适配（§4.3） |
| ⑤ 纯几何启发式 | rig_ta.py v1、（无外部依赖） | 模板骨架落位 + 蒙皮 + aim 摆姿势 | 仅近直立姿势 | ✅ **兜底路线** |

> 另有两类学术方法在调研中被验证为不可落地：skeleton-free 姿势迁移与隐式场
> canonicalization（研究代码脆弱、无产品化实现）；"渲染→2D/3D 姿态估计→反推骨架"
> 组合链路误差层层放大，业内无人用它做生产工具（§4.4）。

---

## 3. 主路线深评：Make-It-Animatable

仓库 `jasongzy/Make-It-Animatable`（424★），CVPR 2025 Highlight，作者郭之洋（USTC/腾讯）等。

### 3.1 功能核实（与本需求逐点对齐）

- **输入**：`.glb/.obj/.fbx/.ply`。网格经 `trimesh.load(force="mesh")` 拍平采样做预测，
  **多部件网格可行**（预测用合并采样点云，最终绑定加载原始文件，材质/纹理保留）。
- **输出**：**Mixamo 标准 52 骨**（含手指，骨名 `mixamorig:Hips` 系）+ 逐顶点权重 +
  **每骨 6-DoF pose-to-rest 变换**（ortho6d/双四元数，网络直接预测）。
  `app_blender.py --reset_to_rest` 用 `bpy.ops.pose.armature_apply` 把预测姿态固化为
  新 rest pose——**"任意姿势 → T-pose"是它的内建产物，不是后处理**。
- **姿势先验**：UI 提供 T-pose / A-pose / 大-pose / 无 四档输入先验辅助，可作为插件参数透出。
- **速度**：核心推理 <1s（百万面 <3s）；端到端含 Blender 绑定导出为十秒~分钟级。
- **无头调用**：`app.py` 的管线函数可直接 import（Gradio 只是壳）；Blender 端本来就是
  子进程 CLI。第三方 ComfyUI-UniRig 已验证无头封装可行（其 `MIA: Auto Rig` 节点参数
  `no_fingers / use_normal / reset_to_rest`）。→ 精确集成规格见
  [MIA无头集成规格.md](MIA无头集成规格.md)。

### 3.2 许可证链路

- 代码 **MIT**；权重 **Apache-2.0**（HF `jasongzy/Make-It-Animatable`，5 个 ckpt 共 ≈2.33GB）。
- **唯一雷区**：submodule `util/auto_rig_pro` 是商业插件 Auto-Rig Pro 的 GPL-3 镜像，
  **只有动画重定向 `retarget()` 用到它**。本插件只做"绑定 + reset_to_rest"，
  **不拉取该 submodule 即可完全绕开**（法律与商誉双干净）。
- 权重训练数据来自 Mixamo（95 角色/2453 动画），Adobe ToS 灰色但作者按 Apache-2.0
  公开分发，下游风险低。

### 3.3 依赖与硬件

Python 3.11 + PyTorch 2.1.2 + CUDA 12.1；`pytorch3d 0.7.7` 走 MiroPsota 预编译轮子
（**有 Windows 轮子，无需本地编译**）；`bpy==4.3.0` pip 包（Blender-as-module，
与插件宿主 Blender 3.6.15 **互不干扰**——它只在外部进程里跑）。无 flash-attn/kaolin
等重灾区依赖。16GB 4090 Laptop 绰绰有余（代码对高面数有 10 万点分块推理防 OOM）。

### 3.4 已核实的风险面（插件必须兜住）

1. **pose-to-rest 非百发百中**：Issue #15 报告 Windows 下"rest.glb 不是标准 T-pose、
   动作扭曲"，无官方回复。→ 插件要做**结果质检**（§7：对称性/肢体伸直度打分）+
   失败时回退几何引擎或人工辅助。
2. **裙/发无专属骨**：公开权重只有标准 52 骨（论文的 VRoid 微调版含耳/尾等附加骨，
   **未发布**）。裙摆长发会被绑到腿/脊柱骨上，摆 T 时可能穿插。→ 保留 v1 的
   protect-cloth 思路与 Assign-selection 人工修正。
3. **项目停更**（2025-05 起，issue 无人回复）：按"fork 自维护"预算；插件与 MIA 之间用
   文件交接（fbx/npz in → fbx out），耦合面小。
4. 已绑定输入处理混乱（#14）、偶发缺 ToeBase（#18）——对本场景（无骨输入）影响小。

---

## 4. 备选与排除理由

### 4.1 UniRig / SkinTokens（VAST/清华系）——缺"摆回 T-pose"这关键一环

- **UniRig**（SIGGRAPH 2025，1.6k★，代码+权重 MIT）：自回归生成**任意拓扑**骨架 +
  蒙皮预测。**确证不做姿势归一化**：全管线无 rest-pose 变换输出，merge 产物"绑定姿势=
  输入姿势"；骨名是 `bone_0/bone_1...` 通用名（Mixamo 映射两个 issue 无人回复）——
  用它还得自己解决"哪根是左大臂"的语义识别 + 反解 T-pose 旋转。
  公开权重**无论文里的 VRoid 动漫微调版**（弹簧骨出不来），Windows 下 flash-attn +
  spconv 是部署重灾区，权重 6GB。其社区封装者（ComfyUI-UniRig，409★）自己的建议就是
  "**人形角色用 MIA**、异形/生物用 UniRig"。
- **SkinTokens**（VAST 2026-04 开源，MIT，Qwen3-0.6B 底座）：UniRig 后继，公开权重
  **含 VRoid 训练数据**，蒙皮精度宣称大幅领先——但**同样不做 repose**，要 ≥14GB 显存 +
  flash-attn，输入限 GLB。→ 定位为**未来蒙皮质量升级选项**：主链路跑通后，可实验
  "MIA 出骨架姿势 + SkinTokens 出权重"的混合。
- RigNet（SIGGRAPH 2020）：GPL-3 传染 + 自备模型必须先减面到 **1K-5K 顶点**
  （网络没在别的范围训过）+ 推理约 10 分钟/角色 + 自述"T-pose 输入效果更好"——
  **消费**规范姿态而非**产出**规范姿态，方向反了，且已被 MIA/UniRig 全面超越。
- 旁证：2026 年 SPRig 论文（arXiv 2602.12740）点名 UniRig 等 SOTA 自动绑定
  "为静态单一 T-pose 输入设计"——"自动绑定不解姿势归一化"是领域共识，
  MIA 是这个共识下的唯一例外。

### 4.2 Mixamo / AccuRig / Meshy 等平台——姿势要求本末倒置

- **Mixamo** 三重硬伤（官方文档逐字核实）：必须**手动放腕/肘/膝/腹股沟标记**
  （半自动）；纯云端、无官方 API、无离线模式（2025 官方社区回复确认），插件里
  只能手动网页往返；FAQ 明确要求 neutral pose——"largely asymmetric or posed"
  的角色自动绑定可能失败，大型头发/服装/夸张比例均列为失败条件，对本场景条条命中。
- **Meshy**：官方教程假定输入 T/A-pose，非中性姿势直接报 "pose estimation
  failed"；Rigging API 无任何 repose 功能（平台里的 T/A-pose 只是图生 3D 的
  生成期开关）。Tripo/Rodin 无证据表明有 repose 能力。
- **AccuRig** 免费桌面应用质量最好，但任意姿势需**手动逐部位调标记**、要
  导出-导入一轮、不可嵌入自动管线。保留定位：离线人工精修时的备选外部工具
  （旧调研 §4 的结论仍成立）。

它们全都把"先摆好姿势"当前置条件——而那正是我们要解决的问题本身。
（Rokoko/Expy Kit 等 retarget 插件同理：源码确证它们把"两套骨架同姿势"当用户责任，
零自动姿势对齐逻辑。）

### 4.3 SMPL/SMPL-X 参数化拟合——对动漫角色不适配

扫描行业的标准"repose"流程（拟合参数化人体 → zero-pose 重摆 + 细节转移）建立在
"目标是真实人体比例、可脱衣拟合"的前提上。动漫/游戏角色的头身比、裙装、发型、
非人部件都在 SMPL 形状空间之外，拟合残差大；且 SMPL 模型本体是研究许可（商用要
另行授权），对开源插件分发不友好。该路线泛化性最强的组件是 **NICP/NSR**
（ECCV 2024，首个宣称跨数千形状、10+ 数据源泛化的 SMPL 模板配准管线，
中等置信度）——**对近真人比例的扫描类输入**可作为未来选配分支，但对强风格化
动漫角色与多部件游戏模型的适用性未经验证。

### 4.4 学术姿势规范化 / 姿态估计辅助——法律或前提封死

- **Skeleton-Free Pose Transfer**（Liao et al., ECCV 2022）：技术上与本需求最
  对口的无骨架方法，有可跑的预训练模型——但采用 **Adobe Research License，
  仅限非商业学术研究、禁止分发、授权可撤销**。免费发给二创社区也构成
  distribution，**法律上直接出局**，只能作算法思路参考。
- **Neural Blend Shapes**（SIGGRAPH 2021）：许可友好（BSD/MIT）、可 CPU 推理，
  但它要求输入**已是近 T-pose 直立对齐**的网格——消费规范姿态而非产出，
  与 RigNet 同一个方向性错误。可作"T 化之后"的蒙皮质量参考。
- 隐式场 canonicalization（SNARF 系）输入假设苛刻（水密/单件/已知拓扑），
  对游戏提取件的脏数据不可用。"渲染→ViTPose/HybrIK 姿态估计→反推 3D 关节"
  链路误差层层放大（2D→3D 歧义、遮挡、风格化比例失配），两路调研共 200+
  agent 检索均未发现任何生产工具走这条路。

### 4.5 纯几何启发式（v1 资产）——降级为兜底

`rig_ta.py` 的完整评估见旧调研 `ninja_ripper/docs/tpose-rigging.md`。它的价值在于
**零依赖、秒级、行为可解释**，作为 MIA 不可用时的兜底和"MIA 结果质检失败后的
第二意见"。已知边界：z 分层关节估计假设近直立站姿；接触粘连（手按髋）是所有
实心化蒙皮的共同边界，仍靠人工辅助按钮。

---

## 5. 共用工程环节：把姿势烘焙为新 rest pose（shape keys 正解）

无论哪条路线，最后一步都是"当前姿势 → 新 rest pose + 网格烘焙"。这一步的业内演进
已由第一路调研（3 票对抗核验）定论：

1. **根因**：Blender 原生 Apply Pose as Rest Pose 只改骨架不带动网格（官方手册明示
   "需要重新蒙皮"）；而网格侧应用 armature modifier 被 `mesh->key` 检查一票否决
   （"Modifier cannot be applied to a mesh with shape keys"，设计任务 #86095 自 2021
   悬而未决，Blender 4.5 LTS 仍在）。Armature 是纯变形修改器，**技术上完全可以**逐
   shape key 正确应用——只是 Blender 没做。
2. **第一代解法（复制-合并法）**：按 shape key 数克隆对象→各留一个 key→分别应用→
   `join_shapes` 合并回来（przemir / SAM-tak / SKkeeper 系）。慢（N 个 key 复制 N 份
   网格），且怕拓扑变化型修改器（本场景只应用 armature，不构成障碍）。
3. **第二代/当前最优（Mysteryem 算法**，Cats PR#438 → 独立插件 Apply Pose as Rest
   Pose Plus）：
   - **通用路径**：对每个 shape key `show_only_shape_key=True` 钉住 → 只启用临时
     armature modifier → `evaluated_depsgraph_get()/evaluated_get()` 求值 →
     `foreach_get/foreach_set` 回写 `co` 数组 → 最后 `bpy.ops.pose.armature_apply()`。
     任意旋转/平移/缩放姿势下 shape keys 外观保持不变。
   - **快路径**：纯平移姿势时，`modifier_apply_as_shapekey` 求一次差量数组，
     `np.add` 广播到所有 key。
   - **历史教训**：Cats 旧版把姿势存成临时 shape key 再反转、只对缩放做标量补偿——
     平移正常、**旋转下 shape keys 全毁**（T-pose 化恰恰以手臂旋转为主）。任何
     "捷径"实现都会踩中同一坑。`align.py` 现行"按原始偏移复原"是同一缺陷的温和版
     （靠"MMD 表情 key 集中在脸部、手臂旋转不波及"侥幸成立，不可带入新插件）。
4. **加分项**（可选实现）：kxn4t/pose-to-rest-pose 展示了 **shape key drivers 的保留**
   （`drivers.from_existing` 复制表达式 + 重映射自引用 target.id）——MMD 模型表情
   联动常用 driver，值得纳入。

**插件实现决定**：`bake.py` 直接实现 Mysteryem 算法（含平移快路径 + 可选 driver 保留），
不复用 align.py 的旧做法。

## 6. 各管线的姿态标准（T vs A）

- **可编码的数值基准**：CharacterGen（SIGGRAPH 2024，基于 1.37 万 VRoid 模型）程序化
  定义 A-pose = 手臂绕 Z 轴 45°、大腿 6°（VRM 骨架，其 rest 即 T-pose；反向 -45°/-6°
  即近似 T 化）。注意该"Z 轴"是 VRM/glTF Y-up 约定，落地 Blender 需换轴。
- MMD 事实标准是 A-pose（Convert_to_MMD5 现行 36° 目标角）；VRM 规范骨架 rest 为
  T-pose；Mixamo 生态以 T-pose 为家。→ 插件默认出 **T-pose**（MIA 的 rest 就是
  Mixamo T），几何引擎的 G3 另提供 A-pose 目标（38°+腿 4°，MMD 惯例），
  下游 MMD 化的精确 A 角对齐仍由 Convert_to_MMD5 负责。
- 未来适配注记：MIA 论文给出了扩展到**任意预定义骨架拓扑**的微调路径
  （只调 weight decoder 末层 + 追加 learnable queries，作者用 35 个带兽耳/尾巴
  的 VRoid 角色验证过）——若将来要 MMD 裙/发物理骨直出，这是可行的定向微调方案
  （4090 级别可训）。

---

## 7. 插件架构（Tpose_change 设计定案）

```
输入网格(们) ──► 引擎选择
                ├─ A. MIA 引擎（推荐，需一次性装推理环境）
                │    导出 GLB → 子进程 runner 跑 MIA 到 vis 阶段
                │    → 只取预测数据 npz（关节+权重+pose-to-rest 矩阵，
                │       经 global_transform 逆变换回原始空间）
                │    → Blender 里建 Mixamo 骨架 + 权重按位置移植回
                │       原始多部件网格（材质/UV/shape keys 全程不动）
                │    → 按预测矩阵摆 T（含 twist；自检失败降级 aim）
                └─ B. 几何引擎（零依赖兜底，继承 v1 并升级）
                     关节估计 → 模板骨架 → 体素测地蒙皮 → aim 摆 T
                ↓
        结果质检（手臂水平度/肘弯曲/左右对称/拉伸面打分）
                ↓ 不达标
        人工辅助层（拖关节重蒙皮 / Assign selection / Fix smears / Smooth）
                ↓
        烘焙 rest pose（Mysteryem 算法，shape keys/drivers 安全）
                ↓
        导出（FBX / XPS / 交给 Convert_to_MMD5）
```

要点：
- **不消费 MIA 的 FBX**：其 FBX 是归一化空间里被 trimesh 拍平的单网格
  （尺寸变了、多部件/材质结构没了），只取预测数据落回原件是更干净的集成
  （细节见 [MIA无头集成规格.md](MIA无头集成规格.md)）。
- **MIA 跑在独立 Python 3.11 环境**，与 Blender 3.6（Py 3.10）完全隔离，
  文件交接（GLB 入、npz+json 出），每任务独立子进程跑完即退。
- 插件不打包权重/模型：一次性安装引导见 `mia_runner/INSTALL.md`（合规 + 包体小）。
- 默认停在 live 预览：质检打分 + 人工修正后再烘焙；质检不达标明确提示
  "换姿势帧/走人工辅助"（旧调研"优先选手臂离身的帧"经验固化成提示）。

## 8. 风险与验证清单（用户实测用）

1. MIA 对典型游戏提取件的 pose-to-rest 成功率（拿 5-10 个不同姿势帧实测；重点看
   Issue #15 的翻车模式是否复现）。
2. 裙/发在 T 化后的穿插程度；Assign-selection 修正的工作量。
3. 多部件网格经"合并预测→权重移植回原件"后接缝处权重连续性。
4. 烘焙后 shape keys（若有）外观不变性——旋转姿势下逐 key 目检。
5. 端到端耗时（目标：单模型 < 2 分钟）。

---

## 参考来源（关键项）

- MIA：github.com/jasongzy/Make-It-Animatable（MIT）；HF jasongzy/Make-It-Animatable
  （Apache-2.0）；arxiv.org/html/2411.18197v3；CVPR 2025 论文页
- UniRig：github.com/VAST-AI-Research/UniRig；HF VAST-AI/UniRig；arxiv 2504.12451；
  ComfyUI-UniRig（github.com/PozzettiAndrea/ComfyUI-UniRig）
- SkinTokens：github.com/VAST-AI-Research/SkinTokens；arxiv 2602.04805
- 烘焙算法：Cats PR#438（github.com/absolute-quantum/cats-blender-plugin/pull/438）；
  github.com/Mysteryem/blender-apply-pose-as-rest-pose-plus；Blender #86095；
  github.com/przemir/ApplyModifierForObjectWithShapeKeys；github.com/kxn4t/pose-to-rest-pose
- 姿态标准：CharacterGen arxiv 2402.17214；Blender 官方手册 Apply Pose as Rest Pose
- 排除路线证据：Mixamo 官方 FAQ/绑定文档（helpx.adobe.com）；Meshy 官方教程与
  Rigging API 文档（meshy.ai）；RigNet（github.com/zhan-xu/RigNet，GPL-3）；
  Neural Blend Shapes（BSD，要求近 T 输入）；Skeleton-Free Pose Transfer
  （github.com/zycliao/skeleton-free-pose-transfer，Adobe Research License）；
  NICP/NSR arxiv 2312.14024；SPRig arxiv 2602.12740（"SOTA 绑定为 T-pose
  输入设计"旁证）
- 旧调研与既有资产：ninja_ripper/docs/tpose-rigging.md（2026-07-04）；
  nr_assemble/rig_ta.py；Convert_to_MMD5/convert/align.py
