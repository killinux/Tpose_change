# Tpose_change

# 这个项目废弃，----> 有姿势+自动生成骨骼+无原始权重---->问题太多---> 换方案：https://github.com/killinux/ripper_tpose 

无骨骼、任意姿势的人形网格（游戏提取件 / XPS / 扫描）一键转 **T-pose** 的
Blender 插件（Blender 3.6+）。附标准骨架（Mixamo 命名）与蒙皮权重，
可直接接 Convert_to_MMD5 / XPS 导出。

选型调研见 [docs/任意姿势转Tpose调研.md](docs/任意姿势转Tpose调研.md)。

## 双引擎

| | AI 引擎（推荐） | 几何引擎（兜底） |
|---|---|---|
| 原理 | 外部进程跑 [Make-It-Animatable](https://github.com/jasongzy/Make-It-Animatable)（CVPR 2025），关节/权重/pose-to-rest 全是神经网络预测，落回原始网格 | z 分层估关节 + 体素测地蒙皮 + aim 摆 T（继承 nr_assemble v1 已验证资产） |
| 输入姿势 | **任意**（坐/蹲/动作姿势） | 近直立站姿 |
| 骨架 | Mixamo 52 骨（可去手指） | 19 骨模板 |
| 依赖 | 一次性装推理环境（GPU，见 [mia_runner/INSTALL.md](mia_runner/INSTALL.md)） | 零依赖 |

两条路都停在 **live 预览**（默认）：先看变形、用修正工具补刀，满意再
"烘焙为 Rest Pose"（Mysteryem 逐 shape key 算法，任意旋转下 shape keys/drivers 安全）。

## 安装

1. 把 `Tpose_change/` 整个目录放进 Blender 的 `scripts/addons/`（或 zip 后
   Install...），启用 "Tpose Change"。
2. （可选，AI 引擎）按 [mia_runner/INSTALL.md](mia_runner/INSTALL.md) 装推理
   环境，然后在插件偏好设置里填 MIA Python 与仓库路径。

## 使用

1. 选中人形模型的所有网格对象（多部件直接多选；**原件不会被修改**，
   所有操作在 `TP_Work` 集合的副本上）。
2. N 面板 > Tpose：
   - 任意姿势 → **AI 一键转 T-pose (MIA)**；
   - 近直立站姿（或没装推理环境）→ **几何一键转 T-pose**；
   - 姿势脏（手贴身等）→ 分步 G1(拖关节)→G2→G3 + 修正工具。
3. 看质检结果与变形；问题区用 **剥离拉伸粘连** / **选中顶点归给…** /
   **平滑权重** 修。
4. **烘焙为 Rest Pose** → 完成。日志在文本编辑器 `Tpose_change.log`。

## 测试状态（2026-07-11，killinux / Blender 3.6.15 / RTX 4090 实测）

| 项 | 结果 |
|---|---|
| 烘焙运行时自测（旋转 45° + 普通/muted/掩码 shape key） | ✅ 8/8 全过，delta 正确旋转、muted 幸存、无双重变形 |
| 几何引擎端到端（Tifa 无骨宽 A 姿势件，9.1 万顶点） | ✅ 1.8s 出 T（臂 8° 设计值），肩部柔化后无折痕，拉伸破面 0.02% |
| MIA 引擎端到端（同模型） | ✅ 29s：权重移植 100% 精确匹配，pose 矩阵直出 T（**臂水平偏差 0.3°/1.1°**，含 twist），烘焙无双重变形 |
| MIA 冒烟（ninja.glb 示例） | ✅ 推理 0.43s，EXIT=0 |

尚待更多样本验证：手贴身/坐蹲等极端姿势的 MIA 成功率、多部件分离模型、
带大量表情 key 的模型（机制已单测，实模型待验）。

## 已知边界

- MIA 公开权重无裙/发专属骨：裙摆长发挂在腿/脊柱骨上，T 化后可能穿插
  （用"选中顶点归给…→非手臂"修）。
- 真实接触部位（手按髋）任何蒙皮都会粘连——修正工具就是为此准备的。
- 几何引擎的关节估计假设近直立；其它姿势请走 AI 引擎或 G1 手动拖关节。
