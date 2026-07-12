# Ninja Ripper 生态调研（2026-07-11）

调研目标：Ninja Ripper 撕取的模型在社区里都被拿去做什么、工具链现状如何、
本插件（无骨任意姿势 → T-pose + 动画级权重）在生态中处于什么位置。

## TL;DR

1. **NR2 的 Local Space 撕取可以直接抓出绑定姿势（T/A-pose）**——抓的是
   蒙皮前的顶点缓冲。下次撕新模型**先试 Local Space**：成功则跳过整个回正
   问题，只剩本插件的"二遍重绑"出权重；失败再走 World Space + 一键原理版。
2. 任何模式都**不带骨骼/权重/动画**（官方 FAQ 原话："Animations/bones/weights
   are not saved at the moment"）。
3. 社区最大的去处是 XPS/MMD/SFM 移植与同人渲染——正是本插件服务的方向；
   全网没有第二个"任意姿势雕像 → 保拓扑 T-pose + 权重"的自动化产品。

---

## 1. Ninja Ripper 官方现状

- **版本**：NR 2.16（2.x 系列经 Patreon/Boosty 订阅分发，新版本需订阅；
  旧版 1.7.1 免费公开）。
- **API 支持**：DX7–DX12、Vulkan、OpenGL（2.16 新增 OpenGL 的 Local Space
  撕取），也覆盖模拟器（RPCS3、shadPS4、Eden、xenia、Cemu 等）。
- **骨骼**：FAQ 明确 "Animations/bones/weights are not saved at the moment"。
  撕出的只有网格 + UV + 贴图（+ 可选 shader），永远需要重新绑骨。
- **替代抓帧工具**：Intel GPA 已于 2026 停更；RenderDoc 补丁版是另一路。
  能用文件级提取器（AssetStudio / UModel 等）时**永远优先**——它们能拿到
  骨骼和动画，NR 只是"万能兜底"。
- 在线游戏注入有封号风险。

## 2. Local Space 撕取（T-pose）：原理、设置与限制

### 原理

GPU 蒙皮的游戏把**绑定姿势（bind pose）的顶点**提交给 GPU，蒙皮矩阵在
shader 里现算。NR 截获的是提交前的顶点缓冲，所以能拿到 T/A-pose 原始数据。
反之 **CPU 蒙皮的游戏**提交的已是变形后的顶点——"Not all games support
T-Pose ripping"（FAQ 原话），此类游戏 Local Space 拿到的仍是当前姿势。

### 设置步骤

撕取端**不需要特殊设置**（正常撕即可，数据里两种空间都有）；
空间选择发生在 **Blender 导入 .nr 文件时**：

1. NR2 侧照常操作：管理员运行 → Target Exe 选游戏 → 设输出目录 →
   注入运行 → 游戏内让角色出现在画面里 → 按撕取热键。
2. Blender 装 NR2 自带的 .nr 导入插件，导入对话框里有两种模式：
   - **World Space Import**：按游戏 3D 坐标摆放，角色是游戏内当前姿势
     （即我们目前一直用的模式；需要填 FOV 做反投影，普通视角填游戏
     垂直 FOV，过场/菜单视角约填 1/4）；
   - **Local Space Import**：每个网格落在各自局部坐标原点，**GPU 蒙皮
     的角色部件呈绑定 T/A-pose**。
3. 两种模式可以**混用**：场景/道具用 World Space，角色用 Local Space。

### Local Space 的代价

- 所有部件堆在原点 (0,0,0)，**需要手工重新拼装**（FAQ 警告 "The model
  loaded in tpose may consist of parts that are in coordinates (0,0,0)"），
  且各部件缩放可能不一致，要手动统一。
- 只对 GPU 蒙皮游戏有效；社区在 vg-resource 论坛维护过
  "Games that are T-Posable with Ninja Ripper" 清单（thread-32972）。

### 与本插件的配合

| 撕取结果 | 流程 |
|---|---|
| Local Space 成功（已是 T/A-pose） | 手工拼装 → 本插件"合并碎片"→ 直接**二遍重绑**（MIA 出骨+权重 + w_solve λ8）即可，无需回正 |
| Local Space 失败（CPU 蒙皮 / 姿势仍歪） | World Space 撕取 → 本插件一键流程（63s：合并→MIA→去串权→回正→烘焙精修→重绑） |

## 3. 社区拿撕取模型做什么（按体量排序）

1. **移植到摆姿势/动画生态**（最大目的地）：
   - XPS / XNALara（DeviantArt 有完整 porting 亚文化）；
   - **MMD**（mmd_tools → PMX → PMXEditor；LearnMMD 称 rip 模型
     "越来越流行"）；
   - SFM / GMod（machinima）。
2. **同人渲染 / 壁纸**：摆姿势打光出图。
3. **VRChat / VTuber 化身**：CATS 减面 → Unity Humanoid → 上传；
   ToS 风险最大的一类。
4. **3D 打印手办**：修流形 + 加厚 + 切片；自用普遍容忍，售卖是 DMCA
   重灾区。
5. **跨游戏改模**：GTA V ZModeler 换人、格斗游戏换装。社区规矩：同游戏
   内改动容忍度高，跨公司移植会被 Nexus / 创意工坊下架。
6. **拓扑 / UV 学习 + cosplay**：研究商业游戏布线；Pepakura 展开做纸模盔甲。

配套技能——贴图/着色器重建：ORM 通道拆分；Genshin 系 toon shader 社区已
完整逆向（festivities/Blender-miHoYo-Shaders，轮廓厚度藏在顶点色，导入需
勾 tangents）。

## 4. 绑骨路线竞品结论（本插件生态位）

社区面对"非 T 姿势 rip"只有四条路：

1. 碰运气等游戏出现 T-pose 瞬间再撕（或用 Local Space，见上）；
2. **手工**掰：雕塑 Pose 笔刷，或"一次性粗骨架 + 自动权重 + Apply Rest"
   ——正是本插件全自动化流程的手工毛坯版；
3. 按原姿势直接绑骨凑合用；
4. 放弃，当雕像渲染。

商用/云端工具全部无法处理任意姿势输入：

- AccuRIG：遇到贴身/插兜的手臂只会"跳过该肢体"（joint masking）；
- Mixamo：非 T/A 姿势直接绑失败；
- Anything World：上传指南明令禁止四肢与躯干交叠；
- Meshy 等生成式方案：把模型重新生成一遍，**拓扑/UV 不保**。

**结论：'任意姿势雕像 → 保拓扑 T-pose + 动画级权重' 这一环节，全网只有
手工方案与本插件的自动管线。**（详细工具对比另见
《任意姿势转Tpose调研.md》。）

## 5. 待办（下次开工）

- [ ] 新模型先试 NR Local Space 撕取（找 GPU 蒙皮游戏验证）；
- [ ] Local Space 成功样本上验证"只重绑不回正"的简化流程；
- [ ] 坐姿/蹲姿样本、带表情 shape key 模型批量验证。

## 参考来源

- 官方 FAQ / 下载 / 更新日志：ninjaripper.com（2.16 changelog:
  "OpenGL: Local space rip (T-pose) added"）
- T-posable 游戏清单：vg-resource thread-32972
- Darktide 撕取指南（World/Local Space 导入模式、FOV 取值）：
  steamcommunity.com/sharedfiles/filedetails/?id=2918680531
- 导入器：NR2 官方 .nr 导入插件；第三方 .rip 导入器
  （Dummiesman/RipImport、angavrilov/blender-import-ninjaripper 等）
