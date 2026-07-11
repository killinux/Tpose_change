# MIA 推理环境安装（一次性，装在跑 Blender 的那台机器上）

> 目标机器：Windows + NVIDIA GPU（≥6GB 显存，RTX 4090 Laptop 16GB 富余）。
> 装完后在 Blender 插件偏好设置里填两个路径即可。全程约 15GB 磁盘（权重 2.3GB）。

## 1. 克隆仓库（不要 --recursive，刻意不拉 auto_rig_pro 子模块）

```bat
cd D:\tools
git clone https://github.com/jasongzy/Make-It-Animatable --single-branch
cd Make-It-Animatable
```

## 2. Python 3.11 环境（conda 或 venv 均可；必须 3.11）

```bat
conda create -n mia python=3.11 -y
conda activate mia
```

## 3. 依赖（逐条执行；轮子均为预编译，无需本地编译器）

```bat
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.1.2+cu121.html
pip install pytorch3d==0.7.7+pt2.1.2cu121 --extra-index-url https://miropsota.github.io/torch_packages_builder
pip install bpy==4.3.0 "gradio>=5.25.0" "numpy~=1.26.4" einops timm PyMCubes matplotlib plyfile potpourri3d shapely spaces "tensorboard~=2.11.2" tqdm trimesh
```

> 注：`bpy==4.3.0` 是 pip 版 Blender-as-module，只活在这个环境里，
> 与宿主 Blender 3.6 无任何冲突。

## 4. 权重与数据（HuggingFace；命令已在 2026-07 实测）

> 注意：新版 huggingface_hub 已废弃 `huggingface-cli download` 旧语法，用 `hf download`。

```bat
pip install "huggingface_hub[cli]"
hf download jasongzy/Make-It-Animatable --include "output/best/new/*" --local-dir .
hf download jasongzy/Make-It-Animatable --include "data/*" --local-dir .
```

**模板骨架 FBX（bones.fbx / bones_vroid.fbx）**：官方放在门控数据集
`jasongzy/Mixamo`（需要人工批准才能下载）。**不必申请**——经源码核实，
import 期只从模板读"骨名+父子关系"，用本插件自带脚本程序化生成完全等价：

```bat
E:\tools\mia_env\Scripts\python.exe <插件目录>\mia_runner\gen_bones.py "<MIA根>\data\Mixamo"
```

（脚本用 mia_env 自带的 bpy 4.3 生成 52 骨 bones.fbx 与 52+7 骨 bones_vroid.fbx，
已在完整推理链路上实测通过。）

装完检查（缺一不可）：
- `output/best/new/` 下有 `bw.pth bw_normal.pth joints.pth joints_coarse.pth pose.pth`
- `data/Mixamo/bones.fbx`、`data/Mixamo/bones_vroid.fbx`（生成脚本产物）
- `data/examples/` 目录存在

## 5. 冒烟测试（不经 Blender，直接命令行）

```bat
conda activate mia
python <插件目录>\mia_runner\runner.py --mia-root D:\tools\Make-It-Animatable ^
    --input <某个人形模型>.glb --output %TEMP%\tpose_test\predict.npz
```

末行输出 `OK ...predict.npz` 即成功（首跑要加载 2.3GB 权重，几十秒属正常；
4090 Laptop 实测全链路约 25 秒）。失败看 `predict.npz.err.json` 里的 traceback。

## 6. Blender 插件偏好设置

编辑 > 偏好设置 > 插件 > Tpose Change：
- **MIA Python** = `<conda环境>\python.exe`（`conda activate mia && where python` 查）
- **MIA 仓库根目录** = `D:\tools\Make-It-Animatable`

## 常见问题

- `import spaces` 报错：runner 自带 stub，忽略。
- 显存不足：MIA 对高面数网格已做 10 万顶点分块；仍不足就先减面副本跑预测
  （权重照样能移植回全分辨率网格——本插件按位置匹配，不要求同拓扑，
  但精确匹配率会降、走最近邻兜底）。
- 卡在下载：HF 镜像 `set HF_ENDPOINT=https://hf-mirror.com` 后重跑 download。
