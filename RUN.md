# DetAny3D 在 SUN RGB-D 的单卡对照

## 新增训练集 1,000 帧对照

使用 [联合实验入口](../baseline_SAM/README.md) 可完成四种方法的推理和检查。也可在项目根目录将 --source 指向 outputs/baseline_SAM 下的已冻结实验名，--out 使用同一实验名，程序从配置中读取图像目录。每帧输入为同一个 DINO 给出的候选。新实验按源配置和候选文件的 SHA-256 隔离缓存。下文原始 100 帧对照使用默认 SOURCES。

```powershell
$name = '替换为 allGT_B_dev1000 开头的实验名'
python code/DetAny3D/run.py --source $name --out $name
python code/DetAny3D/report.py "outputs/DetAny3D/$name/allGT"
```

[实验分析](../../outputs/DetAny3D/shared_dev100/results.md) · [官方仓库](https://github.com/OpenDriveLab/DetAny3D/tree/10e484be0837d80aa33cff6ed95a9be834a3f794) · [模型镜像](https://huggingface.co/LibreYOLO/LibreDetAny3D)

本地运行使用现有 Conda 环境 3d_env，Python 3.13、PyTorch 2.13.0+cu130、RTX 5060 Ti。upstream 为独立官方源码副本，项目分支不纳入嵌套仓库、下载权重、依赖和构建缓存。Google Drive 原链接超时，使用 LibreYOLO 发布的完整权重镜像，模型卡标为非商业用途。文件大小 4,334,195,618 B，SHA-256 为 cd5f737ddbf3ceb64f969141672d04c0a3d785ad3b8a72668619a530840cd217。已核对镜像元数据，未独立比对 Google Drive 原件。

## 复现

在毕设根目录执行。当前机器已完成下载和安装。其他机器需要复制 datasets/SUN_RGBD/dev100、二维元数据及 outputs/baseline_SAM 中两次原始实验。输出源路径固定于 run.py 的 SOURCES，修改后需保持两组逐帧信息相同。

```powershell
conda activate 3d_env
# 仅缺少官方代码或依赖时执行以下四条
git clone https://github.com/OpenDriveLab/DetAny3D.git code/DetAny3D/upstream
git -C code/DetAny3D/upstream checkout 10e484be0837d80aa33cff6ed95a9be834a3f794
python -m pip install --no-deps --target code/DetAny3D/.deps einops==0.8.1 timm==1.0.22 python-box==7.3.2
python code/DetAny3D/fetch.py --mirror

python code/DetAny3D/metrics.py
python code/DetAny3D/run.py --out shared_dev100
foreach ($group in 'core10','extended16') {
    python code/DetAny3D/report.py "outputs/DetAny3D/shared_dev100/$group"
    python code/DetAny3D/cases.py "outputs/DetAny3D/shared_dev100/$group"
}
```

run.py 复用逐帧缓存，完全重跑需换一个新的 --out 名称，并相应调整两条评测命令的目录。fetch.py 不加 --mirror 时使用 huggingface.co。模型只接受本地校验匹配的权重，使用 weights_only 和 strict 加载。当前的 1,917 项均匹配。实例按二维置信度排序，不额外乘预测框质量。

## 单卡适配说明

runtime.py 读取固定版本的模型和 demo 配置，生成 .runtime 工作副本。未修改官方源码。保留 DINOv2、SAM ViT-H、融合模块、深度特征、位姿与框预测分支。用仓库 ops/functions.py 自带的 PyTorch 实现代替 MMCV 编译算子，DINOv2 使用其非 xFormers 路径。省去仅输出稠密深度图和置信图的末端计算，其输入的潜特征仍传给框解码器。选择性加载推理函数，绕开训练、可视化服务等无关依赖。没有对官方多卡环境做逐值一致性验证。

run.py 按官方 demo 归一化，长边 896，经 14 倍数中心裁剪，同步调整二维提示和 K。SUN RGB-D 标定从 1 基像素转换到 0 基。输入 RGB、基线预测二维框和已知内参，按官方 gt_intrinsic 接口生成射线并用同一内参解码。使用官方 6D 旋转解码，从相机坐标 (x,y,z) 映射到 (x,z,−y)，再应用 Rtilt，将中心和局部轴统一到 SUN RGB-D 评测坐标。实测深度图与三维标注均未参与模型推理。每帧缓存保留原相机框、旋转矩阵与变换后的预测。

metrics.py 支持任意朝向的框，枚举两框平面交点，保留在两框内的顶点并求凸包体积。框体积沿用基线的三边乘积。report.py 用相同算法复核 A0、A1 的逐类 AP、TP 与旧结果一致。summary.csv 和 classes.csv 为评测结果。paired.csv 为二维一对一、同类且排除明显投影异常的辅助样本，不能代替 AP。overlays 是逐帧全预测和 GT，cases 是单候选对照。
