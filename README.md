# SUN RGB-D 单帧三维检测 · SAM 对照实验

独立目录。基于原 baseline 的检测、几何、评测和交互查看器代码扩展，无需导入原仓库。共享根目录下的 datasets 和 pretrained_weights。输出仅写入 outputs/baseline_SAM。原来的 20 帧包含在 100 帧中，不重复计数。

## 本次结果

[实验记录与案例](../../outputs/baseline_SAM/results.md)　[原 10 类查看器](../../outputs/baseline_SAM/core10_dev100_20261227_012407/inspect.html)　[扩展 16 类查看器](../../outputs/baseline_SAM/extended16_dev100_20261227_012439/inspect.html)

## 运行

从 D 盘毕设根目录运行，使用已有 conda 环境。使用现有 grounding-dino-tiny 和 SUN RGB-D 元数据。SAM 权重已下载且已校验。prepare.py 和 fetch_sam.py 在文件齐全时复用缓存。fetch_sam.py 默认从 Hugging Face 获取固定版本，必要时增加 --mirror 使用本次使用的 hf-mirror.com。

```powershell
Set-Location D:\undergraduate_thesis
conda activate 3Dvision
python code/baseline_SAM/test_baseline.py -v
python code/baseline_SAM/prepare.py
python code/baseline_SAM/fetch_sam.py
python code/baseline_SAM/run.py
python code/baseline_SAM/run.py --extended
```

每次运行输出一个新目录。以下脚本可读取现有结果，默认示例为原 10 类。重新做实验后将 $run 改为新路径。examples.py 的案例编号仅适用于本次原 10 类。可选的最后一条命令用 Node 核验离线界面的全部掩码点数。

```powershell
$run = 'outputs/baseline_SAM/core10_dev100_20261227_012407'
python code/baseline_SAM/inspect_run.py $run
python code/baseline_SAM/sensitivity.py $run
python code/baseline_SAM/examples.py $run
node code/baseline_SAM/verify_viewer.cjs $run
```

run.py 支持用 --detect-only 仅缓存 DINO 和用 --from-detections $run 重算该目录内的 SAM、A0、A1，后者会覆盖相应评测输出，随后要重新生成查看器和敏感性表。默认使用 FP32，单帧编码图像，按最多 16 个框一组解码 SAM。无需一次将全部 100 帧加载到显存。

## 机制和评测

- Grounding DINO Tiny 从 RGB 和固定提示词生成类别、二维框、置信度。一个 query 取一个类别，分数下限 0.25。扩展词表会影响原类别的预测，因此两组各自运行检测器。
- [SAM ViT-B](https://huggingface.co/facebook/sam-vit-base) 从整张 RGB 提取特征，用每个检测框作为提示，输出单张二值掩码。使用默认零 logit 阈值恢复原图分辨率。A1 只保留框与掩码交集的有效深度像素。A0 保留框内所有有效深度像素。掩码分数不参与检测排序。原始掩码按候选 ID 和宽度逐行位压缩保存在 masks/*.npz，按 np.unpackbits(bits,axis=-1,count=图像宽度) 解包。
- 两组均按实测深度、K 和 Rtilt 反投影，用水平面 PCA 估计朝向，局部三轴各取 5% 和 95% 分位确定六个面。有效点少于 30 个或尺寸退化就不生成框，不用 A0 填补 A1。sensitivity.py 单独检验 1% 和 99%。
- A0、A1 目录各有 predictions.json、targets.json、summary.csv、classes.csv 和 overlays。按同类候选全局分数降序匹配本帧最大三维 IoU 的同类 GT，同一 GT 只命中一次。使用精度包络下的全点 AP，有标注的类别等权平均。沿用原项目定义。
- 查看器 inspect.html 可离线打开，默认展示 007297 的床。顶部方法切换会更新选点、点云、三维框和评测。蓝色表示选点区域，橙色为预测，绿色为标注。三维视图可拖动旋转、滚轮缩放。切换方法时保留当前对照目标，重新选择候选可恢复自动配对。
- paired.csv 的几何诊断按二维 IoU ≥ 0.50 做跨类一对一匹配，优先数量再重叠。只在同类二维与三维标注数量一致时按类内顺序关联，可能有同类歧义。缺失三维预测时已配对 IoU 记 0，未配对留空。正式 AP 不使用二维标注。
