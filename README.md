# SUN RGB-D 单帧三维检测 · SAM 对照实验

原有 100 帧实验可独立运行。新版 1,000 帧对照还调用同级 DetAny3D，结果分别写入 outputs/baseline_SAM 和 outputs/DetAny3D。共享 datasets 和 pretrained_weights。

## 1,000 帧训练集实验

本轮用 B 的全类版本。每帧从三维 GT 单独提取去重的类名，按字母顺序排序，下划线转空格，句点分隔。没有预设的 10 类或 16 类限制。无三维 GT 时保留空预测。全局类名取所有提示的并集，仅用于评测。不要将分数与旧版 B 直接排名。

在项目根目录使用本机 Conda 环境。需先将 Princeton 官方 SUNRGBD.zip 保存在 datasets/SUN_RGBD。脚本核验整个压缩包的 CRC，保留完整 ZIP，仅提取样本所需的图像。dev1000 包含原 100 帧和固定种子 20261228 额外抽取的 900 帧，与测试集无交集。

```powershell
conda activate 3d_env
python -B -u code/baseline_SAM/dev1000.py
```

若希望单独运行三条几何分支，已有 dev1000.json 和图像后可用以下命令。

```powershell
python code/baseline_SAM/run.py --dataset dev1000 --prompt-mode B --all-gt --wide
```

整套流程只运行一次 DINO，SAM 掩码在两种 A1 间共享。A0 与 A1 取各局部轴第 5、95 百分位，A1_wide 取第 1、99 百分位。DetAny3D 读取同一候选 JSON，使用同一 DINO 分数排序。命令行打印的实验名对应两个输出目录。阶段日志在 outputs/baseline_SAM 下同名的 .logs 文件夹。若中断且已完整生成 candidates.json，在代码和数据不变时可追加 --resume 实验名 继续。DINO 未完成则启动新实验。

完整结果见 results.md、comparison.csv、per_class.csv 和 prompt_audit.csv。直接打开 inspect.html，需与 viewer_frames 保持相对位置，可按帧号或候选 ID 跳转。切换方法保留所选 GT。DetAny3D 页面展示的实测点和 SAM 掩码仅用于参照。重新生成四方法页面可用以下命令。原 inspect_run.py 对 1,000 帧配置也会自动切换到按需加载。

几何分支使用双精度凸多边形裁剪计算底面交集，避免原单精度实现偶尔高估小物体或近似平行边的重叠。DetAny3D 采用三维半空间求交，report.py 会用该算法复核几何分支的逐类 AP 和 TP。原始标注中的零体积框保留为不命中，同时单列在评分阶段剔除它们的敏感性结果。

```powershell
$name = '替换为本次实验名'
python code/baseline_SAM/inspect_lazy.py "outputs/baseline_SAM/$name" --det "outputs/DetAny3D/$name/allGT"
node code/baseline_SAM/verify_viewer.cjs "outputs/baseline_SAM/$name"
```

## 切换 Grounding DINO 的提示方式

A/B 决定 DINO 收到哪些词。A0/A1 决定同一批二维候选如何选取深度点。两者可以独立组合。默认值在 [prompts.py](prompts.py) 的 `DEFAULT_PROMPT_MODE`，也可通过运行参数覆盖。

```powershell
# 在毕设根目录，使用已安装依赖的 Conda 环境
python code/baseline_SAM/run.py --prompt-mode A
python code/baseline_SAM/run.py --prompt-mode B
python code/baseline_SAM/run.py --prompt-mode B --extended
```

- A（P0）对每帧联合输入固定 10 类或 16 类词表，不读取 GT 构造提示。
- B（P1）使用当前帧的三维 GT 类名与评测词表的交集。按固定词表顺序去重，合成一条以句点分隔的提示，每帧最多调用一次 DINO。模型不接收实例总数、GT 框、掩码或其他几何标注。交集为空时跳过模型推理，保留该帧和空预测。B 已知正类，结果应与 A 分开标记。
- 两种模式均使用原始类别词表做最终评测。A0 用矩形内有效深度，A1 再与 SAM 前景求交。旧的无模式配置按 A 处理。每次新运行单独输出，B 目录含 `_B_dev100_`。每帧实际提示保存在 config.json 的 frame_prompts 中。--from-detections 会继承缓存的提示模式，不能用它切换模式。
- 在运行目录上执行 `python code/baseline_SAM/inspect_run.py $run` 可导出掩码与带当前帧提示的查看器。执行 `python code/baseline_SAM/compare_prompts.py $runA $runB` 可在 B 目录生成 prompt_audit.csv 与 prompt_comparison.csv。两个参数须为同词表、同帧、同设置的实验目录。A_filtered 只用于诊断事后过滤的影响。

[方案 A/B 实验记录和查看器](../../outputs/baseline_SAM/prompt_AB_dev100.md)

## 原始方案 A 结果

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


## 查看和导出 SAM 原始掩码

在现有 run 目录上执行 `python code/baseline_SAM/inspect_run.py $run`。程序复用 masks/*.npz，重建 inspect.html，并把每个候选裁剪前的原分辨率二值掩码写到 masks_png/帧号/帧号_候选编号.png，黑色为背景，白色为前景。无需重新运行检测和分割。导出时会逐像素读回核验。对已有实验可直接打开网页。

在顶部选择候选，再点「5　SAM 原始掩码」。下拉框可在叠加、纯黑白和「从掩码到拟合」之间切换。绿色表示进入 A1 的有效点，紫色表示 SAM 选中但在 DINO 框外，橙色表示框内无效深度。第 5 页始终显示 A1 掩码，包括在方法选择器切换到 A0 时。其余页继续按当前方法显示。第 1 页的蓝色选点区域还没有排除无效深度。第 5 页可直接保存原始掩码 PNG。

masks_png/index.csv 中 id 与 candidates.json 一致，path 相对于实验输出目录。quality 是 SAM 自己估计的掩码质量，不能当作真实分割 IoU。pixels、inside、valid 依次是原始前景面积、框内前景面积、有效深度点数。掩码保留所有候选，包括未能产生三维框的候选。
