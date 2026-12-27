# SUN RGB-D · A 组开发实验

目标是从单帧 RGB 图像、实测深度及相机标定得到带类别和置信度的三维有向框。A 组独立运行。DetAny3D 是单目参照，SAM 前景筛选与 CLIP 重分类分别留给 B、C 组。

## 逐帧查看中间结果

用 Chrome 或 Edge 打开 [inspect.html](../../outputs/baseline/A_dev20_20261226_202703/inspect.html)。默认展示 `007297:1`，模型预测 bookshelf，GT #0 为 dresser。橙色和绿色分别标出预测和 GT。候选列表的星号表示位置配对后发现类别不同。点击「跳到示例」中的多椅子示例可核对同类目标。鼠标移到图像上查看深度和坐标，点云支持拖动旋转、滚轮缩放和双击俯视。

- **按二维位置** 使用官方 SUNRGBDMeta2DBB_v2.mat 的二维框。核对帧名后，按原顺序将有三维标注、属于评测词表的记录与三维 GT 对齐，检查类别序列。GT # 为帧内 objid。对每帧所有候选忽略预测类别，要求二维 IoU ≥ 0.50，先最大化一对一配对数，再最大化总 IoU。65 对中有 14 对类别不同。另有 7 个类别不同的重复候选，仅供查看。配对是辅助判断，标注投影异常或遮挡时请手动核对。未配对不表示一定漏检。
- **按三维重叠** 使用正式评测的最佳同类 GT。重叠为零时不自动展示 GT。右侧始终单列正式评测判定。手动查看任意 GT 或切换分析模式均不会改变指标。

在项目根目录激活 `3Dvision` 后，执行 `python code/baseline/inspect_run.py`，会为最近一次已完成的 A 组开发实验生成或更新 inspect.html。也可以在命令末尾指定某次输出目录。生成器读取原始图像、候选框和已保存的结果，复核拟合与匹配，不重新运行检测器。缺少本地二维标注时会从 SUN RGB-D 官网获取并校验约 4 MB 的标注文件。viewer.html 是模板，请打开输出目录中的 inspect.html。

## 在项目根目录运行

```powershell
conda activate 3Dvision
Set-Location D:\undergraduate_thesis
python code/baseline/test_baseline.py -v
python code/baseline/run.py
```

已下载的开发样本和模型支持离线推理。每次在 [outputs/baseline](../../outputs/baseline/) 创建新的 A_dev20 时间戳目录。若需要恢复样本，可执行 `python code/baseline/prepare.py`，脚本使用 curl 从官方 ZIP 按字节范围取回缺失样本。只复算三维拟合和指标时，可运行 `python code/baseline/evaluate.py outputs/baseline/A_dev20_20261226_202703`，这会更新该次运行的派生文件。

## 输入与实现

- [SUN RGB-D 官方数据](https://rgbd.cs.princeton.edu/) 使用 SUNRGBDMeta3DBB_v2.mat、SUNRGBDtoolbox 的 allsplit.mat 及 SUNRGBD.zip。按元数据顺序筛选官方训练集有效样本，等分成 20 段取各段中点，不根据类别或结果选图。下载了 20 对原始 RGB 和深度图，未下载整套图像。文件来自 20 个不同序列条目，未额外核查房间级重复。清单、内参、倾斜校正矩阵及 SHA-256 见 [dev20.json](../../datasets/SUN_RGBD/dev20.json)。原始文件按 ZIP CRC 校验。论文使用时按官网要求引用相关数据来源。
- [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 使用 hf-mirror.com 上的版本 a2bb814dd30d776dcf7e30523b00659f4f141c71。模型文件和分词器保存在 [共享权重目录](../../pretrained_weights/grounding-dino-tiny/)。本机为 Python 3.13、torch 2.13.0+cu130、torchvision 0.28.0+cu130、transformers 4.57.3、NumPy 2.4.4、SciPy 1.18.1、OpenCV 5.0.0.93、Pillow 12.2.0。
- [run.py](run.py) 用固定十类英文提示词推理。每个查询取类别词元的最高 sigmoid 分数及对应类别，忽略分隔符，阈值为 0.25，未额外执行 NMS。保存二维框及帧号、查询编号，供 B 组复用。
- [geometry.py](geometry.py) 按官方工具箱对 16 位深度循环右移 3 位，毫米转米并截断到 8 米，忽略零深度。按从 1 开始的像素坐标反投影，经 Rtilt 转到 X 向右、Y 向前、Z 向上的坐标系。使用二维框内所有有效点，以水平面 PCA 估计朝向，在三个局部轴上取第 5 和 95 百分位数作为边界。有效点少于 30 个或尺寸退化时保留候选并标记为空框。
- [evaluate.py](evaluate.py) 在完成拟合后读取三维标注。三维框存储中心、完整边长和按行排列的轴向基。水平面多边形交面积乘高度交长得到相交体积。同类按置信度降序匹配本帧最高 IoU 真值，重复命中计误检。采用全召回点插值 AP，只对有真值的类别取平均。无三维框的候选不参与三维预测排序。

## 首次开发结果

| 三维 IoU 阈值 | 命中 | mAP |
|---|---:|---:|
| 0.25 | 21 | 37.40% |
| 0.50 | 1 | 0.00946% |

20 帧共 200 个二维候选，24 个因有效深度点不足未成框，176 个进入评测。十类中 bookshelf 缺少真值。其余九类有 71 个标注，其中 chair 占 47 个，bathtub 和 toilet 各只有 1 个。这两个单例在 0.25 下 AP 均为 1，显著影响均值。该结果只用于调试，未按基础类和新类划分，不能作为完整测试集指标或与论文数字直接比较。

[结果总表](../../outputs/baseline/A_dev20_20261226_202703/summary.csv) · [分类结果](../../outputs/baseline/A_dev20_20261226_202703/classes.csv) · [二维候选](../../outputs/baseline/A_dev20_20261226_202703/candidates.json) · [三维预测](../../outputs/baseline/A_dev20_20261226_202703/predictions.json) · [投影示例](../../outputs/baseline/A_dev20_20261226_202703/overlays/007297.jpg)

左图黄框为预测，右图绿框为十类范围内的标注。投影仅供排查坐标和拟合问题，实际指标按三维体积计算。
