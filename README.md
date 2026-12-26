# DetAny3D 单目参照计划

[官方仓库](https://github.com/OpenDriveLab/DetAny3D) 公开了模型、训练和推理代码。此目录只记录对照设计，尚未下载或运行 DetAny3D。

计划使用与 [A 组](../baseline/README.md) 相同的图像、相机内参、词表与预测二维框。先核对官方接口对外部二维框、相机标定和输出坐标的支持，再统一到相同的三维框协议。单目分支不读取实测深度。比较中心误差、尺寸误差和三维 IoU 时保留候选 ID。

对照结果单独写入 [outputs/DetAny3D](../../outputs/DetAny3D/)。这项比较同时改变输入信息与几何估计方法，无法单独量化深度的贡献。
