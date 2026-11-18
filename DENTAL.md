# 口内图像的二维 VoCo 预训练

这是原 3D CT VoCo 的二维适配，不是原论文的直接复现。使用 `baselines/mae/util/dental_records.py` 和相同病例级 split，默认只读取 train，展开 full、tooth、sextant 三类样本，训练清单写入输出目录。牙齿等区域依据标注框裁剪，但 VoCo 的监督标签完全由裁剪几何生成，不使用牙位类别。每类样本数量差异可能使单牙样本主导训练；可用 `--categories full` 做全口图像对照。

每张样本缩放到 448×448，分成 4×4 基准块，并随机取 2 个与基准块同尺寸的查询块；每个查询对每个基准块的标签是相交面积除以查询面积。块缩放到 128×128 后做独立水平翻转和轻度颜色扰动。模型是 RGB 二维 Swin UNETR 编码器，多尺度特征投影后采用原版正/负位置损失及基准块去相似正则项；teacher 用 student 初始化，随后按原版动量 0.9 更新。块内独立翻转不会改变其在原图的归属标签。

环境需要 PyTorch、torchvision、Pillow、NumPy 和 MONAI（原仓库使用 MONAI 1.3.0；Python 3.12 需要更新的兼容版本，如 1.5.1）。使用训练环境的 Python 和 torchrun：

```bash
CUDA_VISIBLE_DEVICES=0,1 ./baselines/VoCo/scripts/train_dental.sh
# 断点恢复（需与原任务使用相同的 num_steps、模型和数据参数）
CUDA_VISIBLE_DEVICES=0,1 ./baselines/VoCo/scripts/train_dental.sh --resume exp/voco_dental_no_odontify/checkpoint.pth
```

脚本从 VoCo 目录启动，因而 `--resume` 等相对路径相对于 `baselines/VoCo`。可通过 `DATA_ROOT`、`SPLIT_JSON`、`OUTPUT_DIR`、`MASTER_PORT` 覆盖默认值。默认每 GPU batch 为 2、100000 步、warmup 5000 步；显存不足可设置 `--batch_size 1 --use_checkpoint` 或减小 `--crop_size 64`。分布式按 GPU 数划分 batch。训练保存 `checkpoint.pth`（模型、优化器、调度器和 AMP 状态）以及 `teacher.pth`（teacher 编码器、投影头与训练参数）。checkpoint 记录 split SHA-256，恢复时校验划分和关键几何参数；恢复从保存点后的下一个数据轮次开始，不能保证逐样本随机序列完全重现。

二维图像视角、左右方向与牙列覆盖范围并不总一致，图像坐标不一定代表稳定的解剖位置；对单牙或小块强行划分 4×4 还可能只学习纹理、背景及边缘。正方形缩放会改变原始长宽比，独立颜色扰动也可能损失颜色线索。建议对比 full-only 和三类混合、不同网格大小，并在相同病例划分及下游任务上评估，而不是仅凭预训练损失判断效果。二维 RGB 模型与原版 3D 单通道预训练权重形状不兼容，需要从头训练；输出也不能直接作为本项目其他架构的权重使用，需针对下游编码器实现加载与特征接口。

默认 4×4 网格与原版 VoCo 的基准块数量对齐，每个块覆盖样本宽、高各 1/4（面积 1/16）；查询与基准块尺寸相同，最多覆盖四个基准块，其余不重叠块参与负损失。单牙图像的块可能较小，更容易学习纹理或背景；可用 `--grid 3 --canvas_size 432` 做对照。尺寸是各样本归一化后的相对尺寸，并非原图固定像素；单牙被单独裁出并缩放到画布后，原图像素质量仍限制细节。不同类别的数量不同，因此记录均匀采样并不保证三类均衡。

默认 split 为 `.datasets/intraoral/train_test_seed0_test0p2_no_odontify.json`，与 compare 及其他 baseline 共享。评测优先读取完整 checkpoint 中的 EMA teacher 与几何参数。历史的纯权重 teacher 缺少参数，需要使用配套完整 checkpoint 或显式指定几何。与其他方法相比，VoCo 用 16 次窗口前向并拼接 16×16 特征，不能视作单次 448 输入；画布、编码器输入和特征网格应一并报告。
