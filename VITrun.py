import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as tf
import torch.optim as optim
from pathlib import Path
from ViT import ViT

# 训练数据预处理。
# 1. ToTensor() 会把 PIL 图像或 numpy 数组转成张量，
#    同时把像素值从 [0, 255] 缩放到 [0, 1]。
# 2. Normalize((0.5,), (0.5,)) 会把单通道灰度值进一步映射到大致 [-1, 1]。
#    这里使用和推理脚本相同的归一化方式，保证训练和推理分布一致。
transform = tf.Compose([
    tf.ToTensor(),
    tf.Normalize((0.5,), (0.5,))
])

# 加载 MNIST 训练集和测试集。
# 每张图片的原始张量形状是 (1, 28, 28)，其中：
# - 1 表示灰度图的通道数
# - 28 x 28 表示图像高和宽
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# DataLoader 负责按 batch 取数据。
# - 训练集需要 shuffle=True，避免模型按固定顺序见样本
# - 测试集不需要打乱
train_data = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_data = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 训练超参数说明。
# batch_size:
# 每一步送进模型训练的图片数量。
#
# num_patches:
# 一张 28x28 的图像被切成多少个 patch。
# 这里使用 4x4 patch，因此每个维度上有 28 / 4 = 7 个 patch，
# 总 patch 数量为 7 x 7 = 49。
#
# pat_len / pat_wid:
# 单个 patch 的高和宽。这里都设成 4。
#
# patch_area:
# 单个 patch 展平后的长度。因为每个 patch 是 4x4，所以长度为 16。
#
# d_model:
# Transformer 中每个 token 的特征维度，也就是 embedding 维度。
#
# num_epoches:
# 训练轮数，即完整遍历训练集多少次。
#
# num_heads:
# 多头注意力的头数。需要满足 d_model 可以被 num_heads 整除。
#
# dff:
# 前馈网络隐藏层维度，通常比 d_model 更大。
#
# dropout:
# dropout 概率，用于抑制过拟合。
#
# log_interval:
# 每隔多少个 batch 打印一次训练日志。
batch_size = 64
num_patches = 49
pat_len = 4
pat_wid = 4
patch_area = pat_wid * pat_len
d_model = 128
num_epoches = 30
num_heads = 4
dff = 256
dropout = 0.01
log_interval = 50
save_interval = 5

# checkpoint 保存路径。
# 这里把模型参数和必要超参数一起保存，方便后续推理脚本直接复原模型结构。
save_path = Path(__file__).with_name("vit_mnist_checkpoint.pth")


def patchify(images):
    # 把原始图像 batch 从 (B, 1, 28, 28) 转成 ViT 需要的 (B, 49, 16)。
    images = images.reshape(
        images.size(0),
        images.size(2) // pat_wid, pat_wid,
        images.size(3) // pat_len, pat_len,
    )
    images = images.permute(0, 1, 3, 2, 4)
    images = images.reshape(
        images.size(0),
        num_patches,
        patch_area,
    )
    return images


def save_checkpoint(model, path):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {
                "d_model": d_model,
                "num_heads": num_heads,
                "dff": dff,
                "dropout": dropout,
                "num_patches": num_patches,
            },
        },
        path,
    )


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            images = patchify(images)
            pred = model(images)
            loss = criterion(pred, labels)

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            correct += (pred.argmax(dim=1) == labels).sum().item()

    model.train()
    return total_loss / total, correct / total

# 自动选择训练设备。
# 如果当前环境有可用 CUDA，则优先使用 GPU；否则使用 CPU。
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)
print(
    f"Train batches: {len(train_data)}, Test batches: {len(test_data)}",
    flush=True,
)

# 创建 ViT 模型并搬到目标设备上。
MyViT = ViT(d_model, num_heads, dff, dropout).to(device)
MyViT.train()

# AdamW 优化器。
# - lr: 学习率
# - betas: 一阶矩和二阶矩的指数衰减参数
# - eps: 数值稳定项，防止分母过小
# - weight_decay: 权重衰减，AdamW 会把它和梯度更新解耦
optimizer = optim.AdamW(
    MyViT.parameters(),
    lr=3e-4,
    betas=(0.9, 0.98),
    eps=1e-9,
    weight_decay=0.01,
)

# MNIST 是 10 分类任务，因此使用交叉熵损失。
# 输入是模型输出的 logits，标签是类别索引。
criterion = nn.CrossEntropyLoss()

# 开始训练。
for epoch in range(num_epoches):
    # running_loss 用于累计一个 epoch 内所有 batch 的损失，
    # 最后除以 batch 数量得到平均损失。
    running_loss = 0.0
    print(f"Epoch [{epoch + 1}/{num_epoches}] started", flush=True)

    for batch_idx, (images, labels) in enumerate(train_data, start=1):
        # 清空上一轮反向传播留下的梯度。
        optimizer.zero_grad()

        # 把数据和标签搬到与模型相同的设备上。
        images = images.to(device)
        labels = labels.to(device)

        # patchify 之后，images 的形状从 (B, 1, 28, 28) 变成 (B, 49, 16)。
        images = patchify(images)

        # 送入 ViT 后，pred 的形状为 (batch, 10)。
        # 每一行是对应样本的 10 类 logits。
        pred = MyViT(images)

        # labels 的形状为 (batch,)。
        # 其中每个元素是 0~9 的类别索引。
        loss = criterion(pred, labels)

        # 反向传播：根据损失计算各参数的梯度。
        loss.backward()

        # 优化器根据梯度更新参数。
        optimizer.step()

        # 累加当前 batch 的损失，用于统计 epoch 平均损失。
        running_loss += loss.item()

        # 每隔 log_interval 个 batch 打印一次日志。
        # 最后一个 batch 即使不足 log_interval，也会打印。
        if batch_idx % log_interval == 0 or batch_idx == len(train_data):
            print(
                f"Epoch [{epoch + 1}/{num_epoches}] "
                f"Batch [{batch_idx}/{len(train_data)}] "
                f"Loss: {loss.item():.4f}",
                flush=True,
            )

    # 当前 epoch 的平均损失。
    avg_loss = running_loss / len(train_data)
    print(f"Epoch [{epoch + 1}/{num_epoches}] Loss: {avg_loss:.4f}", flush=True)

    # 每 5 个 epoch 在测试集上评估一次，并保存一次 checkpoint。
    if (epoch + 1) % save_interval == 0:
        test_loss, test_acc = evaluate(MyViT, test_data, criterion, device)
        periodic_save_path = save_path.with_name(f"{save_path.stem}_epoch_{epoch + 1}{save_path.suffix}")
        save_checkpoint(MyViT, periodic_save_path)
        save_checkpoint(MyViT, save_path)
        print(
            f"Epoch [{epoch + 1}/{num_epoches}] "
            f"Test Loss: {test_loss:.4f} Test Acc: {test_acc:.2%}",
            flush=True,
        )
        print(f"Checkpoint saved to: {periodic_save_path}", flush=True)

# 训练结束后额外保存一次最终模型，确保最新参数始终落在固定文件名上。
save_checkpoint(MyViT, save_path)
print(f"Final model saved to: {save_path}", flush=True)
