import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as tf
import torch.optim as optim
from pathlib import Path
from ViT import ViT

# 数据预处理：
# 1. ToTensor() 把像素值从 [0,255] 变成 [0,1]
# 2. Normalize((0.5,), (0.5,)) 把数据大致归一化到 [-1,1]
transform=tf.Compose([
    tf.ToTensor(),
    tf.Normalize((0.5,),(0.5,))
])

# 加载 MNIST 训练集和测试集
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# DataLoader 按 batch 读取数据
# 训练集打乱，测试集不打乱
train_data = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_data = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 这里的超参数含义：
# batch_size: 每次送入模型的图片数量
# num_patches: 一张 28x28 图片被重排成 49 个 patch
# d_model: 每个 token 的特征维度
# num_epoches: 训练轮数
# num_heads: 多头注意力的头数
# dff: 前馈网络隐藏层维度
# dropout: dropout 概率
batch_size=64
num_patches=49
pat_len=4
pat_wid=4
patch_area=pat_wid*pat_len
d_model=64
num_epoches=10
num_heads=8
dff=128
dropout=0.01
log_interval = 50

# 训练结束后把模型权重和超参数一起保存
save_path = Path(__file__).with_name("vit_mnist_checkpoint.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)
print(
    f"Train batches: {len(train_data)}, Test batches: {len(test_data)}",
    flush=True,
)

# 创建 ViT 模型
MyViT=ViT(d_model,num_heads,dff,dropout).to(device)
MyViT.train()

# Adam 优化器
optimizer=optim.Adam(MyViT.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

# MNIST 是 10 分类任务，所以使用交叉熵损失
criterion=nn.CrossEntropyLoss()

# 开始训练
for epoch in range(num_epoches):
    # 统计当前 epoch 的总损失，最后求平均值
    running_loss = 0.0
    print(f"Epoch [{epoch + 1}/{num_epoches}] started", flush=True)

    for batch_idx, (images, labels) in enumerate(train_data, start=1):
        # 每个 batch 训练前先清空梯度
        optimizer.zero_grad()
        images = images.to(device)
        labels = labels.to(device)

        # 原始 MNIST 图片 shape:
        # (batch, 1, 28, 28)
        #
        # 当前这版 ViT 代码里，patchify 逻辑是直接在训练脚本里做的：
        # (batch, 1, 28, 28) -> (batch, 49, 16)
        #
        # 这里按空间位置切成 7x7 个 patch，
        # 每个 patch 是一个真实的 4x4 局部区域
        images=images.reshape(
            images.size(0),
            images.size(2)//pat_wid,
            pat_wid,
            images.size(3)//pat_len,
            pat_len,
        )
        images=images.permute(0,1,3,2,4)
        images=images.reshape(images.size(0),num_patches,patch_area)
        pred=MyViT(images)

        # pred shape: (batch, 10)
        # labels shape: (batch,)
        loss=criterion(pred,labels)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 记录当前 batch 的 loss
        running_loss += loss.item()

        if batch_idx % log_interval == 0 or batch_idx == len(train_data):
            print(
                f"Epoch [{epoch + 1}/{num_epoches}] "
                f"Batch [{batch_idx}/{len(train_data)}] "
                f"Loss: {loss.item():.4f}",
                flush=True,
            )

    # 打印当前 epoch 的平均损失
    avg_loss = running_loss / len(train_data)
    print(f"Epoch [{epoch + 1}/{num_epoches}] Loss: {avg_loss:.4f}", flush=True)

# 保存 checkpoint
# 不只保存参数，还把建模所需的超参数一起存起来
# 这样 draw.py 或其他推理脚本可以直接还原模型结构
torch.save(
    {
        "model_state_dict": MyViT.state_dict(),
        "config": {
            "d_model": d_model,
            "num_heads": num_heads,
            "dff": dff,
            "dropout": dropout,
            "num_patches": num_patches,
        },
    },
    save_path,
)
print(f"Model saved to: {save_path}", flush=True)
