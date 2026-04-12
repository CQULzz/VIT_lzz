import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as tf
import torch.optim as optim
import math


# 这一版 ViT 的输入约定：
# 原始 MNIST 图片先在训练脚本里从 (batch, 1, 28, 28)
# reshape 成 (batch, 49, 16)
# 这里的 49 表示 7x7 个 patch，16 表示每个 patch 展平后的长度 4x4=16
#
# 后续经过 PatchEmbedding 后，张量会变成：
# (batch, 50, d_model)
# 这里多出来的 1 个位置是 [CLS] token
#
# 对多头注意力来说，需要满足：
# d_model = num_heads * d_k


class PatchEmbedding(nn.Module):
    # 作用：
    # 1. 把每个 patch 从 16 维映射到 d_model 维
    # 2. 在最前面拼接一个 [CLS] token
    # 3. 给每个位置加上位置编码
    #
    # 输入 shape:
    # (batch, 49, 16)
    #
    # 输出 shape:
    # (batch, 50, d_model)
    def __init__(self,d_model):
        super().__init__()
        self.d_model=d_model

        # 把每个 patch 的长度 16 映射到 d_model
        self.patch_embed = nn.Linear(16, d_model)

        # 可学习的分类 token
        # 初始形状是 (1, 1, d_model)，forward 里会扩展到整个 batch
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # 可学习的位置编码
        # 50 = 49 个 patch + 1 个 CLS
        self.pos_embed = nn.Parameter(torch.zeros(1, 50, d_model))


    def forward(self,x):
        # 当前 batch 大小
        batch=x.size(0)

        # 把一个 CLS token 模板复制到整个 batch
        # 形状：(batch, 1, d_model)
        cls_tokens = self.cls_token.expand(batch, 1, self.d_model)

        # 每个 patch 做线性映射，得到 patch 的高维表示
        # (batch, 49, 16) -> (batch, 49, d_model)
        x=torch.relu(self.patch_embed(x))

        # 把 CLS token 拼到序列最前面
        # (batch, 49, d_model) -> (batch, 50, d_model)
        x = torch.cat([cls_tokens, x], dim=1)

        # 给每个 token 加上位置编码
        # 这里是逐元素相加，不会改变形状
        x = x + self.pos_embed
        return x

class ForwardFeedBack(nn.Module):
    # Transformer / ViT 中的前馈网络
    # 它会对序列中每个 token 的向量单独做两层 MLP 变换
    #
    # 输入 shape:
    # (batch, seq_len, d_model)
    #
    # 输出 shape:
    # (batch, seq_len, d_model)
    def __init__(self,d_model,dff):
        super().__init__()

        # 先升维到 dff
        self.wise_pos_in=nn.Linear(d_model,dff)

        # 再降回 d_model，方便做残差连接
        self.wise_pos_out=nn.Linear(dff,d_model)

    def forward(self,x):
        # (batch, seq_len, d_model)
        # -> (batch, seq_len, dff)
        # -> ReLU
        # -> (batch, seq_len, d_model)
        return self.wise_pos_out(torch.relu(self.wise_pos_in(x)))


class MultiHead(nn.Module):
    # 多头自注意力
    #
    # 输入 shape:
    # (batch, seq_len, d_model)
    #
    # 输出 shape:
    # (batch, seq_len, d_model)
    def __init__(self,d_model, num_heads):
        self.d_model=d_model
        super().__init__()
        assert self.d_model % num_heads  == 0, "d_model ERROR"
        self.num_heads=num_heads

        self.Wq=nn.Linear(self.d_model,self.d_model)
        self.Wk=nn.Linear(self.d_model,self.d_model)
        self.Wv=nn.Linear(self.d_model,self.d_model)
        self.Wo=nn.Linear(self.d_model,self.d_model)


    def scaled_dot_product(self,Q,K,V):
        # Q, K, V 的形状都是：
        # (batch, num_heads, seq_len, d_k)
        #
        # 先算注意力分数：
        # (batch, num_heads, seq_len, seq_len)
        prob=torch.matmul(Q, K.transpose(-2,-1))/math.sqrt(self.d_model//self.num_heads)

        # 在最后一维做 softmax，得到每个 query 对所有 key 的注意力权重
        prob=torch.softmax(prob,dim=-1)

        # 用注意力权重对 V 做加权求和
        # 输出仍然是 (batch, num_heads, seq_len, d_k)
        attn_score=torch.matmul(prob,V)
        return attn_score

    def split_heads(self,image):
        # 输入：
        # (batch, seq_len, d_model)
        #
        # 先 reshape:
        # (batch, seq_len, num_heads, d_k)
        #
        # 再 transpose:
        # (batch, num_heads, seq_len, d_k)
        image_split_heads=image.contiguous().view(image.size(0),image.size(1),self.num_heads,-1).transpose(2,1)
        return image_split_heads
        
    def combine_heads(self,image):
        # 输入：
        # (batch, num_heads, seq_len, d_k)
        #
        # 先 transpose 回来：
        # (batch, seq_len, num_heads, d_k)
        #
        # 再把 num_heads 和 d_k 合并：
        # (batch, seq_len, d_model)
        image=image.transpose(2,1)
        image_combine_heads=image.contiguous().view(image.size(0),image.size(1),self.d_model)
        return image_combine_heads
    
    def forward(self,image):
        # 线性变换得到 Q / K / V
        Q=self.split_heads(self.Wq(image))
        K=self.split_heads(self.Wk(image))
        V=self.split_heads(self.Wv(image))

        # 多头注意力：
        # 先算每个头的注意力，再把多个头合回来
        attn_score=self.combine_heads(self.scaled_dot_product(Q,K,V))
        
        # 最后经过输出线性层
        output=self.Wo(attn_score)

        return output


class EncoderLayer(nn.Module):
    # 单个 Encoder 层，包含两部分：
    # 1. 多头自注意力
    # 2. 前馈网络
    #
    # 两部分后面都带：
    # 残差连接 + Dropout + LayerNorm
    def __init__(self, d_model, num_heads, dff, dropout):
        super().__init__()
        self.self_attn=MultiHead(d_model,num_heads)
        self.ffb=ForwardFeedBack(d_model,dff)
        self.norm1=nn.LayerNorm(d_model)
        self.norm2=nn.LayerNorm(d_model)
        self.dropout=nn.Dropout(dropout)


    def forward(self,x):
        # 第一个子层：自注意力
        # attn_output 和 x 的形状相同，都是 (batch, seq_len, d_model)
        attn_output=self.self_attn(x)

        # 残差连接：
        # 原输入 x + 注意力输出
        # 然后做 dropout 和 layer norm
        x=self.norm1(x+self.dropout(attn_output))

        # 第二个子层：前馈网络
        ff_output=self.ffb(x)

        # 再做一次残差连接和归一化
        x=self.norm2(x+self.dropout(ff_output))
        return x

class ViT(nn.Module):
    # 最终的 ViT 模型
    #
    # 流程：
    # patch 序列 -> PatchEmbedding -> 多层 Encoder -> 取 CLS -> 分类头
    def __init__(self, d_model, num_heads, dff, dropout):
        super().__init__()
        self.pe=PatchEmbedding(d_model)

        # 最后的分类层，把 CLS token 的表示映射到 10 个数字类别
        self.output=nn.Linear(d_model,10)

        # 堆叠 4 个独立的 EncoderLayer
        # 注意这里是 4 个新的对象，不是同一个 encoder 重复放 4 次
        self.MutiEncoder=nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dff, dropout) for _ in range(4)]
        )

    def forward(self,x):
        # x 的输入 shape:
        # (batch, 49, 16)

        # 先做 patch embedding，得到：
        # (batch, 50, d_model)
        x=self.pe(x)

        # 依次经过 4 层 encoder
        for layer in self.MutiEncoder:
            x=layer(x)

        # 取第 0 个位置，也就是 CLS token
        # 形状：(batch, d_model)
        x=x[:,0]

        # 最终输出 10 类分类分数
        # 形状：(batch, 10)
        x=self.output(x)
        return x
