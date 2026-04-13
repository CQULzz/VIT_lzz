import torch
import torch.nn as nn
import math


# 这一版 ViT 的输入约定。
#
# 在训练脚本里，原始 MNIST 图像先从：
# (batch, 1, 28, 28)
# 变成：
# (batch, 49, 16)
#
# 这三个维度的含义分别是：
# - batch: 一个 batch 中样本的数量
# - 49: 一张 28x28 图被切成的 patch 数量，即 7 x 7
# - 16: 每个 patch 的长度，因为每个 patch 是 4 x 4，展平后就是 16
#
# 送入 PatchEmbedding 后，张量会变成：
# (batch, 50, d_model)
#
# 这里的 50 = 49 个图像 patch + 1 个额外的 CLS token。
# CLS token 是专门给分类任务用的“全局汇总位置”，最后分类时只取它。
#
# 对多头注意力来说，还需要满足：
# d_model = num_heads * d_k
# 也就是每个头分到的维度 d_k 乘上头数后，能够还原回 d_model。


class PatchEmbedding(nn.Module):
    # PatchEmbedding 的职责有三件事：
    # 1. 把每个 16 维 patch 线性映射到 d_model 维
    # 2. 在序列最前面拼接一个可学习的 CLS token
    # 3. 给序列中每个位置加上可学习的位置编码
    #
    # 输入 shape:
    # (batch, 49, 16)
    #
    # 输出 shape:
    # (batch, 50, d_model)
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

        # 把 patch 的原始长度 16 投影到 Transformer 使用的特征维度 d_model。
        self.patch_embed = nn.Linear(16, d_model)

        # CLS token 是一个可学习参数。
        # 初始形状是 (1, 1, d_model)，forward 时会扩展到整个 batch。
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # 位置编码同样是可学习参数。
        # 50 表示 49 个 patch token + 1 个 CLS token。
        self.pos_embed = nn.Parameter(torch.zeros(1, 50, d_model))

    def forward(self, x):
        # 当前 batch 大小。
        batch = x.size(0)

        # 扩展 CLS token，使每个样本都在序列最前面拥有一个 CLS 位置。
        # 形状：
        # (1, 1, d_model) -> (batch, 1, d_model)
        cls_tokens = self.cls_token.expand(batch, 1, self.d_model)

        # 对每个 patch 做线性投影：
        # (batch, 49, 16) -> (batch, 49, d_model)
        x = self.patch_embed(x)

        # 把 CLS token 拼接到 patch 序列最前面：
        # (batch, 49, d_model) -> (batch, 50, d_model)
        x = torch.cat([cls_tokens, x], dim=1)

        # 加上位置编码。
        # 位置编码不会改变形状，只会给不同位置的 token 引入可区分的位置信息。
        x = x + self.pos_embed
        return x


class ForwardFeedBack(nn.Module):
    # Transformer / ViT 中的前馈网络。
    # 它对序列里的每个 token 独立地做两层 MLP 变换，
    # 不会在 token 之间做混合；token 之间的交互主要发生在注意力层。
    #
    # 输入 shape:
    # (batch, seq_len, d_model)
    #
    # 输出 shape:
    # (batch, seq_len, d_model)
    def __init__(self, d_model, dff):
        super().__init__()

        # 第一层把特征维度从 d_model 扩张到 dff。
        self.wise_pos_in = nn.Linear(d_model, dff)

        # 第二层再把维度压回 d_model，方便和残差分支相加。
        self.wise_pos_out = nn.Linear(dff, d_model)

    def forward(self, x):
        # 形状变化：
        # (batch, seq_len, d_model)
        # -> (batch, seq_len, dff)
        # -> ReLU
        # -> (batch, seq_len, d_model)
        return self.wise_pos_out(torch.relu(self.wise_pos_in(x)))


class MultiHead(nn.Module):
    # 多头自注意力层。
    #
    # 输入 shape:
    # (batch, seq_len, d_model)
    #
    # 输出 shape:
    # (batch, seq_len, d_model)
    def __init__(self, d_model, num_heads):
        self.d_model = d_model
        super().__init__()

        # d_model 必须能被头数整除，
        # 这样每个头才能分到同样大小的子空间。
        assert self.d_model % num_heads == 0, "d_model ERROR"
        self.num_heads = num_heads

        # Q、K、V 的线性投影层。
        # 输入和输出都是 d_model，区别在于参数不同。
        self.Wq = nn.Linear(self.d_model, self.d_model)
        self.Wk = nn.Linear(self.d_model, self.d_model)
        self.Wv = nn.Linear(self.d_model, self.d_model)

        # 多头输出重新拼接后，再过一个输出线性层。
        self.Wo = nn.Linear(self.d_model, self.d_model)

    def scaled_dot_product(self, Q, K, V):
        # Q、K、V 的形状：
        # (batch, num_heads, seq_len, d_k)
        #
        # 注意力分数的计算：
        # Q @ K^T
        # 结果形状：
        # (batch, num_heads, seq_len, seq_len)
        #
        # 这里每个 query 位置都会对序列中所有 key 位置打分。
        prob = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_model // self.num_heads)

        # 在最后一维做 softmax，
        # 把“打分”变成“每个 query 对所有 key 的注意力权重分布”。
        prob = torch.softmax(prob, dim=-1)

        # 注意力权重与 V 相乘，得到每个头的输出：
        # (batch, num_heads, seq_len, d_k)
        attn_score = torch.matmul(prob, V)
        return attn_score

    def split_heads(self, image):
        # 输入：
        # (batch, seq_len, d_model)
        #
        # 先 reshape 成：
        # (batch, seq_len, num_heads, d_k)
        #
        # 再 transpose 成：
        # (batch, num_heads, seq_len, d_k)
        #
        # 这样每个头就能独立地计算自己的注意力。
        image_split_heads = image.contiguous().view(
            image.size(0),
            image.size(1),
            self.num_heads,
            -1,
        ).transpose(2, 1)
        return image_split_heads

    def combine_heads(self, image):
        # 输入：
        # (batch, num_heads, seq_len, d_k)
        #
        # 先 transpose 回：
        # (batch, seq_len, num_heads, d_k)
        #
        # 再把 num_heads 和 d_k 合并回 d_model：
        # (batch, seq_len, d_model)
        image = image.transpose(2, 1)
        image_combine_heads = image.contiguous().view(image.size(0), image.size(1), self.d_model)
        return image_combine_heads

    def forward(self, image):
        # 先把输入投影成 Q、K、V，然后分别拆成多头形式。
        Q = self.split_heads(self.Wq(image))
        K = self.split_heads(self.Wk(image))
        V = self.split_heads(self.Wv(image))

        # 每个头先独立做 scaled dot-product attention，
        # 然后再把所有头拼回去。
        attn_score = self.combine_heads(self.scaled_dot_product(Q, K, V))

        # 最后通过输出线性层，得到标准的 d_model 维输出。
        output = self.Wo(attn_score)
        return output


class EncoderLayer(nn.Module):
    # 单个 Encoder 层由两部分组成：
    # 1. 多头自注意力
    # 2. 前馈网络
    #
    # 每个子层后面都接：
    # 残差连接 + Dropout + LayerNorm
    def __init__(self, d_model, num_heads, dff, dropout):
        super().__init__()
        self.self_attn = MultiHead(d_model, num_heads)
        self.ffb = ForwardFeedBack(d_model, dff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 第一部分：多头自注意力。
        # 输入和输出形状相同，都是 (batch, seq_len, d_model)。
        attn_output = self.self_attn(x)

        # 残差连接：
        # 原输入 x 与注意力输出相加，然后经过 dropout 和 layer norm。
        x = self.norm1(x + self.dropout(attn_output))

        # 第二部分：前馈网络。
        ff_output = self.ffb(x)

        # 再做一次残差连接和归一化。
        x = self.norm2(x + self.dropout(ff_output))
        return x


class ViT(nn.Module):
    # 最终的 Vision Transformer 模型。
    #
    # 前向流程可以概括为：
    # patch 序列 -> PatchEmbedding -> 多层 Encoder -> 取 CLS -> 分类头
    def __init__(self, d_model, num_heads, dff, dropout):
        super().__init__()

        # patch embedding 模块负责把原始 patch 序列转换成 Transformer 可处理的 token 序列。
        self.pe = PatchEmbedding(d_model)

        # 分类头。
        # 最后会把 CLS token 的表示映射到 10 个数字类别。
        self.output = nn.Linear(d_model, 10)

        # 堆叠 4 个独立的 EncoderLayer。
        # 这里是 4 个互不共享参数的层，不是同一个层重复引用 4 次。
        self.MutiEncoder = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dff, dropout) for _ in range(4)]
        )

    def forward(self, x):
        # 输入 x 的形状：
        # (batch, 49, 16)
        #
        # 49 是 patch 数量，16 是单个 patch 的展开长度。

        # PatchEmbedding 之后：
        # (batch, 49, 16) -> (batch, 50, d_model)
        x = self.pe(x)

        # 依次通过 4 层 Encoder。
        for layer in self.MutiEncoder:
            x = layer(x)

        # 取第 0 个位置，也就是 CLS token。
        # 形状：
        # (batch, 50, d_model) -> (batch, d_model)
        x = x[:, 0]

        # 分类头输出 10 类 logits：
        # (batch, d_model) -> (batch, 10)
        x = self.output(x)
        return x
