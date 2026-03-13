"""
注意力机制实现（从零手写）
================================
本模块实现了以下几种注意力机制：
  1. 基础点积注意力（Scaled Dot-Product Attention）
  2. 因果注意力（Causal Self-Attention，用于 GPT）
  3. 多头注意力（Multi-Head Attention）

数学原理：
  Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) · V

  其中：
  - Q（Query）：查询矩阵
  - K（Key）：键矩阵
  - V（Value）：值矩阵
  - d_k：键向量的维度（用于缩放，防止梯度消失）
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """
    缩放点积注意力（最基础的注意力计算单元）

    Args:
        dropout: 注意力权重的 Dropout 概率，用于正则化
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,  # 查询矩阵 (batch, heads, seq_len, d_k)
        k: torch.Tensor,  # 键矩阵   (batch, heads, seq_len, d_k)
        v: torch.Tensor,  # 值矩阵   (batch, heads, seq_len, d_v)
        mask: torch.Tensor = None,  # 掩码矩阵（可选），用于因果注意力或 padding
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            output: 注意力加权后的输出 (batch, heads, seq_len, d_v)
            attn_weights: 注意力权重 (batch, heads, seq_len, seq_len)
        """
        d_k = q.size(-1)  # 键向量维度，用于缩放

        # 第一步：计算注意力分数 = Q * K^T / sqrt(d_k)
        # (batch, heads, seq_len, d_k) x (batch, heads, d_k, seq_len)
        # → (batch, heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        # 第二步：应用掩码（将被遮住的位置设为负无穷，softmax 后趋近于 0）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 第三步：Softmax 归一化，得到注意力权重（概率分布）
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 第四步：用注意力权重对 V 加权求和
        output = torch.matmul(attn_weights, v)

        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制

    核心思路：
      不用一个大注意力，而是用 num_heads 个小注意力并行计算，
      每个"头"关注不同的语义子空间，最后拼接再投影。

    Args:
        d_model:   模型总维度（如 GPT-2 small 是 768）
        num_heads: 注意力头数（如 GPT-2 small 是 12）
        dropout:   Dropout 概率
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # Q、K、V 的线性投影层（合并成一个大矩阵，效率更高）
        self.w_q = nn.Linear(d_model, d_model, bias=False)  # Query 投影
        self.w_k = nn.Linear(d_model, d_model, bias=False)  # Key 投影
        self.w_v = nn.Linear(d_model, d_model, bias=False)  # Value 投影
        self.w_o = nn.Linear(d_model, d_model, bias=False)  # 输出投影

        self.attention = ScaledDotProductAttention(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将张量拆分为多头形式
        (batch, seq_len, d_model) → (batch, num_heads, seq_len, d_k)
        """
        batch_size, seq_len, _ = x.shape
        # 重塑 + 转置，让 num_heads 维度在前
        x = x.view(batch_size, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将多头结果合并回原始形状
        (batch, num_heads, seq_len, d_k) → (batch, seq_len, d_model)
        """
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,       # 输入 (batch, seq_len, d_model)
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # 1. 线性投影得到 Q、K、V
        q = self.split_heads(self.w_q(x))
        k = self.split_heads(self.w_k(x))
        v = self.split_heads(self.w_v(x))

        # 2. 多头并行注意力计算
        attn_output, _ = self.attention(q, k, v, mask)

        # 3. 合并多头 + 最终线性投影
        output = self.w_o(self.merge_heads(attn_output))
        return output


class CausalSelfAttention(nn.Module):
    """
    因果自注意力（Causal Self-Attention）

    GPT 使用的注意力形式：每个位置只能"看到"自己及之前的 token，
    不能看到未来的 token（通过下三角掩码实现）。

    Args:
        d_model:    模型维度
        num_heads:  注意力头数
        max_seq_len: 最大序列长度（用于预生成因果掩码）
        dropout:    Dropout 概率
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int = 1024,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads, dropout)

        # 预生成因果掩码（下三角矩阵）：1 表示"可以看"，0 表示"不能看"
        # 例如 4x4 的因果掩码：
        # [[1, 0, 0, 0],
        #  [1, 1, 0, 0],
        #  [1, 1, 1, 0],
        #  [1, 1, 1, 1]]
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer('causal_mask', causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        # 取出对应序列长度的因果掩码
        mask = self.causal_mask[:seq_len, :seq_len]
        return self.mha(x, mask)
