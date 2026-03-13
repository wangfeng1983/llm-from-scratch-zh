"""
GPT 完整架构实现（从零搭建）
================================
本模块实现了一个完整的 GPT 风格语言模型，包含：
  - Token Embedding（词嵌入）
  - Position Embedding（位置嵌入）
  - N 个 Transformer Block（核心模块）
  - LayerNorm + 输出投影

架构示意：
  输入 token ids
      ↓
  Token Embedding + Position Embedding
      ↓
  Transformer Block × N（因果注意力 + FFN）
      ↓
  LayerNorm
      ↓
  输出层（Linear → logits）
      ↓
  词汇表上的概率分布（Softmax）
"""

import torch
import torch.nn as nn
from dataclasses import dataclass
from .attention import CausalSelfAttention


@dataclass
class GPTConfig:
    """GPT 模型超参数配置"""
    vocab_size: int = 50257       # 词汇表大小（GPT-2 默认值）
    max_seq_len: int = 1024       # 最大序列长度
    d_model: int = 768            # 模型隐层维度
    num_heads: int = 12           # 注意力头数
    num_layers: int = 12          # Transformer 层数
    ffn_dim: int = 3072           # 前馈网络中间层维度（通常为 4 × d_model）
    dropout: float = 0.1          # Dropout 概率

    # 几种预设配置，方便快速调用
    @classmethod
    def small(cls):
        """迷你 GPT（~10M 参数，适合学习和本地实验）"""
        return cls(d_model=256, num_heads=8, num_layers=4, ffn_dim=1024)

    @classmethod
    def gpt2_small(cls):
        """GPT-2 Small 配置（~117M 参数）"""
        return cls(d_model=768, num_heads=12, num_layers=12, ffn_dim=3072)

    @classmethod
    def gpt2_medium(cls):
        """GPT-2 Medium 配置（~345M 参数）"""
        return cls(d_model=1024, num_heads=16, num_layers=24, ffn_dim=4096)


class FeedForward(nn.Module):
    """
    前馈网络（FFN / MLP）
    
    结构：Linear → GELU → Linear → Dropout
    
    每个 Transformer Block 中都有一个 FFN，
    负责对注意力输出做非线性变换，增加模型表达能力。
    """

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, ffn_dim),  # 扩展维度（通常 4 倍）
            nn.GELU(),                     # GELU 激活（比 ReLU 更平滑）
            nn.Linear(ffn_dim, d_model),  # 压缩回原始维度
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    Transformer Block（GPT 的核心重复单元）

    结构：
      x → LayerNorm → CausalSelfAttention → 残差连接
        → LayerNorm → FeedForward → 残差连接

    注意：GPT 使用 Pre-LayerNorm（先做归一化再做注意力），
    与原始 Transformer 的 Post-LayerNorm 不同，训练更稳定。
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)   # 注意力前的 LayerNorm
        self.ln2 = nn.LayerNorm(config.d_model)   # FFN 前的 LayerNorm
        self.attn = CausalSelfAttention(
            d_model=config.d_model,
            num_heads=config.num_heads,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )
        self.ffn = FeedForward(config.d_model, config.ffn_dim, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 残差连接 1：注意力子层
        x = x + self.attn(self.ln1(x))
        # 残差连接 2：前馈子层
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    """
    GPT 完整模型

    Args:
        config: GPTConfig 超参数配置
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # 词嵌入 + 位置嵌入
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        # N 个 Transformer Block
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])

        # 最终 LayerNorm + 输出投影（映射到词汇表大小）
        self.ln_final = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 权重共享：输出层矩阵 = 词嵌入矩阵（节省参数，GPT 原文做法）
        self.lm_head.weight = self.token_emb.weight

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """权重初始化（按 GPT-2 原始做法）"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,       # 输入 token ids (batch, seq_len)
        labels: torch.Tensor = None,   # 训练时传入，用于计算损失
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            logits: 每个位置的词汇表概率分数 (batch, seq_len, vocab_size)
            loss:   交叉熵损失（训练时返回，推理时为 None）
        """
        batch_size, seq_len = input_ids.shape
        assert seq_len <= self.config.max_seq_len, \
            f"序列长度 {seq_len} 超过最大限制 {self.config.max_seq_len}"

        # 1. 词嵌入 + 位置嵌入
        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        x = self.emb_dropout(x)

        # 2. 逐层 Transformer Block
        for block in self.blocks:
            x = block(x)

        # 3. 最终归一化 + 输出投影
        x = self.ln_final(x)
        logits = self.lm_head(x)  # (batch, seq_len, vocab_size)

        # 4. 计算损失（训练时）
        loss = None
        if labels is not None:
            # 语言模型训练：预测下一个 token
            # 输入 [A, B, C, D] → 预测 [B, C, D, ?]
            # 所以 logits 错开一位与 labels 对齐
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,  # -100 的位置不计算损失（用于 padding）
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,  # 初始输入（prompt）
        max_new_tokens: int = 100,
        temperature: float = 1.0,  # 温度：越低越确定，越高越随机
        top_k: int = 50,           # Top-K 采样
    ) -> torch.Tensor:
        """
        自回归生成文本

        Args:
            input_ids:      输入 token ids (1, seq_len)
            max_new_tokens: 最多生成多少个新 token
            temperature:    采样温度（0.1=保守，1.0=正常，2.0=随机）
            top_k:          只从概率最高的 top_k 个 token 中采样

        Returns:
            生成后的完整 token ids (1, seq_len + max_new_tokens)
        """
        self.eval()
        for _ in range(max_new_tokens):
            # 如果序列太长，截断到最大长度
            cur_ids = input_ids[:, -self.config.max_seq_len:]

            # 前向传播
            logits, _ = self(cur_ids)

            # 取最后一个位置的 logits
            next_logits = logits[:, -1, :] / temperature  # 温度缩放

            # Top-K 采样：只保留 top_k 个候选 token
            if top_k > 0:
                top_values, _ = torch.topk(next_logits, top_k)
                threshold = top_values[:, -1].unsqueeze(-1)
                next_logits[next_logits < threshold] = float('-inf')

            # 采样
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # 追加到序列
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def num_parameters(self) -> int:
        """统计模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
