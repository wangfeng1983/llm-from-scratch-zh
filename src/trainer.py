"""
训练循环实现
================================
封装了 GPT 模型的完整训练流程，包含：
  - 优化器配置（AdamW + 学习率调度）
  - 梯度裁剪（防止梯度爆炸）
  - 训练/验证循环
  - 检查点保存与加载
  - 训练日志

训练大模型的关键技巧（本模块均有实现）：
  1. AdamW 优化器（权重衰减修正版 Adam）
  2. Cosine 学习率预热 + 衰减
  3. 梯度裁剪（max_norm=1.0）
  4. 混合精度训练（FP16/BF16，可选）
"""

import os
import time
import math
import torch
import torch.nn as nn
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from torch.utils.data import DataLoader

from .model import GPT, GPTConfig


@dataclass
class TrainConfig:
    """训练超参数配置"""
    # 基础训练参数
    max_iters: int = 10000          # 总训练步数
    eval_interval: int = 500        # 每隔多少步做一次验证
    save_interval: int = 1000       # 每隔多少步保存一次检查点
    log_interval: int = 50          # 每隔多少步打印日志

    # 批次大小
    batch_size: int = 32            # 批次大小
    seq_len: int = 256              # 序列长度（训练时的上下文窗口）

    # 学习率配置
    learning_rate: float = 3e-4     # 最大学习率
    min_lr: float = 3e-5            # 最小学习率（Cosine 衰减终点）
    warmup_iters: int = 200         # 学习率预热步数
    lr_decay_iters: int = 10000     # 学习率衰减步数

    # 优化器参数
    weight_decay: float = 0.1       # 权重衰减（L2 正则化）
    beta1: float = 0.9              # Adam β1
    beta2: float = 0.95             # Adam β2
    grad_clip: float = 1.0          # 梯度裁剪阈值（0 表示不裁剪）

    # 混合精度（在有 GPU 时自动启用 BF16）
    dtype: str = 'auto'             # 'float32' / 'bfloat16' / 'float16' / 'auto'

    # 保存路径
    output_dir: str = 'outputs'     # 输出目录


class Trainer:
    """
    GPT 训练器

    用法：
        config = TrainConfig()
        trainer = Trainer(model, train_loader, val_loader, config)
        trainer.train()
    """

    def __init__(
        self,
        model: GPT,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: TrainConfig = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or TrainConfig()

        # 确定设备
        self.device = 'cuda' if torch.cuda.is_available() else \
                      'mps' if torch.backends.mps.is_available() else 'cpu'
        print(f"使用设备：{self.device}")
        self.model = self.model.to(self.device)

        # 确定训练精度
        if self.config.dtype == 'auto':
            self.dtype = torch.bfloat16 if (
                torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            ) else torch.float32
        else:
            self.dtype = getattr(torch, self.config.dtype)
        print(f"训练精度：{self.dtype}")

        # 配置优化器
        self.optimizer = self._build_optimizer()

        # 创建输出目录
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

        # 训练状态
        self.iter_num = 0
        self.best_val_loss = float('inf')

    def _build_optimizer(self) -> torch.optim.AdamW:
        """
        构建 AdamW 优化器
        
        关键：对 bias 和 LayerNorm 的参数不做权重衰减
        （只对矩阵权重做 L2 正则化）
        """
        decay_params = []    # 需要权重衰减的参数（线性层、嵌入层的权重矩阵）
        no_decay_params = [] # 不需要权重衰减的参数（bias、LayerNorm）

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or 'bias' in name or 'ln' in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optim_groups = [
            {'params': decay_params,    'weight_decay': self.config.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ]

        optimizer = torch.optim.AdamW(
            optim_groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
        )

        num_decay = sum(p.numel() for p in decay_params)
        num_no_decay = sum(p.numel() for p in no_decay_params)
        print(f"优化器参数统计：衰减参数 {num_decay:,}，不衰减参数 {num_no_decay:,}")

        return optimizer

    def get_lr(self, iter_num: int) -> float:
        """
        Cosine 学习率调度 with 预热
        
        分三段：
        1. 预热阶段（0 → warmup_iters）：线性从 0 升到 max_lr
        2. 衰减阶段（warmup_iters → lr_decay_iters）：Cosine 衰减到 min_lr
        3. 稳定阶段（> lr_decay_iters）：保持 min_lr
        """
        cfg = self.config
        # 1. 预热
        if iter_num < cfg.warmup_iters:
            return cfg.learning_rate * iter_num / cfg.warmup_iters
        # 3. 超过衰减终点
        if iter_num > cfg.lr_decay_iters:
            return cfg.min_lr
        # 2. Cosine 衰减
        decay_ratio = (iter_num - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)

    @torch.no_grad()
    def evaluate(self) -> float:
        """在验证集上计算平均 loss"""
        if self.val_loader is None:
            return float('nan')
        self.model.eval()
        losses = []
        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch.get('labels', input_ids).to(self.device)
            with torch.autocast(device_type=self.device, dtype=self.dtype):
                _, loss = self.model(input_ids, labels)
            losses.append(loss.item())
        self.model.train()
        return sum(losses) / len(losses)

    def train(self) -> None:
        """主训练循环"""
        cfg = self.config
        self.model.train()
        train_iter = iter(self.train_loader)

        print(f"\n{'='*50}")
        print(f"模型参数量：{self.model.num_parameters():,}")
        print(f"开始训练，共 {cfg.max_iters} 步")
        print(f"{'='*50}\n")

        t0 = time.time()
        for self.iter_num in range(cfg.max_iters):

            # 动态调整学习率
            lr = self.get_lr(self.iter_num)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

            # 获取一个 batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                batch = next(train_iter)

            input_ids = batch['input_ids'].to(self.device)
            labels = batch.get('labels', input_ids).to(self.device)

            # 前向传播 + 计算损失（混合精度）
            with torch.autocast(device_type=self.device, dtype=self.dtype):
                _, loss = self.model(input_ids, labels)

            # 反向传播
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # 梯度裁剪（防止梯度爆炸）
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)

            self.optimizer.step()

            # 打印训练日志
            if self.iter_num % cfg.log_interval == 0:
                t1 = time.time()
                dt = t1 - t0
                t0 = t1
                print(
                    f"步骤 {self.iter_num:6d} | "
                    f"loss {loss.item():.4f} | "
                    f"lr {lr:.2e} | "
                    f"耗时 {dt*1000/cfg.log_interval:.1f}ms/步"
                )

            # 验证评估
            if self.iter_num % cfg.eval_interval == 0:
                val_loss = self.evaluate()
                print(f"\n  ✅ 验证 loss：{val_loss:.4f}\n")

                # 保存最优模型
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best')

            # 定期保存检查点
            if self.iter_num % cfg.save_interval == 0 and self.iter_num > 0:
                self.save_checkpoint(f'step_{self.iter_num}')

        # 训练结束，保存最终模型
        self.save_checkpoint('final')
        print(f"\n🎉 训练完成！最佳验证 loss：{self.best_val_loss:.4f}")

    def save_checkpoint(self, tag: str) -> None:
        """保存检查点"""
        path = Path(self.config.output_dir) / f'{tag}.pt'
        checkpoint = {
            'iter_num': self.iter_num,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'model_config': self.model.config,
            'best_val_loss': self.best_val_loss,
        }
        torch.save(checkpoint, path)
        print(f"  💾 检查点已保存：{path}")

    @classmethod
    def load_checkpoint(cls, path: str, model: GPT) -> 'Trainer':
        """加载检查点"""
        checkpoint = torch.load(path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        trainer = cls(model, None, None, checkpoint['config'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.iter_num = checkpoint['iter_num']
        trainer.best_val_loss = checkpoint['best_val_loss']
        print(f"检查点加载成功，从步骤 {trainer.iter_num} 继续训练")
        return trainer
