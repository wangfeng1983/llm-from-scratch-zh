"""
llm-from-scratch-zh 核心模块
"""
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer
from .trainer import Trainer, TrainConfig
from .attention import MultiHeadAttention, CausalSelfAttention

__all__ = [
    'GPT', 'GPTConfig',
    'BPETokenizer',
    'Trainer', 'TrainConfig',
    'MultiHeadAttention', 'CausalSelfAttention',
]
