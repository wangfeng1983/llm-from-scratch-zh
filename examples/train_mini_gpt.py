"""
训练一个迷你 GPT —— 5分钟入门实战
================================
这个脚本会训练一个小型 GPT 模型，在莎士比亚文本上学习写作。
不需要 GPU，CPU 也能跑！（大约 5-10 分钟）

运行方式：
    python examples/train_mini_gpt.py
"""

import sys
import urllib.request
from pathlib import Path

# 将项目根目录加入路径
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import Dataset, DataLoader
from src.model import GPT, GPTConfig
from src.trainer import Trainer, TrainConfig


# ============================================================
# 第一步：准备数据（莎士比亚文本，经典入门数据集）
# ============================================================

def download_shakespeare():
    """下载莎士比亚文本（约 1MB）"""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    path = Path("data/shakespeare.txt")
    path.parent.mkdir(exist_ok=True)

    if not path.exists():
        print("正在下载莎士比亚数据集...")
        urllib.request.urlretrieve(url, path)
        print(f"下载完成！文件大小：{path.stat().st_size / 1024:.1f} KB")
    else:
        print(f"数据集已存在：{path}")

    return path.read_text(encoding='utf-8')


class CharDataset(Dataset):
    """
    字符级数据集
    
    把文本切成固定长度的窗口，每个样本是一段连续字符。
    模型的任务：给定前 seq_len 个字符，预测后面每个字符。
    """

    def __init__(self, text: str, seq_len: int = 128):
        # 构建字符词汇表
        chars = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)
        self.seq_len = seq_len

        # 将文本转为 id 序列
        self.data = torch.tensor(
            [self.char_to_id[ch] for ch in text],
            dtype=torch.long
        )
        print(f"字符词汇表大小：{self.vocab_size}")
        print(f"数据集 token 数：{len(self.data):,}")

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        chunk = self.data[idx: idx + self.seq_len + 1]
        return {
            'input_ids': chunk[:-1],  # 输入序列
            'labels':    chunk[1:],   # 目标序列（错一位）
        }


# ============================================================
# 第二步：配置并训练模型
# ============================================================

def main():
    print("=" * 50)
    print("🧠 迷你 GPT 训练示例")
    print("=" * 50)

    # 准备数据
    text = download_shakespeare()
    dataset = CharDataset(text, seq_len=128)

    # 分割训练集/验证集（90% / 10%）
    n = len(dataset)
    train_size = int(0.9 * n)
    train_data, val_data = torch.utils.data.random_split(
        dataset, [train_size, n - train_size]
    )

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_data,   batch_size=32, shuffle=False, num_workers=0)

    # 模型配置（迷你版，参数量约 2M，CPU 也能跑）
    model_config = GPTConfig(
        vocab_size=dataset.vocab_size,
        max_seq_len=128,
        d_model=128,    # 隐层维度
        num_heads=4,    # 注意力头数
        num_layers=4,   # Transformer 层数
        ffn_dim=512,    # FFN 维度
        dropout=0.1,
    )
    model = GPT(model_config)
    print(f"\n模型参数量：{model.num_parameters():,}")

    # 训练配置
    train_config = TrainConfig(
        max_iters=2000,
        eval_interval=200,
        save_interval=1000,
        log_interval=50,
        learning_rate=3e-4,
        warmup_iters=100,
        output_dir='outputs/mini_gpt',
    )

    # 开始训练！
    trainer = Trainer(model, train_loader, val_loader, train_config)
    trainer.train()

    # ============================================================
    # 第三步：用训练好的模型生成文本
    # ============================================================
    print("\n" + "=" * 50)
    print("🎭 用训练好的模型生成莎士比亚风格文本")
    print("=" * 50)

    model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # 用前几个字符作为 prompt
    prompt = "ROMEO:"
    input_ids = torch.tensor(
        [[dataset.char_to_id[ch] for ch in prompt]],
        dtype=torch.long, device=device
    )

    output_ids = model.generate(
        input_ids,
        max_new_tokens=200,
        temperature=0.8,
        top_k=40,
    )

    generated_text = ''.join([
        dataset.id_to_char[i] for i in output_ids[0].tolist()
    ])
    print(f"\n生成的文本：\n{'-'*40}")
    print(generated_text)
    print('-' * 40)
    print("\n✅ 完成！模型已保存到 outputs/mini_gpt/")
    print("👉 下一步：阅读第3章文档，了解 Attention 机制原理")


if __name__ == '__main__':
    main()
