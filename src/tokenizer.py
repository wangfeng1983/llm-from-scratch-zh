"""
BPE 分词器实现（Byte Pair Encoding）
================================
分词器负责将原始文本转换为模型可处理的 token id 序列。

BPE 算法核心思路：
  1. 从字符级别的词汇表开始
  2. 统计相邻字节对的出现频率
  3. 反复合并最高频的字节对，扩充词汇表
  4. 重复直到词汇表达到目标大小

示例：
  "hello world" → ["hello", "world"] → [15496, 995]
"""

import re
import json
from collections import Counter
from pathlib import Path


class BPETokenizer:
    """
    简化版 BPE 分词器（参考 GPT-2 实现）

    用法：
        tokenizer = BPETokenizer()
        tokenizer.train(texts, vocab_size=1000)
        ids = tokenizer.encode("你好，世界")
        text = tokenizer.decode(ids)
    """

    def __init__(self):
        self.vocab: dict[str, int] = {}     # 词 → id
        self.id_to_token: dict[int, str] = {}  # id → 词
        self.merges: list[tuple[str, str]] = []  # BPE 合并规则

        # 特殊 token
        self.pad_token = "<|pad|>"
        self.eos_token = "<|endoftext|>"
        self.unk_token = "<|unk|>"

    def train(self, texts: list[str], vocab_size: int = 1000) -> None:
        """
        在给定文本上训练 BPE 分词器

        Args:
            texts:      训练文本列表
            vocab_size: 目标词汇表大小
        """
        print(f"开始训练 BPE 分词器，目标词汇表大小：{vocab_size}")

        # 第一步：初始化基础词汇表（字符级别）
        # 将每个词表示为字符序列（末尾加特殊结束符 </w>）
        word_freq: Counter = Counter()
        for text in texts:
            for word in text.split():
                word_freq[word] += 1

        # 将词拆分为字符
        vocab_words = {
            ' '.join(list(word)) + ' </w>': freq
            for word, freq in word_freq.items()
        }

        # 收集所有基础字符
        chars = set()
        for word in vocab_words:
            chars.update(word.split())

        # 初始化词汇表（特殊 token + 基础字符）
        special_tokens = [self.pad_token, self.eos_token, self.unk_token]
        all_tokens = special_tokens + sorted(chars)
        self.vocab = {token: idx for idx, token in enumerate(all_tokens)}
        self.id_to_token = {idx: token for token, idx in self.vocab.items()}

        # 第二步：BPE 合并循环
        num_merges = vocab_size - len(self.vocab)
        for i in range(num_merges):
            # 统计所有相邻字节对的频率
            pairs = self._get_stats(vocab_words)
            if not pairs:
                break

            # 选择最高频的字节对
            best_pair = max(pairs, key=pairs.get)

            # 合并这个字节对
            vocab_words = self._merge_vocab(best_pair, vocab_words)
            self.merges.append(best_pair)

            # 将新合并的 token 加入词汇表
            new_token = ''.join(best_pair).replace(' ', '')
            self.vocab[new_token] = len(self.vocab)
            self.id_to_token[len(self.id_to_token)] = new_token

            if (i + 1) % 100 == 0:
                print(f"  合并进度：{i + 1}/{num_merges}，当前词汇表大小：{len(self.vocab)}")

        print(f"训练完成！最终词汇表大小：{len(self.vocab)}")

    def _get_stats(self, vocab_words: dict) -> Counter:
        """统计所有字节对的出现频率"""
        pairs: Counter = Counter()
        for word, freq in vocab_words.items():
            symbols = word.split()
            for i in range(len(symbols) - 1):
                pairs[(symbols[i], symbols[i + 1])] += freq
        return pairs

    def _merge_vocab(self, pair: tuple, vocab_words: dict) -> dict:
        """合并词汇表中所有出现该字节对的词"""
        new_vocab = {}
        bigram = re.escape(' '.join(pair))
        pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        for word in vocab_words:
            new_word = pattern.sub(''.join(pair), word)
            new_vocab[new_word] = vocab_words[word]
        return new_vocab

    def encode(self, text: str) -> list[int]:
        """
        将文本编码为 token id 列表

        Args:
            text: 输入文本

        Returns:
            token id 列表
        """
        tokens = []
        for word in text.split():
            # 将词拆分为字符序列
            chars = list(word) + ['</w>']
            # 应用 BPE 合并规则
            for pair in self.merges:
                i = 0
                while i < len(chars) - 1:
                    if chars[i] == pair[0] and chars[i + 1] == pair[1]:
                        chars = chars[:i] + [''.join(pair)] + chars[i + 2:]
                    else:
                        i += 1
            tokens.extend(chars)

        # 将 token 转换为 id
        ids = []
        for token in tokens:
            ids.append(
                self.vocab.get(token, self.vocab.get(self.unk_token, 0))
            )
        return ids

    def decode(self, ids: list[int]) -> str:
        """
        将 token id 列表解码为文本

        Args:
            ids: token id 列表

        Returns:
            解码后的文本
        """
        tokens = [self.id_to_token.get(i, self.unk_token) for i in ids]
        text = ' '.join(tokens)
        text = text.replace('</w> ', ' ').replace('</w>', '')
        return text

    def save(self, path: str) -> None:
        """保存分词器到文件"""
        data = {
            'vocab': self.vocab,
            'merges': self.merges,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2))
        print(f"分词器已保存到：{path}")

    @classmethod
    def load(cls, path: str) -> 'BPETokenizer':
        """从文件加载分词器"""
        data = json.loads(Path(path).read_text())
        tokenizer = cls()
        tokenizer.vocab = data['vocab']
        tokenizer.id_to_token = {int(v): k for k, v in data['vocab'].items()}
        tokenizer.merges = [tuple(p) for p in data['merges']]
        return tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
