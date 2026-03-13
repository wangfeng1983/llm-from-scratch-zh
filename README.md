<div align="center">

# 🧠 从零构建大语言模型（中文版）

**LLM From Scratch · 全中文注释 · 可运行代码 · 无废话实战**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![Stars](https://img.shields.io/github/stars/wangfeng1983/llm-from-scratch-zh?style=social)](https://github.com/wangfeng1983/llm-from-scratch-zh/stargazers)

> 📖 本项目用**最直白的中文**，带你从一行代码都没有，一步步构建出一个可以对话的语言模型。
> 代码注释、文档、示例**全部中文**，专为中文开发者打造。

[快速开始](#-快速开始) · [章节目录](#-章节目录) · [在线体验](#-在线体验) · [学习路径](#-推荐学习路径) · [参与贡献](#-参与贡献)

</div>

---

## ✨ 为什么是这个项目？

| 痛点 | 本项目的解法 |
|------|-------------|
| 国外教程全英文，理解成本高 | **全中文注释**，术语中英对照 |
| 代码跑不通 / 依赖混乱 | 每章独立可运行，`pip install -r requirements.txt` 一键就绪 |
| 只讲理论，不讲工程 | 从数据清洗到模型部署，完整闭环 |
| 内容陈旧，不含 RLHF / MoE | 覆盖 **2025-2026 最新技术**（RLHF、MoE、KV Cache、推理扩展） |
| 没有中文社区讨论 | 配套 Issues 讨论区，欢迎提问 |

---

## 📚 章节目录

### 🔰 基础篇

| 章节 | 内容 | 代码 | 文档 |
|------|------|------|------|
| 第 1 章 | [大语言模型是什么](docs/01-什么是大语言模型.md) | — | ✅ |
| 第 2 章 | [文本处理与分词器实现](docs/02-文本处理与分词器.md) | [tokenizer.py](src/tokenizer.py) | ✅ |
| 第 3 章 | [注意力机制从零手写](docs/03-注意力机制详解.md) | [attention.py](src/attention.py) | ✅ |
| 第 4 章 | [Transformer 架构搭建](docs/04-Transformer架构实现.md) | [model.py](src/model.py) | ✅ |

### ⚙️ 进阶篇

| 章节 | 内容 | 代码 | 文档 |
|------|------|------|------|
| 第 5 章 | [GPT 完整实现与训练](docs/05-GPT完整实现.md) | [trainer.py](src/trainer.py) | ✅ |
| 第 6 章 | [预训练数据处理](docs/06-预训练数据处理.md) | [dataset.py](src/dataset.py) | ✅ |
| 第 7 章 | [指令微调 SFT](docs/07-指令微调SFT.md) | [finetune.py](src/finetune.py) | ✅ |
| 第 8 章 | [RLHF 强化学习对齐](docs/08-RLHF强化学习对齐.md) | [rlhf.py](src/rlhf.py) | ✅ |

### 🚀 实战篇

| 章节 | 内容 | 代码 | 文档 |
|------|------|------|------|
| 第 9 章 | [KV Cache 推理加速](docs/09-KV-Cache推理加速.md) | [inference.py](src/inference.py) | ✅ |
| 第 10 章 | [MoE 混合专家架构](docs/10-MoE混合专家架构.md) | [moe.py](src/moe.py) | 🚧 |
| 第 11 章 | [推理扩展与思维链](docs/11-推理扩展与思维链.md) | — | 🚧 |
| 第 12 章 | [本地部署与量化](docs/12-本地部署与量化.md) | [deploy.py](src/deploy.py) | 🚧 |

---

## 🚀 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/wangfeng1983/llm-from-scratch-zh.git
cd llm-from-scratch-zh

# 2. 安装依赖（推荐 Python 3.10+）
pip install -r requirements.txt

# 3. 运行第一个示例：训练一个迷你 GPT
python examples/train_mini_gpt.py

# 4. 与你的模型对话
python examples/chat_demo.py --model outputs/mini_gpt.pt
```

---

## 💻 在线体验

| 平台 | 链接 | 说明 |
|------|------|------|
| Google Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wangfeng1983/llm-from-scratch-zh/blob/main/notebooks/01_快速入门.ipynb) | 无需本地环境，免费 GPU |
| 本地 Jupyter | `jupyter lab notebooks/` | 需先安装依赖 |

---

## 📐 推荐学习路径

```
【完全新手】约 4-6 周
第1章 → 第2章 → 第3章 → 第4章 → 第5章 → 跑通 train_mini_gpt.py

【有深度学习基础】约 2-3 周
第3章 → 第4章 → 第5章 → 第6章 → 第7章

【想了解前沿技术】
第8章（RLHF） → 第9章（KV Cache） → 第10章（MoE） → 第11章（推理扩展）
```

---

## 🏗️ 项目结构

```
llm-from-scratch-zh/
├── docs/              # 每章详细文档（全中文）
├── src/               # 核心模块源码（全中文注释）
│   ├── tokenizer.py   # BPE 分词器
│   ├── attention.py   # 多头注意力机制
│   ├── model.py       # GPT 完整架构
│   ├── dataset.py     # 数据加载与处理
│   ├── trainer.py     # 训练循环
│   ├── finetune.py    # SFT 微调
│   ├── rlhf.py        # RLHF 对齐
│   └── inference.py   # 推理与 KV Cache
├── notebooks/         # 交互式 Jupyter 教程
├── examples/          # 可直接运行的示例脚本
└── assets/            # 图片与示意图
```

---

## 🔑 核心概念速查

<details>
<summary><b>什么是 Attention（注意力机制）？</b></summary>

注意力机制让模型在处理每个词时，能够"关注"句子中与它相关的其他词。
数学上：`Attention(Q, K, V) = softmax(QK^T / √d_k) · V`
详见 → [第3章文档](docs/03-注意力机制详解.md)

</details>

<details>
<summary><b>预训练和微调有什么区别？</b></summary>

- **预训练**：用海量无标注文本学习语言规律（"学会语言"）
- **SFT 微调**：用高质量指令数据让模型学会"听话"（"学会服从指令"）
- **RLHF**：用人类反馈继续优化，让输出更符合人类偏好（"学会讨人喜欢"）

</details>

<details>
<summary><b>KV Cache 是什么？为什么重要？</b></summary>

推理时复用已计算的 Key/Value，避免重复计算，推理速度可提升 **5-10 倍**。
详见 → [第9章文档](docs/09-KV-Cache推理加速.md)

</details>

---

## 🗺️ 技术路线图

- [x] 第 1-5 章：GPT 架构完整实现
- [x] 第 6-8 章：预训练 + SFT + RLHF
- [x] 第 9 章：KV Cache 推理加速
- [ ] 第 10 章：MoE 混合专家架构（进行中）
- [ ] 第 11 章：推理扩展 / 思维链
- [ ] 第 12 章：量化部署（GGUF / llama.cpp）
- [ ] 多模态扩展（图文模型）

---

## 📊 和其他教程的对比

| | 本项目 | Raschka《LLMs From Scratch》 | Karpathy Zero to Hero |
|--|--------|-------------------------------|----------------------|
| 语言 | ✅ 全中文 | ❌ 英文 | ❌ 英文 |
| 代码注释 | ✅ 全中文 | ❌ 英文 | ❌ 英文 |
| RLHF | ✅ | ✅ | ❌ |
| MoE 架构 | ✅ | ❌ | ❌ |
| KV Cache | ✅ | ✅ | ❌ |
| 推理扩展 | ✅ | ❌ | ❌ |
| 可运行代码 | ✅ | ✅ | ✅ |

---

## 🤝 参与贡献

欢迎提交 PR！贡献方式：
- 🐛 发现 Bug → [提 Issue](https://github.com/wangfeng1983/llm-from-scratch-zh/issues)
- 📝 完善文档 → Fork → 修改 → PR
- 💡 新章节建议 → [Discussions](https://github.com/wangfeng1983/llm-from-scratch-zh/discussions)

详见 [CONTRIBUTING.md](CONTRIBUTING.md)

---

## 📖 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer 原始论文
- [Build a LLM From Scratch](https://github.com/rasbt/LLMs-from-scratch) - Sebastian Raschka
- [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) - Andrej Karpathy
- [Lil'Log](https://lilianweng.github.io/) - Lilian Weng

---

## 📄 许可证

本项目基于 [MIT License](LICENSE) 开源，请自由使用和二次创作，附上来源链接即可。

---

<div align="center">

如果这个项目对你有帮助，请点个 ⭐ Star！这是对我最大的鼓励。

**觉得有用？分享给你的朋友吧 👇**

</div>
