# Day 1 Hugging Face 生态与 Hub

对应代码：[hf_hub_basics.py](hf_hub_basics.py)。本日依据整体规划与本地代码整理；当前可读取的聊天记录没有包含 Day 1 原始讲解。

## 今天要建立的认识

Hugging Face 是围绕模型、数据集和机器学习工具形成的生态。Hub 是存放和分享模型、数据集等资源的平台；Transformers 是加载和运行 Transformer 模型的 Python 库；huggingface_hub 负责与 Hub 交互和下载文件。下载模型只是拿到文件，加载模型才会在内存中创建对象，推理则是实际执行计算。这三步不能混为一谈。

本阶段使用 `Qwen/Qwen2.5-0.5B-Instruct`。斜杠前是组织，后是仓库名；0.5B 表示约五亿参数规模，准确数量以代码统计为准；Instruct 表示已经经过指令相关训练，适合按照模板进行对话。它不是随机初始化模型，也不是仅靠下载就完成了微调。

## Hub 与 Model Card

模型主页不只是下载链接。README.md 通常会显示为 Model Card，应检查模型用途、基础模型、许可证、语言支持、使用方式、限制、推荐的 Transformers 版本及聊天模板示例。选择模型时要同时考虑任务、硬件和使用许可。

代码中的 `HfApi().list_repo_files(repo_id=MODEL_ID)` 只列出远程仓库文件名，不会把所有权重加载到内存，也不会生成答案。它需要访问网络。

## 模型仓库文件结构

| 文件 | 作用 |
| --- | --- |
| config.json | 模型结构和架构配置，如层数、隐藏维度、词表维度 |
| generation_config.json | 默认生成配置，如 EOS、采样或长度相关参数 |
| model.safetensors | 训练好的参数张量，不能用结构配置替代 |
| model-00001-of-000xx.safetensors | 分片权重的一部分，大模型可能使用多个分片 |
| model.safetensors.index.json | 指明每个参数位于哪个权重分片 |
| tokenizer.json | Fast Tokenizer 使用的分词器序列化数据 |
| tokenizer_config.json | 分词器配置，可能包含 chat_template 等内容 |
| special_tokens_map.json | 特殊 Token 的角色映射，部分仓库可能没有单独文件 |
| vocab.json 与 merges.txt | 部分 BPE 分词器使用的词表和合并规则 |
| README.md 与 LICENSE | 模型说明和许可 |

这是一组常见文件，不是所有模型必须完全相同。核心关系是：config 决定模型怎么搭，weights 决定模型学到了什么，tokenizer 决定文本如何映射为数字。分词器必须与模型匹配。

## 读取模型配置

```python
config_path = hf_hub_download(
    repo_id=MODEL_ID,
    filename="config.json",
)
with open(config_path, encoding="utf-8") as f:
    config = json.load(f)
```

`hf_hub_download` 下载指定文件并返回本地路径；返回值不是模型实例。`json.load` 把配置读成 Python 字典，`config.get("hidden_size")` 等读取字段。

| 字段 | 含义 |
| --- | --- |
| model_type | 模型家族，供 Auto 类选择实现 |
| architectures | 仓库描述的架构类名 |
| vocab_size | 模型词表维度，不一定等于分词器基础词表大小 |
| hidden_size | 每个位置隐藏向量的维度 |
| num_hidden_layers | Transformer 层数 |
| num_attention_heads | 查询注意力头数 |
| num_key_value_heads | Key/Value 头数，可能少于查询头数 |
| intermediate_size | FFN 中间层维度 |

这些字段描述结构，不是数亿个训练参数本身。只拿到 config.json 不能恢复训练后的能力。

## 下载与缓存

```python
import os
os.environ["HF_HOME"] = r"E:\huggingface"
# 应在导入 Hugging Face 库之前设置环境变量
from huggingface_hub import snapshot_download
model_path = snapshot_download(
    repo_id=MODEL_ID,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md", "LICENSE"],
)
```

`snapshot_download` 下载仓库某个版本的文件快照；`allow_patterns` 限制要下载的文件类型。该模式适合当前练习，换模型时需检查是否还需要其他格式文件。

HF_HOME 指定 Hugging Face 的存储根目录，Hub 缓存通常在其 hub 子目录中。缓存可能包含 blobs、refs、snapshots：blobs 存实际文件，refs 记录版本引用，snapshots 按提交版本组织文件。打印的模型路径可能包含版本哈希，不要手动假定固定路径。

首次运行通常需要联网下载，后续可复用缓存。`local_files_only=True` 表示只查本地；缺文件时会报错，不会自动联网补全。完整缓存后才能离线加载。磁盘上有模型文件也不表示内存或显存中已加载模型。

## 代码执行顺序与运行

在仓库根目录安装依赖并执行：

```powershell
pip install -r requirements.txt
python module01_huggingface/hf_hub_basics.py
```

`main()` 依次打印模型 ID，列出仓库文件，下载并解析 config.json，下载选定模型文件，打印本地缓存路径。今天的程序不执行模型前向传播，也不生成回答。

观察结果时，要能指出权重、配置、分词器分别是哪一类文件，以及缓存最终放在哪里。模型权重和缓存不提交到学习代码仓库。

## 复习检查

1. 为什么只有 config.json 不能得到预训练能力？
2. hf_hub_download 与 snapshot_download 分别返回什么？
3. HF_HOME 与本地项目代码目录是什么关系？
4. 列出远程文件、下载模型、加载模型、执行推理有什么区别？

参考：[Hub 文档](https://huggingface.co/docs/hub/index)、[下载指南](https://huggingface.co/docs/huggingface_hub/guides/download)。
