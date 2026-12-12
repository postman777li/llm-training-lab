# LLM Training Lab

阶段二：LLM Training & Fine-tuning。共 **30 天、7 个模块、2 个完整实战项目**。

已整理 Day 1–22 的概念与代码。Day 23–30 为待学习占位。项目一为 Day 17 完整 SFT 实验，项目二为 Day 27–30 综合微调项目。

## 模块导航

| 模块 | 天数 | 内容 |
| --- | --- | --- |
| 01 | Day 1–4 | [Hugging Face 生态与 Transformers](module01_huggingface/README.md) |
| 02 | Day 5–8 | [Datasets 与大模型数据处理](module02_datasets/README.md) |
| 03 | Day 9–12 | [预训练与语言模型训练机制](module03_pretraining/README.md) |
| 04 | Day 13–17 | [SFT 监督微调](module04_sft/README.md) |
| 05 | Day 18–22 | [PEFT 与 LoRA](module05_peft_lora/README.md) |
| 06 | Day 23–26 | [QLoRA 与显存优化](module06_qlora/README.md) |
| 07 | Day 27–30 | [综合实战与实验分析](module07_projects/README.md) |

## 每日导航

| Day | 主题 | 概念笔记 | 状态 |
| --- | --- | --- | --- |
| 1 | Hugging Face 生态与 Hub | [Day 1](module01_huggingface/day01_concepts.md) | 已整理 |
| 2 | Transformers 模型加载 | [Day 2](module01_huggingface/day02_concepts.md) | 已整理 |
| 3 | Tokenizer 与 Tokenizers | [Day 3](module01_huggingface/day03_concepts.md) | 已整理 |
| 4 | 大模型推理与生成 | [Day 4](module01_huggingface/day04_concepts.md) | 已整理 |
| 5 | Hugging Face Datasets | [Day 5](module02_datasets/day05_concepts.md) | 已整理 |
| 6 | 数据集预处理 | [Day 6](module02_datasets/day06_concepts.md) | 已整理 |
| 7 | 大模型数据质量 | [Day 7](module02_datasets/day07_concepts.md) | 已整理 |
| 8 | 大模型数据组织 | [Day 8](module02_datasets/day08_concepts.md) | 已整理 |
| 9 | Language Modeling | [Day 9](module03_pretraining/day09_concepts.md) | 已整理 |
| 10 | Causal LM Loss | [Day 10](module03_pretraining/day10_concepts.md) | 已整理 |
| 11 | 预训练数据管线 | [Day 11](module03_pretraining/day11_concepts.md) | 已整理 |
| 12 | Hugging Face 预训练实验 | [Day 12](module03_pretraining/day12_concepts.md) | 已整理 |
| 13 | SFT 基础原理 | [Day 13](module04_sft/day13_concepts.md) | 已整理 |
| 14 | Chat Template | [Day 14](module04_sft/day14_concepts.md) | 已整理 |
| 15 | SFT 数据与 Loss Mask | [Day 15](module04_sft/day15_concepts.md) | 已整理 |
| 16 | TRL 与 SFTTrainer | [Day 16](module04_sft/day16_concepts.md) | 已整理 |
| 17 | 完整 SFT 实验 | [Day 17](module04_sft/day17_concepts.md) | 已整理 |
| 18 | PEFT 参数高效微调 | [Day 18](module05_peft_lora/day18_concepts.md) | 已整理 |
| 19 | LoRA 数学原理 | [Day 19](module05_peft_lora/day19_concepts.md) | 已整理 |
| 20 | LoRA 参数配置 | [Day 20](module05_peft_lora/day20_concepts.md) | 已整理 |
| 21 | LoRA 训练 | [Day 21](module05_peft_lora/day21_concepts.md) | 已整理 |
| 22 | LoRA 模型管理 | [Day 22](module05_peft_lora/day22_concepts.md) | 已整理 |
| 23 | 模型量化基础 | [Day 23](module06_qlora/day23_concepts.md) | 待学习 |
| 24 | BitsAndBytes | [Day 24](module06_qlora/day24_concepts.md) | 待学习 |
| 25 | QLoRA 原理 | [Day 25](module06_qlora/day25_concepts.md) | 待学习 |
| 26 | QLoRA 实战 | [Day 26](module06_qlora/day26_concepts.md) | 待学习 |
| 27 | 微调项目准备 | [Day 27](module07_projects/day27_concepts.md) | 待学习 |
| 28 | 完整 LoRA / QLoRA 训练 | [Day 28](module07_projects/day28_concepts.md) | 待学习 |
| 29 | 微调效果评估 | [Day 29](module07_projects/day29_concepts.md) | 待学习 |
| 30 | 项目整理与复现 | [Day 30](module07_projects/day30_concepts.md) | 待学习 |

## 运行模块一

使用当前项目的 Python 环境：

```powershell
pip install -r requirements.txt
python module01_huggingface/hf_hub_basics.py
python module01_huggingface/load_model.py
python module01_huggingface/tokenizer_practice.py
python module01_huggingface/inference.py
```

Day 1 联网下载模型，Day 2–4 从本地缓存加载；缓存设置为 `E:\huggingface`。这些路径可按实际电脑修改。依赖暂未锁定版本，后续训练模块随课程补充依赖与复现配置。

## 笔记来源与更新方式

Day 3–4 保存了所引用聊天中可读取的完整讲解、代码示例及追问，并纠正 Qwen 模板与词表维度的易混表述。Day 1–2 按整体规划和本地代码整理，Day 2 加入聊天中的 from_config 追问；未声称恢复了不可读取的原始课程全文。

每次学习后更新当天概念文件、追问、当天代码与运行观察，同时更新本页和模块页的状态。共享数据处理与训练流程在后续项目中逐步整合。未学习代码只有占位说明，不含虚构运行结果。

两个项目的保存与评估说明分别见 [SFT 实验](module04_sft/sft_experiment.py) 和 [综合项目](module07_projects/full_llm_finetuning/README.md)。完整原始学习规划见 [STUDY_PLAN.txt](STUDY_PLAN.txt)。


## 本地与 GitHub 文档约定

概念 Markdown、模块导航和数据流文档保存在 GitHub。本地工作区使用 Git sparse-checkout 排除所有 .md 文件，保留 Python 代码及必要配置；后续更新文档后继续维持这一约定。

模块二已同步 Day 5–8 本地代码、[数据流说明](module02_datasets/data_flow.md)和[工程实践说明](module02_datasets/engineering_notes.md)。Day 5–7 依据现有代码整理并加入可读取追问；Day 8 保存接口可读取的讲解，补充实际实现边界。未把教学实现标记为生产级，也未虚构运行结果。

## 模块三学习主线

Day 9 看模型预测什么；Day 10 验证 Loss 怎么算；Day 11 准备并保存数据；Day 12 加载数据完成参数更新、评估与保存。每天概念页均先写当天任务、核心、输入、处理、产出及是否更新参数，再展开原理、API 与课堂例子。详见 [模块三总览](module03_pretraining/README.md)。已整理课程和代码，不表示本次同步已重新完成训练。

## 模块四学习主线

Day 13 统一指令数据，Day 14 使用对话模板并定位回答，Day 15 构造 Loss Mask，Day 16 执行 SFT，Day 17 对比微调前后的模型。五天的任务、核心和产物见 [模块四总览](module04_sft/README.md)。

## 模块五学习主线

Day 18 比较训练开销，Day 19 手写低秩层，Day 20 将 LoRA 注入 Qwen，Day 21 复用 SFT 流程训练 Adapter，Day 22 加载、比较并合并模型。详见 [模块五总览](module05_peft_lora/README.md)。
