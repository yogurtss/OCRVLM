# 模型接入与数值检查

[返回 README](../README.md) · [实验协议](EXPERIMENT_PROTOCOL.md) · [源代码](../src/ocr_mech/adapters/)

## 运行前检查

项目使用 Transformers 原生 [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) 单图区域识别接口。默认配置使用单 GPU、BF16、eager attention、贪心生成和文本提示词 `OCR:`。目标模型始终处于 `eval()`、`requires_grad_(False)` 和推理模式。独立分类器使用 CPU 上的 scikit-learn。

```bash
# 可选。填写含 config.json、processor、tokenizer、chat template 和权重的模型目录
export OCR_MODEL_PATH=/path/to/PaddleOCR-VL-1.6
ocr-mech inspect-model --config configs/models/paddleocr_vl16.yaml
```

使用 Hub 时取消环境变量，在模型 YAML 的 `revision` 写入待验证的 commit。默认关闭远程代码。指定本地路径会强制 `local_files_only`，并顺序计算 safetensors 文件的 SHA-256。加载网络盘权重时，计算哈希可能需要一段时间。模型文件和 tokenizer 应一起归档。本地版本号覆盖权重文件，未覆盖 tokenizer 的内容。

`inspect-model` 打印架构、各逻辑位置对应的实际模块路径、输入或输出槽位、每层维度、能力与 forward 签名。执行阶段会写入 `model_info.json`。结构检查后还要运行 smoke，验证各位置实际可用。

## 从图像到预测位置

1. 传入一张 RGB 图，用实际 chat template 添加图像和指令。只处理无 padding 的单图，保留 processor 生成的 `image_grid_thw`、`pixel_values`、`mm_token_type_ids` 和 mask。
2. 将原始字格半开框投影到 resize 后的行列网格，取与格子有正面积相交的 patch。编码器使用未合并的行优先网格，projector 使用合并后的网格。用真实 `image_token_id` 出现位置将合并网格映射到解码器序列。逐图检查时间维、整除关系与占位符数。在 `behavior/*.png` 中检查绿色目标框与红色选区，浅蓝色表示其余网格。边界 token 可能同时覆盖相邻字符。
3. 独立编码输出前缀及前缀加候选，要求前缀不变、A/B 各只增加一个不同 token。向提示文本追加前缀，同时延长 mask 和多模态类型字段。模型原生逻辑重算 mRoPE。预测 query 是前缀末位置，目标 token 尚未输入。
4. 对自由生成的第一步核对原生 forward logits。首次解码器重放从原模型捕获包含位置编码信息的解码器实参，并检查重放与原始 logits 的偏差。涉及视觉层时直接运行完整模型。跨样本不复用 KV 缓存。

## 可干预位置

| 名称 | 张量位置 | 处理 |
|---|---|---|
| `vision.i`、`vision` | 首层、中层、末端归一化 | 按原始 patch 选取局部区域 |
| `projector` | 投影器输出 | 按合并网格取局部 token |
| `pre.i`、`post.i` | decoder block 输入及输出 | 取预测 query 的 residual |
| `attn.i`、`mlp.i` | 两个子层的输出 | 记录范数或替换 query |
| `head.i` | `o_proj` 输入 | 按 query head 划分，投影前替换 |
| `weights.i`、`value.i` | eager 注意力返回的权重、V 投影输出 | 只保留目标 query 权重行和证据位置的 V |
| `norm.i` | 同层 MLP 之前的归一化输入 | 注入单个 head 在 residual 空间中的贡献差值 |

实际检查包括 `Hq % Hkv == 0`、投影输入输出宽度、分组、kernel、真实 hook 是否触发。对第 h 个 query head，KV 索引为 `h // (Hq // Hkv)`。本次 Paddle 运行解析出 18 层，每层 16 个 query head、2 个 KV head、head 维度 128。实现从运行时读取这些数值。

修改时复制张量，逐项检查形状，按原 dtype 和 device 写回，保留 tuple 其余槽位。hook 在上下文管理器的 `finally` 内移除。单头边干预重放完整序列再取目标 MLP 输出，以保持 BF16 矩阵乘法的形状。详见[首次验收](records/2026-12-23.md)。

## 更换架构

同架构的本地快照可以直接更换路径。其他架构在 `adapters/` 下继承 `BaseAdapter`，实现输入准备、tokenizer、生成、前向、真实位置映射、head 布局和最终读出。用 `adapter: 包路径:类名` 配置导入。新模型先校验第一步 logits、视觉 overlay 和记录 hook 的前后等价性。检查 V 投影后是否还有归一化或位置变换。无法取得权重或未确认 GQA 时应中止相应实验。没有可分解的边时保持 `edge = False`，实验 4 将只运行节点中介。

Toy 使用已知字形库匹配等宽英文字符，按规则构造位置明确的注意力图。第 0 层 head 0 读取目标字符，第 1 层 head 1 和 2 分别读取图像提示及解码前缀。第 3 号 head 的输出投影为零，可作为无依赖对照。Toy 不支持多行中文案例。
