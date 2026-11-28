# DS1017 DSpark 在昇腾上的适配

目标是 DeepSeek-V4.1-Flash-1017 自带的 `mtp.*` 草稿层，以及按置信度动态分配验证长度。参考 vLLM Ascend 的 `DeepseekV41DSparkForCausalLM`、`AscendDSparkSpeculator` 和 vLLM 的 `AdaptiveVerificationManager`。当前仓库已有 NPU eager 平台、HCCL 入口、自适应预算计算，以及主模型指定层的辅助隐藏状态捕获；这些还不能构成可运行的 DSpark 服务。

## 模型与权重

草稿模型从同一 checkpoint 的 `mtp.<stage>.*` 加载。`dspark_block_size` 是每轮草稿容量，`n_mtp_layers` 是草稿 Block 数，`dspark_target_layer_ids` 指向主模型中提供辅助隐藏状态的层。第一个草稿 Block 使用 `main_proj` 和 `main_norm` 融合这些状态；最后一个 Block 使用 `norm`、Markov 头和置信度头。草稿层有自己的滑窗 KV 状态，不能沿用主模型层的 KV 页或 GDN 状态。

`python deploy/inspect_dspark.py MODEL_DIR` 可只读取配置和 safetensors 头部，检查关键草稿张量及其形状。它是前置检查，不代表 checkpoint 已被完整加载或推理路径已可运行。

## 执行路径

1. 主模型在 `dspark_target_layer_ids` 对应层的 attention 输入处保存辅助隐藏状态；预填充时，草稿模型还需用这些状态建立自己的滑窗 KV。
2. 解码时，草稿模型对每条请求产生最多 `dspark_block_size` 个候选 token，并输出每个位置的置信度。Markov 头对草稿 logits 提供 token 条件偏置。
3. 自适应验证使用上一步置信度与实测的草稿、验证耗时选择总预算，再按本步置信度分给各请求。验证 batch 需按实际长度压紧，更新每条请求的 attention 元数据、logits 索引和 KV 提交位置。
4. 目标模型按请求长度验证候选，接受前缀并产生目标 token；仅提交接受部分的状态。拒绝后，草稿 KV 必须回退或重建到新序列末尾。零草稿预算应退化为普通解码。

现有 `executors.pytorch.spec` 是固定长度 EAGLE 链：它要求目标模型的 `draft_forward` 与主模型共用状态。DSpark 的 Block 草稿、独立滑窗和一次生成多个候选不能直接复用这条链。现有 `layers.ds1017` 也明确拒绝 `draft_tokens`，必须先实现变长验证元数据和状态提交。

## 验证条件

本机可用合成小模型检查配置、权重映射、草稿数值、变长验证和贪心输出一致性。上线前还必须在真实昇腾设备上检查 NPU 算子、HCCL、FP8/FP4 权重路径、实际 checkpoint 加载与端到端正确性，并记录固定验证与自适应验证的吞吐和接受率。
