# Phase 1 -> Phase 2 无损骨架抽取（Skeleton Extraction v3.1）交接说明

本目录（Google Drive `academic-style-rewriter/data/01_to_aiize/`）包含已清洗、去重、按论文严格隔离切分、并通过确定性 LaTeX Masking 校验的 **3,160 条顶刊人类正样本段落**（已专项补齐 **Abstract 摘要 ~10% + Introduction 引言 ~27% + 主体推导/讨论 ~63%**，直击学术论文 AI 味最重的摘要与引言重灾区）。

在 v3.1 原生工作流（**人 + 主 Agent / PhysAnchor 定物理骨架 → 本地小模型按 PRL / PRB-PRX 文风直接落笔**）下，**不再需要模仿大模型写 AI 腔整段（Step B 已彻底取消）**——每条只需 **1 次单步无损骨架抽取**，费用减半且彻底免疫未来大模型的 AI 味分布漂移。

## 文件说明
- `to_aiize_pilot_40.jsonl`：**40 条试跑包**（20 `prl` + 20 `prb_prx`，均取自 `train` 集、40 篇不同论文，覆盖 `abstract` + `intro` + `body`，按 70/30 配好 `physanchor_ir` / `plain_bullets`）。建议先跑这 40 条 + 本地体检脚本确认骨架质量后再跑全量。
- `to_aiize_tasks.jsonl`：全部 3,160 条待抽取段落（合并版，`prl` + `prb_prx`）。
- `to_aiize_prl.jsonl`：短文档 1,580 条（PRL + PRB Letter）。
- `to_aiize_prb_prx.jsonl`：长文档 1,580 条（PRB + PRX + PRX Quantum + PRR）。
- `prompt_templates.json`（v3.1）：单步无损骨架抽取模板，已按 `(style, split, section_role)` 分层精确配好 **70% `physanchor_ir` + 30% `plain_bullets`**。
- `check_aiized_local.py`：零依赖本地快速体检脚本（查占位符、骨架结构、`[ROLE] abstract` 一致性、压缩比防丢信息）。
- `corpus_stats.json`：正样本统计（论文篇数、作者分布、年份分布、`abstract/intro/body` 占比、盲测集论文清单）。

## 两种抽取模板（每条仅 1 次 API 调用）
填入每行的 **`{section_role}`**（`abstract | intro | body`）和 **`{human_masked}`**：
1. **`prompt_variant == "physanchor_ir"`（70%，主力）**：
   - 使用 `prompt_templates.json["physanchor_ir"]["prompt"]`。
   - 产出与 `PhysAnchor` 语义对齐的轻量段落骨架 IR：
     - `[ROLE]`（`abstract | intro | setup | derivation | result | discussion`；`section_role == "abstract"` 时强制输出 `[ROLE] abstract`）
     - `[TRANSITION]`（可选，段间衔接；摘要不写）
     - `[POINTS]`（每条带 `[rigor: proof|derivation|numerical|conjecture|literature|definition|context]` 及占位符语法角色锚点）
     - `[CONDITIONS]`（物理假设、对称性、参数范围、边界条件）
     - `[CAVEATS]`（可选，有限尺寸/未证明假设/开放限制）
2. **`prompt_variant == "plain_bullets"`（30%，格式鲁棒性）**：
   - 使用 `prompt_templates.json["plain_bullets"]["prompt"]`。
   - 产出平铺原子 `- ` 要点清单，让本地画笔同时兼容人/Agent 随手写的非结构化要点。

## 执行建议与输出格式
- **模型选择**：只需选 **1 个提取精准、遵从格式稳定的模型** 即可全量跑完（可选轮换 2 个模型微增表述多样性，不再需要刻意凑 3 家模仿 AI 腔）。
- **自动重试小技巧**：抽取后立刻用正则检查 `human_masked` 的所有占位符（`<MATH_k>` 等）是否 100% 完整出现在 `skeleton_masked` 中；若漏了，重试 1 次即可。
- **上传路径**：上传到 Drive `academic-style-rewriter/data/02_aiized_raw/`（可单文件或按风格拆成 `extracted_prl.jsonl` / `extracted_prb_prx.jsonl`）。每行保留输入全部字段（含 `section_role`），新增：
  - `"extractor_model"`（必填）：实际抽取所用的模型名（如 `"gemini-2.5-flash"`, `"claude-sonnet-4"`, `"gpt-4.1-mini"`）
  - `"skeleton_masked"`（必填）：抽取出的无损骨架文本（原样保留全部占位符，无 markdown 代码块包裹、无 `"Here is..."` 前缀）

上传前可在本地跑一次零依赖自检：
```bash
python3 check_aiized_local.py extracted_pilot_40.jsonl
```

## 回传后 Remote 自动执行的 Phase 2 门控
你上传到 Drive `data/02_aiized_raw/` 后告诉我，Remote 会自动运行 `asr gate-aiized`：
- 严检每条 `(skeleton_masked, human_masked)` 占位符 100% 精确一致；
- 严检 `physanchor_ir` 含 `[POINTS]`、条数 `>= 2`、内容字数比在 `0.35x–1.45x` 之间（拦截过度浓缩丢信息导致的幻觉训练，也拦截原样复制）；
- 淘汰含聊天前缀、`<think>`、漏掉原文物理限定词或发生确定性膨胀的脏对；
- 按论文严格无泄漏输出 `train_<style>.jsonl`、`val_<style>.jsonl`、`blind_eval_<style>.jsonl`（`<|style:...|>\n### SKELETON\n...\n### PARAGRAPH\n`）到 `data/03_sft_ready/`，直接进入 Colab L4 20-step Smoke Test。


