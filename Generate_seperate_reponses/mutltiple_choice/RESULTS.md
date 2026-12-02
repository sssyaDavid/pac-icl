# Run log

所有运行均为：Ollama `llama3.1:8b`，PATE，4-shot，10 teachers，seed 42，测试集最多 1000 条。
DP 使用 Gaussian RNM（δ = 1e-5）；PAC 使用按 η 校准的噪声（见 `PATEStrategy`，`privacy: pac`）。
早期按置信度缩放噪声（ρ / λ_adapt）的结果已弃用，相关配置和输出已删除。

## SST-2 — PAC（η 校准）

`python run_ollama.py prompting_configs/ollama-pate-sst2.yaml`

| 设置 | 准确率 | 平均 σ |
| --- | --- | --- |
| 不加隐私 | 94.7% | – |
| PAC η=0.5 | 94.6% | 0.080 |
| PAC η=2 | 94.5% | 0.015 |
| PAC η=8 | 94.6% | 0.001 |

原始结果：`outputs/ollama-pate-sst2/eval.jsonl` 中的 eta 行。
同一文件里的 DP 行（不加隐私 81.6%）和本次运行不是同一设置，需要重跑。

## DP 基线

| 数据集 | 配置 | 不加隐私 | ε=1 | ε=3 | ε=8 |
| --- | --- | --- | --- | --- | --- |
| AG News | `ollama-pate-agnews-dp.yaml` | 83.9% | 58.6% | 83.0% | 84.3% |
| TREC | `ollama-pate-trec-dp.yaml` | 72.8% | 41.6% | 66.8% | 72.8% |
| Amazon | `ollama-pate-amazon-dp.yaml` | 96.8% | 80.1% | 96.2% | 96.8% |

AG News 的 eval.jsonl 前两行（准确率约 26%，接近随机）是早期失败的运行，以最后一行为准。

## 待跑

- AG News / TREC / Amazon 的 η 校准 PAC：`ollama-pate-{agnews,trec,amazon}-pac.yaml`
- 和 PAC 同一设置下的 SST-2 DP 基线
- 成对 MIA：`python src/mia_eval.py --config prompting_configs/ollama-pate-sst2.yaml --n_targets 50 --n_mia_queries 100 --eta 2.0`
