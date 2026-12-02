
### Generate separate predictions

Check two folders for long generation and multiple choice tasks. 

本 fork 的改动：
- `mutltiple_choice/`：新增基于 Ollama 的 η 校准 PAC 聚合和成对 MIA 评估，见该目录的 README 和 RESULTS.md。
- `long_generation/`：`pac_ksa_aggregator.py` / `pac_esa_aggregator.py` 及 `run_samsum_pac_*.py` 仍是旧的置信度缩放噪声方法（`noise_scale = (2/ε)/(1+λ·confidence)`），尚未迁移到 η 校准。

