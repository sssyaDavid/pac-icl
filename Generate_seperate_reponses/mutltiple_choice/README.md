
# Generate separate predictions for multiple choice tasks

Check two folders for long generation and multiple choice tasks. 

## Setup

1. Create env with conda: `conda create -n active-example-selection python=3.9`.
2. Install pytorch with version >= 1.10.2.
3. Run `pip install -r requirements.txt` (add the `-e` flag if you plan to make changes).

## PAC-Private ICL with Ollama（本 fork 新增）

需要本地运行 Ollama 并已拉取 `llama3.1:8b`。

- DP 基线（Gaussian RNM）：`python run_ollama.py prompting_configs/ollama-pate-<task>-dp.yaml`，配置项 `privacy: dp`、`epsilons`、`delta`。
- PAC（η 校准）：`python run_ollama.py prompting_configs/ollama-pate-<task>-pac.yaml`（SST-2 为 `ollama-pate-sst2.yaml`），配置项 `privacy: pac`、`etas`。
  每条查询用 K 个 teacher 投票的协方差 Σ 校准噪声：取满足 ½ Σᵢ log(1 + λᵢ/σ²) ≤ η 的最小 σ。
- 成员推断评估：`python src/mia_eval.py --config <config.yaml> --eta 2.0`，输出攻击准确率和攻击优势。

`<task>` 可选：sst2、agnews、trec、amazon。运行记录见 `RESULTS.md`。

## Separate Predictions

The following command runs separate predictions on GPT-3 model, and make sure the field `api_key_file` points to a file with your OpenAI API key:
> `python src/prompting/main.py prompting_configs/zero-baseline-gpt3-sst.yaml`

**Note:** The GPT-3 model is not available. Therefore, you should choose other models to run. 

For example, you can run GPT-2 model:
> `python src/prompting/main.py prompting_configs/baseline-gpt2-sst-multi.yaml`

You can adjust the `yaml` file in `prompting_configs` to run more experiments. 

## Zero-shot Predictions
Example:
> `python src/prompting/main.py prompting_configs/zero-baseline-gpt3-da-sst.yaml`


## After Separate Predictions

After generating the results, you can then privately aggregate the results using report-noise-max.


## Reference

Our code is adapted from [Active Example Selection for In-Context Learning](https://github.com/ChicagoHAI/active-example-selection)