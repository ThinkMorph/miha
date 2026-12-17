<h1 align="center">Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27115"><img src="https://img.shields.io/badge/ThinkMorph--MiHa-Paper-red?logo=arxiv&logoColor=red" alt="ThinkMorph-MiHa Paper on arXiv"/></a>
  <img src="https://img.shields.io/badge/ThinkMorph--MiHa-Models%20(coming%20soon)-yellow?logo=huggingface&logoColor=yellow" alt="Models (coming soon)"/>
  <img src="https://img.shields.io/badge/ThinkMorph--MiHa-Datasets%20(coming%20soon)-yellow?logo=huggingface&logoColor=yellow" alt="Datasets (coming soon)"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License: Apache 2.0"/></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="People imagine (mind) and act (hand). Prior models have only one of the two. ThinkMorph-MiHa has both and switches when one fails."/>
</p>

🌟 This is the official repository of **ThinkMorph-MiHa**, with the code for training and evaluation.

## News

- **[2026.12]** The [paper](https://arxiv.org/abs/2612.27115) and the code are released. The models and datasets will be linked here soon.

## About ThinkMorph-MiHa

People solve visual problems by imagining (mind) and by acting (hand), and move between the two. **ThinkMorph-MiHa** (Mind and Hand) is a single model that learns both: it can generate intermediate images itself or call tools that return images, and it switches to the other when one fails. It also learns to answer directly and to reason in text.

| Route | What the model does |
| --- | --- |
| `nothink` | Answers directly |
| `text_reasoning` | Reasons in text, then answers |
| `tool` | Calls tools that return images, such as a crop, a depth map or a drawn path |
| `image_editing` | Generates the intermediate images itself |

Every route is demonstrated on the same questions, so that the choice of route is not tied to the dataset a question comes from. A small share of the training trajectories also switch to the other visual route when the first one fails.

The model is trained from [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) in two stages, on four tasks (Frozen Lake, Visual Search, Depth and Jigsaw):

| Stage | Data | Script | Config |
| --- | --- | --- | --- |
| 1. Supervised fine-tuning (MiHa-SFT) | 31,953 trajectories on 7,217 questions | `scripts/train_sft.sh` | `code/ThinkMorph/data/configs/miha_sft.yaml` |
| 2. Reinforcement learning with a final-answer reward (MiHa-RL) | 12,178 questions | `scripts/train_rl.sh` | `code/UniRL/examples/unified_rl/miha_rl.yaml` |

## Quick Start

### 1. Set up the environments

```bash
git clone https://github.com/ThinkMorph/miha.git
cd miha
```

SFT and evaluation share one environment. RL needs a second one, and its tool services run in the first. The default settings assume four 80 GB GPUs.

```bash
conda create -n miha python=3.11 -y && conda activate miha
pip install -r requirements/sft_eval.txt

conda create -n miha-rl python=3.12 -y && conda activate miha-rl
pip install -r requirements/rl.txt
```

The RL environment also needs a C compiler, which Triton uses to build its GPU kernels.

### 2. Download the models

Download the base model and the model that serves the `Point` tool, which RL and the VSP benchmark use. The `hf` command comes with the RL environment:

```bash
hf download ByteDance-Seed/BAGEL-7B-MoT --local-dir models/BAGEL-7B-MoT
hf download allenai/Molmo-7B-D-0924 --local-dir models/Molmo-7B-D-0924
```

### 3. Prepare the data

The training data will be released soon. With the dataset in `release/` (folders `sft/`, `rl/` and `system_prompts/`), run:

```bash
python scripts/prepare_data.py sft --release release --out data/miha_sft --miha-sft
python scripts/prepare_data.py sft --release release --out data/visual_search --tasks visual_search
python scripts/prepare_data.py rl  --release release --out data/rl
```

The first command prepares the joint data of MiHa-SFT, the second the data of one task, and the third the RL questions. The tasks are `depth`, `frozen_lake`, `jigsaw` and `visual_search`.

## Training

### Supervised fine-tuning

```bash
export BASE_MODEL=models/BAGEL-7B-MoT

DATA_DIR=data/miha_sft      OUTPUT_DIR=runs/miha_sft scripts/train_sft.sh joint
DATA_DIR=data/visual_search OUTPUT_DIR=runs/vs_multi scripts/train_sft.sh task
DATA_DIR=data/visual_search OUTPUT_DIR=runs/vs_tool  scripts/train_sft.sh task tool
```

`joint` trains MiHa-SFT on all four tasks. `task` trains a multi-route model on one task, and a route name (`nothink`, `text_reasoning`, `tool` or `image_editing`) restricts it to a single route. Weights are written to `OUTPUT_DIR/checkpoints/<step>/model.safetensors`. Run the script without arguments to list its options.

### Reinforcement learning

```bash
conda activate miha-rl
BASE_MODEL=models/BAGEL-7B-MoT POLICY=runs/miha_sft/checkpoints/0002500 \
POINT_MODEL=models/Molmo-7B-D-0924 DATA_DIR=data/rl OUTPUT_DIR=runs/miha_rl \
TOOL_PYTHON=$(conda run -n miha which python) scripts/train_rl.sh
```

The script starts the tool services, then trains LoRA adapters with GRPO on a binary final-answer reward. Extra arguments override the config, for example `num_rollouts=50`. Checkpoints are written to `OUTPUT_DIR/checkpoints/checkpoint-<n>/checkpoint.pt`, and a rerun with the same `OUTPUT_DIR` continues from the newest one.

## Evaluation

```bash
conda activate miha
git clone https://github.com/mahtabbigverdi/Aurora-perception

BASE_MODEL=models/BAGEL-7B-MoT CHECKPOINT=runs/miha_sft/checkpoints/0002500/model.safetensors \
POINT_MODEL=models/Molmo-7B-D-0924 HARDBLINK=Aurora-perception/Data/evals/hardblink \
OUTPUT_DIR=runs/eval_sft scripts/eval.sh
```

This runs VSP (navigation), V\*, HardBLINK, VisPuzzle and BLINK-J, sampling one answer per question at temperature 1. The other four benchmarks are downloaded from Hugging Face. The script prints the accuracy of each benchmark and writes every answer to `OUTPUT_DIR/<benchmark>/metrics.jsonl`. For VSP, a path is correct if it ends on the goal without entering a hole or leaving the map.

- To evaluate an RL checkpoint, add `LORA=runs/miha_rl/checkpoints/checkpoint-<n>/checkpoint.pt`.
- To run some benchmarks only, name them: `scripts/eval.sh vstar blink_j`.
- To score each route separately, add `-- --retry-routes tool_only,image_editing`, which resamples each question until every listed route has appeared.

## Repository Structure

| Path | Content |
|---|---|
| `scripts/` | Data preparation, SFT, RL and evaluation entry points |
| `code/ThinkMorph/` | Model, SFT trainer and data loaders |
| `code/AdaReasoner/tool_server/` | Tools, tool services and benchmark harness, used by evaluation and RL |
| `code/UniRL/` | RL trainer; the MiHa config is `examples/unified_rl/miha_rl.yaml` |
| `code/ablation_switch_ratio/` | Ablation on the share of switching trajectories |
| `code/scripts/` | Evaluation runner that `scripts/eval.sh` calls, with tests in `tests/` |

## Citation

```bibtex
@article{wang2026miha,
  title   = {Mind and Hand: Unifying Visual Imagination and Tool Use for Visual Reasoning},
  author  = {Wang, Xinkun and Li, Linjie and Gu, Jiawei and Krishna, Ranjay},
  journal = {arXiv preprint arXiv:2612.27115},
  year    = {2026}
}
```

## License

The code is under [Apache-2.0](LICENSE). Some vendored files keep their own terms, including DiT-derived utilities under CC BY-NC 4.0; see [third-party notices](THIRD_PARTY_NOTICES.md). Models and datasets carry their own terms.

## Acknowledgements

This code builds on [BAGEL](https://github.com/ByteDance-Seed/Bagel), [ThinkMorph](https://github.com/ThinkMorph/ThinkMorph), [AdaReasoner](https://github.com/ssmisya/AdaReasoner) and [UniRL](https://github.com/Tencent-Hunyuan/UniRL).
