# auto-tune

LLM-guided closed-loop optimization of a YOLOv8 object detector for low data domains. The orchestrator cycles through generating a synthetic dataset via inpainting, training, evaluating and using an LLM to analyse metrics to eventually proposes config changes, then repeat.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- CUDA 12.1 (for PyTorch GPU support)
- A running [llama.cpp](https://github.com/ggerganov/llama.cpp) server (default: `http://localhost:8080`), or an Anthropic API key

## Setup

```bash
uv sync
```

This installs all dependencies including PyTorch (CUDA 12.1 wheel from `download.pytorch.org`).

### Background images and object crops

Place background images in `data/backgrounds/`. These are used by the inpainting pipeline to generate synthetic training data.

### LLM backend

**Option A - local llama.cpp server (default)**

Start the llama.cpp server with the model you want to use, then update `config.yaml`:

```yaml
agent:
  llm_provider: llama_cpp
  llama_cpp_base_url: http://localhost:8080
  model: unsloth/GLM-4.7-Flash-GGUF:UD-Q4_K_XL
```

The orchestrator automatically loads and unloads the model between iterations to free VRAM for training.

**Option B - Anthropic Claude**

Set your API key, then update `config.yaml`:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

```yaml
agent:
  llm_provider: anthropic
  model: claude-sonnet-4-6
```

## Configuration

Edit `config.yaml` to control the optimization loop:

| Section | Key | Description |
|---|---|---|
| `agent` | `max_iterations` | Maximum LLM-guided iterations |
| `agent` | `target_metric_value` | Stop when `mAP50_95` reaches this value |
| `agent` | `accumulate_datasets` | Keep datasets from all runs (`true`) or overwrite (`false`) |
| `dataset` | `n_train` / `n_val` | Number of synthetic images per split |
| `dataset` | `count_per_image` | `[min, max]` objects inpainted per image |
| `inpainting` | `model` | HuggingFace inpainting model ID |
| `training` | `epochs` / `batch` / `imgsz` | YOLOv8 training hyperparameters |

### Detection with real images

Set these keys in the existing `agent` section of `config.yaml`. Keep your LLM backend settings in the same section.

```yaml
agent:
  task: detection
  real_train_dir: data/real_detection
  real_val_dir: data/real_detection
```

Use the dataset root for both keys when the same export contains both splits.
The training tool expects `train/images` and `val/images` with matching YOLO
labels under `train/labels` and `val/labels`. If your export uses
`valid/`, rename it to `val/` and update the YAML paths accordingly.

For evaluation, place a `data.yaml` in the directory specified by `real_val_dir`.
For example, for a single-class dataset, use the following in
`data/real_detection/data.yaml`, replacing `path` with the absolute dataset path:

```yaml
path: /absolute/path/to/data/real_detection
train: train/images
val: val/images
names: {0: object}
```

Set `n_val: 0` in the `dataset` section to generate synthetic images for training only.

With `real_train_dir` set, the first iteration trains on the real dataset.
Later iterations can merge generated images into the training split, while
`real_val_dir` fixes the evaluation dataset.

## Running

In Bash, choose a new output directory for each run. The orchestrator creates
it. Save stdout and stderr in a separate log file:

```bash
run_dir=experiment/detection-run
mkdir -p experiment
set -o pipefail
uv run orchestrator.py --config config.yaml --out-dir "$run_dir" 2>&1 | tee "${run_dir}.log"
```

To resume in the same shell, copy the ID from a line containing `ckpt id:`
in the log and replace `<checkpoint-id>` below. Reuse the original config
and output directory, which contains `checkpoints.db`. In a new shell,
set `run_dir` to the original directory first:

```bash
uv run orchestrator.py --config config.yaml --out-dir "$run_dir" \
  --resume-checkpoint "<checkpoint-id>" 2>&1 | tee -a "${run_dir}.log"
```

Per-iteration logs and checkpoints are stored under the run directory.

## Citation

If you use this codebase, or otherwise find our work valuable, please kindly cite our work:

```
@InProceedings{10.1007/978-3-032-39388-3_38,
 author="Placitelli, Alessio Pierluigi and Scarrica, Vincenzo Mariano and Staiano, Antonino",
 editor="Sintorn, Ida-Maria and Pal, Umapada and Lu, Shijian",
 title="A Closed-Loop Agentic Framework for Marine Litter Monitoring: Data Synthesis, Augmentation, and Performance-Guided Optimization",
 booktitle="Pattern Recognition. ICPR 2026 International Workshops",
 year="2027",
 publisher="Springer Nature Switzerland",
 address="Cham",
 pages="543--557",
 abstract="Data scarcity remains a major obstacle to robust computer vision for marine litter monitoring, especially for emerged litter detection and temporal tracking in UAV-based imagery. This paper introduces a closed-loop agentic framework that autonomously generates, annotates, and refines synthetic training data to improve downstream detection and tracking performance. The system is supervised by either a remote or local reasoning agent, which coordinates data generation, annotation, training, and evaluation within an iterative optimization loop.",
 isbn="978-3-032-39388-3"
}
```

## License
This software is licensed under the terms of the MIT license.
