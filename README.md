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

## Running

```bash
uv run orchestrator.py --config config.yaml |& tee experiment/test.log
```

To resume from a specific run index (e.g. after a crash):

```bash
uv run orchestrator.py --config config.yaml --run-id-start 3
```

Logs and checkpoints for each iteration are written to `experiment/`.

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
