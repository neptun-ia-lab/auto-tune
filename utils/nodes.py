import shutil
import json
import sys
import textwrap
import yaml

from pathlib import Path
from pydantic import BaseModel
from typing import Literal, Optional

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from utils.misc import _run_id_str, _deep_merge, _run, build_llm
from utils.config import filter_config, load_yaml, save_yaml
from utils.state import AgentState, RunRecord


class Decision(BaseModel):
    action: Literal[
        "tune_loss_only", "tune_data_or_prompt", "generate_more_data", "stop"
    ]
    reasoning: str
    config_updates: dict  # partial nested dict matching config.yaml structure


def unload_llm(state: AgentState, config: RunnableConfig) -> AgentState:
    if config["configurable"]["llm_provider"] == "llama_cpp":
        from tools.llm_manager import unload_model

        print("[orchestrator] unloading LLM to free VRAM ...")
        try:
            unload_model(
                config["configurable"]["llama_cpp_base_url"],
                config["configurable"]["llm_model"],
            )
        except Exception as e:
            print(f"[orchestrator] warning: unload_model failed: {e}")
    return state


def load_llm(state: AgentState, config: RunnableConfig) -> AgentState:
    if config["configurable"]["llm_provider"] == "llama_cpp":
        from tools.llm_manager import load_model

        print("[orchestrator] loading LLM ...")
        load_model(
            config["configurable"]["llama_cpp_base_url"],
            config["configurable"]["llm_model"],
        )
    return state


def _ensure_mot_yolo_frames(video_dir: Path, split: str, log_path: Path) -> None:
    if (video_dir / split / "images").exists():
        return
    print(f"[orchestrator] converting videos to frames in {video_dir / split}")
    _run(
        [
            sys.executable,
            "tools/generate_dataset_from_videos.py",
            "--videos-dir",
            str(video_dir / split),
            "--out-dir",
            str(video_dir / split),
        ],
        log_path=log_path,
    )


def generate_dataset(state: AgentState, config: RunnableConfig) -> AgentState:
    out_dir = Path(config["configurable"]["out_dir"])
    task = config["configurable"].get("task", "detection")

    # For MOT, real data directories hold raw videos. Convert them to frames
    # in-place so the rest of the pipeline can treat them as regular YOLO datasets.
    if task == "mot":
        if config["configurable"]["real_train_dir"]:
            _ensure_mot_yolo_frames(
                Path(config["configurable"]["real_train_dir"]),
                "train",
                out_dir / "real_train_conversion.log",
            )
        if config["configurable"]["real_val_dir"]:
            _ensure_mot_yolo_frames(
                Path(config["configurable"]["real_val_dir"]),
                "val",
                out_dir / "real_val_conversion.log",
            )

    # Baseline pass: skip generation and train directly on real data.
    if config["configurable"]["real_train_dir"] and not state["baseline_done"]:
        print(
            "[orchestrator] baseline pass - using real training data only, skipping generation"
        )
        return {
            **state,
            "dataset_dir": config["configurable"]["real_train_dir"],
            "baseline_done": True,
        }

    run_log_dir = out_dir / _run_id_str(state["run_id"])
    run_synth_dir = out_dir / "datasets" / f"dataset-{_run_id_str(state['run_id'])}"

    # Generate new synthetic dataset into its own versioned directory.
    if task == "mot":
        videos_dir = run_synth_dir / "videos"
        _run(
            [
                sys.executable,
                "tools/generate_videos.py",
                "--config",
                state["config_path"],
                "--seed",
                str(state["run_id"]),
                "--out-dir",
                str(videos_dir),
            ],
            log_path=run_log_dir / "generate_videos.log",
        )
        _run(
            [
                sys.executable,
                "tools/annotate_videos.py",
                str(videos_dir),
                "--config",
                state["config_path"],
                "--out-dir",
                str(videos_dir),
            ],
            log_path=run_log_dir / "annotate_videos.log",
        )
        _run(
            [
                sys.executable,
                "tools/generate_dataset_from_videos.py",
                "--videos-dir",
                str(videos_dir),
                "--out-dir",
                str(run_synth_dir / "train"),
            ],
            log_path=run_log_dir / "generate_dataset_from_videos.log",
        )
    else:
        _run(
            [
                sys.executable,
                "tools/generate_dataset.py",
                "--config",
                state["config_path"],
                "--seed",
                str(state["run_id"]),
                "--out-dir",
                str(run_synth_dir),
            ],
            log_path=run_log_dir / "generate_dataset.log",
        )

    # Assemble the final training dataset from all sources.
    if config["configurable"]["accumulate_datasets"]:
        synth_dirs = [Path(d) for d in state.get("good_synth_dirs", [])] + [
            run_synth_dir
        ]
    else:
        synth_dirs = [run_synth_dir]

    src_dirs: list[str] = (
        [config["configurable"]["real_train_dir"]]
        if config["configurable"]["real_train_dir"]
        else []
    ) + [str(d) for d in synth_dirs]

    if len(src_dirs) > 1:
        from tools.dataset_merge import merge_splits

        final_dir = out_dir / "dataset-final"
        shutil.rmtree(final_dir, ignore_errors=True)
        print(
            f"[orchestrator] assembling final dataset {final_dir} from "
            + f"{len(src_dirs)} sources: {src_dirs}"
        )
        merge_splits(src_dirs, str(final_dir), "train")
        # Val comes from real data if available, otherwise latest synthetic generation.
        val_src = (
            Path(config["configurable"]["real_val_dir"])
            if config["configurable"]["real_val_dir"]
            else run_synth_dir
        )
        shutil.copytree(val_src / "val", final_dir / "val")
        dataset_dir = str(final_dir)
    else:
        dataset_dir = str(run_synth_dir)

    return {**state, "dataset_dir": dataset_dir, "baseline_done": True}


def train(state: AgentState, config: RunnableConfig) -> AgentState:
    run_log_dir = Path(config["configurable"]["out_dir"]) / _run_id_str(state["run_id"])
    try:
        stdout = _run(
            [
                sys.executable,
                "tools/train.py",
                "--config",
                state["config_path"],
                "--out-dir",
                str(run_log_dir),
                "--dataset-dir",
                state["dataset_dir"],
            ],
            log_path=run_log_dir / "train.log",
        )
        try:
            metrics = json.loads(stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            metrics = {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}
    except RuntimeError:
        # Training may have completed and written metrics.json before the process
        # crashed. I have honestly no idea why this happens.
        metrics_path = run_log_dir / "metrics.json"
        if metrics_path.exists():
            print(
                f"[orchestrator] train subprocess crashed but {metrics_path} exists — recovering metrics"
            )
            metrics = json.loads(metrics_path.read_text())
        else:
            raise

    return {**state, "current_metrics": metrics}


def evaluate(state: AgentState, config: RunnableConfig) -> AgentState:
    run_log_dir = Path(config["configurable"]["out_dir"]) / _run_id_str(state["run_id"])
    task = config["configurable"].get("task", "detection")

    if task == "mot":
        videos_dir = Path(config["configurable"]["real_val_dir"]) or (
            Path(config["configurable"]["out_dir"])
            / "datasets"
            / f"dataset-{_run_id_str(state['run_id'])}"
            / "videos"
        )

        stdout = _run(
            [
                sys.executable,
                "tools/eval_mots.py",
                "--weights-dir",
                str(run_log_dir),
                "--videos-dir",
                str(videos_dir / "val"),
                "--config",
                state["config_path"],
            ],
            log_path=run_log_dir / "eval_mots.log",
        )
    else:
        eval_dir = config["configurable"]["real_val_dir"] or state["dataset_dir"]
        stdout = _run(
            [
                sys.executable,
                "tools/evaluate.py",
                "--weights-dir",
                str(run_log_dir),
                "--dataset-dir",
                eval_dir,
            ],
            log_path=run_log_dir / "evaluate.log",
        )

    try:
        eval_metrics = json.loads(stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        eval_metrics = {}

    return {**state, "current_metrics": {**state["current_metrics"], **eval_metrics}}


def record_run(state: AgentState, config: RunnableConfig) -> dict:
    """Close out an iteration: snapshot the config + metrics into a RunRecord and clear temp fields."""
    assert len(state["runs"]) == 0 or state["pending_decision"] is not None, (
        "pending_decision must be set before record_run (except for the baseline)"
    )
    tunable_dict: dict = config["configurable"]["tunable_settings"]
    cfg = load_yaml(state["config_path"])
    tunable = filter_config(cfg, to_keep=list(tunable_dict.keys()))
    record: RunRecord = {
        "run_id": state["run_id"],
        "metrics": state["current_metrics"],
        "config": tunable,
        "produced_by": state["pending_decision"],
    }
    return {
        **state,
        "runs": state["runs"] + [record],
        "current_metrics": {},
        "pending_decision": None,
    }


def _accumulate_datasets(
    state: AgentState, config: RunnableConfig, target_metric: str
) -> list[str]:
    """Return updated good_synth_dirs, accumulating the latest dataset only if it improved."""
    good_synth_dirs = list(state.get("good_synth_dirs", []))
    if not (config["configurable"]["accumulate_datasets"] and state["runs"]):
        return good_synth_dirs

    last_run = state["runs"][-1]
    pb = last_run["produced_by"]
    if pb is None or pb["decision"] not in (
        "tune_data_or_prompt",
        "generate_more_data",
    ):
        return good_synth_dirs

    out_dir = Path(config["configurable"]["out_dir"])
    last_synth_dir = str(
        out_dir / "datasets" / f"dataset-{_run_id_str(state['run_id'])}"
    )
    current_metric = last_run["metrics"].get(target_metric, 0.0)
    # Compare against the best metric seen across ALL prior runs (not just the preceding one),
    # so a dataset that merely recovers from a recent regression is not falsely accumulated.
    best_prior_metric = max(
        (r["metrics"].get(target_metric, 0.0) for r in state["runs"][:-1]), default=0.0
    )
    if current_metric > best_prior_metric:
        good_synth_dirs.append(last_synth_dir)
        print(
            f"[orchestrator] dataset {last_synth_dir} ACCUMULATED "
            f"(+{current_metric - best_prior_metric:.4f} vs best {best_prior_metric:.4f})"
        )
    else:
        print(
            f"[orchestrator] dataset {last_synth_dir} DISCARDED "
            f"(no improvement over best: {current_metric:.4f} vs best {best_prior_metric:.4f})"
        )
    return good_synth_dirs


def _real_data_context(real_train_dir: Optional[str]) -> str:
    if not real_train_dir:
        return ""
    return textwrap.dedent("""\

    Data context:
    - Run 001 is a BASELINE trained on real annotated images only (no synthetic data).
    - Subsequent runs may use a mix of real + synthetic data for training (depending on previous decisions).
    - Evaluation is always on real validation data.
    """)


def _accumulate_note(target_metric: str, accumulate_datasets: bool) -> str:
    if accumulate_datasets:
        return textwrap.dedent(f"""\

        Dataset semantics:
        - 'tune_data_or_prompt' changes data/prompt parameters, generates a new synthetic dataset,
          and trains on it. If the result improves {target_metric}, that dataset is KEPT in a "good pool"
          and included in all future training runs. If it regresses, the dataset is discarded.
        - 'generate_more_data' generates another batch of synthetic data using the active config
          (no parameter change, just a new random seed). Use this when the active data config
          is proving useful and you want more samples from it before exploring new configs.
          The new batch is only kept if it improves {target_metric}.
        """)
    return textwrap.dedent("""\

    Dataset semantics:
    - 'tune_data_or_prompt' generates a BRAND NEW synthetic dataset from scratch (new random seed).
      This means some metric variance between 'tune_data_or_prompt' runs is inherent randomness,
      not purely caused by your config changes.
    - When metrics regress slightly after a 'tune_data_or_prompt', consider whether it was truly
      a bad config or just dataset noise before abandoning that direction.
    """)


def _general_rules(target_metric: str) -> str:
    return textwrap.dedent(f"""\

    General Rules:
    - Prefer minimal, targeted changes; don't change everything at once.
    - If metrics are still improving, keep the same strategy.
    - If metrics plateau or regress, try a different parameter group.
    - If the most recent run set a new best on the current config, prefer generate_more_data over tune_data_or_prompt.
    - If you change any dataset or prompt parameter, set action = "tune_data_or_prompt".
    - If the current data config has recently improved metrics and you want more data from it
      without changing config, set action = "generate_more_data" (config_updates must be {{}}).
    - Set action = "stop" if the target {target_metric} has been reached or further improvement seems unlikely.
    - config_updates must be a valid partial nested dict matching config.yaml structure.
    """)


def _build_detection_system_prompt(
    target_metric: str,
    accumulate_datasets: bool,
    real_train_dir: Optional[str],
    tunable_dict: dict,
) -> str:
    param_descriptions = "\n".join(
        f" - {key}: {desc}" for key, desc in tunable_dict.items()
    )
    return (
        textwrap.dedent(f"""\
        You are an expert ML engineer optimising an object-detection model.
        The model is trained on real images, but the dataset is limited and can be augmented
        with synthetically generated images if needed (Stable Diffusion inpainting).

        Your job: analyse the training metrics across all runs and decide what to change next
        to maximise {target_metric} on the validation set.""")
        + _real_data_context(real_train_dir)
        + _accumulate_note(target_metric, accumulate_datasets)
        + f"\n        Tunable parameters description:{param_descriptions}"
        + _general_rules(target_metric)
        + textwrap.dedent("""\

        Data generation rules (inpaint):
        - Background/scene context defines the domain; MUST never change.
          Changing the background type causes domain shift and will ALWAYS hurt metrics.
        - New objects can be added to inpaint.objects if they make sense in the background/scene context.
        - Viewpoint descriptor must match the camera angle in real images; MUST never change.
          A wrong viewpoint can cause performance regression.
        - Lighting conditions can be varied.
        - Object condition/appearance can be varied (e.g. "weathered", "partially submerged",
            "sun-bleached", "dirty")
        - Object visibility can be varied as it can improve robustness to occlusion (e.g.
          "fully visible", "mostly visible", "partially occluded").
        - The ONLY supported placeholder in prompt_template is {object}.
        - The maximum length of the prompt template is 77 tokens (Stable Diffusion limitation).
          Be concise when describing the object and its desired appearance, but avoid losing
          critical details.
    """)
        # - If you only change loss weights, set action = "tune_loss_only"
        #   (dataset regeneration will be skipped - faster iteration).
    )


def _build_mot_system_prompt(
    target_metric: str,
    accumulate_datasets: bool,
    real_train_dir: Optional[str],
    tunable_dict: dict,
) -> str:
    param_descriptions = "\n".join(
        f" - {key}: {desc}" for key, desc in tunable_dict.items()
    )
    return (
        textwrap.dedent(f"""\
        You are an expert ML engineer optimising a multi-object tracking (MOT) model.
        The model is a YOLOv8 detector fine-tuned on video frames. Training data is limited
        and can be augmented with synthetically generated videos (LTX-2 video diffusion model).
        The detector is paired with ByteTrack at inference time; improving detection quality
        directly improves tracking metrics.

        Your job: analyse the tracking metrics across all runs and decide what to change next
        to maximise {target_metric} on the validation set.""")
        + _real_data_context(real_train_dir)
        + _accumulate_note(target_metric, accumulate_datasets)
        + f"\n        Tunable parameters description:{param_descriptions}"
        + _general_rules(target_metric)
        + textwrap.dedent("""\

        Data generation rules (video):
        - synthesis.mot.prompt describes the full scene, including environment, objects, motion, and camera style.
        - The scene/domain context MUST stay consistent across runs; changing it causes domain shift.
        - Viewpoint and camera angle must match the real validation videos; MUST never change.
        - Motion characteristics can be varied (speed, direction, wave rhythm).
        - Object appearance within the scene can be varied (e.g. "weathered", "sun-bleached", "partially submerged").
        - Lighting and weather conditions can be varied to improve model robustness.
        - There is no token length limit on synthesis.mot.prompt.
    """)
    )


def _build_system_prompt(
    task: str,
    target_metric: str,
    accumulate_datasets: bool,
    real_train_dir: Optional[str],
    tunable_dict: dict,
) -> str:
    if task == "mot":
        return _build_mot_system_prompt(
            target_metric, accumulate_datasets, real_train_dir, tunable_dict
        )
    return _build_detection_system_prompt(
        target_metric, accumulate_datasets, real_train_dir, tunable_dict
    )


def _metrics_str(m_dict: dict) -> str:
    # Iterate all the metrics in m_dict and their values, formatting them
    # as "metric_name=0.1234". Make sure the metrics are always in the
    # same order!
    metrics = [f"{k}={v:.4f}" for k, v in sorted(m_dict.items()) if v is not None]
    return "  ".join(metrics) if metrics else "(no metrics)"


def _build_human_prompt(
    state: AgentState,
    config: RunnableConfig,
    tunable: dict,
    original_config: dict,
) -> str:
    target_metric = config["configurable"]["target_metric_name"]

    is_post_baseline = (
        bool(config["configurable"]["real_train_dir"]) and len(state["runs"]) == 1
    )
    post_baseline_note = (
        "\nNOTE: No synthetic data has been generated yet. Run 001 is the real-data-only "
        "baseline. Your task now is to configure the synthetic data generation parameters "
        "for the FIRST synthetic run. Do NOT interpret the baseline result as evidence that "
        "synthetic data failed - it simply hasn't been tried yet.\n"
        if is_post_baseline
        else ""
    )

    history_lines = []
    for r in state["runs"]:
        pb = r["produced_by"]
        line = f"Run {_run_id_str(r['run_id'])}: {_metrics_str(r['metrics'])}"
        if pb is None:
            line += "\n  Active config change: (baseline - original config)"
        else:
            delta_str = (
                json.dumps(pb["config_delta"], separators=(",", ":"))
                if pb["config_delta"]
                else "(no change)"
            )
            line += f"\n  Active config change: {delta_str}"
            if reasoning := pb["reasoning"].strip().replace("\n", " "):
                line += f'\n  Reasoning: "{reasoning}"'
        history_lines.append(line)

    changelog_section = (
        "\n".join(history_lines) if history_lines else "  (no history yet)"
    )

    # Best run section
    best_section = ""
    if state["runs"]:
        best_run = max(
            state["runs"],
            key=lambda r: r["metrics"].get(target_metric, 0.0),
        )
        is_current_best = best_run is state["runs"][-1]
        if is_current_best:
            best_note = (
                "NOTE: The current run IS the best so far, and it was produced by the "
                "current config. The preferred next action is 'generate_more_data' "
                "draw another batch from the same config to confirm the gain isn't "
                "noise and to accumulate more good samples in the pool. Only switch "
                "to 'tune_data_or_prompt' once 'generate_more_data' stops yielding "
                "improvements."
            )
        else:
            best_note = (
                "NOTE: Recent runs have regressed from this best. "
                "You may continue exploring new parameter combinations rather than "
                "reverting. Reverting to an already-tried config consumes an iteration "
                "without producing new information."
            )
        best_section = (
            f"--- Best result so far ---\n"
            f"Run {_run_id_str(best_run['run_id'])}: {_metrics_str(best_run['metrics'])}\n"
            f"Config at that run:\n{yaml.dump(best_run['config'], default_flow_style=False)}"
            f"{best_note}\n\n"
        )

    # Stagnation warning: if the last several decisions were all tune_loss_only,
    # nudge the LLM to try a data/prompt change.
    _STAGNATION_THRESHOLD = 3
    recent_decisions = [
        r["produced_by"]["decision"]
        for r in state["runs"][-_STAGNATION_THRESHOLD:]
        if r["produced_by"] is not None
    ]
    stagnation_warning = ""
    if len(recent_decisions) >= _STAGNATION_THRESHOLD and all(
        d == "tune_loss_only" for d in recent_decisions
    ):
        stagnation_warning = (
            f"\nWARNING: The last {_STAGNATION_THRESHOLD} decisions were all 'tune_loss_only' "
            f"with no consistent improvement. Loss tuning appears to have plateaued. "
            f"You MUST choose 'tune_data_or_prompt' or 'generate_more_data' this round. "
            f"Make a meaningful change to the prompt template, guidance_scale, or objects, "
            f"or use 'generate_more_data' to generate more data from the current config.\n"
        )

    return textwrap.dedent(f"""\
        Iteration {len(state["runs"])} of {config["configurable"]["max_iterations"]}.
        Target {target_metric}: {config["configurable"]["target_metric_value"]}
        {post_baseline_note}
        {best_section}
        --- Decision history ---
        {changelog_section}

        --- Original tunable config (preserve key semantics when modifying prompts) ---
        {yaml.dump(original_config, default_flow_style=False)}
        --- Current tunable config ---
        {yaml.dump(tunable, default_flow_style=False)}
        {stagnation_warning}
        What should change for the next run?
    """)


def analyze_and_decide(state: AgentState, config: RunnableConfig) -> AgentState:
    assert state["pending_decision"] is None, (
        "pending_decision must be None at the start of analyze_and_decide "
        "(should have been consumed by record_run)"
    )
    tunable_dict: dict = config["configurable"]["tunable_settings"]
    target_metric = config["configurable"]["target_metric_name"]

    cfg = load_yaml(state["config_path"])
    tunable = filter_config(cfg, to_keep=list(tunable_dict.keys()))
    original_config = state["runs"][0]["config"] if state["runs"] else tunable

    good_synth_dirs = _accumulate_datasets(state, config, target_metric)

    system_prompt = _build_system_prompt(
        config["configurable"].get("task", "detection"),
        target_metric,
        config["configurable"]["accumulate_datasets"],
        config["configurable"]["real_train_dir"],
        tunable_dict,
    )
    human_prompt = _build_human_prompt(state, config, tunable, original_config)

    print(f"\n[orchestrator] human prompt:\n{human_prompt}")

    llm = build_llm(
        config["configurable"]["llm_provider"],
        config["configurable"]["llm_model"],
        config["configurable"]["llama_cpp_base_url"],
    )
    structured_llm = llm.with_structured_output(Decision)

    decision: Decision = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
    )

    print(f"\n[orchestrator] decision: {decision.action}")
    print(f"[orchestrator] reasoning: {decision.reasoning}")
    print(
        f"[orchestrator] config_updates: {json.dumps(decision.config_updates, indent=2)}"
    )

    return {
        **state,
        "pending_decision": {
            "decision": decision.action,
            "reasoning": decision.reasoning,
            "config_delta": decision.config_updates,
        },
        "good_synth_dirs": good_synth_dirs,
        "run_id": state["run_id"] + 1,
    }


def update_config(state: AgentState, config: RunnableConfig) -> AgentState:
    assert state["pending_decision"] is not None
    cfg = load_yaml(state["config_path"])
    config_delta = state["pending_decision"]["config_delta"]
    updated = _deep_merge(cfg, config_delta)
    # We never modify the original config file; instead create a new config
    # in the directory of the current run and use that from now on.
    run_cfg_path = (
        Path(config["configurable"]["out_dir"])
        / _run_id_str(state["run_id"])
        / "config.yaml"
    )
    run_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    save_yaml(str(run_cfg_path), updated)
    print(f"[orchestrator] config saved to {run_cfg_path} with updates: {config_delta}")
    return {**state, "config_path": str(run_cfg_path)}


def route_decision(state: AgentState, config: RunnableConfig) -> str:
    assert state["pending_decision"] is not None
    latest_metric_val = (
        state["runs"][-1]["metrics"].get(
            config["configurable"]["target_metric_name"], 0.0
        )
        if state["runs"]
        else 0.0
    )
    if latest_metric_val >= config["configurable"]["target_metric_value"]:
        print(
            f"[orchestrator] target {config['configurable']['target_metric_name']} {config['configurable']['target_metric_value']} reached - stopping."
        )
        return "end"
    if len(state["runs"]) >= config["configurable"]["max_iterations"]:
        print(
            f"[orchestrator] max iterations {config['configurable']['max_iterations']} reached - stopping."
        )
        return "end"
    decision = state["pending_decision"]["decision"]
    if decision == "stop":
        return "end"
    if decision == "generate_more_data":
        return "generate_more"
    return "tune_data"
