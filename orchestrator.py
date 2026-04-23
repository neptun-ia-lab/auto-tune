import argparse
from pathlib import Path
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph

from utils.config import load_yaml
from utils.nodes import (
    unload_llm,
    generate_dataset,
    train,
    evaluate,
    record_run,
    load_llm,
    analyze_and_decide,
    update_config,
    route_decision,
)
from utils.state import AgentState


def build_graph(checkpointer) -> CompiledStateGraph:
    g = StateGraph(AgentState)

    g.add_node("unload_llm", unload_llm)
    g.add_node("generate_dataset", generate_dataset)
    g.add_node("train", train)
    g.add_node("evaluate", evaluate)
    g.add_node("record_run", record_run)
    g.add_node("load_llm", load_llm)
    g.add_node("analyze_and_decide", analyze_and_decide)
    g.add_node("update_config", update_config)

    # First pass (baseline): unload -> generate -> train -> evaluate -> record -> load -> decide
    g.set_entry_point("unload_llm")
    g.add_edge("unload_llm", "generate_dataset")
    g.add_edge("generate_dataset", "train")
    g.add_edge("train", "evaluate")
    g.add_edge("evaluate", "record_run")
    g.add_edge("record_run", "load_llm")
    g.add_edge("load_llm", "analyze_and_decide")

    # Decision routing
    g.add_conditional_edges(
        "analyze_and_decide",
        route_decision,
        {
            "end": END,
            "tune_loss": "unload_llm_loss",
            "tune_data": "unload_llm_data",
            "generate_more": "unload_llm_more",
        },
    )

    # tune_loss_only branch: skip generate
    g.add_node("unload_llm_loss", unload_llm)
    g.add_node("update_config_loss", update_config)
    g.add_edge("unload_llm_loss", "update_config_loss")
    g.add_edge("update_config_loss", "train")

    # tune_data_or_prompt branch: update config -> generate
    g.add_node("unload_llm_data", unload_llm)
    g.add_node("update_config_data", update_config)
    g.add_edge("unload_llm_data", "update_config_data")
    g.add_edge("update_config_data", "generate_dataset")

    # generate_more_data branch: skip update_config, go straight to dataset gen
    g.add_node("unload_llm_more", unload_llm)
    g.add_edge("unload_llm_more", "generate_dataset")

    return g.compile(checkpointer=checkpointer)


def _resume_from_checkpoint(
    graph: CompiledStateGraph, checkpoint_id: str, thread_config: dict
) -> dict:
    print(f"[orchestrator] resuming from checkpoint id {checkpoint_id} ...")

    history = list(graph.get_state_history(thread_config))
    starting_point = next(
        s for s in history if s.config["configurable"]["checkpoint_id"] == checkpoint_id
    )

    if starting_point is None:
        raise RuntimeError(
            f"No checkpoint found with id {checkpoint_id}. Cannot resume."
        )

    # Merge thread_config with the checkpoint's configurable to ensure
    # we have the correct out_dir and other params. Start from
    # the checkpoint starting_point.config and only change configurable
    resume_config = {
        **starting_point.config,
        "configurable": {
            **starting_point.config["configurable"],
            **thread_config["configurable"],
        },
    }

    return resume_config


def main():
    parser = argparse.ArgumentParser(description="LangGraph orchestrator for auto-tune")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", default="experiment")
    parser.add_argument(
        "--resume-checkpoint",
        type=str,
        default=None,
        help="Resume running from a specific checkpoint id",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    agent_cfg = cfg.get("agent", {})

    out_dir = Path(args.out_dir)
    if out_dir.exists() and args.resume_checkpoint is None:
        print(
            f"[orchestrator] output directory {out_dir} already exists and no resume requested."
        )
        print("[orchestrator] this may lead to conflicts!")

    out_dir.mkdir(parents=True, exist_ok=True)

    with SqliteSaver.from_conn_string(str(out_dir / "checkpoints.db")) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        # See https://docs.langchain.com/oss/javascript/concepts/context#config
        thread_config = {
            "configurable": {
                "thread_id": "main",
                "out_dir": str(out_dir),
                "tunable_settings": agent_cfg.get("tunable", {}),
                # If set, use as real-data baseline and merge with synthetic for training
                "real_train_dir": agent_cfg.get("real_train_dir", ""),
                # If set, evaluate against real images instead of synthetic val
                "real_val_dir": agent_cfg.get("real_val_dir", ""),
                "max_iterations": agent_cfg.get("max_iterations", 10),
                "target_metric_name": agent_cfg.get("target_metric_name", "mAP50"),
                "target_metric_value": agent_cfg.get("target_metric_value", 0.80),
                "llm_provider": agent_cfg.get("llm_provider", "anthropic"),
                "llm_model": agent_cfg.get("model", "claude-sonnet-4-6"),
                "llama_cpp_base_url": agent_cfg.get(
                    "llama_cpp_base_url", "http://localhost:8080"
                ),
                "accumulate_datasets": agent_cfg.get("accumulate_datasets", True),
                "task": agent_cfg.get("task", "detection"),
            }
        }

        initial_state: Optional[AgentState] = None

        if args.resume_checkpoint is not None:
            thread_config = _resume_from_checkpoint(
                graph, checkpoint_id=args.resume_checkpoint, thread_config=thread_config
            )
        else:
            initial_state = {
                "config_path": args.config,
                "dataset_dir": "",
                "run_id": 1,
                "baseline_done": False,
                "runs": [],
                "current_metrics": {},
                "pending_decision": None,
                "good_synth_dirs": [],
            }

        final_state = None
        current_node = None
        for chunk in graph.stream(
            initial_state,
            thread_config,
            stream_mode=["updates", "checkpoints"],
            version="v2",
        ):
            if chunk["type"] == "updates":
                current_node = next(iter(chunk["data"]))
            elif chunk["type"] == "checkpoints":
                snapshot = chunk["data"]
                checkpoint_id = snapshot["config"]["configurable"].get(
                    "checkpoint_id", "N/A"
                )
                print(f"[orchestrator (ckpt id: {checkpoint_id})] {current_node}")
                final_state = snapshot

    final_state_metrics = (
        final_state["values"]["runs"][-1]["metrics"] if final_state else "none"
    )
    print("\n[orchestrator] done.")
    print(f"[orchestrator] final metrics: {final_state_metrics}")


if __name__ == "__main__":
    main()
