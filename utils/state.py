from typing import Optional
from typing_extensions import TypedDict


class ProducedBy(TypedDict):
    decision: (
        str  # "tune_loss_only" | "tune_data_or_prompt" | "generate_more_data" | "stop"
    )
    reasoning: str
    config_delta: dict


class RunRecord(TypedDict):
    run_id: int
    metrics: dict  # merged train + eval metrics
    config: dict  # tunable config used for this run's training
    produced_by: Optional[ProducedBy]  # None only for the baseline run


class AgentState(TypedDict):
    """
    The state maintained and updated across the graph execution.
    """

    config_path: str
    dataset_dir: str  # dataset used for current training run

    run_id: int  # current run counter; incremented by analyze_and_decide
    baseline_done: bool  # True after the real-data-only baseline run

    runs: list[RunRecord]  # completed run history (one entry per Train+Eval cycle)
    current_metrics: (
        dict  # temp: written by train, merged by evaluate, cleared by record_run
    )
    pending_decision: Optional[
        ProducedBy
    ]  # set by analyze_and_decide, consumed by record_run

    good_synth_dirs: list[
        str
    ]  # synthetic dataset dirs that improved metrics (conditional accumulation)
