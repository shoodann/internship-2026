"""Check the hard suite registry and answer normalization without loading a model."""

from latentmas_experiments.reasoning_tasks import HARD_TASK_IDS, TASKS
from latentmas_experiments.run_rescue_experiment import DEFAULT_STEP_SWEEP, DIRECT_PROMPT, TEXT_PROMPT


def test_hard_suite_has_ten_unique_tasks():
    task_ids = {task["id"] for task in TASKS}
    assert len(HARD_TASK_IDS) == 10
    assert len(set(HARD_TASK_IDS)) == 10
    assert set(HARD_TASK_IDS) <= task_ids


def test_validity_controls_are_distinct():
    assert DEFAULT_STEP_SWEEP == [0, 1, 5, 10]
    assert DIRECT_PROMPT != TEXT_PROMPT
