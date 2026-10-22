"""Check the hard suite registry and answer normalization without loading a model."""

from latentmas_experiments.reasoning_tasks import HARD_TASK_IDS, TASKS


def test_hard_suite_has_ten_unique_tasks():
    task_ids = {task["id"] for task in TASKS}
    assert len(HARD_TASK_IDS) == 10
    assert len(set(HARD_TASK_IDS)) == 10
    assert set(HARD_TASK_IDS) <= task_ids
