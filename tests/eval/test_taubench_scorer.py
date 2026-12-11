"""Unit tests for TauBenchScorer ID matching and denominator accounting."""

from src.eval.taubench_scorer import TauBenchScorer, TauBenchTask, TauBenchTrajectory


def test_score_batch_matches_by_task_id_and_counts_uncompleted_in_denominator():
    scorer = TauBenchScorer()
    tasks = [
        TauBenchTask(
            task_id="t1",
            domain="retail",
            instruction="a",
            tools=[],
            expected_actions=[],
            success_criteria={"final_state": {"ok": True}},
        ),
        TauBenchTask(
            task_id="t2",
            domain="retail",
            instruction="b",
            tools=[],
            expected_actions=[],
            success_criteria={"final_state": {"ok": True}},
        ),
        TauBenchTask(
            task_id="t3",
            domain="airline",
            instruction="c",
            tools=[],
            expected_actions=[],
            success_criteria={"final_state": {"ok": True}},
        ),
        TauBenchTask(
            task_id="t4",
            domain="airline",
            instruction="d",
            tools=[],
            expected_actions=[],
            success_criteria={"final_state": {"ok": True}},
        ),
    ]
    # Out-of-order and only 2 of 4 completed
    trajectories = [
        TauBenchTrajectory(
            task_id="t3", turns=[], final_state={"ok": True}, success=True, num_turns=2
        ),
        TauBenchTrajectory(
            task_id="t1", turns=[], final_state={"ok": True}, success=True, num_turns=1
        ),
    ]
    res = scorer.score_batch(tasks, trajectories)
    assert res["n_tasks"] == 4
    assert res["n_completed"] == 2
    assert res["completion_rate"] == 0.5
    assert res["success_rate"] == 0.5
    assert res["domain_breakdown"]["retail"]["n"] == 2
    assert res["domain_breakdown"]["retail"]["success_rate"] == 0.5
    assert res["domain_breakdown"]["airline"]["n"] == 2
    assert res["domain_breakdown"]["airline"]["success_rate"] == 0.5


def test_score_batch_empty_trajectories_keeps_n_tasks():
    scorer = TauBenchScorer()
    tasks = [
        TauBenchTask(
            task_id="t1",
            domain="retail",
            instruction="a",
            tools=[],
            expected_actions=[],
            success_criteria={"final_state": {"ok": True}},
        )
    ]
    res = scorer.score_batch(tasks, [])
    assert res["n_tasks"] == 1
    assert res["n_completed"] == 0
    assert res["success_rate"] == 0.0
