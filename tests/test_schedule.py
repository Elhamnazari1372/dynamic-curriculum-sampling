"""Known-output tests for the dynamic weighting. Every expected value is worked out by hand."""

import json

import numpy as np
import pytest

from curriculum.functions import build
from curriculum.schedule import CurriculumSampler, WeightSchedule, normalize


def make_sampler(functions, mode="step", update_interval=1, initial_loss=None, sizes=None, seed=0):
    schedule = WeightSchedule({name: build(func, params) for name, (func, params) in functions.items()})
    sizes = sizes or {name: 100 for name in functions}
    return CurriculumSampler(schedule, sizes, mode, update_interval, np.random.default_rng(seed), initial_loss)


def weights_per_step(sampler, steps, losses=None):
    """Return the weights used at each step, recording ``losses[step]`` after it if given."""
    history = []
    for step in range(steps):
        sampler.sample(1)
        history.append(dict(sampler.weights))
        if losses is not None:
            sampler.record_loss(losses[step])
    return history


def test_normalize_matches_example():

    assert normalize({"A": 0.6, "B": 0.4, "C": 0.2}) == pytest.approx({"A": 0.5, "B": 1 / 3, "C": 1 / 6})


def test_normalize_clips_negative_weights():
    assert normalize({"A": -1.0, "B": 1.0, "C": 3.0}) == pytest.approx({"A": 0.0, "B": 0.25, "C": 0.75})


def test_weights_that_already_sum_to_one_are_unchanged():
    assert normalize({"A": 0.7, "B": 0.2, "C": 0.1}) == pytest.approx({"A": 0.7, "B": 0.2, "C": 0.1})


@pytest.mark.parametrize("raw", [{"A": 0.0, "B": 0.0}, {"A": -1.0, "B": -2.0}])
def test_all_zero_weights_are_an_error(raw):
    with pytest.raises(ValueError, match="zero or negative"):
        normalize(raw)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_weights_are_an_error(bad):
    with pytest.raises(ValueError, match="weight for 'A'"):
        normalize({"A": bad, "B": 1.0})


EXAMPLE_CURRICULUM = {
    "A": ("keypoints", {"points": {0: 0.70, 10: 0.50, 100: 0.10}}),
    "B": ("keypoints", {"points": {0: 0.20, 10: 0.35, 100: 0.40}}),
    "C": ("keypoints", {"points": {0: 0.10, 10: 0.15, 100: 0.50}}),
}


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        (0, {"A": 0.70, "B": 0.20, "C": 0.10}),
        (10, {"A": 0.50, "B": 0.35, "C": 0.15}),
        (100, {"A": 0.10, "B": 0.40, "C": 0.50}),

        (55, {"A": 0.30, "B": 0.375, "C": 0.325}),

        (5, {"A": 0.60, "B": 0.275, "C": 0.125}),

        (500, {"A": 0.10, "B": 0.40, "C": 0.50}),
    ],
)
def test_example_weights(x, expected):
    schedule = WeightSchedule({name: build(func, params) for name, (func, params) in EXAMPLE_CURRICULUM.items()})
    assert schedule.weights(x) == pytest.approx(expected)


def test_example_through_the_sampler():
    sampler = make_sampler(EXAMPLE_CURRICULUM, update_interval=10)
    history = weights_per_step(sampler, 101)
    assert history[0] == pytest.approx({"A": 0.70, "B": 0.20, "C": 0.10})
    assert history[9] == pytest.approx({"A": 0.70, "B": 0.20, "C": 0.10})
    assert history[10] == pytest.approx({"A": 0.50, "B": 0.35, "C": 0.15})
    assert history[100] == pytest.approx({"A": 0.10, "B": 0.40, "C": 0.50})


def test_step_mode_updates_only_at_interval_boundaries():

    sampler = make_sampler(
        {"A": ("linear", {"slope": 1.0, "intercept": 1.0}), "B": ("constant", {"value": 2.0})}, update_interval=3
    )
    history = weights_per_step(sampler, 7)
    expected_a = [1 / 3] * 3 + [4 / 6] * 3 + [7 / 9]
    assert [w["A"] for w in history] == pytest.approx(expected_a)
    assert [w["B"] for w in history] == pytest.approx([1 - a for a in expected_a])


def test_step_mode_ignores_losses():
    functions = {"A": ("linear", {"slope": 1.0, "intercept": 1.0}), "B": ("constant", {"value": 2.0})}
    with_losses = weights_per_step(make_sampler(functions, update_interval=2), 6, losses=[9.0] * 6)
    without = weights_per_step(make_sampler(functions, update_interval=2), 6)
    assert with_losses == without


LOSS_FUNCTIONS = {"A": ("linear", {"slope": 1.0, "intercept": 0.0}), "B": ("constant", {"value": 1.0})}


def test_loss_mode_uses_initial_loss_then_window_mean():


    sampler = make_sampler(LOSS_FUNCTIONS, mode="loss", update_interval=2, initial_loss=3.0)
    history = weights_per_step(sampler, 6, losses=[1.0, 3.0, 5.0, 7.0, 0.0, 0.0])
    assert [w["A"] for w in history] == pytest.approx([3 / 4, 3 / 4, 2 / 3, 2 / 3, 6 / 7, 6 / 7])


def test_loss_mode_keeps_previous_input_when_no_loss_was_recorded():
    sampler = make_sampler(LOSS_FUNCTIONS, mode="loss", update_interval=2, initial_loss=3.0)
    for _ in range(4):
        sampler.sample(1)
    assert sampler.schedule_input == 3.0
    assert sampler.weights["A"] == pytest.approx(3 / 4)


def test_loss_mode_requires_initial_loss():
    with pytest.raises(ValueError, match="initial_loss"):
        make_sampler(LOSS_FUNCTIONS, mode="loss")


def test_sampled_proportions_match_weights():
    sampler = make_sampler(EXAMPLE_CURRICULUM, update_interval=1000)
    partitions, _ = sampler.sample(200_000)
    proportions = np.bincount(partitions, minlength=3) / 200_000

    assert proportions == pytest.approx([0.70, 0.20, 0.10], abs=0.005)


def test_partition_with_zero_weight_is_never_sampled():
    sampler = make_sampler({"A": ("constant", {"value": 1.0}), "B": ("constant", {"value": -2.0})})
    partitions, _ = sampler.sample(10_000)
    assert set(partitions.tolist()) == {0}


def test_example_indices_stay_within_their_partition():
    sizes = {"A": 3, "B": 50}
    sampler = make_sampler(
        {"A": ("constant", {"value": 1.0}), "B": ("constant", {"value": 1.0})}, sizes=sizes, update_interval=1000
    )
    partitions, examples = sampler.sample(20_000)
    assert examples[partitions == 0].max() == 2
    assert examples[partitions == 1].max() == 49
    assert examples.min() == 0

    assert set(examples[partitions == 0].tolist()) == {0, 1, 2}


def test_partition_is_read_in_order_and_wraps_around():

    sampler = make_sampler(
        {"A": ("constant", {"value": 1.0}), "B": ("constant", {"value": 0.0})}, sizes={"A": 3, "B": 5}
    )
    batches, cursors, passes = [], [], []
    for _ in range(4):
        _, examples = sampler.sample(2)
        batches.append(examples.tolist())
        cursors.append(sampler.cursors.tolist())
        passes.append(sampler.passes.tolist())
    assert batches == [[0, 1], [2, 0], [1, 2], [0, 1]]
    assert cursors == [[2, 0], [1, 0], [0, 0], [2, 0]]
    assert passes == [[0, 0], [1, 0], [2, 0], [2, 0]]


def test_batch_larger_than_partition_wraps_more_than_once():
    sampler = make_sampler({"A": ("constant", {"value": 1.0})}, sizes={"A": 3})
    _, examples = sampler.sample(8)
    assert examples.tolist() == [0, 1, 2, 0, 1, 2, 0, 1]
    assert sampler.cursors.tolist() == [2]
    assert sampler.passes.tolist() == [2]


def test_each_partition_is_read_in_order_when_interleaved():
    sizes = {"A": 5, "B": 7}
    sampler = make_sampler(
        {"A": ("constant", {"value": 1.0}), "B": ("constant", {"value": 1.0})}, sizes=sizes, update_interval=1000
    )
    read = {0: [], 1: []}
    for _ in range(50):
        partitions, examples = sampler.sample(3)
        for p, e in zip(partitions.tolist(), examples.tolist()):
            read[p].append(e)
    for p, size in enumerate(sizes.values()):
        n = len(read[p])
        assert read[p] == [i % size for i in range(n)]
        assert sampler.cursors[p] == n % size
        assert sampler.passes[p] == n // size
    assert len(read[0]) + len(read[1]) == 150


def test_restored_state_continues_exactly(tmp_path):
    def run_steps(sampler, steps):
        out = []
        for _ in range(steps):
            partitions, examples = sampler.sample(4)
            sampler.record_loss(float(sampler.step))
            out.append((partitions.tolist(), examples.tolist(), dict(sampler.weights)))
        return out

    original = make_sampler(LOSS_FUNCTIONS, mode="loss", update_interval=3, initial_loss=3.0, sizes={"A": 6, "B": 4})
    run_steps(original, 4)
    state = json.loads(json.dumps(original.state_dict()))

    restored = make_sampler(
        LOSS_FUNCTIONS, mode="loss", update_interval=3, initial_loss=99.0, sizes={"A": 6, "B": 4}, seed=12345
    )
    restored.load_state_dict(state)
    assert run_steps(restored, 6) == run_steps(original, 6)


def test_state_for_other_partitions_is_rejected():
    state = make_sampler({"A": ("constant", {"value": 1.0})}).state_dict()
    other = make_sampler({"B": ("constant", {"value": 1.0})})
    with pytest.raises(ValueError, match="state is for partitions"):
        other.load_state_dict(state)


def test_same_seed_gives_same_samples():
    first = make_sampler(EXAMPLE_CURRICULUM, seed=7).sample(100)
    second = make_sampler(EXAMPLE_CURRICULUM, seed=7).sample(100)
    other = make_sampler(EXAMPLE_CURRICULUM, seed=8).sample(100)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert not all(np.array_equal(a, b) for a, b in zip(first, other))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "epoch"}, "mode must be one of"),
        ({"update_interval": 0}, "update_interval"),
        ({"sizes": {"A": 0, "B": 5}}, "no examples"),
        ({"sizes": {"A": 5}}, "no examples"),
    ],
)
def test_invalid_sampler_arguments(kwargs, message):
    functions = {"A": ("constant", {"value": 1.0}), "B": ("constant", {"value": 1.0})}
    with pytest.raises(ValueError, match=message):
        make_sampler(functions, **kwargs)
