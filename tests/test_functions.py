import math

import pytest

from curriculum.functions import available, build


@pytest.mark.parametrize(
    ("name", "params", "x", "expected"),
    [
        ("constant", {"value": 0.3}, 1234.0, 0.3),
        ("linear", {"slope": 2.0, "intercept": 3.0}, 4.0, 11.0),
        ("exp", {"a": 2.0, "b": 0.5}, 2.0, 2.0 * math.e),
        ("cos", {"amplitude": 1.0, "period": 4.0, "offset": 1.0}, 0.0, 2.0),
        ("cos", {"amplitude": 1.0, "period": 4.0, "offset": 1.0}, 1.0, 1.0),
        ("cos", {"amplitude": 1.0, "period": 4.0, "offset": 1.0}, 2.0, 0.0),
    ],
)
def test_function_values(name, params, x, expected):
    assert build(name, params)(x) == pytest.approx(expected, abs=1e-12)


def test_keypoints_interpolate_and_hold_end_values():
    f = build("keypoints", {"points": {10: 0.5, 0: 0.7, 100: 0.1}})
    assert f(-5) == pytest.approx(0.7)
    assert f(0) == pytest.approx(0.7)
    assert f(5) == pytest.approx(0.6)
    assert f(10) == pytest.approx(0.5)
    assert f(55) == pytest.approx(0.3)
    assert f(100) == pytest.approx(0.1)
    assert f(1000) == pytest.approx(0.1)


def test_single_keypoint_is_constant():
    f = build("keypoints", {"points": {5: 0.4}})
    assert f(0) == f(5) == f(50) == 0.4


def test_builtin_names():
    assert available() == ["constant", "cos", "exp", "keypoints", "linear"]


@pytest.mark.parametrize(
    ("name", "params", "message"),
    [
        ("sigmoid", {}, "unknown weight function"),
        ("linear", {"slope": 1.0}, "bad parameters"),
        ("linear", {"slope": 1.0, "intercept": 0.0, "extra": 1.0}, "bad parameters"),
        ("exp", {"a": "1", "b": 0.1}, "must be numeric"),
        ("constant", {"value": True}, "must be numeric"),
        ("keypoints", {"points": {}}, "at least one point"),
        ("keypoints", {"points": {0: "high"}}, "must be numeric"),
        ("cos", {"amplitude": 1.0, "period": 0.0}, "period must be positive"),
    ],
)
def test_invalid_functions_are_rejected(name, params, message):
    with pytest.raises(ValueError, match=message):
        build(name, params)
