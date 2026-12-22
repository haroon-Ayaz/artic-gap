import numpy as np
import pandas as pd
import pytest

from artic_gap.data.events import critical, gaps, smooth, validate
from artic_gap.marl.social import social
from artic_gap.marl.train import advantages
from artic_gap.metrics.geometry import drac, pet, ttc
from artic_gap.vehicles.artic import FR, B, D, advance, bodies, box, pursue, steady, unit


def test_schema():
    d = pd.DataFrame(dict(trackId=[1, 1], frame=[0, 1], **{"class": ["car", "car"]}))
    validate(d, 25)
    for bad, hz in [
        (d, 24),
        (d.assign(frame=[0, 2]), 25),
        (d.assign(**{"class": ["car", "plane"]}), 25),
    ]:
        with pytest.raises(Exception):
            validate(bad, hz)


def test_smoothing():
    z = np.column_stack([np.arange(50) * 0.4, np.ones(50)])
    assert np.max(abs(smooth(z)[10:, 0] - z[10:])) < 0.03


def test_forced():
    a = list(gaps(0, 5, [(2, 0.5, "car", 10), (6, 0.5, "HGV", 8)]))
    assert a == [(1.5, False, "car", 10, None), (3.0, True, "HGV", 8, 0.5)]
    assert a[-1][-1] < 1


def test_gap_recovery():
    x = np.random.default_rng(42).lognormal(np.log(3), 0.25, 1500)
    rows = [{"reject": [np.floor(v * 5) / 5], "gap": np.ceil(v * 5) / 5} for v in x]
    assert critical(rows)[0] == pytest.approx(3, abs=0.1)
    assert critical([dict(reject=[], gap=4)])[0] is None


def test_circle():
    r = 10.105
    state = (r, 0.0, np.pi / 2, np.pi / 2)
    for _ in range(5000):
        state = advance(*state, 4.0, np.arctan(3.6 / r), 0.01)
    x, y, h, b = state
    axle = np.array([x, y]) + D * unit(h) - B * unit(b)
    assert np.linalg.norm(axle) == pytest.approx(steady(r), abs=0.001)
    from shapely import Point

    for p in bodies(np.array([x, y]), h, b):
        assert p.distance(Point(0, 0)) >= 5.3
        assert np.linalg.norm(np.array(p.exterior.coords), axis=1).max() <= 12.5


def test_decay_reverse():
    state = (0.0, 0.0, 0.0, 0.3)
    for _ in range(400):
        state = advance(*state, 5.0, 0.0, 0.05)
    assert abs(state[3]) < 1e-5
    with pytest.raises(ValueError):
        advance(*state, -0.1, 0.0, 0.1)
    with pytest.raises(ValueError):
        pursue(0.0, 0.0, 0.0, -1.0, 0.0, 0.2, np.ones((2, 2)))


def test_conflicts():
    a = box(np.zeros(2), 0.0, 2.0, 2.0)
    b = box(np.array([6.0, 0.0]), 0.0, 2.0, 2.0)
    assert ttc(a, [2, 0], b, [0, 0]) == 2
    assert np.isinf(ttc(a, [-2, 0], b, [0, 0]))
    assert pet([1, 3], [4, 7]) == 1 and pet([0, 2], [1, 4]) == 0
    assert drac(4, 4) == 2


def test_trailer_only():
    tractor, trailer = bodies(np.zeros(2), 0.0, -0.7)
    rigid = box(np.array([FR - 8.25, 0.0]), 0.0, 16.5, 2.5)
    car = box(np.array([-6.0, 5.0]), 0.0, 3.0, 1.8)
    assert ttc(trailer, [0, 0], car, [0, 0]) == 0
    for p in (rigid, tractor):
        assert np.isinf(ttc(p, [0, 0], car, [0, 0]))


def test_reward_and_mask():
    assert social(4, 7, 0) == 4
    assert social(4, 7, np.pi / 2) == pytest.approx(7)
    rows = [
        (i, None, None, 0, 0, 1, done) for i, done in [(1, False), (2, True), (1, True), (1, True)]
    ]
    assert np.allclose(advantages(rows, [0] * 4), [1 + 0.99 * 0.95, 1, 1, 1])


def test_scenario_identity():
    from artic_gap.data.events import canonical_scenario

    a = {"actors": [[4, "truck", -0.0, 5.0, 3.5, 1.7]]}
    b = {"actors": [[4, "truck", 0.0, 5.0 + 1e-13, 3.5, 1.7]]}
    assert canonical_scenario(a) == canonical_scenario(b)
    assert canonical_scenario(a) != canonical_scenario(dict(a, seed=10))
