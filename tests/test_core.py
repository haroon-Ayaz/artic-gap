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


@pytest.mark.parametrize("sign", [-1, 1])
def test_moving_car_contacts_only_trailer(sign):
    from artic_gap.vehicles.artic import TAIL

    angle = sign * np.pi / 4
    tractor, trailer = bodies(np.zeros(2), 0.0, angle)
    rigid = box(np.array([FR - 8.25, 0.0]), 0.0, 16.5, 2.5)
    # The car's nose starts 3 m behind the tail and closes at 2 m/s.
    axis = unit(angle)
    car = box(np.array([D, 0.0]) - (TAIL + 3 + 1.5) * axis, angle, 3.0, 1.8)
    truck_v = np.array([4.0, 0.0])
    car_v = truck_v + 2 * axis
    assert car.distance(trailer) == pytest.approx(3.0)
    assert ttc(trailer, truck_v, car, car_v) == pytest.approx(1.5)
    assert ttc(car, car_v, trailer, truck_v) == pytest.approx(1.5)
    assert np.isinf(ttc(trailer, truck_v, car, car_v, horizon=1.49))
    for other in (tractor, rigid):
        assert np.isinf(ttc(other, truck_v, car, car_v))


@pytest.mark.parametrize("direction", [-1, 1])
def test_full_steady_turn_swept_annulus(direction):
    from shapely import Point

    from artic_gap.vehicles.artic import L

    radius = 10.105
    speed = 4.0
    dt = 2 * np.pi * radius / speed / 1800
    steer = direction * np.arctan(L / radius)
    heading = direction * np.pi / 2
    state = (radius, 0.0, heading, heading)
    for _ in range(3600):
        state = advance(*state, speed, steer, dt)
    start = state[2]
    for step in range(1800):
        state = advance(*state, speed, steer, dt)
        if step % 5 == 0:
            x, y, h, b = state
            for body in bodies(np.array([x, y]), h, b):
                assert body.distance(Point(0, 0)) >= 5.3
                assert np.linalg.norm(np.asarray(body.exterior.coords), axis=1).max() <= 12.5
    assert state[2] - start == pytest.approx(direction * 2 * np.pi)


@pytest.mark.parametrize(("last_pass", "forced"), [(6.0, 1.0), (6.52, 0.0)])
def test_entry_extraction_from_tracks(last_pass, forced):
    from artic_gap.data.events import CENTERS, extract

    # Minor-arm entry at t=5. First lag starts at t=0.04, and a 4 m
    # vehicle moving at 4 m/s occupies the gate from 1.5 to 2.5 s.
    t = np.arange(201) / 25
    heading = np.deg2rad(85.0)
    p = CENTERS["inD"] + (8.99 - t[:, None]) * unit(heading)
    tracks = {1: dict(i=1, a=1, b=0, kind="car", p=p, t=t, v=np.ones_like(t), L=4.0)}
    # A 4.16 m vehicle clears half its length in 0.52 s. At 6.52 s its nose
    # reaches the gate exactly 1 s after entry, on a 25 Hz sample.
    for i, when, kind in [(2, 2.0, "car"), (3, last_pass, "truck_bus")]:
        p = np.array([132.0, -54.0]) + (t[:, None] - when) * np.array([4.0, 0.0])
        tracks[i] = dict(
            i=i, a=2, b=0, kind=kind, p=p, t=t, v=np.full_like(t, 4.0), L=4.16 if i == 3 else 4.0
        )
    events, _ = extract("inD", tracks, "transfer")
    assert len(events) == 1
    e = events[0]
    assert e["t"] == 5 and e["cls"] == "HGV"
    assert e["reject"] == pytest.approx([1.46])
    assert e["gap"] == pytest.approx(last_pass - 3.02)
    assert e["pet"] == pytest.approx(last_pass - 5.52)
    assert e["forced"] == forced
