"""Gate-shape collision in a Course: ``tools.GateCollision``, ``tools.Progress(shape=)``
and ``CourseConfig.gate_shape`` (the preset and the config build the same course)."""
import numpy as np
import pytest
import warp as wp

from track_gen import GateGenConfig, TrackGenConfig, tools
from track_gen.collision import GateContact, RoundFrame, SquareFrame
from track_gen.course import Course, CourseConfig
from track_gen.pipeline import presets

E = 4
DEV = "cpu"
# The standard 0.9 m gate (1.5 m outer with SquareFrame()); scale=6.0 keeps all 4 envs of
# seeds=3 valid (at scale=1.0 these gates overlap and the checks reject every env).
SCALE = 6.0


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``q`` (x, y, z, w) applied to ``v`` (numpy, one vector)."""
    u, w = q[:3], q[3]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _gate_point(course, e: int, g: int, local) -> np.ndarray:
    """World position of gate ``g`` of env ``e`` at gate-local ``local`` (x fwd, y left,
    z up)."""
    G = course.result.position.shape[0] // E
    c = course.result.position.numpy()[e * G + g]
    q = course.result.orientation.numpy()[e * G + g]
    return (c + _quat_rotate(q, np.asarray(local, np.float64))).astype(np.float32)


def _set(pos: wp.array, p: np.ndarray) -> None:
    wp.copy(pos, wp.array(p, dtype=wp.vec3f, device=DEV))


def _preset_course(shape):
    return Course.gates(presets.gates(num_envs=E, device=DEV, gate_width=0.9, scale=SCALE),
                        collision=tools.GateCollision(shape, 0.05), seeds=3)


def _config_course(shape):
    return Course(CourseConfig(mode="gates",
                               gen=GateGenConfig(num_envs=E, device=DEV, gate_width=0.9,
                                                 scale=SCALE),
                               seeds=3, gate_shape=shape, agent_radius=0.05))


def _bound(course):
    pos = wp.zeros(E, dtype=wp.vec3f, device=DEV)
    course.bind(pos)
    return pos


def test_gates_preset_with_gate_collision():
    shape = SquareFrame()
    course = _preset_course(shape)
    _bound(course)
    res = course.step()
    assert type(res.contacts) is GateContact
    assert course.components["progress"].utility.shape is shape
    assert course.components["collision"].shape is shape


def _trajectory(course, k: int) -> np.ndarray:
    """[E, 3] positions for step ``k``: sweeps through and around gate ``k // 4`` (so
    frames are hit and gates are passed)."""
    hs = 0.45
    g, phase = divmod(k, 4)
    G = course.result.position.shape[0] // E
    counts = course.result.count.numpy()
    local = [(-0.4, 0.0, 0.0), (0.0, hs + 0.1, 0.0), (0.0, 0.0, 0.0), (0.4, 0.0, 0.0)][phase]
    out = np.zeros((E, 3), np.float32)
    for e in range(E):
        out[e] = np.nan_to_num(_gate_point(course, e, g % max(int(counts[e]), 1) % G, local))
    return out


def _snap(res) -> dict:
    out = {f"contacts.{k}": getattr(res.contacts, k).numpy().copy()
           for k in ("hit", "depth", "distance", "normal", "gate")}
    out.update({f"events.{k}": getattr(res.events, k).numpy().copy()
                for k in ("passed", "next_checkpoint", "dist_to_next")})
    return out


def test_config_gate_shape_equals_preset():
    a, b = _preset_course(SquareFrame()), _config_course(SquareFrame())
    np.testing.assert_array_equal(a.result.position.numpy(), b.result.position.numpy())
    assert int(a.result.valid.numpy().sum()) > 0
    pa, pb = _bound(a), _bound(b)
    hits = passed = 0
    for k in range(20):
        traj = _trajectory(a, k)
        _set(pa, traj)
        _set(pb, traj)
        sa, sb = _snap(a.step()), _snap(b.step())
        for name in sa:
            np.testing.assert_array_equal(sa[name], sb[name], err_msg=f"step {k}: {name}")
        hits += int(sa["contacts.hit"].sum())
        passed += int(sa["events.passed"].sum())
    assert hits > 0 and passed > 0    # the trajectory exercises both


def test_config_validation():
    gcfg = GateGenConfig(num_envs=E, device=DEV, gate_width=0.9)
    with pytest.raises(ValueError, match="gate_shape"):
        CourseConfig(mode="track", gen=TrackGenConfig(num_envs=E, device=DEV), checkpoint_spacing=0.5,
                     gate_shape=SquareFrame())
    with pytest.raises(ValueError, match="agent_radius"):
        CourseConfig(mode="gates", gen=gcfg, gate_shape=SquareFrame())
    with pytest.raises(ValueError, match="post_radius"):
        CourseConfig(mode="gates", gen=gcfg, gate_shape=SquareFrame(), agent_radius=0.05,
                     post_radius=0.1)
    with pytest.raises(ValueError, match="agent_radius"):
        CourseConfig(mode="gates", gen=gcfg, agent_radius=0.05)
    with pytest.raises(ValueError, match="frame_collision"):
        CourseConfig(mode="gates", gen=gcfg, gate_shape=SquareFrame(), agent_radius=0.05,
                     frame_collision=True, frame_thickness=0.05, frame_depth=0.05)
    with pytest.raises(TypeError, match="gate_shape: shape must be a GateShape"):
        CourseConfig(mode="gates", gen=gcfg, gate_shape="square", agent_radius=0.05)
    with pytest.raises(ValueError, match="gate_shape: invalid SquareFrame.*border"):
        CourseConfig(mode="gates", gen=gcfg, gate_shape=SquareFrame(border=-0.1),
                     agent_radius=0.05)


def test_component_validation():
    with pytest.raises(TypeError, match="GateCollision: shape must be a GateShape"):
        tools.GateCollision("square", 0.05)
    with pytest.raises(ValueError, match="GateCollision: invalid RoundFrame"):
        tools.GateCollision(RoundFrame(depth=0.0), 0.05)
    with pytest.raises(ValueError, match="radius"):
        tools.GateCollision(SquareFrame(), 0.0)
    with pytest.raises(ValueError, match="window"):
        tools.GateCollision(SquareFrame(), 0.05, window=0)
    with pytest.raises(TypeError, match="Progress: shape must be a GateShape"):
        tools.Progress(shape="round")
    assert tools.Progress().shape is None


@pytest.mark.parametrize("shape,passed,hit", [(RoundFrame(), 0, 1), (SquareFrame(), 1, 0)],
                         ids=["round", "square"])
def test_round_course_corner_crossing(shape, passed, hit):
    """A fly-through at the opening's corner (0.8 hs, 0.8 hs): inside the square
    opening, but in a round frame's material (the control: a square frame passes it)."""
    course = _config_course(shape)
    pos = _bound(course)
    valid = course.result.valid.numpy().astype(bool)
    assert valid.any()
    c = 0.8 * 0.45
    passed_sum = np.zeros(E, np.int64)
    hit_max = np.zeros(E, np.int64)
    for x in (-0.4, -0.2, 0.0, 0.2, 0.4):
        _set(pos, np.stack([_gate_point(course, e, 0, (x, c, c)) for e in range(E)]))
        res = course.step()
        passed_sum += res.events.passed.numpy()
        hit_max = np.maximum(hit_max, res.contacts.hit.numpy())
    np.testing.assert_array_equal(passed_sum[valid], passed)
    np.testing.assert_array_equal(hit_max[valid], hit)
