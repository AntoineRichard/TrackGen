"""Gates-mode Course facade: 3D CourseLine + TrackLocalizer integration."""
import numpy as np
import pytest
import warp as wp

from track_gen._src.course import Course, CourseConfig
from track_gen._src.types import GateGenConfig

E = 4


def _course(**kw):
    # scale=3.0: at the default scale=1.0, 0.2-wide gates overlap/cross and
    # the finalizer rejects every env (seeds=11 yields valid == [0,0,0,0]),
    # making the localization test vacuous. A larger loop keeps all 4 valid.
    gcfg = GateGenConfig(device="cpu", num_envs=E, gate_width=0.2,
                         scale=3.0,
                         z_profile="uniform", z_min=0.5, z_max=1.5)
    c = Course(CourseConfig(mode="gates", gen=gcfg, seeds=11, **kw))
    pos = wp.zeros(E, dtype=wp.vec3f, device="cpu")
    c.bind(pos)
    c.generate()
    return c, pos


def test_gates_course_has_localizer_and_line():
    c, _ = _course()
    assert c.course_line is not None
    assert c.localizer is not None
    assert int(c.course_line.centerline.valid.numpy().sum()) \
        == int(c.result.valid.numpy().sum())


def test_step_localizes_near_first_gate():
    c, pos = _course()
    e = int(np.flatnonzero(c.result.valid.numpy())[0])
    G = c.result.position.shape[0] // E
    gate0 = c.result.position.numpy()[e * G]
    p = pos.numpy()
    p[e] = gate0 + np.array([0.0, 0.0, 0.1], np.float32)
    wp.copy(pos, wp.array(p, dtype=wp.vec3f, device="cpu"))
    res = c.step()
    frame = res.frame
    assert frame is not None
    # foot point at gate 0 => s near 0 (mod length), n_up near +0.1
    L = float(c.course_line.centerline.length.numpy()[e])
    s = float(frame.s.numpy()[e])
    assert min(s, L - s) < 0.2 * L
    assert abs(float(frame.n_up.numpy()[e]) - 0.1) < 0.05


def test_gate_shape_collision_hits_on_post():
    from track_gen.collision import GateContact, SquareFrame
    c, pos = _course(gate_shape=SquareFrame(0.05, 0.05), agent_radius=0.05)
    assert isinstance(c.step().contacts, GateContact)
    e = int(np.flatnonzero(c.result.valid.numpy())[0])
    G = c.result.position.shape[0] // E
    centre = c.result.position.numpy()[e * G]
    left = c.result.left.numpy()[e * G]
    hs = float(c.result.half_size.numpy()[e * G])
    # post centre = gate centre + (hs + thickness/2) along the left axis.
    axis = (left - centre) / hs
    p = pos.numpy()
    p[e] = centre + (hs + 0.025) * axis
    wp.copy(pos, wp.array(p, dtype=wp.vec3f, device="cpu"))
    contacts = c.step().contacts
    assert int(contacts.hit.numpy()[e]) == 1
    assert float(contacts.depth.numpy()[e]) > 0.0


def test_gate_shape_config_validation():
    from track_gen.collision import SquareFrame
    gcfg = GateGenConfig(device="cpu", num_envs=E, gate_width=0.2, scale=3.0)
    shape_kw = dict(gate_shape=SquareFrame(0.05, 0.05), agent_radius=0.05)
    with pytest.raises(ValueError):    # exclusive with post discs
        CourseConfig(mode="gates", gen=gcfg, post_radius=0.1, **shape_kw)
    with pytest.raises(ValueError):    # a shape needs the agent radius
        CourseConfig(mode="gates", gen=gcfg, gate_shape=SquareFrame(0.05, 0.05))
    with pytest.raises(ValueError):    # the radius needs a shape
        CourseConfig(mode="gates", gen=gcfg, agent_radius=0.05)


def test_track_mode_rejects_gate_options():
    from track_gen._src.types import TrackGenConfig
    tcfg = TrackGenConfig(device="cpu", num_envs=E)
    with pytest.raises(ValueError):
        CourseConfig(mode="track", gen=tcfg, checkpoint_spacing=0.1,
                     samples_per_gate=4)
    with pytest.raises(ValueError):
        CourseConfig(mode="track", gen=tcfg, checkpoint_spacing=0.1,
                     localize_window=4)
    from track_gen.collision import SquareFrame
    for kw in (dict(gate_shape=SquareFrame()), dict(agent_radius=0.05)):
        with pytest.raises(ValueError):
            CourseConfig(mode="track", gen=tcfg, checkpoint_spacing=0.1, **kw)


@pytest.mark.cuda
def test_cuda_gates_graph_replay_refreshes_line_and_frame():
    """The regeneration graph (generator + refresh) must contain the
    CourseLine resample and the localizer reset: poison both, replay via
    generate(seeds=...), and check they are recomputed; then step()
    localizes on the new line."""
    dev = "cuda:0"
    from track_gen._src.course_line import CourseLine
    gcfg = GateGenConfig(device=dev, num_envs=E, gate_width=0.2, scale=3.0,
                         z_profile="uniform", z_min=0.5, z_max=1.5)
    c = Course(CourseConfig(mode="gates", gen=gcfg, seeds=11,
                            localize_window=4))
    pos = wp.zeros(E, dtype=wp.vec3f, device=dev)
    c.bind(pos)
    c.generate()
    assert c.graph is not None                    # regeneration graph captured
    c.course_line.centerline.center.fill_(12345.0)    # poison the line ...
    c.localizer._last.fill_(5)                    # ... and the warm memory
    c.generate(seeds=77)                          # replay path
    ref = CourseLine(c.result, 8)
    ref.refresh()
    np.testing.assert_allclose(c.course_line.centerline.center.numpy(),
                               ref.centerline.center.numpy(), rtol=1e-5,
                               equal_nan=True)
    assert (c.localizer._last.numpy() == -1).all()

    valid = np.flatnonzero(c.result.valid.numpy())
    assert valid.size > 0
    e = int(valid[0])
    G = c.result.position.shape[0] // E
    gate0 = c.result.position.numpy()[e * G]
    p = pos.numpy()
    p[e] = gate0 + np.array([0.0, 0.0, 0.1], np.float32)
    wp.copy(pos, wp.array(p, dtype=wp.vec3f, device=dev))
    frame = c.step().frame
    assert frame is not None
    L = float(c.course_line.centerline.length.numpy()[e])
    s = float(frame.s.numpy()[e])
    assert min(s, L - s) < 0.2 * L
    assert abs(float(frame.n_up.numpy()[e]) - 0.1) < 0.05
