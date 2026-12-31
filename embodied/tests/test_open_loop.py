"""Open-loop timing, replay, and FP32 policy regression tests."""

from pathlib import Path
from types import SimpleNamespace

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import pytest
import ruamel.yaml as yaml

from dreamerv3.agent import Agent, imagination_times
from dreamerv3.main import wrap_env
from embodied.core import wrappers
from embodied.core.replay import Replay
from embodied.envs.dummy import Dummy
from embodied.jax import nets


def _config(open_loop):
    path = Path(__file__).resolve().parents[2] / "dreamerv3" / "configs.yaml"
    configs = yaml.YAML(typ="safe").load(path.read_text())
    return (
        elements.Config(configs["defaults"])
        .update(configs["debug"])
        .update({"agent.open_loop": open_loop, "agent.imag_length": 3})
    )


def test_episode_clock_and_replay(monkeypatch):
    """Store independent per-environment elapsed seconds only when enabled."""
    ticks = iter([1000.0, 1001.0, 1002.0, 1004.0, 1010.0, 1011.0])
    monkeypatch.setattr(
        wrappers, "time", SimpleNamespace(monotonic=lambda: next(ticks))
    )
    envs = [wrap_env(Dummy("disc", length=2), _config(True)) for _ in range(2)]
    replay = Replay(length=3, capacity=20)

    def step(env, reset=False):
        action = {k: v.sample() for k, v in env.act_space.items()}
        action["reset"] = reset
        return env.step(action)

    for worker, reset in [(0, True), (1, True), (0, False), (1, False), (0, False)]:
        obs = step(envs[worker], reset=reset)
        replay.add(obs, worker)
        if worker == 1 and not reset:
            assert obs["elapsed_time"] == 3, "Each environment owns its epoch."
    np.testing.assert_array_equal(replay.sample(1)["elapsed_time"], [[0, 2, 10]])
    obs = step(envs[0], reset=True)
    assert obs["is_first"] and obs["elapsed_time"] == 0, "Reset must restart the clock."
    assert (
        "elapsed_time" not in wrap_env(Dummy("disc"), _config(False)).obs_space
    ), "Closed-loop schema must be unchanged."


def test_existing_elapsed_time(monkeypatch):
    """Preserve the environment's clock and observation space."""
    space = elements.Space(np.float32, (), 0, 100)
    obs = {"elapsed_time": np.float32(7), "is_first": True}
    env = SimpleNamespace(obs_space={"elapsed_time": space}, step=lambda _: obs)

    def unexpected_clock():
        pytest.fail("The environment already provides elapsed time.")

    monkeypatch.setattr(wrappers, "time", SimpleNamespace(monotonic=unexpected_clock))
    wrapped = wrappers.EpisodeTime(env)
    assert wrapped.obs_space["elapsed_time"] is space, "Preserve the declared space."
    assert wrapped.step({}) is obs, "Preserve the original observation."


@pytest.mark.parametrize(
    "elapsed,first,last,expected",
    [
        (
            [0, 1, 3, 6],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [[0, 1, 3, 6, 7], [1, 3, 6, 8, 11], [3, 6, 9, 12, 15], [6, 9, 12, 15, 18]],
        ),
        (
            [1, 2, 0, 4],
            [1, 0, 1, 0],
            [0, 1, 0, 0],
            [[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [0, 4, 8, 12, 16], [4, 8, 12, 16, 20]],
        ),
        ([2], [1], [1], [[2, 2, 2, 2, 2]]),
        (
            [0, 0, 2],
            [1, 0, 0],
            [0, 0, 0],
            [[0, 2, 4, 6, 8], [0, 2, 4, 6, 8], [2, 4, 6, 8, 10]],
        ),
    ],
)
def test_imagination_times(elapsed, first, last, expected):
    """Use valid replay deltas, cycle partial prefixes, and handle empty input."""
    obs = dict(
        elapsed_time=jnp.array([elapsed], jnp.float32),
        is_first=jnp.array([first], bool),
        is_last=jnp.array([last], bool),
    )
    for starts in [len(elapsed), 1]:
        result = jax.jit(lambda x: imagination_times(x, starts, 4))(obs)
        np.testing.assert_array_equal(result, expected[-starts:])
        assert result.dtype == jnp.float32, result.dtype


@pytest.mark.parametrize("num_frequencies", [0, 1, 10])
@pytest.mark.parametrize("shape", [(3,), (2, 3)])
def test_encode_time(num_frequencies, shape):
    """Check FP32 features, logarithmic spacing, ordering, and scalar fallback."""
    elapsed = np.linspace(0, 0.25, num=np.prod(shape), dtype=np.float32).reshape(shape)
    lo, hi = 1 / 60, 15.0
    model = object.__new__(Agent)
    model.config = (
        _config(True).update({"agent.num_frequencies": num_frequencies}).agent
    )
    result = jax.jit(model._encode_time)(elapsed)
    assert (
        result.dtype == jnp.float32
    ), f"Expected FP32 time features, got {result.dtype}."
    if num_frequencies == 0:
        np.testing.assert_array_equal(
            result,
            elapsed[..., None],
            err_msg="Zero frequencies must preserve scalar elapsed time.",
        )
    else:
        frequencies = np.geomspace(lo, hi, num_frequencies)
        phase = 2 * np.pi * elapsed[..., None] * frequencies
        expected = np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)
        np.testing.assert_allclose(
            result,
            expected,
            atol=5e-6,
            rtol=1e-5,
            err_msg="Expected logarithmically spaced sine features followed by cosine features.",
        )


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"num_frequencies": -1}, "num_frequencies"),
        ({"num_frequencies": 1.5}, "num_frequencies"),
        ({"num_frequencies": True}, "num_frequencies"),
        ({"min_frequency": 0}, "Frequency bounds"),
        ({"min_frequency": -1}, "Frequency bounds"),
        ({"min_frequency": 16}, "Frequency bounds"),
        ({"min_frequency": float("nan")}, "Frequency bounds"),
        ({"max_frequency": float("inf")}, "Frequency bounds"),
    ],
)
def test_invalid_time_config(overrides, match):
    """Reject invalid open-loop frequency settings before building the model."""
    config = SimpleNamespace(**{**dict(_config(True).agent), **overrides})
    with pytest.raises(ValueError, match=match):
        object.__new__(Agent).__init__({}, {}, config)


@pytest.mark.parametrize(
    "open_loop,num_frequencies", [(False, 10), (True, 0), (True, 10)]
)
def test_policy_and_training(open_loop, num_frequencies):
    """Exercise real posterior, actor, replay context, and learner losses."""
    cfg = _config(open_loop).update({"agent.num_frequencies": num_frequencies})
    env = wrap_env(Dummy("disc", size=(64, 64)), cfg)
    obs_space = {k: v for k, v in env.obs_space.items() if k != "image"}
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    model = object.__new__(Agent)
    model.__init__(obs_space, act_space, elements.Config(**cfg.agent, replay_context=1))
    B, T = 2, 5
    spaces = {**obs_space, **act_space, **model.ext_space}
    data = {k: jnp.zeros((B, T, *v.shape), v.dtype) for k, v in spaces.items()}
    data["is_first"] = data["is_first"].at[:, 0].set(True)
    if open_loop:
        data["elapsed_time"] = jnp.broadcast_to(
            jnp.arange(T, dtype=jnp.float32), (B, T)
        )
    state, carry = nj.pure(model.init_train)({}, B, seed=0, create=True)
    train = nj.pure(model.train)
    initialize = jax.jit(lambda s, c, d: train(s, c, d, seed=1, create=True))
    state, (carry, _, metrics) = initialize(state, carry, data)
    for key in ("loss/policy", "loss/value", "loss/repval"):
        assert np.isfinite(metrics[key]), key
    policy_kernel = state["pol/mlp/linear0/kernel"]
    rssm = cfg.agent.dyn.rssm
    latent_size = rssm.deter + rssm.stoch * rssm.classes
    expected_input_size = max(1, 2 * num_frequencies) if open_loop else latent_size
    assert (
        policy_kernel.shape[0] == expected_input_size
    ), f"Expected actor input size {expected_input_size}, got {policy_kernel.shape[0]}."
    assert (
        state["val/mlp/linear0/kernel"].shape[0] == latent_size
    ), "Critic must remain latent-conditioned."
    assert ("loss/elapsed_time" in metrics) == open_loop, "Time is an observation."
    if open_loop:
        assert np.isfinite(metrics["loss/elapsed_time"]), "Time loss must be finite."
    assert model.pol.fp32 == open_loop, "Only the open-loop actor uses FP32."
    assert not model.val.fp32, "Critic precision must remain unchanged."
    _, (_, report) = jax.jit(lambda s, c, d: nj.pure(model.report)(s, c, d, seed=3))(
        state, carry, data
    )
    assert all(
        np.isfinite(value).all() for value in jax.tree.leaves(report)
    ), "Report must remain finite."
    _, policy_carry = nj.pure(model.init_policy)(state, B, seed=0)
    obs = {k: data[k][:, 1] for k in obs_space}
    policy = nj.pure(model.policy)
    _, (_, actions, _) = policy(state, policy_carry, obs, seed=2)
    if open_loop:
        altered = {**obs, "vector": jnp.ones_like(obs["vector"])}
        _, (_, other, _) = policy(state, policy_carry, altered, seed=2)
        for key in actions:
            np.testing.assert_array_equal(actions[key], other[key])


def test_fp32_actor_layers():
    """Keep FP32 activations and gradients through the original MLP layers."""
    model = nets.MLP(layers=2, units=8, fp32=True, name="mlp")
    inputs = jnp.array([[1.0], [1.001]], jnp.float32)
    params, outputs = nj.pure(model)({}, inputs, seed=0, create=True)
    assert outputs.dtype == jnp.float32, outputs.dtype

    def loss(x):
        return nj.pure(model)(params, x, seed=0)[1].sum()

    assert jax.grad(loss)(inputs).dtype == jnp.float32, "Actor gradients must be FP32."
