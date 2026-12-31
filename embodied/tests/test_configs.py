"""Provide test configs functionality."""

from __future__ import annotations


import pathlib

import elements
import ruamel.yaml as yaml

CONFIGS = pathlib.Path(__file__).resolve().parents[2] / "dreamerv3" / "configs.yaml"


def test_run_args_declare_the_resume_regex() -> None:
    """Verify run args declare the resume regex."""
    configs = yaml.YAML(typ="safe").load(CONFIGS.read_text())
    config = elements.Config(configs["defaults"])
    args = elements.Config(**config.run, logdir=config.logdir)
    assert args.from_checkpoint == "", 'Expected args from checkpoint to equal "".'
    assert (
        args.from_checkpoint_regex == ""
    ), "parallel/train pass it to agent.load; empty loads every parameter"


def test_fourier_time_defaults() -> None:
    """Verify the open-loop encoding defaults and scalar compatibility flag."""
    configs = yaml.YAML(typ="safe").load(CONFIGS.read_text())
    config = elements.Config(configs["defaults"])
    assert (
        config.agent.num_frequencies == 10
    ), f"Expected 10 Fourier frequencies by default, got {config.agent.num_frequencies}."
    assert (
        config.agent.min_frequency == 1 / 60
    ), f"Expected minimum frequency of 1/60 Hz, got {config.agent.min_frequency}."
    assert (
        config.agent.max_frequency == 15.0
    ), f"Expected maximum frequency of 15 Hz, got {config.agent.max_frequency}."
    assert not config.agent.open_loop, "Closed loop remains the default."
