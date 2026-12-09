"""Smoke tests: a fixed fast subset of demos must run green.

The full demo sweep takes minutes (some generative demos need ~40 s each, and
the DQN demo alone takes ~13 s), so this runs the chapter under construction
plus the chapter-01 optimisers, excluding the slowest demos. Extend the list
when a demo is fast and load-bearing; keep slow demos out.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

DEMOS = [
    "01-optimization/sgd.py",
    "01-optimization/adam.py",
    "18-reinforcement-learning/mdp.py",
    "18-reinforcement-learning/td_learning.py",
    "18-reinforcement-learning/reinforce.py",
    "18-reinforcement-learning/actor_critic.py",
    "18-reinforcement-learning/ppo.py",
    "18-reinforcement-learning/sac.py",
    "18-reinforcement-learning/bandits.py",
    "18-reinforcement-learning/trpo.py",
    "18-reinforcement-learning/ddpg.py",
    "18-reinforcement-learning/model_based.py",
]


@pytest.mark.parametrize("relative", DEMOS)
def test_demo_passes(relative: str):
    result = subprocess.run(
        [sys.executable, relative],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "demo passed" in result.stdout
