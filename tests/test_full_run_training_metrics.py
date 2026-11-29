import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

from scripts.train_full_run import (
    MAX_EPISODE_STEPS,
    _make_floor_eval_callback,
    evaluate,
    get_reward_tag,
)


def test_reward_tag_includes_active_shaping_scale():
    assert get_reward_tag(True) == "reward_shaped_floor_0p02_act_0p1"
    assert get_reward_tag(True, 0.03, 0.5) == "reward_shaped_floor_0p03_act_0p5"
    assert get_reward_tag(False) == "sparse_reward"


class FakeEvalCallback:
    def __init__(
        self,
        _eval_env,
        *,
        log_path,
        eval_freq,
        n_eval_episodes,
    ):
        assert _eval_env is None
        self.log_path = log_path
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.n_calls = 0
        self.num_timesteps = 0
        self.evaluations_timesteps = []
        self.evaluations_results = []
        self.evaluations_length = []
        self.evaluations_successes = []
        self.next_episode_floors = []
        self.next_episode_acts = []

    def _log_success_callback(self, _locals_, _globals_):
        assert _locals_["done"] is True
        assert not _globals_

    def _on_step(self):
        self.evaluations_timesteps.append(self.num_timesteps)
        self.evaluations_results.append([-1.0] * self.n_eval_episodes)
        self.evaluations_length.append([10] * self.n_eval_episodes)
        for floor, act in zip(self.next_episode_floors, self.next_episode_acts):
            self._log_success_callback(
                {"done": True, "info": {"floor": floor, "act": act}},
                {},
            )
        return True


def test_floor_eval_callback_saves_floors_for_each_checkpoint(tmp_path):
    callback = _make_floor_eval_callback(
        FakeEvalCallback,
        eval_env=None,
        log_path=str(tmp_path / "evaluations"),
        eval_freq=1,
        n_eval_episodes=2,
    )

    callback.n_calls = 1
    callback.num_timesteps = 50
    callback.next_episode_floors = [3, 8]
    callback.next_episode_acts = [0, 1]
    assert callback._on_step()

    callback.n_calls = 2
    callback.num_timesteps = 100
    callback.next_episode_floors = [4, 9]
    callback.next_episode_acts = [1, 2]
    assert callback._on_step()

    with np.load(tmp_path / "evaluations.npz") as evaluations:
        np.testing.assert_array_equal(evaluations["timesteps"], [50, 100])
        np.testing.assert_array_equal(
            evaluations["floors_reached"],
            [[3, 8], [4, 9]],
        )
        np.testing.assert_array_equal(
            evaluations["act_indices_reached"],
            [[0, 1], [1, 2]],
        )
        assert bool(evaluations["reward_shaping"])
        assert float(evaluations["floor_progression_reward"]) == 0.02
        assert float(evaluations["act_completion_reward"]) == 0.1


def test_floor_eval_callback_remembers_cards_by_average_floors():
    class MemoryEnv:
        def __init__(self):
            self.memories = []

        def env_method(self, method_name, memory):
            assert method_name == "set_card_memory"
            self.memories.append(memory)

    callback = _make_floor_eval_callback(
        FakeEvalCallback,
        eval_env=None,
        log_path=None,
        eval_freq=100,
        n_eval_episodes=1,
    )
    callback.training_env = MemoryEnv()
    callback.eval_env = MemoryEnv()
    callback.n_calls = 1
    callback.locals = {
        "dones": np.array([True, True]),
        "infos": [
            {
                "floor": 10,
                "final_deck": [{"card_id": "CARD_A"}, {"card_id": "CARD_A"}],
            },
            {
                "floor": 20,
                "final_deck": [{"card_id": "CARD_A"}, {"card_id": "CARD_B"}],
            },
        ],
    }

    assert callback._on_step()

    assert callback.card_memory == {"CARD_A": 15.0, "CARD_B": 20.0}
    assert callback.training_env.memories == [callback.card_memory]
    assert callback.eval_env.memories == [callback.card_memory]


def test_final_evaluation_saves_win_and_act_reach_rates(tmp_path, monkeypatch):
    captured_card_memories = []

    class FakeRunEnv:
        def __init__(self, **kwargs):
            assert kwargs["reward_shaping"] is True
            assert kwargs["floor_progression_reward"] == 0.03
            assert kwargs["act_completion_reward"] == 0.5
            assert kwargs["max_steps"] == MAX_EPISODE_STEPS
            self.card_memory = kwargs["card_memory"]
            captured_card_memories.append(self.card_memory)
            self.episode = -1
            self.act_indices = [1, 2]
            self.rewards = [0.1, 1.1]
            self.successes = [False, True]
            self.unwrapped = self

        def reset(self, seed):
            self.episode += 1
            self.run_state = SimpleNamespace(
                current_act_index=self.act_indices[self.episode],
                total_floor=5 + self.episode,
            )
            return object(), {}

        def action_masks(self):
            return [True]

        def step(self, _action):
            return (
                object(),
                self.rewards[self.episode],
                True,
                False,
                {
                    "is_success": self.successes[self.episode],
                    "final_deck": [
                        {
                            "card_id": f"CARD_{self.episode}",
                            "upgraded": False,
                            "enchantments": {},
                        }
                    ],
                },
            )

    class FakeModel:
        def predict(self, _obs, **_kwargs):
            assert _kwargs["deterministic"] is True
            assert _kwargs["action_masks"] == [True]
            return 0, None

    wrappers = ModuleType("sb3_contrib.common.wrappers")
    wrappers.ActionMasker = lambda env, _mask_fn: env
    sb3 = ModuleType("sb3_contrib")
    sb3.__path__ = []
    sb3_common = ModuleType("sb3_contrib.common")
    sb3_common.__path__ = []
    monkeypatch.setitem(sys.modules, "sb3_contrib", sb3)
    monkeypatch.setitem(sys.modules, "sb3_contrib.common", sb3_common)
    monkeypatch.setitem(sys.modules, "sb3_contrib.common.wrappers", wrappers)

    sts2_env = ModuleType("sts2_env")
    sts2_env.__path__ = []
    gym_env = ModuleType("sts2_env.gym_env")
    gym_env.__path__ = []
    run_env = ModuleType("sts2_env.gym_env.run_env")
    run_env.STS2RunEnv = FakeRunEnv
    monkeypatch.setitem(sys.modules, "sts2_env", sts2_env)
    monkeypatch.setitem(sys.modules, "sts2_env.gym_env", gym_env)
    monkeypatch.setitem(sys.modules, "sts2_env.gym_env.run_env", run_env)

    output_path = tmp_path / "final_evaluation.json"
    card_memory = {"CARD_A": 15.0}
    metrics = evaluate(
        FakeModel(),
        act_count=3,
        n_episodes=2,
        floor_progression_reward=0.03,
        act_completion_reward=0.5,
        output_path=output_path,
        card_memory=card_memory,
    )

    assert captured_card_memories == [card_memory]
    assert metrics["win_rate"] == 0.5
    assert metrics["reward_shaping"] is True
    assert metrics["floor_progression_reward"] == 0.03
    assert metrics["act_completion_reward"] == 0.5
    assert np.isclose(metrics["mean_reward"], 0.6)
    assert metrics["act_2_reach_rate"] == 1.0
    assert metrics["act_3_reach_rate"] == 0.5
    saved_metrics = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_metrics == metrics
    assert saved_metrics["episode_decks"] == [
        {
            "episode": 1,
            "cards": [
                {"card_id": "CARD_0", "upgraded": False, "enchantments": {}}
            ],
        },
        {
            "episode": 2,
            "cards": [
                {"card_id": "CARD_1", "upgraded": False, "enchantments": {}}
            ],
        },
    ]
