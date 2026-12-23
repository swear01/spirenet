"""RewardConfig.turn_price: the cost of combat rounds, off by default."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ppo_stubs import obs_frame, room_ids, terminal_frame
from spire.rewards import RewardConfig, RoomIds, episode_targets, frame_facts
from spire.rollout import reward_groups
from spire.schema import Kind, Result
from spire.train import TrainConfig, build, config_dict
from spire.vocab import Vocab

PRICE = 0.002


def fight(floor: int, room: int, rounds: list[int], hp: int = 80, seats: int = 1) -> list:
    return [obs_frame(Kind.COMBAT, floor, room, True, [hp] * seats, round=r) for r in rounds]


def targets(vocab: Vocab, frames: list, price: float = PRICE):
    return episode_targets([frame_facts(f) for f in frames], RoomIds.from_vocab(vocab),
                           RewardConfig(gamma=1.0, turn_price=price))


@pytest.fixture
def run(vocab: Vocab) -> list:
    R = room_ids(vocab)
    return [*fight(1, R["Monster"], [1, 1, 2, 2, 3]),  # two rounds after the first
            obs_frame(Kind.REWARD, 1, R["Monster"], False, [80]),
            *fight(2, R["Elite"], [1, 2]),  # one; the round number restarts
            obs_frame(Kind.MAP, 2, R["Map"], False, [80], elites=1),
            terminal_frame(Result.WIN, 3, R["Boss"], [0], elites=1, bosses=1)]


def test_price_falls_on_the_transition_that_starts_the_round(vocab: Vocab, run: list) -> None:
    turn = targets(vocab, run).components["turn"]
    np.testing.assert_allclose(turn, [0, -PRICE, 0, -PRICE, 0, 0, -PRICE, 0, 0], atol=1e-9)


def test_only_the_turn_component_differs_from_the_default(vocab: Vocab, run: list) -> None:
    base, priced = targets(vocab, run, 0.0), targets(vocab, run)
    assert not base.components["turn"].any()
    for k in base.components.keys() - {"turn"}:
        np.testing.assert_array_equal(base.components[k], priced.components[k])
    np.testing.assert_allclose(priced.rewards - base.rewards, priced.components["turn"], atol=1e-7)


def test_adjacent_fights_do_not_share_rounds(vocab: Vocab) -> None:
    R = room_ids(vocab)
    frames = [*fight(1, R["Monster"], [1]), *fight(2, R["Monster"], [4])]
    assert not targets(vocab, frames).components["turn"].any()


def test_price_is_per_team_round(vocab: Vocab) -> None:
    R = room_ids(vocab)
    sums = [targets(vocab, fight(1, R["Monster"], [1, 2, 3], seats=n)).components["turn"].sum() for n in (1, 3)]
    assert sums[0] == sums[1] == pytest.approx(-2 * PRICE)


def test_critic_groups_still_sum_to_the_reward(vocab: Vocab, run: list) -> None:
    t = targets(vocab, run)
    np.testing.assert_allclose(reward_groups(t).sum(1), t.rewards, atol=1e-6)


@pytest.mark.parametrize("bad", [-0.001, float("nan"), float("inf")])
def test_invalid_price_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="turn_price"):
        RewardConfig(turn_price=bad)


def test_config_records_only_a_set_price() -> None:
    cfg = TrainConfig(run_name="t")
    assert "turn_price" not in config_dict(cfg)["rewards"]
    d = config_dict(replace(cfg, rewards=RewardConfig(turn_price=PRICE)))
    assert d["rewards"]["turn_price"] == PRICE
    assert build(TrainConfig, d).rewards.turn_price == PRICE
