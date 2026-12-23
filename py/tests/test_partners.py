"""Independent teammates and slips (spire.partners): the seat mask, what is recorded, and a PPO update on it."""
from __future__ import annotations

import copy
from collections import Counter
from typing import Any

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeJob, JobList, TorchPolicy, parse_lineup
from spire.learner import Learner, PPOConfig
from spire.model import ModelConfig, SpireNet
from spire.partners import SEAT_SLOT, PartnerConfig, Partners, merge_partner_reports, sample_scores
from spire.proto import parse_frame
from spire.rewards import RewardConfig, RoomIds
from spire.rollout import GAEConfig, RolloutConfig, RolloutStore, Segment, build_batch
from spire.schema import ActionCol, Kind, Verb, ViewMode
from spire.synth import FakeHost, FakeHostConfig, FrameGen, random_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import TrainConfig, check_partners, config_dict
from spire.vocab import Vocab

SMALL = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16)


def _net(vocab: Vocab, seed: int = 0, **kw: Any) -> tuple[Tokenizer, SpireNet]:
    torch.manual_seed(seed)
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, **kw))
    return tok, SpireNet(tok.layout, SMALL).eval()


def _combat_frames(vocab: Vocab, n: int, seats: int = 3) -> list[Any]:
    gen, out = FrameGen(vocab), []
    for seed in range(500):
        f = parse_frame(random_frame(gen, np.random.default_rng(seed), Kind.COMBAT, n_seats=seats, view=ViewMode.TEAM))
        if len(np.unique(f.actions[:, ActionCol.SEAT])) > 1:
            out.append(f)
            if len(out) == n:
                return out
    raise AssertionError("not enough multi-seat fights")


@pytest.mark.parametrize("rules_mode", ["mask", "free"])
def test_model_masks_exactly_the_barred_seats(vocab: Vocab, rules_mode: str) -> None:
    tok, net = _net(vocab)
    net.rules_mode = rules_mode
    frames = _combat_frames(vocab, 6)
    enc = tok.encode_batch(frames, sort=False)
    samples = enc.samples()
    with torch.inference_mode():
        free = net(tok.collate(samples))["logits"]
        for s in samples:
            s.history[SEAT_SLOT] = -0b101  # seats 0 and 2 may not act
        held = net(tok.collate(samples))["logits"]
    for i, f in enumerate(frames):
        seat = f.actions[:, ActionCol.SEAT]
        got = torch.isfinite(held[i, :f.n_actions]).numpy()
        np.testing.assert_array_equal(got, torch.isfinite(free[i, :f.n_actions]).numpy() & (seat == 1))
        assert torch.equal(held[i, :f.n_actions][got], free[i, :f.n_actions][got])  # the scores do not move


def test_restrict_draws_one_moving_seat(vocab: Vocab) -> None:
    p = Partners(PartnerConfig(p_mix=1.0), 0)
    seen: Counter[int] = Counter()
    for f in _combat_frames(vocab, 20):
        acts = f.actions
        for _ in range(10):
            hist = np.zeros(32, np.int16)
            assert p.restrict(("", "noisy", "random"), f, (), hist) in ("", "noisy", "random")
            allowed = [s for s in range(3) if not (-int(hist[SEAT_SLOT]) >> s) & 1]
            assert len(allowed) == 1
            mine = acts[acts[:, ActionCol.SEAT] == allowed[0], ActionCol.VERB]
            assert len(mine) and (mine != Verb.UNDO_END_TURN).any()
            seen[allowed[0]] += 1
    assert len(seen) == 3
    full = np.ones(32, np.int16)  # a sixth ban already sits in the slot
    assert p.restrict(("", "noisy", "random"), f, (), full) is None and p.counts["slot_conflicts"] == 1


def test_begin_gives_the_learner_one_seat() -> None:
    p = Partners(PartnerConfig(p_mix=1.0, partners=(("noisy", 1.0), ("random", 1.0), ("off.pt", 0.0))), 3)
    lineups = [p.begin(3) for _ in range(300)]
    assert all(x.count("") == 1 for x in lineups) and {x.index("") for x in lineups} == {0, 1, 2}
    assert {n for x in lineups for n in x} == {"", "noisy", "random"}
    assert p.begin(1) == () and Partners(PartnerConfig(slip_prob=0.1), 0).begin(3) == ()
    with pytest.raises(ValueError, match="without a loaded policy"):
        Partners(PartnerConfig(p_mix=0.5, partners=(("old.pt", 1.0),)), 0)


@pytest.mark.parametrize("bad", [dict(p_mix=1.5), dict(slip_prob=1.0), dict(noisy_temperature=0.0),
                                 dict(partners=(("noisy", 1.0), ("noisy", 1.0))),
                                 dict(p_mix=0.5, partners=(("noisy", 0.0),))])
def test_config_rejects(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PartnerConfig(**bad)


def test_sample_scores() -> None:
    rng, z = np.random.default_rng(0), np.asarray([-np.inf, 0.0, 2.0, -np.inf])
    cold = np.mean([sample_scores(z, 1.0, rng) == 2 for _ in range(4000)])
    flat = np.mean([sample_scores(z, np.inf, rng) == 2 for _ in range(4000)])
    assert cold == pytest.approx(np.exp(2) / (1 + np.exp(2)), abs=0.03) and flat == pytest.approx(0.5, abs=0.04)


def _collect(vocab: Vocab, tok: Tokenizer, net: SpireNet, cfg: PartnerConfig | None, *, partner: Any = None,
             lineup: str = "DEFECT+IRONCLAD+SILENT", games: int = 6) -> tuple[list[Segment], dict[str, int], list[Any]]:
    policy = TorchPolicy(net, tok, use_graphs=False, seed=5)
    segments: list[Segment] = []
    reports: list[dict[str, Any]] = []
    steps: list[Any] = []
    store = RolloutStore(segments.append, RoomIds.from_vocab(vocab), rewards=RewardConfig(gamma=1.0),
                         config=RolloutConfig(segment_len=16))
    jobs = [EpisodeJob(parse_lineup(lineup, vocab), lineup, seed=f"{17 + k:012d}") for k in range(games)]
    host = FakeHost(vocab, config=FakeHostConfig(mean_decisions=32, min_decisions=32, max_decisions=32, length_sigma=0,
                                                 abort_prob=0, hashes=False))
    kw: dict[str, Any] = {} if cfg is None else dict(partners=cfg, partner_seed=1, partner_policies=partner)
    try:
        actor = Actor([host], policy, tok, JobList(jobs), ActorConfig(max_batch=2, report_interval=0.05), store=store,
                      on_report=reports.append, on_decision=lambda e, f, a: steps.append((f, a)), **kw)
        actor.run(max_seconds=60)
    finally:
        policy.close()
        host.close()
    return segments, merge_partner_reports(reports), steps


def _update(net: SpireNet, tok: Tokenizer, segments: list[Segment]) -> tuple[Any, dict[str, Any]]:
    net = copy.deepcopy(net)
    ppo = PPOConfig(epochs=1, minibatch=256, micro_batch=16, micro_tokens=4096, bf16=False,
                    gae=GAEConfig(gamma=1.0, macro_micro=True, stitch_segments=True))
    learner = Learner(net, tok, ppo, device="cpu", fast=False, size_fn=lambda s: tok.config.bucket(s.n_tokens))
    return net, learner.update(segments)


def test_mixed_team_records_partner_steps_as_untrained(vocab: Vocab) -> None:
    tok, net = _net(vocab)
    segments, counts, steps = _collect(vocab, tok, net, PartnerConfig(
        p_mix=1.0, partners=(("noisy", 1.0), ("random", 1.0)), slip_prob=0.3))
    rb = build_batch(segments, GAEConfig(gamma=1.0, macro_micro=True, stitch_segments=True), 0)
    assert len(rb.actions) == len(steps) == 6 * 32
    assert counts["mixed_episodes"] == 6 and counts["plain_episodes"] == 0
    assert counts["learner_steps"] + counts["partner_steps"] + counts["slips"] == len(steps)
    assert min(counts["learner_steps"], counts["partner_steps"], counts["slips"]) > 0
    assert (rb.n_legal == 1).sum() >= counts["partner_steps"] + counts["slips"]
    assert (rb.n_legal > 1).sum() > 0
    # every recorded action is legal under the mask stored with it, with the behaviour policy's log-prob
    with torch.inference_mode():
        for s, a, lp in zip(rb.samples, rb.actions, rb.logp):
            z = net(tok.collate([s]))["logits"][0]
            assert torch.isfinite(z[a]) and torch.log_softmax(z, 0)[a].item() == pytest.approx(lp, abs=1e-3)
    _, metrics = _update(net, tok, segments)
    assert metrics["nonfinite_skipped"] == metrics["illegal_chosen"] == 0


def test_partner_steps_give_no_policy_gradient(vocab: Vocab) -> None:
    """With every step a teammate's or a slip, only the value and auxiliary losses are left: the policy head stays."""
    tok, net = _net(vocab)
    segments, _, _ = _collect(vocab, tok, net, PartnerConfig(p_mix=1.0))
    for s in segments:
        s.n_legal[:] = 1
    after, _ = _update(net, tok, segments)
    old, new = dict(net.named_parameters()), dict(after.named_parameters())
    assert all(torch.equal(old[k], new[k]) for k in old if k.startswith("act_score"))
    assert any(not torch.equal(old[k], new[k]) for k in old if k.startswith("value_head"))


def test_checkpoint_partner_plays_its_seats(vocab: Vocab) -> None:
    tok, net = _net(vocab)
    _, other = _net(vocab, seed=9)
    old = TorchPolicy(other, tok, use_graphs=False, seed=2)
    rows = 0
    finish = old.finish

    def counted(h: Any) -> Any:
        nonlocal rows
        out = finish(h)
        rows += len(out.actions)
        return out

    old.finish = counted  # type: ignore[method-assign]
    _, counts, _ = _collect(vocab, tok, net, PartnerConfig(p_mix=1.0, partners=(("old.pt", 1.0),)),
                            partner={"old.pt": old})
    assert rows == counts["partner_steps"] > 0


def test_slips_alone_work_in_single_player(vocab: Vocab) -> None:
    tok, net = _net(vocab)
    segments, counts, _ = _collect(vocab, tok, net, PartnerConfig(slip_prob=0.5), lineup="DEFECT")
    assert counts["slips"] > 0 and counts["partner_steps"] == 0 and counts["plain_episodes"] == 6
    assert all((s.history[SEAT_SLOT] == 0) for seg in segments for s in seg.samples)


def test_off_is_identical(vocab: Vocab) -> None:
    tok, net = _net(vocab)
    a, _, sa = _collect(vocab, tok, net, None)
    b, counts, sb = _collect(vocab, tok, net, PartnerConfig())
    assert [x for _, x in sa] == [x for _, x in sb] and not any(counts.values())
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x.logp, y.logp)
        np.testing.assert_array_equal(x.n_legal, y.n_legal)
    assert "partners" not in config_dict(TrainConfig(run_name="t"))
    assert config_dict(TrainConfig(run_name="t", partners=PartnerConfig(p_mix=0.5)))["partners"]["p_mix"] == 0.5


def test_a_bad_checkpoint_is_refused_at_start_up(tmp_path: Any) -> None:
    path = tmp_path / "weights.pt"
    cfg = TrainConfig(run_name="t", tokenizer=TokenizerConfig(cycle_ban=True),
                      partners=PartnerConfig(p_mix=0.5, partners=((str(path), 1.0),)))
    with pytest.raises(AssertionError, match="no checkpoint"):
        check_partners(cfg)
    torch.save({"model": {}}, path)
    with pytest.raises(AssertionError, match="not a training checkpoint"):
        check_partners(cfg)
    torch.save({"extra": {"tokenizer": {"cycle_ban": False}}}, path)
    with pytest.raises(AssertionError, match="tokenizer"):
        check_partners(cfg)
