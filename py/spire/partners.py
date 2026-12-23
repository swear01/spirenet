"""Independent teammates and slips for training (default OFF = bit-identical no-op).

The host's TEAM view hands every seat's actions to one policy, so plain self-play trains one mind that moves all
seats. Two behaviour changes make training closer to a table of separate, imperfect players:

* **partners** - with probability ``p_mix`` a multi-seat episode gives the learner ONE random seat; every other seat
  is played by its own draw from ``partners``: ``"random"`` (uniform over legal actions), ``"noisy"`` (the current
  network at ``noisy_temperature``) or the path of a training checkpoint (an older model, or one fitted to human play).
  At each decision one seat with a legal action is drawn uniformly and only it may act, so the learner does not
  choose when a teammate moves.
* **slips** - on a combat decision the learner's own choice is replaced, with probability ``slip_prob``, by a sample
  from its scores at ``slip_temperature``. Lines that only work when executed perfectly lose value; safe orders and
  early potions gain it.

Steps the learner did not choose are recorded with ONE legal action: the PPO, entropy and KL terms skip them
(``n_legal > 1`` is the learner's policy mask) while returns and the value losses still see them.

The seat restriction travels inside the sample: the LAST cycle-ban slot of ``history`` holds ``-(bitmask of the
seats that may not act)``. Banned rows are stored as positive numbers from the first slot on, and only the FIRST slot
has another negative meaning, so :class:`spire.model.SpireNet` applies the same mask when acting and when learning.

Limits: the learner still SEES its teammates' hands (TEAM view) although the unmodified game shows only their
number of cards, and the value head is not told which seat is the learner's.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .proto import Frame
from .schema import ActionCol, Verb
from .tokenize import CYCLE_BAN_SLOTS

BUILTIN = ("random", "noisy")
SEAT_SLOT = -1  # history column of the seat mask: the last cycle-ban slot
_KEYS = ("mixed_episodes", "mixed_wins", "mixed_losses", "plain_episodes", "plain_wins", "plain_losses",
         "learner_steps", "partner_steps", "slips", "slot_conflicts")


@dataclass(frozen=True)
class PartnerConfig:
    p_mix: float = 0.0  # share of multi-seat episodes with independent teammates
    partners: tuple[tuple[str, float], ...] = (("noisy", 1.0),)  # (kind or checkpoint path, weight), drawn per seat
    noisy_temperature: float = 3.0
    slip_prob: float = 0.0  # per combat decision of the learner
    slip_temperature: float = 3.0
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("p_mix", "slip_prob"):
            v = getattr(self, name)
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"partners.{name} {v!r}: must be in [0, 1]")
        if self.slip_prob == 1.0:
            raise ValueError("partners.slip_prob 1.0 leaves the learner no combat decision")
        for name in ("noisy_temperature", "slip_temperature"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"partners.{name} {v!r}: must be finite and > 0")
        names = [n for n, _ in self.partners]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError("partners.partners: empty or duplicate names")
        if not all(math.isfinite(w) and w >= 0.0 for _, w in self.partners):
            raise ValueError("partners.partners: weights must be finite and >= 0")
        if self.p_mix > 0.0 and not sum(w for _, w in self.partners) > 0.0:
            raise ValueError("partners.p_mix > 0 needs a partner with positive weight")

    @property
    def on(self) -> bool:
        return self.p_mix > 0.0 or self.slip_prob > 0.0

    @property
    def checkpoints(self) -> tuple[str, ...]:
        """The partners that need a network of their own."""
        return tuple(n for n, w in self.partners if w > 0.0 and n not in BUILTIN) if self.p_mix > 0.0 else ()


def sample_scores(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """One draw from softmax(logits / temperature) over the finite entries (``inf``: uniform)."""
    rows = np.flatnonzero(np.isfinite(logits))
    assert len(rows), "no legal action"
    z = logits[rows].astype(np.float64) / temperature
    p = np.exp(z - z.max())
    return int(rng.choice(rows, p=p / p.sum()))


class Partners:
    """Per-actor state: who plays which seat, whose turn it is, and the counts of the report."""

    def __init__(self, cfg: PartnerConfig, seed: int | Sequence[int], policies: Mapping[str, Any] | None = None) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.policies = dict(policies or {})
        if missing := set(cfg.checkpoints) - set(self.policies):
            raise ValueError(f"partners without a loaded policy: {sorted(missing)}")
        self.names = [n for n, w in cfg.partners if w > 0.0]
        w = np.asarray([w for _, w in cfg.partners if w > 0.0], np.float64)
        self._p = w / w.sum() if len(w) else w
        self.counts: Counter[str] = Counter()

    def begin(self, n_seats: int) -> tuple[str, ...]:
        """The player of every seat ("" = the learner) of a new episode; () = the learner plays all of them."""
        if n_seats < 2 or self.cfg.p_mix == 0.0 or self.rng.random() >= self.cfg.p_mix:
            return ()
        me = int(self.rng.integers(n_seats))
        return tuple("" if s == me else self.names[int(self.rng.choice(len(self.names), p=self._p))]
                     for s in range(n_seats))

    def end(self, seats: tuple[str, ...], result: str) -> None:
        kind = "mixed" if seats else "plain"
        self.counts[f"{kind}_episodes"] += 1
        if result in ("win", "loss"):
            self.counts[f"{kind}_{'wins' if result == 'win' else 'losses'}"] += 1

    def restrict(self, seats: tuple[str, ...], frame: Frame, bans: Sequence[int], history: np.ndarray) -> str | None:
        """Draw the seat that acts at ``frame``, write the mask into ``history`` and return its player ("" = the
        learner). None: the slot is taken by a sixth ban, so the step cannot be restricted (and must not train)."""
        acts = frame.actions
        seat = acts[:, ActionCol.SEAT].astype(np.int64)
        ok = np.ones(len(acts), bool)
        if len(bans):
            ok[np.asarray(bans, np.int64)] = False
        # a seat that already ended its turn only offers to take it back: it is not waiting to move
        moving = np.unique(seat[ok & (acts[:, ActionCol.VERB] != Verb.UNDO_END_TURN)])
        if not len(moving):
            moving = np.unique(seat[ok])
        assert len(moving) and moving[0] >= 0 and moving[-1] < len(seats), "an action without a seat"
        s = int(moving[self.rng.integers(len(moving))])
        if len(np.unique(seat)) > 1:
            if history[SEAT_SLOT] != 0:
                self.counts["slot_conflicts"] += 1
                return None
            history[SEAT_SLOT] = -(((1 << len(seats)) - 1) & ~(1 << s))
        return seats[s]

    def choose(self, player: str, logits: np.ndarray) -> int:
        """The action of a built-in partner from the learner's scores of the frame."""
        return sample_scores(logits, math.inf if player == "random" else self.cfg.noisy_temperature, self.rng)

    def slips(self) -> bool:
        return self.cfg.slip_prob > 0.0 and self.rng.random() < self.cfg.slip_prob

    def slip(self, logits: np.ndarray) -> int:
        return sample_scores(logits, self.cfg.slip_temperature, self.rng)

    def take(self) -> dict[str, int]:
        out = {k: self.counts[k] for k in _KEYS}
        self.counts.clear()
        return out


def merge_partner_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """The interval's counts over all actor reports."""
    return {k: sum(int(r["partners"][k]) for r in reports if r.get("partners")) for k in _KEYS}


assert CYCLE_BAN_SLOTS > 1, "the seat mask needs a slot apart from the removal rule's"
