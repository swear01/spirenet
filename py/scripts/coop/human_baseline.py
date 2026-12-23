"""Human reference numbers per party size from a Spire Codex run export (https://spire-codex.com/developers).

    python -I py/scripts/coop/human_baseline.py runs-v0.115.0.jsonl.gz --out baseline.json

Standard Ascension 10 runs only. Team-mates often upload the same run, so runs are deduplicated by
(seed, start_time). Only aggregates are written: no player ids, seeds or run hashes. Uploads are voluntary and
cover every skill level, so this describes typical uploaded play, not expert play. Abandoned runs keep their
finished fights and are left out of win rates. ``damage_taken`` and the potions are per map point: fights in
event rooms are skipped, and so are map points with more than one fight.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator

ROOMS = ("monster", "elite", "boss")


def runs(path: Path, stats: Counter[str]) -> Iterator[dict[str, Any]]:
    seen: set[tuple[str, int]] = set()
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            stats["lines"] += 1
            key = (d["seed"], d["start_time"])
            if key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            if d["game_mode"] == "standard" and not d["is_custom_game"] and not d["modifiers"] \
                    and d["ascension"] == 10 and 1 <= len(d["players"]) <= 4:
                stats["kept"] += 1
                yield d


def quantiles(c: Counter[int]) -> dict[str, float]:
    n, out, run = sum(c.values()), {}, 0
    marks = [("p10", .1), ("p50", .5), ("p90", .9)]
    for v in sorted(c):
        run += c[v]
        while marks and run >= marks[0][1] * n:
            out[marks.pop(0)[0]] = v
    return {"n": n, "mean": round(sum(k * m for k, m in c.items()) / n, 2), **out}


def analyse(path: Path, min_encounter: int = 30) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    finished: Counter[int] = Counter()
    won: Counter[int] = Counter()
    turns: dict[Any, Counter[int]] = defaultdict(Counter)
    damage: dict[Any, Counter[int]] = defaultdict(Counter)
    used: dict[Any, Counter[int]] = defaultdict(Counter)  # potions per player and fight
    potion_room: dict[tuple[int, str], Counter[str]] = defaultdict(Counter)
    for d in runs(path, stats):
        p = len(d["players"])
        if not d["was_abandoned"]:
            finished[p] += 1
            won[p] += d["win"]
        points = [m for act in d["map_point_history"] for m in act]
        for i, m in enumerate(points):
            fights = [r for r in m["rooms"] if r["room_type"] in ROOMS and r["turns_taken"] > 0]
            if len(fights) != 1 or len(m["rooms"]) != 1:
                continue
            if i == len(points) - 1 and not d["win"]:
                stats["last_fight_of_unwon_run"] += 1  # lost or interrupted: turns and damage are censored
                continue
            r = fights[0]
            room, enc = r["room_type"], r.get("model_id", "?")
            for key in ((p, room), (p, room, enc)):
                turns[key][r["turns_taken"]] += 1
                for s in m["player_stats"]:
                    damage[key][s["damage_taken"]] += 1
                    used[key][len(s.get("potion_used", ()))] += 1
            for s in m["player_stats"]:
                potion_room[p, room].update(map(str, s.get("potion_used", ())))

    def row(key: Any) -> dict[str, Any]:
        u = used[key]
        n = sum(u.values())
        return {"turns": quantiles(turns[key]), "damage_per_player": quantiles(damage[key]),
                "potions_per_player": round(sum(k * v for k, v in u.items()) / n, 3),
                "players_using_a_potion": round(1 - u[0] / n, 3)}

    return {"counts": dict(stats),
            "win_rate": {p: {"finished": finished[p], "won": won[p], "rate": round(won[p] / finished[p], 4)}
                         for p in sorted(finished)},
            "rooms": {f"{p}p/{room}": row((p, room)) for p in range(1, 5) for room in ROOMS if (p, room) in turns},
            "encounters": {f"{k[0]}p/{k[1]}/{k[2]}": row(k) for k in sorted(k for k in turns if len(k) == 3)
                           if sum(turns[k].values()) >= min_encounter},
            "potions": {f"{p}p/{room}": potion_room[p, room].most_common(25) for p, room in sorted(potion_room)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = analyse(a.export)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("counts", "win_rate")}))
    for k, v in res["rooms"].items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
