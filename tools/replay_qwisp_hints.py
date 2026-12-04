"""Replay last-position K8 hints against a bounded, per-layer LRU expert cache."""
import argparse
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path


def replay(rows, capacity, policy, transitions):
    cache = OrderedDict()
    previous = ()
    counts = Counter()
    for row in rows:
        predicted = ()
        if policy == "previous":
            predicted = previous
        elif policy == "transition":
            votes = Counter()
            for expert in previous:
                votes.update(transitions[expert])
            predicted = sorted(votes, key=lambda e: (-votes[e], e))[:8]
        for expert in predicted:
            if expert not in cache:
                counts["prefetch_loads"] += 1
                cache[expert] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
        counts["route_overlap"] += len(set(previous).intersection(row))
        for expert in row:
            counts["requests"] += 1
            if expert in cache:
                cache.move_to_end(expert)
            else:
                counts["demand_loads"] += 1
                cache[expert] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
        previous = row
    return counts


def evaluate(path):
    raw = path.read_bytes()
    trace = json.loads(raw)
    routes = trace["reference"]
    positions = sorted({int(key.split(":")[1]) for key in routes})
    if positions != list(range(positions[0], positions[-1]+1)) or len(routes) != 40*len(positions):
        raise ValueError("expected consecutive positions across 40 complete layers")
    scores = {}
    for layer in range(40):
        rows = []
        for pos in positions:
            record = routes[f"{layer}:{pos}"]
            row = record["experts"]
            if record["position"] != pos or len(row) != 8 or len(set(row)) != 8 or any(type(e) != int or not 0 <= e < 256 for e in row):
                raise ValueError("invalid K8 route")
            rows.append(row)
        split = len(rows) // 2
        transitions = [Counter() for _ in range(256)]
        for past, future in zip(rows[:split-1], rows[1:split]):
            for expert in past:
                transitions[expert].update(future)
        for capacity in (8, 16, 32, 64):
            for policy in ("baseline", "previous", "transition"):
                scores.setdefault(f"{capacity}/{policy}", Counter()).update(replay(rows[split:], capacity, policy, transitions))
    return dict(fixture=path.parent.name, sha256=hashlib.sha256(raw).hexdigest(),
                training_positions=len(positions)//2, held_out_positions=len(positions)-len(positions)//2, layers=40, scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([evaluate(path) for path in args.trace], indent=2))
