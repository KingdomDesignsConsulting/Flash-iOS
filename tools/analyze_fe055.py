#!/usr/bin/env python3
"""Analyze private FE055 stderr traces without loading models or GPU state.

Logical packed-weight bytes are not measured DRAM/SSD traffic. Serial window
unions estimate reuse opportunities, not realizable speedups. Windows never
cross missing positions, execution kinds, layers or user-declared phases.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

WIDTHS = (1, 2, 4, 8, 128)
EVENT_LIMIT = 100000
PHASE_FIELDS = ("grouped_wall_ms", "grouping_wall_ms", "stage_wall_ms",
                "expert_encode_wait_wall_ms", "cache_insert_wall_ms",
                "shared_inclusive_wall_ms", "combine_wall_ms")


class TraceError(ValueError):
    pass


def need(condition, detail):
    if not condition:
        raise TraceError(detail)


def parse_trace(path):
    header = footer = None
    routes = {}
    groups = {}
    phases = {}
    manifest = {}
    events = 0
    with Path(path).open("r", encoding="utf-8", errors="replace") as stream:
        for lineno, line in enumerate(stream, 1):
            need(line.startswith("FE055 ") and line.endswith("\n"),
                 f"line {lineno}: invalid or incomplete private trace record")
            try:
                fields = line.split()
                kind = fields[1]
                if kind == "BEGIN":
                    need(header is None and footer is None and len(fields) == 6,
                         "duplicate or malformed BEGIN")
                    version, layers, experts, k = map(int, fields[2:])
                    need((version, layers, experts, k) == (1, 40, 256, 8),
                         "unexpected trace version or model geometry")
                    header = (layers, experts, k)
                    continue
                need(header is not None and footer is None, "event outside trace")
                layers, experts, k = header
                if kind == "END":
                    need(len(fields) == 5, "malformed END")
                    footer = tuple(map(int, fields[2:]))
                    continue
                events += 1
                need(events <= EVENT_LIMIT, "event budget exceeded")
                if kind == "ROUTE":
                    mode = fields[2]
                    layer, pos, count = map(int, fields[3:6])
                    need(mode in ("serial", "grouped") and 0 <= layer < layers
                         and 0 <= pos < 32768 and count == k and len(fields) == 6+k,
                         "invalid route geometry")
                    key = (layer, pos)
                    need(key not in routes, "duplicate route position; use single-run CLI traces")
                    row = {}
                    for item in fields[6:]:
                        expert, bits, size = map(int, item.split(":"))
                        need(0 <= expert < experts and expert not in row
                             and bits in (2, 4) and 0 < size <= 128*1024*1024,
                             "invalid expert")
                        identity = (layer, expert)
                        prior = manifest.setdefault(identity, (bits, size))
                        need(prior == (bits, size), "expert identity changed")
                        row[expert] = (bits, size)
                    routes[key] = (mode, row)
                elif kind == "GROUP":
                    need(len(fields) >= 11, "malformed GROUP")
                    layer, base, rows, unique, hits, mapped, read, mb, rb = map(int, fields[2:11])
                    need(0 <= layer < layers and 0 <= base < 32768 and rows == 128
                         and base+rows <= 32768 and 0 < unique <= experts
                         and min(hits, mapped, read, mb, rb) >= 0
                         and unique == hits+mapped+read, "invalid group geometry")
                    need(len(fields) == 11+unique, "missing group source identities")
                    sources = {}
                    for item in fields[11:]:
                        es, source = item.split(":")
                        e = int(es)
                        need(0 <= e < experts and e not in sources and source in ("h","m","r"),
                             "invalid group source")
                        sources[e] = source
                    need(Counter(sources.values()) == Counter({k:v for k,v in
                         (("h",hits),("m",mapped),("r",read)) if v}),
                         "group source counts mismatch")
                    key = (layer, base)
                    need(key not in groups, "duplicate GROUP")
                    groups[key] = dict(rows=rows, unique=unique, hits=hits,
                                       mapped_groups=mapped, pread_groups=read,
                                       mapped_bytes=mb, pread_bytes=rb, sources=sources)
                elif kind == "PHASE":
                    need(len(fields) == 11, "malformed PHASE")
                    layer, base = map(int, fields[2:4])
                    values = list(map(float, fields[4:]))
                    need(0 <= layer < layers and 0 <= base < 32768
                         and all(math.isfinite(x) and x >= 0 for x in values),
                         "invalid phase timings")
                    key = (layer, base)
                    need(key not in phases, "duplicate PHASE")
                    phases[key] = dict(zip(PHASE_FIELDS, values))
                else:
                    raise TraceError("unknown event")
            except (ValueError, IndexError) as exc:
                raise TraceError(f"line {lineno}: {exc}") from exc
    need(header is not None and footer == (events, 0, 0),
         "missing, truncated, invalid or mismatched END")
    need(routes, "no route observations")
    need(groups.keys() == phases.keys(), "GROUP/PHASE mismatch")
    by_pos = defaultdict(set)
    modes_by_pos = defaultdict(set)
    for (layer, pos), (mode, _) in routes.items():
        by_pos[pos].add(layer)
        modes_by_pos[pos].add(mode)
    need(all(len(ls) == header[0] for ls in by_pos.values()),
         "incomplete transformer layer coverage")
    need(all(len(modes)==1 for modes in modes_by_pos.values()),
         "mixed execution kinds at the same logical position")
    positions = sorted(by_pos)
    need(positions == list(range(positions[0], positions[-1]+1)),
         "missing logical positions")
    group_layers = defaultdict(set)
    for layer, base in groups:
        group_layers[base].add(layer)
    need(all(len(ls)==header[0] for ls in group_layers.values()),
         "incomplete grouped slab coverage")
    covered = set()
    for (layer, base), group in groups.items():
        union = {}
        for pos in range(base, base+group["rows"]):
            key = (layer, pos)
            need(key in routes and routes[key][0] == "grouped" and key not in covered,
                 "group does not cover exactly one set of grouped rows")
            covered.add(key)
            union.update(routes[key][1])
        need(len(union) == group["unique"], "group unique count disagrees with rows")
        sources = group["sources"]
        need(sources.keys() == union.keys(), "group source identities differ from routes")
        need(all(union[e][0] == 4 for e,s in sources.items() if s == "h"),
             "Q2 group incorrectly reported resident")
        need(sum(union[e][1] for e,s in sources.items() if s == "m") == group["mapped_bytes"]
             and sum(union[e][1] for e,s in sources.items() if s == "r") == group["pread_bytes"],
             "staging bytes disagree with expert identities")
    need(covered == {key for key, (mode, _) in routes.items() if mode == "grouped"},
         "grouped rows missing group evidence")
    return dict(header=header, events=events, routes=routes, groups=groups,
                phases=phases, positions=positions, manifest=manifest)


def quant_stats(windows):
    hist = {2: Counter(), 4: Counter()}
    routed = Counter()
    unique = Counter()
    assignments = Counter()
    counts = []
    for rows in windows:
        counter = Counter()
        weight = {}
        for row in rows:
            counter.update(row.keys())
            weight.update(row)
            for bits, size in row.values():
                assignments[bits] += 1
                routed[bits] += size
        for expert, count in counter.items():
            bits, size = weight[expert]
            hist[bits][count] += 1
            unique[bits] += size
        counts.append(len(counter))
    return dict(windows=len(windows),
                mean_unique_experts=statistics.mean(counts) if counts else None,
                per_quant={str(bits): dict(
                    assignments=assignments[bits],
                    occupancy_histogram={str(k): v for k, v in sorted(hist[bits].items())},
                    logical_routed_bytes=routed[bits], logical_unique_bytes=unique[bits],
                    logical_reuse_fraction=1-unique[bits]/routed[bits] if routed[bits] else None)
                    for bits in (2, 4)})


def summarize(data, prefill_end):
    layers, experts, k = data["header"]
    routes, groups, phases = data["routes"], data["groups"], data["phases"]
    positions = data["positions"]
    need(positions[0] == 0, "expected cold CLI forward starting at position zero")
    need(positions[0] < prefill_end <= positions[-1]+1,
         "prefill boundary outside observed positions")
    for _, base in groups:
        need(base+128 <= prefill_end, "grouped slab crosses declared prefill boundary")
    out = {}
    per_layer = {}
    for phase, bounds in (("prefill", (0, prefill_end)),
                          ("decode_forward", (prefill_end, positions[-1]+1))):
        start, end = bounds
        for mode in ("serial", "grouped"):
            runs = []
            by_layer = defaultdict(list)
            for layer in range(layers):
                run = []
                for pos in range(start, end):
                    actual, row = routes[layer, pos]
                    if actual == mode:
                        run.append(row)
                    elif run:
                        runs.append(run)
                        by_layer[layer].append(run)
                        run = []
                if run:
                    runs.append(run)
                    by_layer[layer].append(run)
            if not runs:
                continue
            results = {}
            for n in WIDTHS:
                windows = [run[i:i+n] for run in runs for i in range(0,len(run)-n+1,n)]
                stats = quant_stats(windows)
                stats["uncovered_layer_rows"] = sum(map(len,runs))-len(windows)*n
                results[str(n)] = stats
            out[f"{phase}:{mode}"] = results
            per_layer[f"{phase}:{mode}"] = {
                str(layer): {str(n): quant_stats([run[i:i+n] for run in lr
                    for i in range(0,len(run)-n+1,n)]) for n in WIDTHS}
                for layer, lr in by_layer.items()}
    stage = dict(groups=len(groups))
    for name in ("unique","hits","mapped_groups","pread_groups","mapped_bytes","pread_bytes"):
        stage[name] = sum(g[name] for g in groups.values())
    stage["phase_wall_sums_ms"] = {f:sum(v[f] for v in phases.values()) for f in PHASE_FIELDS}
    source_bytes = defaultdict(Counter)
    source_groups = defaultdict(Counter)
    for (layer, base), g in groups.items():
        for e, source in g["sources"].items():
            bits, size = data["manifest"][(layer,e)]
            source_bytes[str(bits)][source] += size
            source_groups[str(bits)][source] += 1
    stage["unique_packed_bytes_by_quant_and_source"] = source_bytes
    stage["groups_by_quant_and_source"] = source_groups
    stage["source_legend"] = {"h":"observed hot malloc-cache hit", "m":"mapped copy", "r":"pread"}
    wall = stage["phase_wall_sums_ms"]["stage_wall_ms"]
    stage["software_staging_GB_per_s_including_lookup"] = ((stage["mapped_bytes"]+stage["pread_bytes"])/wall/1e6 if wall else None)
    stage["scope_note"] = ("Completed grouped-layer staging only. Mapped copy and pread byte "
                           "counts are software-requested bytes, not physical SSD/DRAM traffic. "
                           "Wall fields overlap; shared includes combine; grouped wall includes "
                           "observer overhead; do not add the fields.")
    return dict(schema=1, geometry=dict(layers=layers, experts=experts, top_k=k),
                events=data["events"], positions=[positions[0],positions[-1]],
                prefill_end_exclusive=prefill_end, routes=len(routes),
                observed_expert_identities=len(data["manifest"]),
                window_metrics=out, per_layer_window_metrics=per_layer, grouped_stage=stage,
                limitations=["Logical packed bytes are not effective bandwidth or GPU traffic.",
                             "Serial and grouped windows estimate same-layer reuse, not a causal verifier.",
                             "Trace instrumentation changes wall time; benchmark separately without tracing."])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--prefill-end", required=True, type=int,
                   help="exclusive number of actual CLI prompt tokens (no warm restore)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        report = summarize(parse_trace(a.trace), a.prefill_end)
        with a.trace.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        report["trace_sha256"] = digest.hexdigest()
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except (TraceError, OSError) as exc:
        print(f"FE055 ANALYSIS REFUSED: {exc}", file=sys.stderr)
        return 1
    print(f"FE055 ANALYSIS PASS: {report['routes']} complete routed layer-rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
