"""Generate the public report entirely from aggregate JSON and versioned definitions."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

import yaml

from artic_gap.report.figures import figure


def fmt(v):
    if v is None:
        return "—"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def interval(x):
    if not x:
        return "—"
    return f"{x['mean']:.2f} [{fmt(x['ci'][0])}, {fmt(x['ci'][1])}]"


def spread(vals):
    x = [v for v in vals if v is not None]
    return f"{mean(x):.2f} ± {pstdev(x):.2f}" if x else "—"


def table(cols, rows):
    return (
        "\n".join(
            "| " + " | ".join(map(fmt, r)) + " |"
            for r in [cols.split("|"), ["---"] * len(cols.split("|")), *rows]
        )
        + "\n"
    )


def read(name):
    return json.loads(Path(f"results/{name}.json").read_text())


def write(file, text):
    p = Path(file)
    if "--check" in sys.argv:
        if not p.exists() or p.read_text() != text:
            raise SystemExit(f"Out of date: {file}")
    else:
        p.write_text(text)


FAMILIES = {
    "Gap acceptance": ("gap", "critical_gap", "headway", "forced"),
    "Speed": ("entry", "circ"),
    "Trajectory": ("ade", "fde"),
    "Conflict measures": ("ttc", "pet", "min_sep", "max_drac", "ttc_conflicts", "pet_conflicts"),
    "Failure modes": ("collisions", "offroad", "stalls"),
    "Efficiency": ("delay", "queue", "queue95", "throughput", "journey"),
    "Lorry motion": ("offtracking", "apron_s", "apron_events", "roll", "angle"),
}
SOURCES = ("Recorded data", "Simulated stress tests", "UK site")
RATINGS = ("green", "amber", "red")


def credibility_summary(evidence):
    families = {metric: name for name, metrics in FAMILIES.items() for metric in metrics}
    if set(evidence) != set(SOURCES):
        raise ValueError("Unexpected evidence sources")
    counts: Counter[tuple[str, str, str]] = Counter()
    for source, rows in evidence.items():
        for row in rows:
            counts[source, families[row[2]], row[-1]] += 1
    output = []
    for source in SOURCES:
        cells: list[list] = []
        for family in FAMILIES:
            values = [counts[source, family, c] for c in RATINGS]
            if any(values):
                cells.append([family, *values])
        if sum(sum(row[1:]) for row in cells) != len(evidence[source]):
            raise ValueError(f"Unaccounted ratings in {source}")
        output.append(f"### {source}\n\n" + table("Metric family|Green|Amber|Red", cells))
    return "\n".join(output)


def generate():
    runs = read("evaluation")
    traj = read("log_replay")
    inv = read("inventory")
    cal = read("calibration")
    gap = read("gaps")
    replay = read("replay")
    shadow = read("shadow")
    maps = read("map")
    training = read("training")
    svo = read("svo")
    resources = read("resources")
    assert len(runs) == 54 and len(traj) == 30 and all(len(r["args"]) == 6 for r in runs)
    assert len(set(tuple(r["args"]) for r in runs)) == 54
    tol = yaml.safe_load(Path("config/tolerances.yaml").read_text())
    definitions = yaml.safe_load(Path("config/metrics.yaml").read_text())
    report = []

    def add(s):
        report.append(s)

    modes = ["default", "calibrated", "clone", "self", "svo"]
    sites = ["test", "transfer"]

    def group(s, m):
        return [r["metrics"] for r in runs if r["args"][:2] == [s, m] and not r["args"][4]]

    def errors(s, m):
        return [x for x in traj if x["split"] == s and x["mode"] == m]

    mixed = [r for r in runs if r["args"][4]]
    totals = {
        k: sum(r["metrics"][k] for r in mixed)
        for k in ["rigid_conflicts", "ttc_conflicts", "only_rigid", "only_artic"]
    }
    live = shadow["live"]
    baseline = mean(r[0] for r in cal["test_default"])
    fitted = mean(r[0] for r in cal["test_calibrated"])

    def speed_error(mode):
        return mean(r["entry"]["w1"] for r in group("test", mode))

    add("# artic-gap")
    add(
        "A SUMO roundabout simulator with an articulated tractor–semitrailer model, calibrated traffic and learned drivers. It compares rigid and articulated footprints on the same paths, then tests driver behaviour against drone recordings at a roundabout and a second junction."
    )
    add("## Results at a glance")
    add(f"""1. **Calibration reduced held-out roundabout loss by {1 - fitted / baseline:.1%}.** Across three seeds the mean fell from {baseline:.2f} to {fitted:.2f} after {cal["trials"]} calibration trials.
2. **Learned drivers matched entry speeds more closely than default SUMO.** On the held-out roundabout, the distance between recorded and simulated speed distributions was {speed_error("svo"):.2f} m/s for MAPPO with SVO, {speed_error("self"):.2f} m/s for selfish MAPPO and {speed_error("default"):.2f} m/s for default SUMO.
3. **Vehicle geometry changed the conflict count.** Across {len(mixed)} simulated stress runs the rigid footprint flagged {totals["rigid_conflicts"]} vehicle pairs under the time-to-collision threshold and the articulated footprint flagged {totals["ttc_conflicts"]}. Only the rigid footprint flagged the {totals["only_rigid"]} differing pairs.
4. **Shadow replay sustained 25 Hz.** Across {live["frames"]:,} frames the 95th percentile compute time was {live["ms"]["total"][1]:.2f} ms, with {live["late"]} steps over the 40 ms budget.""")
    add(
        "My reading is that a single rigid pose can obscure where a trailer actually travels. The direction of the resulting error depends on the manoeuvre. These two synthetic placements test the detector independently of how often the situation occurs."
    )
    add("![Two constructed trailer contact tests](docs/geometry.svg)")
    add(
        "Start with the [operations guide](docs/operations.md), [architecture](docs/architecture.md), [kinematics](docs/kinematics.md), [model card](docs/model-card.md), [validity limits](docs/odd.md) or [credibility register](docs/credibility.md)."
    )
    add("## Data and geometry")
    add(
        table(
            "Recording|Tracks|Vehicle classes|Long candidates|Map RMS (m)|Envelope IoU [95% CI]|Max offset (m) [95% CI]",
            [
                [
                    s + " 00",
                    v["tracks"],
                    ", ".join(
                        f"{k} {n}"
                        for k, n in v["classes"].items()
                        if k in ["car", "van", "truck", "bus", "truck_bus"]
                    ),
                    replay[s]["iou"]["n"],
                    maps[s]["rms_m"],
                    interval(replay[s]["iou"]),
                    interval(replay[s]["max_offset"]),
                ]
                for s, v in inv.items()
            ],
        )
    )
    add(
        "Long candidates are at least 14 m. Known buses are excluded. The junction combines buses and trucks, so vehicle type is uncertain. IoU compares a model sweep to the observed single-box sweep. There are no observed articulation angles. Map RMS measures distance to approximate route centrelines sampled every fifth frame. Both networks remain coarse."
    )
    add(
        table(
            "Site|Nearby pairs|Rigid TTC|Articulated TTC|Rigid only|Trailer only|Rigid PET|Articulated PET",
            [
                [
                    s,
                    *[
                        x["counts"][k]
                        for k in (
                            "pairs",
                            "rigid",
                            "artic",
                            "only_rigid",
                            "only_artic",
                            "pet_rigid",
                            "pet_artic",
                        )
                    ],
                ]
                for s, x in replay.items()
            ],
        )
    )
    add(
        "The paired screen uses one count per candidate and neighbour. TTC assumes constant velocities and headings. PET uses occupancy of a small patch inside the shared sweep. The two screens are separate. [Replay intervals and sample sizes](results/replay.json) use resampling by long vehicle."
    )
    add(
        "In the recorded sample, neither geometry flagged a pair missed by the other. The difference appeared in simulated stress tests. It does not establish a real-world reduction in risk."
    )
    add("## Gap acceptance")
    rows = []
    for s in ["train", *sites]:
        for c in ("all", "all-car", "all-van", "all-HGV"):
            e = gap[s][c]
            rows.append(
                [
                    s,
                    c.removeprefix("all-"),
                    e["n"],
                    e["rejections"],
                    e["mle"],
                    e["raff"],
                    interval(e["headway"]),
                    interval(e["forced"]),
                ]
            )
    add(
        table(
            "Split|Bounding class|Entries|With rejection|MLE (s)|Raff (s)|Follow-up (s)|Short clearance fraction",
            rows,
        )
    )
    add(
        f"""The first 70% of the roundabout recording supplies training data with a ten-second exclusion band around the boundary. The remaining block is the test set. The junction is transfer-only. Entries require an observed bounding vehicle within the analysis window. HGV denotes a pooled heavy-vehicle proxy here. A dash indicates missing evidence. The train-only car versus heavy comparison gave KS {gap["train"]["comparison"]["ks"]:.3f} and p={gap["train"]["comparison"]["p"]:.3f}, so one driver parameter set was retained. Sparse rejections make the fitted gap thresholds unstable. [Per-arm estimates and conditional bootstrap intervals](results/gaps.json) exclude unidentified resamples."""
    )
    add("## Calibration")
    add(
        table(
            "Split|Default loss|Calibrated loss",
            [
                [s, *[spread([x[0] for x in cal[s + "_" + m]]) for m in modes[:2]]]
                for s in ["train", *sites]
            ],
        )
    )
    add(
        f"""Optuna evaluated {cal["trials"]} Krauss configurations with three demand-matched seeds. Lower loss is better. Calibration improved the roundabout score and worsened transfer. Loss sums Wasserstein distances for accepted gaps, entry speed, conflicting speed and the binary short-clearance indicator (weight five), plus absolute critical-gap error and headway distance. Each unavailable term contributes a fixed penalty of two. Training uses edge transitions as a fast proxy for geometric gates. Compare within each split. [Seed-level losses](results/calibration.json)."""
    )
    add(table("Parameter|Selected value", [[k, f"{v:.5f}"] for k, v in cal["params"].items()]))
    add("## Human-likeness ladder")
    add(
        f"""**Social Value Orientation (SVO) is poorly identified in this sample.** Across {svo["n"]} entries, drivers rejected only {svo["rejected_gaps"]} gaps. Most entries therefore show what a driver accepted without revealing what they would refuse. The model placed {svo["histogram"][0]} estimates at its zero-degree boundary. That concentration reflects limited evidence and cannot establish that those drivers were selfish.

The shared actors trained on {sum(r["transitions"] for r in training):,} decisions. The two MAPPO variants produced similar entry-speed errors. Neither consistently outperformed SUMO across measures and sites."""
    )
    rows = []
    for s in sites:
        for m in modes:
            sim = group(s, m)
            log = errors(s, m)
            assert len(sim) == len(log) == 3
            dist = [
                spread([(x[key] or {}).get("w1") for x in sim])
                for key in ["gap", "entry", "circ", "ttc", "forced"]
            ]
            rows.append(
                [
                    s,
                    m,
                    *dist,
                    *[spread([(x[k] or {}).get("mean") for x in log]) for k in ["ade", "fde"]],
                    *[sum(x[k] for x in sim) for k in ["collisions", "offroad", "stalls"]],
                ]
            )
    add(
        table(
            "Split|Driver|Gap s|Entry m/s|Conflicting m/s|TTC s|Short fraction|ADE m|FDE m|Collision IDs|Off-network IDs|Stalls",
            rows,
        )
    )
    add(
        "First five scores are distribution distances. ADE and FDE compare a single controlled car with its recorded position over three seconds, with neighbours replayed on mapped routes. Values show means ± population SD across seeds. Failure counts sum unique vehicle IDs within each run across the three seeds. Limited completions can distort apparent accuracy. See [distribution tests, KS statistics and intervals](results/evaluation.json) and [controlled replay](results/log_replay.json)."
    )
    add("## Mixed traffic")
    rows = []
    for f in (0.8, 2.0):
        for n in (1, 3):
            for a in (False, True):
                group_m = [r["metrics"] for r in mixed if r["args"][3:] == [f, n, a]]
                assert len(group_m) == 3
                rows.append(
                    [
                        str(f) + "×",
                        n,
                        "Rule" if a else "Human",
                        *[
                            spread([x[k] for x in group_m])
                            for k in [
                                "rigid_conflicts",
                                "ttc_conflicts",
                                "pet_conflicts",
                                "throughput",
                                "journey",
                                "offtracking",
                                "roll",
                                "collisions",
                            ]
                        ],
                    ]
                )
    add(
        table(
            "Demand|Lorries|Control|Rigid TTC|Artic TTC|PET|veh/h|Trip s|Offset m|SRT ratio|Collision IDs",
            rows,
        )
    )
    add(
        "Demand multipliers compress or expand observed start times. The mixed experiment applies external steering to heavy vehicles. SUMO handles longitudinal following for the human baseline. The rule controller also checks nearby body conflicts and caps speed. The roll column is a steering-based proxy. SUMO collision notifications include snap and rigid-body effects. Treat these runs as stress tests. The controller has unresolved conflicts and is unsuitable for deployment."
    )
    add("## Shadow replay")
    add(
        f"""The 25 Hz replay processed {live["frames"]} frames in {live["seconds"]:.2f} seconds with {live["late"]} compute steps above 40 ms. A separate load test duplicates scene participants. Its first observed slowdown below real time was at {next((v["peak"] for k, v in shadow.items() if k != "live" and v["rtf"] < 1), "no tested")} peak actors. This is a compute test, not a traffic-capacity estimate."""
    )
    add(table("Stage|Median ms|p95 ms", [[k, *v] for k, v in live["ms"].items()]))
    add(
        f"""Peak sampled CPU use was {resources["peak_cpu_cores"]:.1f} core equivalents. The GPU peaked at {resources["peak_gpu_pct"]}% compute and {resources["peak_vram_mib"]} MiB resident memory. Small neural updates shared the workload with CPU simulation. [Resource summary](results/resources.json)."""
    )
    evidence: dict[str, list[list]] = {source: [] for source in SOURCES}

    def assess(label, site, driver, n, estimate, bounds, status, source="Recorded data"):
        evidence[source].append([site, driver, label, n, estimate, bounds, status])

    for m in modes:
        for key, limit in [
            ("gap", "gap_w1"),
            ("entry", "entry_speed_w1"),
            ("circ", "circulation_w1"),
            ("ttc", "ttc_w1"),
            ("forced", "forced_rate"),
            ("ade", "ade"),
            ("fde", "fde"),
        ]:
            stats = []
            for split in sites:
                log = key in ["ade", "fde"]
                samples = [r[key] for r in (errors(split, m) if log else group(split, m)) if r[key]]
                n = min([r["n"] if log else min(r["sim"], r["real"]) for r in samples], default=0)
                value = mean(r["mean" if log else "w1"] for r in samples) if samples else None
                bounds = (
                    f"{min(r['ci'][0] for r in samples):.2f}–{max(r['ci'][1] for r in samples):.2f}"
                    if samples
                    else "—"
                )
                stats.append(
                    (
                        split,
                        n,
                        value,
                        bounds,
                        len(samples) == 3 and value is not None and value <= tol[limit],
                    )
                )
            for s, n, val, bounds, ok in stats:
                rating = (
                    "red"
                    if not ok
                    else "green"
                    if all(x[-1] and x[1] >= tol["minimum_n"] for x in stats)
                    else "amber"
                )
                assess(key, s, m, n, val, bounds, rating)
    for s in sites:
        for label in ("headway", "critical_gap"):
            for c in ("all-car", "all-van", "all-HGV"):
                r = gap[s][c]
                assess(label, s, c[4:], r["n"], None, "no stable target", "red")
    for r in mixed:
        _, _, seed, f, n, a = r["args"]
        for key in definitions:
            if key in r["metrics"] and isinstance(r["metrics"][key], (float, int)):
                assess(
                    key,
                    f"{f}× / {n} HGV / {seed}",
                    "rule" if a else "human",
                    n,
                    r["metrics"][key],
                    "simulation only",
                    "red",
                    source="Simulated stress tests",
                )
    for key in definitions:
        assess(key, "UK", "all", 0, None, "no recordings", "red", source="UK site")
    for site in sites:
        for key in ["collisions", "offroad", "stalls"]:
            assess(key, site, "all", 0, None, "no matched labels", "red")
    summary = credibility_summary(evidence)
    add("## Credibility")
    add(
        "Each count represents a row in the [credibility register](docs/credibility.md). Recorded-data rows compare models with observations or mark missing labels. Stress tests and the UK site have no matched observations, so red in those sections means unvalidated. A stress-test row represents one measure in one run."
    )
    add(summary)
    add("## Metric dictionary")
    add(
        table(
            "Key|Definition|Unit|Threshold|Basis|Articulated geometry",
            [[k, *v[:-1], "yes" if v[-1] else "no"] for k, v in definitions.items()],
        )
    )
    add(
        "The ladder uses a rigid TTC proxy for comparability with the recorded boxes. Trailer polygons apply in the paired and mixed screens. See the [method notes and sources](docs/methods.md) for thresholds, limitations and references."
    )
    add("## Sources and reproduction")
    add(
        "The [rounD](https://levelxdata.com/round-dataset/) and [inD](https://levelxdata.com/ind-dataset/) samples come from the [trajectory support repository](https://github.com/ZhuoCaooo/trajectory_dataset_support). [Checksums](SHA256SUMS) fix the inputs. The UK abstraction uses © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL. Publications, individual tracks and raw files are excluded from Git."
    )
    add(
        "Run `make verify` for synthetic tests and report consistency. Follow the [reproduction instructions](docs/operations.md) for the full pipeline."
    )
    write("README.md", "\n\n".join(report) + "\n")
    write("docs/geometry.svg", figure())
    write(
        "docs/credibility.md",
        "# Credibility register\n\nGreen requires both splits within the precommitted tolerance and at least 30 observations per seed. Amber means this split passes but sample size or transfer falls short. Red means missing evidence or a failed target. Intervals span the extremes of seed-wise bootstrap bounds. Sample sizes use the smallest available group, never the sum of repeated seeds. For simulations the count is the designated lorry count. All aggregate driver rows pool flow and class because finer effects are not identified.\n\n"
        + summary
        + "\n## Evidence by source\n\n"
        + "\n".join(
            f"### {source} details\n\n"
            + table(
                "Condition|Driver or class|Measure|N|Estimate|Interval or limitation|Rating", rows
            )
            for source, rows in evidence.items()
        ),
    )
    write(
        "results/manifest.sha256",
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n"
            for p in sorted(Path("results").glob("*.json"))
        ),
    )


if __name__ == "__main__":
    generate()
