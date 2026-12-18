"""Validate complete, comparable release aggregates before typesetting a ranking."""
import csv
import statistics
import json
import math
import sys
from pathlib import Path

WORD_PANELS = {"cord": (100, 2356), "gnhk": (172, 9658)}
SUITES = ("private", "cord", "gnhk", "funsd", "parsebench", "invoice", "omni")


def validate(report):
    engines = {"pulse": report["pulse"], **report["competitor_baselines"]}
    if len(engines) != 7:
        raise ValueError("Expected seven distinct systems")
    reference = {}
    for name, row in engines.items():
        for task in SUITES:
            item = row["word_localization" if task in (*WORD_PANELS, "private", "funsd") else "text"][task]
            if not item["source"] or item["pages"] <= 0:
                raise ValueError(f"{name}/{task} missing provenance")
            source = item["source"], item["pages"], item.get("gold")
            if "gold" in item:
                g, p, e = item["gold"], item["predicted"], item["exact"]
                if g <= 0 or e < 0 or e > min(g, p):
                    raise ValueError(f"{name}/{task} invalid gold or hit count")
                if not math.isclose(item["score"], 100 * e / g, abs_tol=1e-8):
                    raise ValueError(f"{name}/{task} inconsistent recall")
            if task in WORD_PANELS and source[1:] != WORD_PANELS[task]:
                raise ValueError(f"{name}/{task} wrong page count or gold total")
            if source != reference.setdefault(task, source):
                raise ValueError(f"{name}/{task} inconsistent sample")
            if not 0 <= item["score"] <= 100 or item["score"] != row["scores"][task]:
                raise ValueError(f"{name}/{task} inconsistent table value")
        for key, tasks in (("mean7", SUITES), ("mean6", SUITES[1:])):
            expected = sum(row["scores"][t] for t in tasks) / len(tasks)
            if not math.isclose(expected, row[key], abs_tol=1e-8):
                raise ValueError(f"{name} inconsistent {key}")
    return sorted(((n, r["mean7"]) for n, r in engines.items()), key=lambda p: -p[1])



def check_files(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    def rows(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    data = read("benchmarks_raw.json")
    if data["version"] != "1.0.0" or data["sdk_version"] != "1.0.1" or data["protocol"]["sdk"] != data["sdk_version"]:
        raise ValueError("Wrong model or runtime version")
    ranks = validate(data)
    paired = read("paired.json")
    dev = read("development_indices.json")
    totals = paired["full"]["units"]
    if set(dev) != set(totals):
        raise ValueError("Missing partition data")
    for task, n in totals.items():
        idx = dev[task]
        if (not all(type(i) is int and 0 <= i < n for i in idx)
                or idx != sorted(set(idx)) or len(idx) != paired["dev"]["units"][task]
                or n - len(idx) != paired["reserved"]["units"][task]):
            raise ValueError(f"Invalid development indices for {task}")
    if paired["resamples"] != 10000 or paired["seed"] != 261214:
        raise ValueError("Bootstrap settings changed")
    scores = rows("quality_by_suite.csv")
    if len({(r["partition"], r["reader"]) for r in scores}) != len(scores) or len(scores) != 21:
        raise ValueError("Incomplete or duplicate score rows")
    for rec in scores:
        for label, cols in [("all", SUITES), ("public", SUITES[1:]),
                            ("words", SUITES[:4]), ("text", SUITES[4:])]:
            if abs(statistics.mean(float(rec[t]) for t in cols) - float(rec[label])) > 0.00011:
                raise ValueError(f"Mean mismatch {rec['reader']} {label}")
    for name, count in [("full", 1559), ("dev", 290), ("reserved", 1269)]:
        subset = paired[name]
        if sum(subset["units"].values()) != count:
            raise ValueError("Bad unit count")
        for group, d in subset["aggregates"].items():
            if abs(d["caspian_score"] - d["runner_score"] - d["margin_vs_best"]) > 0.00011:
                raise ValueError(f"Margin mismatch for {name} {group}")
            if not d["ci95_vs_best"][0] <= d["margin_vs_best"] <= d["ci95_vs_best"][1]:
                raise ValueError("Unexpected confidence interval")
    for row in rows("word_scores.csv"):
        g, p, e = (int(row[f]) for f in ("gold", "predicted", "exact"))
        if g <= 0 or p <= 0 or not 0 <= int(row["exact75"]) <= int(row["exact50"]) <= e <= min(g, p):
            raise ValueError("Invalid word counts")
        if abs(100 * e / g - float(row["recall"])) > 0.0001 or abs(200 * e / (g + p) - float(row["F1"])) > 0.001:
            raise ValueError("Invalid word statistics")
    trial_rows, performance = rows("trials.csv"), rows("performance.csv")
    key = lambda r: (r["device"], r["cores"], r["panel"], r["model"])
    if len(performance) != 9 or len(trial_rows) != 21:
        raise ValueError("Missing timing rows")
    for row in performance:
        runs = [r for r in trial_rows if key(r) == key(row)]
        if len(runs) != int(row["trials"]):
            raise ValueError("Missing trials")
        for field in ("pps", "p50_ms", "p95_ms", "usd_per_1m"):
            if abs(statistics.median(float(r[field]) for r in runs) - float(row[field])) > 0.001:
                raise ValueError(f"Median mismatch for {field}")
        if not math.isclose(float(row["usd_per_1m"]), 1e6 * float(row["usd_s"]) / float(row["pps"]), rel_tol=0.001):
            raise ValueError("Cost mismatch")
    wheel_runs = trial_rows
    if len(wheel_runs) != 21:
        raise ValueError("Incomplete wheel measurements")
    for row in performance:
        if row["model"] != "1.0.0" or row["sdk"] != "1.0.1":
            raise ValueError("Wrong release")
        runs = [r for r in wheel_runs if key(r) == key(row)]
        if sorted(int(r["trial"]) for r in runs) != list(range(1, int(row["trials"]) + 1)):
            raise ValueError("Missing or repeated wheel trial")
        for r in runs:
            if r["sdk"] != row["sdk"] or float(r["usd_s"]) != float(row["usd_s"]) or r["workers"] != row["workers"]:
                raise ValueError("Inconsistent allocation")
            if not 0 < float(r["p50_ms"]) <= float(r["p95_ms"]) or int(r["words"]) <= 0:
                raise ValueError("Invalid wheel timing")
            if not math.isclose(float(r["usd_per_1m"]), 1e6 * float(r["usd_s"]) / float(r["pps"]), rel_tol=0.001):
                raise ValueError("Wheel cost mismatch")
    layout = read("layout.json")
    for split in ("full", "reserved"):
        for k, task in layout["boxes"][split].items():
            if sum(task["bins"]) != task["exact"]:
                raise ValueError("Invalid polygon histogram")
            if k != "pooled":
                row = next(r for r in rows("word_scores.csv")
                           if r["reader"] == "Caspian OCR Mini" and r["partition"] == split
                           and r["suite"] == ("private" if k == "conf" else k))
                if any(int(row[t]) != task[t] for t in ("gold", "predicted", "exact", "exact50", "exact75")):
                    raise ValueError("Polygon diagnostic differs from main panel")
    order = layout["reading"]["all"]
    if not (order["pages"] == 200 and order["correct"] <= order["matched"] <= order["pairs"]):
        raise ValueError("Invalid order panel")
    for field in ("pages", "eligible", "covered", "pairs", "matched", "correct", "adj_matched", "adj_correct"):
        if order[field] != sum(d[field] for k, d in layout["reading"].items() if k != "all"):
            raise ValueError(f"Invalid ordering total for {field}")
    if sum(int(r["target_lines"]) for r in rows("language_pools.csv")) != 76500:
        raise ValueError("Inconsistent training pool targets")
    if len(rows("cpu_comparison.csv")) != 7:
        raise ValueError("Missing CPU size comparison")
    probe = read("probe.json")
    fields = probe["counts"]
    total = fields["All"]
    for key, value in total.items():
        if sum(item[key] for label, item in fields.items() if label != "All") != value:
            raise ValueError(f"Field probe total mismatch for {key}")
    for label, row in fields.items():
        if (row["clean"] != row["both"] + row["lost"]
                or row["perturbed"] != row["both"] + row["gained"]
                or row["n"] != row["clean"] + row["neither"] + row["gained"]):
            raise ValueError(f"Invalid paired counts for {label}")
    drop = 100 * (total["clean"] - total["perturbed"]) / total["n"]
    if total["n"] != 512 or not math.isclose(probe["loss_pp"], drop):
        raise ValueError("Incorrect scan-damage summary")
    arms = rows("ablations.csv")
    if len(arms) != 4 or len({(r["router"], r["cjk"]) for r in arms}) != 4:
        raise ValueError("Missing components in development study")
    release = next(r for r in arms if r["router"] == r["cjk"] == "release")
    # All four training controls were run together before the alignment patch.
    if any(r["sdk"] != "1.0.0" for r in arms) or (float(release["mean7"]), float(release["public6"])) != (75.655, 74.131):
        raise ValueError("Incorrect frozen component controls")
    for group, column in (("all", "mean7"), ("public", "mean6")):
        if abs(paired["full"]["aggregates"][group]["caspian_score"] - data["pulse"][column]) > 0.0001:
            raise ValueError("Mismatched full evaluation")
    for split in ("reserved", "full"):
        panel = layout["boxes"][split]
        for field in ("pages", "gold", "predicted", "exact", "exact50", "exact75", "loc50", "loc75"):
            if sum(row[field] for key, row in panel.items() if key != "pooled") != panel["pooled"][field]:
                raise ValueError(f"Inconsistent pooled {field} in {split}")
    if layout["info"]["model_revision"] != read("benchmarks_raw.json")["protocol"]["weight_revision"]:
        raise ValueError("Different model revisions in layout and accuracy panels")
    return ranks


if __name__ == "__main__":
    if len(sys.argv) > 1:
        ranks = validate(json.loads(Path(sys.argv[1]).read_text()))
    else:
        ranks = check_files(Path(__file__).parent)
    for name, score in ranks:
        print(f"{score:6.2f}  {name}")
