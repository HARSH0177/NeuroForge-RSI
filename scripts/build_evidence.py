"""Generate the report's CSV series and SVGs directly from archived evidence."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path("results/archive")
COLORS = ("#176984", "#9a4b21", "#60479b", "#287153")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def comparison(path, config, records, digest, blocks):
    cells = [(i, r) for i, r in enumerate(records)
             if r["rule_sha256"] == digest and r["graph"] == config["graph"]
             and r["family"] == "recall" and r["block"] in blocks
             and r["profile"] in config["profiles"]]
    expected = {(b, p) for b in blocks for p in config["profiles"]}
    require(len(cells) == len(expected) and
            {(r["block"], r["profile"]) for _, r in cells} == expected and
            all(r["status"] == "ok" and r["completed_updates"] == config["horizon"]
                for _, r in cells), f"Incomplete or duplicate rows for {digest}")
    return mean(r["Q"] for _, r in cells), path, " + ".join(f"{i}/Q" for i, _ in cells)


def evidence():
    path = ARCHIVE / "V2_4_GPU_Results/aggregate.json"
    v24 = read(path)
    for name, table, fields in (
        ("primary", "primary_table", ("fixed", "static_adaptive", "adaptive", "random")),
        ("successor", "successor_table", ("ancestor_delta", "trained_evolver_delta")),
    ):
        rows = [(f"Replicate {row['replicate']}", field.replace("_", " "),
                 row[field], path, f"{table}/{i}/{field}")
                for i, row in enumerate(v24[table]) for field in fields]
        yield f"v24-{name}", f"V2.4 · {name.title()} comparison", "Q gain", rows

    path = ARCHIVE / "V2_5A_GPU_Results/records.json"
    records = read(path)
    require(len(records) == 64, "V2.5A trial count")
    for family in ("recall", "xor"):
        rows = []
        for profile in ("standard", "sparse_cues", "interference", "sparse_interference"):
            for rule in ("zero", "Lion_lr012", "Lion_lr024", "AdamW_lr012"):
                cells = [(i, r) for i, r in enumerate(records)
                         if (r["family"], r["profile"], r["rule"]) == (family, profile, rule)]
                require(len(cells) == 2 and {r["block"] for _, r in cells} == {1201, 1202}
                        and all(r["status"] == "ok" and r["completed_updates"] == 600
                                for _, r in cells), f"V2.5A coverage for {family}/{profile}/{rule}")
                rows.append((profile.replace("_", " "), rule.replace("_lr", " 0."),
                             100 * mean(r["curve"][-1]["conflict_acc"] for _, r in cells), path,
                             " + ".join(f"{i}/curve/{len(r['curve']) - 1}/conflict_acc" for i, r in cells)))
        yield f"v25a-{family}", f"V2.5A · {family.upper()} sensitivity", "Final conflict accuracy (%)", rows

    rows = []
    for step in range(0, 601, 100):
        for rule in ("zero", "Lion_lr012", "Lion_lr024", "AdamW_lr012"):
            points = [(i, k, point["conflict_acc"]) for i, r in enumerate(records)
                      if (r["family"], r["profile"], r["rule"]) ==
                      ("recall", "sparse_interference", rule)
                      for k, point in enumerate(r["curve"]) if point["step"] == step]
            require(len(points) == 2, f"Missing combined-stress checkpoints for {rule}/{step}")
            rows.append((str(step), rule.replace("_lr", " 0."),
                         100 * mean(value for _, _, value in points), path,
                         " + ".join(f"{i}/curve/{k}/conflict_acc" for i, k, _ in points)))
    yield "v25a-learning", "V2.5A · Combined-stress recall", "Conflict accuracy (%)", rows

    base = ARCHIVE / "V2_5B_GPU_Results"
    path = base / "records.json"
    config = read(base / "protocol.json")["config"]
    summary = read(base / "summary.json")
    records = read(path)
    require(len(records) == 39, "V2.5B trial count")
    rows = [(arm.replace("_", " "), "Transfer",
             *comparison(path, config, records, info["selected_rule_hash"], [config["transfer_block"]]))
            for arm, info in summary["arms"].items()]
    path = base / "summary.json"
    rows.append(("Lion 0.024", "Transfer", summary["fresh_tuned_Lion024"]["mean_Q"],
                 path, "fresh_tuned_Lion024/mean_Q"))
    yield "v25b-transfer", "V2.5B · Single-block transfer", "Q", rows

    base = ARCHIVE / "V2_5C_GPU_Results"
    path = base / "records.json"
    config = read(base / "protocol.json")["config"]
    searches = read(base / "searches.json")["proposal_searches"]
    records = read(path)
    require(len(records) == 158 and not read(base / "summary.json")["complete"],
            "V2.5C partial checkpoint")
    rows = []
    for seed in config["search_seeds"]:
        selection = searches[str(seed)]
        for label, digest in (
            ("Frozen Gen 2", selection["inherited_gen2"]["selected_rule_hash"]),
            ("Dev-selected control", selection["preselected_control"]["rule_hash"]),
        ):
            rows.append((str(seed), label, *comparison(path, config, records, digest, config["holdout_blocks"])))
    deltas = [left[2] - right[2] for left, right in zip(rows[::2], rows[1::2])]
    require(round(mean(deltas), 5) == -0.16875 and sum(d > 0 for d in deltas) == 1,
            "V2.5C primary comparison")
    yield "v25c-holdout", "V2.5C · Frozen-editor holdout", "Q", rows

    path = Path("results/prototype_results.json")
    cpu = read(path)
    rows = [(r["label"], "Fresh seeds", cpu["holdout_q_by_program_hash"][r["sha256"]],
             path, f"holdout_q_by_program_hash/{r['sha256']}")
            for r in cpu["records"] if r["sha256"] == cpu["best_generated_dev"]["sha256"]
            or r["label"] in ("sgd", "rmsprop99", "lion")]
    require(len(rows) == 4, "CPU holdout inventory")
    yield "cpu-synthesis", "CPU · Program synthesis on fresh seeds", "Q", rows


def plot(title, metric, rows):
    groups = list(dict.fromkeys(row[0] for row in rows))
    arms = list(dict.fromkeys(row[1] for row in rows))
    left, width = 182, 532
    low = min(0, min(row[2] for row in rows))
    high = 100 if metric.endswith("(%)") else max(row[2] for row in rows)
    stride = len(arms) * 22 + 10
    bottom = 94 + len(groups) * stride

    def x(value):
        return left + width * (value - low) / (high - low)

    def label(px, py, value, size=14, anchor="start"):
        return (f'<text x="{px:.2f}" y="{py:.2f}" font-size="{size}" '
                f'text-anchor="{anchor}">{escape(str(value))}</text>')

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 810 {bottom + 42}" role="img">',
           f"<title>{escape(title)}</title>", '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="system-ui, sans-serif" fill="#172d3e">',
           label(20, 32, title, 22), label(20, 56, metric)]
    if len(arms) > 1:
        for i, arm in enumerate(arms):
            px = 20 + i * 194
            svg += [f'<rect x="{px}" y="70" width="11" height="11" fill="{COLORS[i]}"/>',
                    label(px + 16, 80, arm, 12)]
    for i in range(5):
        value = low + i * (high - low) / 4
        px = x(value)
        svg += [f'<path d="M {px:.2f},94 V {bottom}" stroke="#d8e2ea"/>',
                label(px, bottom + 21, f"{value:.3g}", 11, "middle")]
    svg.append(f'<path d="M {x(0):.2f},94 V {bottom}" stroke="#708694"/>')
    for group, arm, value, _, _ in rows:
        i = arms.index(arm)
        y = 96 + groups.index(group) * stride + i * 22
        if i == 0:
            svg.append(label(left - 10, y + 11 * len(arms) + 2, group, 13, "end"))
        svg += [f'<rect x="{min(x(0), x(value)):.2f}" y="{y}" height="15" '
                f'width="{abs(x(value) - x(0)):.2f}" fill="{COLORS[i]}"/>',
                label(max(x(0), x(value)) + 5, y + 12, f"{value:.5g}", 11)]
    return "\n".join(svg + ["</g>", "</svg>", ""])


def learning_curve(title, metric, rows):
    """Render mean accuracy on the actual checkpoint grid."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 810 360" role="img">',
           f"<title>{escape(title)}</title>", '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="system-ui, sans-serif" fill="#172d3e" font-size="13">',
           f'<text x="20" y="32" font-size="22">{escape(title)}</text>',
           f'<text x="20" y="56">{escape(metric)}</text>']
    for value in range(0, 101, 25):
        y = 274 - 1.8 * value
        svg += [f'<path d="M 70,{y} H 754" stroke="#d8e2ea"/>',
                f'<text x="60" y="{y + 4}" text-anchor="end">{value}</text>']
    for step in range(0, 601, 100):
        svg.append(f'<text x="{70 + 1.14 * step}" y="296" text-anchor="middle">{step}</text>')
    svg.append('<text x="412" y="320" text-anchor="middle">Training updates</text>')
    for i, arm in enumerate(dict.fromkeys(row[1] for row in rows)):
        color = COLORS[i]
        points = [(70 + 1.14 * int(step), 274 - 1.8 * value)
                  for step, rule, value, _, _ in rows if rule == arm]
        coordinates = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        svg.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="3"/>')
        svg.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="{color}"/>' for x, y in points)
        svg.append(f'<text x="{75 + i * 180}" y="344" fill="{color}">{escape(arm)}</text>')
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check committed outputs without writing")
    args = parser.parse_args()
    for name, title, metric, rows in evidence():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("group", "series", "value", "source_file", "source_fields"))
        writer.writerows((g, s, v, p.as_posix(), f) for g, s, v, p, f in rows)
        render = learning_curve if name == "v25a-learning" else plot
        outputs = {ROOT / "results/figures" / f"{name}.csv": stream.getvalue(),
                   ROOT / "figures" / f"{name}.svg": render(title, metric, rows)}
        for path, content in outputs.items():
            if args.check:
                require(path.read_text(encoding="utf-8") == content, f"Stale {path}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8", newline="\n")
        print(name)


if __name__ == "__main__":
    main()
