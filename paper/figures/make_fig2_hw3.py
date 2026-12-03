"""Figure 2 (HW3): outcomes of the unsupported-field inputs by donor placement, for every
synthetic setting whose controls passed.

Rows: Qwen Salary and Qwen Founding Year (Middle, Short Adjacent from W3, Adjacent), Qwen Annual
Budget (W5) and Llama Salary (W1) (Middle, Adjacent). Llama Founding Year failed the development
gate and is not drawn; its counts are in the CSV and the appendix.

All counts are read from paper/analysis/hw3_results/figure2_counts.csv, which
paper/analysis/hw3_analysis.py writes from the run outputs and `paper_tables.py hw3` re-checks
against them. As an independent check, the HW2 rows are also recounted from the locked HW2
results (experiments/*/results/outcome_rates.csv and request_level.jsonl).

Run from the repository root:
  python paper/figures/make_fig2_hw3.py
Writes paper/figures/fig2_placement_outcomes.pdf and fig2_placement_outcomes_preview.png and
prints every count drawn.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

GROUPS = [  # (experiment rows to use, model, task in CSV, label lines, placements)
    (("HW2", "W3"), "Qwen", "Salary", ("Salary", "Qwen2.5-1.5B"),
     ("MIDDLE", "SHORT_ADJACENT", "ADJACENT")),
    (("HW2", "W3"), "Qwen", "Founding Year", ("Founding", "Year", "Qwen2.5-1.5B"),
     ("MIDDLE", "SHORT_ADJACENT", "ADJACENT")),
    (("W5",), "Qwen", "Annual Budget", ("Budget", "Qwen2.5-1.5B"), ("MIDDLE", "ADJACENT")),
    (("W1",), "Llama", "Salary", ("Salary", "Llama-3.2-1B"), ("MIDDLE", "ADJACENT")),
]
PLACEMENT_LABEL = {"MIDDLE": "Middle", "SHORT_ADJACENT": "Short adj.", "ADJACENT": "Adjacent"}
HW2_RESULTS = {"Salary": ("experiments/hw2_missing_fields/results", None),
               "Founding Year": ("experiments/hw2_year_generalization/results", "STRICT")}
# Left to right: donor match starts at 0 so its share can be compared across rows.
ORDER = ["donor_match", "context_absent", "other_in_context", "abstain", "invalid"]
STYLE = {  # face, hatch, label text color; same palette as the HW2 figures
    "donor_match": ("#E07B39", None, "#1A1A1A"),
    "context_absent": ("#6B6B6B", None, "#FFFFFF"),
    "other_in_context": ("#72A9EB", "//////", "#1A1A1A"),
    "abstain": ("#2A78D6", None, "#FFFFFF"),
    "invalid": ("#1A1A1A", None, "#FFFFFF"),
}
LEGEND = {
    "donor_match": "Donor match",
    "context_absent": "Context-absent value",
    "other_in_context": 'Other in-context ("null")',
    "abstain": "Abstention (null)",
    "invalid": "Invalid",
}
HATCH_COLOR = "#2A78D6"
INK, GRAY, RULE = "#1A1A1A", "#5C5C5C", "#D0D0D0"
LABEL_PAD_PT = 1.2  # print a segment's count only if it fits with this padding per side
GAP_PT = 0.5  # white stroke between segments


def load_csv(path):
    table = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["family"] != "MISSING":
                continue
            key = (r["experiment"], r["model"], r["task"], r["placement"])
            assert key not in table, key
            c = {k: int(r[f"{k}_n"]) for k in ORDER}
            c["n"], c["string_null"] = int(r["n"]), int(r["string_null_n"])
            assert sum(c[k] for k in ORDER) == c["n"], (key, c)
            assert c["string_null"] <= c["other_in_context"], (key, c)
            table[key] = c
    return table


def check_hw2(root, table):
    """Recount the HW2 rows from the locked HW2 result files."""
    for task, (rel, policy) in HW2_RESULTS.items():
        res = root / rel
        counts = {p: Counter() for p in ("MIDDLE", "ADJACENT")}
        with open(res / "outcome_rates.csv", newline="") as f:
            for r in csv.DictReader(f):
                if (policy is None or r["policy"] == policy) and r["family"] == "MISSING":
                    counts[r["placement"]][r["category"].lower()] += int(r["count"])
        nulls = Counter()
        with open(res / "request_level.jsonl") as f:
            for line in f:
                r = json.loads(line)
                if r["family"] == "MISSING" and r["parse"]["value"] == "null":
                    nulls[r["placement"]] += 1
        for p, c in counts.items():
            got = table[("HW2", "Qwen", task, p)]
            for k in ORDER:
                assert got[k] == c[k], (task, p, k, got[k], c[k])
            assert got["string_null"] == nulls[p], (task, p, got["string_null"], nulls[p])


def select(table):
    rows = []
    for experiments, model, task, label, placements in GROUPS:
        group = []
        for p in placements:
            hits = [table[(e, model, task, p)] for e in experiments if (e, model, task, p) in table]
            assert len(hits) == 1, (experiments, model, task, p)
            group.append((p, hits[0]))
        rows.append((label, group))
    return rows


def report(rows):
    print(f"{'setting':<28}{'placement':<16}{'n':>6}" + "".join(f"{k:>18}" for k in ORDER)
          + f"{'string null':>13}")
    for label, group in rows:
        for p, c in group:
            cells = "".join(f"{c[k]:>8} ({100 * c[k] / c['n']:5.1f}%)" for k in ORDER)
            print(f"{' '.join(label):<28}{p:<16}{c['n']:>6}{cells}{c['string_null']:>13}")


def draw(rows, out_pdf, out_png):
    plt.rcParams.update({
        "font.family": ["Liberation Sans", "DejaVu Sans"],  # Liberation Sans = Arial metrics
        "font.size": 6.5,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "xtick.major.size": 2.0,
        "xtick.labelsize": 6,
        "hatch.linewidth": 0.45,
        "pdf.fonttype": 42,
        "text.hinting": "no_hinting",
    })
    unit, group_gap, bar_h = 0.152, 0.45, 0.76  # inches per row; gaps and bars in row units
    n_rows = sum(len(g) for _, g in rows)
    span = n_rows + group_gap * (len(rows) - 1)
    W = 3.03  # ACL \columnwidth is 7.7 cm
    left, right, bottom, top = 1.06, 0.08, 0.30, 0.27
    H = bottom + top + span * unit
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, 1 - (left + right) / W, span * unit / H])

    fig_x = blended_transform_factory(fig.transFigure, ax.transData)
    seg_labels, y = [], 0.0
    for gi, (label, group) in enumerate(rows):
        y0 = y
        for p, c in group:
            yc, x = y + 0.5, 0.0
            for k in ORDER:
                w = 100.0 * c[k] / c["n"]
                if w <= 0:
                    continue
                face, hatch, tcol = STYLE[k]
                ax.barh(yc, w, left=x, height=bar_h, color=face, edgecolor="white",
                        linewidth=GAP_PT, zorder=2)
                if hatch:
                    ax.barh(yc, w, left=x, height=bar_h, color="none", edgecolor=HATCH_COLOR,
                            hatch=hatch, linewidth=0, zorder=3)
                    ax.barh(yc, w, left=x, height=bar_h, color="none", edgecolor="white",
                            linewidth=GAP_PT, zorder=4)
                bbox = dict(boxstyle="square,pad=0.1", fc=face, ec="none") if hatch else None
                t = ax.text(x + w / 2, yc, f"{c[k]:,}", ha="center", va="center", color=tcol,
                            fontsize=5.6, zorder=5, bbox=bbox)
                seg_labels.append((t, w))
                x += w
            ax.text(-1.5, yc, PLACEMENT_LABEL[p], ha="right", va="center", color=INK)
            y += 1.0
        # Group label: task in bold, model below it; centred on the group's rows.
        mid = (y0 + y) / 2
        lines = label
        step = 0.8 if len(lines) > 2 else 0.95
        first = mid - step * (len(lines) - 1) / 2
        for i, line in enumerate(lines):
            is_model = i == len(lines) - 1
            ax.text(0.012, first + i * step, line, transform=fig_x, ha="left", va="center",
                    fontweight="normal" if is_model else "bold", color=GRAY if is_model else INK,
                    fontsize=6 if is_model else 6.5)
        if gi < len(rows) - 1:
            yr = y + group_gap / 2
            ax.plot([0.012, 1 - right / W], [yr, yr], transform=fig_x, color=RULE,
                    linewidth=0.4, clip_on=False, zorder=1)
            y += group_gap

    ax.set_xlim(0, 100)
    ax.set_ylim(span, 0)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(axis="x", colors=GRAY, labelcolor=INK)
    n_all = {c["n"] for _, g in rows for _, c in g}
    assert len(n_all) == 1
    ax.set_xlabel(f"% of {n_all.pop():,} inputs per row; labels are counts",
                  fontsize=6, color=INK, labelpad=2)

    # Drop count labels that do not fit inside their segment (all counts are in the appendix).
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pct = ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]
    pad_px = 2 * LABEL_PAD_PT * fig.dpi / 72
    for t, w in seg_labels:
        if t.get_window_extent(renderer).width + pad_px > w * px_per_pct:
            t.remove()

    handles = {}
    for k in ORDER:
        face, hatch, _ = STYLE[k]
        handles[k] = Patch(facecolor=face, edgecolor=HATCH_COLOR if hatch else face, hatch=hatch,
                           linewidth=0, label=LEGEND[k])
    # ncol=3 fills column-wise; this order makes the rows read left to right in block order.
    leg = [handles[k] for k in ("donor_match", "abstain", "context_absent", "invalid",
                                "other_in_context")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.005, 0.997), ncol=3,
               frameon=False, fontsize=6, handlelength=1.3, handleheight=0.9,
               handletextpad=0.4, columnspacing=0.9, labelspacing=0.35, borderaxespad=0.0,
               borderpad=0.1)

    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=400)
    plt.close(fig)
    return W, H


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=here.parents[1],
                    help="repository root that contains experiments/ and paper/")
    ap.add_argument("--out", type=Path, default=here / "fig2_placement_outcomes.pdf")
    ap.add_argument("--png", type=Path, default=here / "fig2_placement_outcomes_preview.png")
    a = ap.parse_args()
    table = load_csv(a.root / "paper/analysis/hw3_results/figure2_counts.csv")
    check_hw2(a.root, table)
    rows = select(table)
    report(rows)
    W, H = draw(rows, a.out, a.png)
    print(f"wrote {a.out} and {a.png} ({W:.2f} x {H:.2f} in)")


if __name__ == "__main__":
    main()
