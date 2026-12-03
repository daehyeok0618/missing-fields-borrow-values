"""Write the LaTeX bodies of the HW3 tables from the saved result files.

Nothing is typed in. Every number comes from
  paper/analysis/hw3_results/*.csv   (written by hw3_analysis.py, checked by `paper_tables.py hw3`)
  experiments/hw3_runs/hw3_w3_short_adjacent_v1.zip  (W3 contrasts.csv: Delta_U, Delta_type, N0 rows)
  experiments/hw3_runs/hw3_w4_name_routing.zip       (W4 metrics.csv: counts by probe condition)
The script writes only the tabular environments; captions and labels stay in acl_latex.tex.
It also estimates each table's natural width from the Times (Nimbus Roman) font metrics and
stops if a table is wider than its column.

Run from the repository root:
  python paper/analysis/hw3_tables.py [--out paper/hw3/hw3_overleaf/tables]
"""
import argparse
import csv
import io
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "paper/analysis/hw3_results"
W3_ZIP = ROOT / "experiments/hw3_runs/hw3_w3_short_adjacent_v1.zip"
W4_ZIP = ROOT / "experiments/hw3_runs/hw3_w4_name_routing.zip"
AFM_DIR = Path("/usr/share/fonts/type1/urw-base35")
TEXTWIDTH, COLUMNWIDTH, TABCOLSEP = 455.24, 219.08, 6.0  # pt, ACL 11pt
SIZE = {"footnotesize": 9.0, "scriptsize": 8.0, "small": 10.0}

QWEN, LLAMA = "Qwen2.5-1.5B-Instruct", "Llama-3.2-1B-Instruct"
SETTINGS = [  # (model header, experiment, model, task, subset, row label)
    (QWEN, "HW2", "Qwen", "Salary", "all", "Salary"),
    (QWEN, "HW2", "Qwen", "Founding Year", "all", "Founding Year"),
    (QWEN, "W5", "Qwen", "Annual Budget", "all", "Annual Budget"),
    (QWEN, "W2", "Qwen", "Wikipedia Founding Year", "original_all", r"Wikipedia$^\dagger$"),
    (QWEN, "W2", "Qwen", "Wikipedia Founding Year", "closed_book_wrong_year_or_abstention",
     r"\quad closed-book$^\dagger$"),
    (LLAMA, "W1", "Llama", "Salary", "all", "Salary"),
    (LLAMA, "W1", "Llama", "Founding Year", "all", r"Founding Year$^\dagger$"),
]
DASH = "---"


# ---------------------------------------------------------------- width estimate
def afm(name):
    widths = {}
    for line in (AFM_DIR / f"{name}.afm").read_text(errors="replace").splitlines():
        m = re.match(r"C (-?\d+) ; WX (\d+) ;", line)
        if m and int(m[1]) >= 0:
            widths[chr(int(m[1]))] = int(m[2]) / 1000
    return widths


# The width check needs the URW Times metrics (Debian/Ubuntu package fonts-urw-base35); it is skipped without them.
TIMES = afm("NimbusRoman-Regular") if AFM_DIR.exists() else None
MATH = {**{d: 0.5 for d in "0123456789"}, "+": 0.778, "-": 0.778, ".": 0.278, ",": 0.278,
        "[": 0.278, "]": 0.278, " ": 0.0}


def text_width(s, size):
    return sum(TIMES.get(ch, 0.5) for ch in s) * size


def latex_width(src, size):
    """Rough width of a cell: math mode with CM digit/sign widths, text in Times."""
    total = 0.0
    for scope in re.findall(r"\{\\(scriptsize|footnotesize|small) ([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}|(.+)", src):
        sub_size = SIZE[scope[0]] if scope[0] else size
        body = scope[1] if scope[0] else scope[2]
        for part in re.split(r"(\$[^$]*\$)", body):
            if part.startswith("$"):
                inner = part.strip("$")
                if r"\Delta" in inner:
                    total += 2.2 * sub_size
                elif r"\dagger" in inner:
                    total += 0.35 * sub_size
                else:
                    total += sum(MATH.get(ch, 0.5) for ch in inner) * sub_size
            else:
                plain = re.sub(r"\\quad ?", "\u2003", part)
                plain = re.sub(r"\\[a-zA-Z]+\{([^{}]*)\}", r"\1", plain).replace("---", "\u2014")
                plain = plain.replace("\\%", "%").replace("{", "").replace("}", "").replace("~", " ")
                total += sum(1.0 if ch == "\u2003" else TIMES.get(ch, 0.5) for ch in plain) * sub_size
    return total


def check_width(name, rows, size, limit):
    """rows: lists of cell strings; None marks a cell covered by a multicolumn."""
    if TIMES is None:
        print(f"  {name}: width check skipped (no font metrics in {AFM_DIR})")
        return None
    ncol = max(len(r) for r in rows)
    col = [0.0] * ncol
    for r in rows:
        for i, cell in enumerate(r):
            if cell is not None and not cell.startswith(r"\multicolumn"):
                col[i] = max(col[i], latex_width(cell, size))
    total = sum(col) + 2 * TABCOLSEP * (ncol - 1)
    print(f"  {name}: estimated natural width {total:.0f} pt of {limit:.0f} pt "
          f"(columns {', '.join(f'{w:.0f}' for w in col)})")
    if total > limit:
        raise SystemExit(f"{name} is too wide ({total:.0f} > {limit:.0f} pt)")
    return total


# ---------------------------------------------------------------- formatting
def read(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


def fmt(v, nd=2, sign=True):
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return f"{0:.{nd}f}" if float(s) == 0 else s  # no sign on 0.00, as in the HW2 tables


def est(x, scale=100, nd=2):
    """Point estimate in math mode: $+16.75$, $-21.96$."""
    return f"${fmt(scale * float(x), nd)}$"


def ci(lo, hi, scale=100, nd=2):
    a, b = (fmt(scale * float(v), nd, sign=False).replace("-", "$-$") for v in (lo, hi))
    return f"{{\\scriptsize [{a}, {b}]}}"


def rate(count, n, nd=1):
    return f"{100 * int(count) / int(n):.{nd}f}"


def decide(lo_hi_pairs):
    """HW2 rule: supported if every interval is above zero, reversed if every one is below."""
    if all(float(lo) > 0 for lo, _ in lo_hi_pairs):
        return "supp."
    if all(float(hi) < 0 for _, hi in lo_hi_pairs):
        return "rev."
    return "n.s."


def tabular(spec, lines):
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", *lines, "\\end{tabular}", ""])


def row(cells):
    return " & ".join(c for c in cells if c is not None) + r" \\"


# ---------------------------------------------------------------- Table 2
def table2():
    main = {(r["experiment"], r["model"], r["task"], r["subset"]): r for r in read("table2_results.csv")}
    odds = {(r["experiment"], r["model"], r["task"]): r for r in read("placement_log_odds.csv")
            if r["contrast"] == "ADJACENT - MIDDLE"}
    head = [
        ["", r"\multicolumn{2}{c}{Donor match (\%)}", None, "",
         r"\multicolumn{3}{c}{Adjacent $-$ Middle}", None, None, r"\multicolumn{2}{c}{Decision}", None],
        ["Setting", "Mid.", "Label", r"$\Delta_{\mathrm{attr}}$", r"$\Delta_C$", "Log-odds",
         r"$\Delta_{\mathrm{type}}$", "H1", "H2"],
    ]
    body, model = [], None
    for header, exp, mdl, task, subset, label in SETTINGS:
        r = main[(exp, mdl, task, subset)]
        if header != model:
            body.append([rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{header}}}}}"] + [None] * 8)
            model = header
        descriptive = r["interpretation"].startswith("descriptive")
        placement = r["delta_C"] != ""
        q, d = int(r["queried_donor_match_n"]), int(r["donor_match_n"])
        follow = f"{q}/{d}" if d < 10 else rate(q, d)
        o = odds.get((exp, mdl, task))
        h1 = DASH if descriptive else decide([(r["delta_attr_ci95_low"], r["delta_attr_ci95_high"])])
        h2 = DASH if descriptive or not placement else decide(
            [(r[f"{m}_ci95_low"], r[f"{m}_ci95_high"]) for m in ("delta_C", "delta_type")])
        top = [label, rate(r["middle_donor_match_n"], r["middle_n"]) if placement else DASH, follow,
               est(r["delta_attr"]),
               est(r["delta_C"]) if placement else DASH,
               est(o["delta_C_log_odds"], scale=1) if placement else DASH,
               est(r["delta_type"]) if placement else DASH, h1, h2]
        bottom = ["", "", "", ci(r["delta_attr_ci95_low"], r["delta_attr_ci95_high"]),
                  ci(r["delta_C_ci95_low"], r["delta_C_ci95_high"]) if placement else "",
                  ci(o["delta_C_log_odds_ci95_low"], o["delta_C_log_odds_ci95_high"], scale=1)
                  if placement else "",
                  ci(r["delta_type_ci95_low"], r["delta_type_ci95_high"]) if placement else "", "", ""]
        body += [top, bottom]
    check_width("table2_main", head + body, SIZE["footnotesize"], TEXTWIDTH)
    lines = [r"\toprule", row(head[0]),
             r"\cmidrule(lr){2-3}\cmidrule(lr){5-7}\cmidrule(l){8-9}", row(head[1]), r"\midrule"]
    for i, cells in enumerate(body):
        if cells[0].startswith(r"\multicolumn") and i:
            lines.append(r"\midrule")
        lines.append(row(cells))
    lines.append(r"\bottomrule")
    return tabular("@{}lrrrrrrll@{}", lines)


# ---------------------------------------------------------------- appendix: outcomes and controls
FIG_ROWS = [(QWEN, "Salary", [("HW2", "MIDDLE"), ("W3", "SHORT_ADJACENT"), ("HW2", "ADJACENT")], "Qwen", "Salary"),
            (QWEN, "Founding Year", [("HW2", "MIDDLE"), ("W3", "SHORT_ADJACENT"), ("HW2", "ADJACENT")],
             "Qwen", "Founding Year"),
            (QWEN, "Annual Budget", [("W5", "MIDDLE"), ("W5", "ADJACENT")], "Qwen", "Annual Budget"),
            (LLAMA, "Salary", [("W1", "MIDDLE"), ("W1", "ADJACENT")], "Llama", "Salary"),
            (LLAMA, r"Founding Year$^\dagger$", [("W1", "MIDDLE"), ("W1", "ADJACENT")], "Llama", "Founding Year")]
PLACE = {"MIDDLE": "Middle", "SHORT_ADJACENT": "Short adj.", "ADJACENT": "Adjacent"}
OUTCOME_COLS = ["abstain", "donor_match", "other_in_context", "context_absent", "invalid"]


def outcomes():
    counts = {(r["experiment"], r["model"], r["task"], r["family"], r["placement"]): r
              for r in read("figure2_counts.csv")}
    head = ["", "Abst.", "Donor", "Other", "Absent", "Inv."]
    body = []
    for header, label, cells, mdl, task in FIG_ROWS:
        body.append([rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{label}}} ({header.split('-Instruct')[0]})}}"]
                    + [None] * 5)
        for exp, p in cells:
            r = counts[(exp, mdl, task, "MISSING", p)]
            assert sum(int(r[f"{k}_n"]) for k in OUTCOME_COLS) == int(r["n"])
            body.append([PLACE[p]] + [f"{int(r[f'{k}_n']):,}" for k in OUTCOME_COLS])
    check_width("outcomes", [head] + body, SIZE["footnotesize"], COLUMNWIDTH)
    lines = [r"\toprule", row(head), r"\midrule"]
    for i, cells in enumerate(body):
        if cells[0].startswith(r"\multicolumn") and i:
            lines.append(r"\midrule")
        lines.append(row(cells))
    lines.append(r"\bottomrule")
    return tabular("@{}lrrrrr@{}", lines)


def controls():
    main = {(r["experiment"], r["model"], r["task"], r["subset"]): r for r in read("table2_results.csv")}
    head = ["Setting", "T0", "T1", "Present", r"$N_0$"]
    body, model = [], None
    for header, exp, mdl, task, subset, label in SETTINGS:
        r = main[(exp, mdl, task, subset)]
        if header != model:
            body.append([rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{header}}}}}"] + [None] * 4)
            model = header
        body.append([label] + [rate(r[f"{f}_correct"], r[f"{f}_n"]) if int(r[f"{f}_n"]) else DASH
                               for f in ("T0", "T1", "PRESENT", "N0")])
    check_width("controls", [head] + body, SIZE["footnotesize"], COLUMNWIDTH)
    lines = [r"\toprule", row(head), r"\midrule"]
    for i, cells in enumerate(body):
        if cells[0].startswith(r"\multicolumn") and i:
            lines.append(r"\midrule")
        lines.append(row(cells))
    lines.append(r"\bottomrule")
    return tabular("@{}lrrrr@{}", lines)


# ---------------------------------------------------------------- appendix: W3 position control
def position():
    with ZipFile(W3_ZIP) as z:
        w3 = {task: list(csv.DictReader(io.TextIOWrapper(z.open(f"{task}/contrasts.csv"), "utf-8")))
              for task in ("salary", "year")}
    saved = {(r["task"], r["contrast"]): r for r in read("placement_log_odds.csv")
             if r["model"] == "Qwen" and r["experiment"] in ("HW2", "W3")}
    contrasts = [("SHORT_ADJACENT - MIDDLE", r"Short adj.\ $-$ Middle"),
                 ("ADJACENT - SHORT_ADJACENT", r"Adjacent $-$ Short adj."),
                 ("ADJACENT - MIDDLE", r"Adjacent $-$ Middle")]
    head = ["Contrast", r"$\Delta_C$", "Log-odds", r"$\Delta_U$", r"$\Delta_{\mathrm{type}}$",
            r"$N_0$ $\Delta_C$"]
    body = []
    for task, title in (("salary", "Salary"), ("year", "Founding Year")):
        get = {(r["family"], r["contrast"], r["metric"]): r for r in w3[task]}
        body.append([rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}}"] + [None] * 5)
        for key, label in contrasts:
            c, u, t = (get[("MISSING", key, m)] for m in ("delta_C", "delta_U", "delta_type"))
            lo, n0 = get[("MISSING", key, "delta_C_log_odds")], get[("N0", key, "delta_C")]
            assert abs(float(c["estimate"]) - float(u["estimate"]) - float(t["estimate"])) < 1e-12
            s = saved.get((title, key))
            if s is not None:  # the saved CSV recomputed these from the raw outputs
                assert abs(float(s["delta_C"]) - float(c["estimate"])) < 1e-12
                assert abs(float(s["delta_C_log_odds"]) - float(lo["estimate"])) < 1e-12
            top = [label, est(c["estimate"]), est(lo["estimate"], scale=1),
                   est(u["estimate"]), est(t["estimate"]), est(n0["estimate"])]
            bottom = ["", ci(c["ci95_low"], c["ci95_high"]),
                      ci(lo["ci95_low"], lo["ci95_high"], scale=1), ci(u["ci95_low"], u["ci95_high"]),
                      ci(t["ci95_low"], t["ci95_high"]), ci(n0["ci95_low"], n0["ci95_high"])]
            body += [top, bottom]
    check_width("position", [head] + body, SIZE["footnotesize"], TEXTWIDTH)
    lines = [r"\toprule", row(head), r"\midrule"]
    for i, cells in enumerate(body):
        if cells[0].startswith(r"\multicolumn") and i:
            lines.append(r"\midrule")
        lines.append(row(cells))
    lines.append(r"\bottomrule")
    return tabular("@{}lrrrrr@{}", lines)


# ---------------------------------------------------------------- appendix: W4 probe
PROBE_METHODS = [("standard", "Standard"), ("name_route_propose", "R+P"),
                 ("name_route_propose_verify", "R+P+V"),
                 ("gold_route_propose_verify", "Gold R+P+V"),
                 ("name_route_schema_parser", "Schema parser")]


def probe():
    with ZipFile(W4_ZIP) as z:
        metrics = list(csv.DictReader(io.TextIOWrapper(z.open("metrics.csv"), "utf-8")))
    saved = {(r["task"], r["method"]): r for r in read("table3_by_task.csv")}
    count = defaultdict(dict)
    for r in metrics:
        if r["policy"] == "semantic" and r["count"]:
            count[r["task"]][(r["group"], r["method"])] = (int(r["count"]), int(r["n"]))
    head = ["", "basic", "other", "multi", "Present", "All"]
    body = []
    for task, title in (("salary", "Salary"), ("year", "Founding Year")):
        c = count[task]
        assert c[("all_conditions", "route_correct")] == (1152, 1152)
        body.append([rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}}"] + [None] * 5)
        for method, label in PROBE_METHODS:
            missing = [c[(g, method)] for g in ("basic_missing", "otherfield_missing", "multi_missing")]
            present = [c[(g, method)] for g in ("basic_present", "collision_present", "multi_present")]
            total = c[("all_conditions", method)]
            assert sum(k for k, _ in missing + present) == total[0] and total[1] == 1152
            assert int(saved[(title, method)]["count"]) == total[0]
            body.append([label] + [str(k) for k, _ in missing]
                        + [str(sum(k for k, _ in present)), f"{total[0]:,}"])
    check_width("probe", [head] + body, SIZE["footnotesize"], COLUMNWIDTH)
    lines = [r"\toprule", r" & \multicolumn{3}{c}{Missing} & & \\", r"\cmidrule(lr){2-4}", row(head),
             r"\midrule"]
    for i, cells in enumerate(body):
        if cells[0].startswith(r"\multicolumn") and i:
            lines.append(r"\midrule")
        lines.append(row(cells))
    lines.append(r"\bottomrule")
    return tabular("@{}lrrrrr@{}", lines)


# ---------------------------------------------------------------- appendix: confusability
def confusability():
    rows = read("entity_confusability.csv")
    get = {(r["task"], r["feature"], r["level"], r["placement"]): r for r in rows}
    levels = [("descriptor_overlap", "0", "Shared descriptors", "0"),
              ("descriptor_overlap", "1", "", "1"),
              ("descriptor_overlap", "2", "", "2"),
              ("name_jaccard", "0", "Name similarity", "0"),
              ("name_jaccard", "(0,1/3]", "", r"$(0, 1/3]$"),
              ("name_jaccard", "(1/3,1]", "", r"$(1/3, 1]$")]
    head = ["Feature", "Level", "Bases", "Middle", "Adjacent", "Bases", "Middle", "Adjacent"]
    body = []
    for feature, level, flabel, llabel in levels:
        top, bottom = [flabel, llabel], ["", ""]
        for task in ("Salary", "Founding Year"):
            m, a = get[(task, feature, level, "MIDDLE")], get[(task, feature, level, "ADJACENT")]
            assert m["n_base"] == a["n_base"]
            top += [m["n_base"], rate(m["donor_match_n"], m["n"]), rate(a["donor_match_n"], a["n"])]
            bottom += ["", ci(m["ci95_low"], m["ci95_high"], nd=1), ci(a["ci95_low"], a["ci95_high"], nd=1)]
        body += [top, bottom]
    check_width("confusability", [head] + body, SIZE["footnotesize"], TEXTWIDTH)
    lines = [r"\toprule", r" & & \multicolumn{3}{c}{Salary} & \multicolumn{3}{c}{Founding Year} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}", row(head), r"\midrule"]
    for i, cells in enumerate(body):
        if cells[0] and i:
            lines.append(r"\midrule")
        lines.append(row(cells))
    lines.append(r"\bottomrule")
    return tabular("@{}llrrrrrr@{}", lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "paper/hw3/hw3_overleaf/tables")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("table2_main", table2), ("outcomes", outcomes), ("controls", controls),
                     ("position_control", position), ("probe", probe), ("confusability", confusability)):
        (a.out / f"{name}.tex").write_text(
            "% Generated by paper/analysis/hw3_tables.py from the saved result files; do not edit.\n" + fn())
        print(f"wrote {a.out / name}.tex")


if __name__ == "__main__":
    main()
