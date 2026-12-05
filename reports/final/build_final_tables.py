"""Final-report version of the INT8 results table: rules A, B and C (10% and 15%) in one table.

Reads the same committed files as scripts/build_checkpoint2_assets.py (per-video dev/test scores of FP32 and of
every ablation engine) and reuses its helpers; the Checkpoint 2 generator and its output are not changed.
Run from the repository root:  python reports/final/build_final_tables.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import build_checkpoint2_assets as CP2  # noqa: E402
from qpad import ablation as AB  # noqa: E402
from qpad.config import load_config  # noqa: E402

OUT = Path(__file__).resolve().parent / "tables" / "int8_results.tex"
METRICS = (("print_apcer_errors", "print_apcer_pct"), ("replay_apcer_errors", "replay_apcer_pct"),
           ("bpcer_errors", "bpcer_pct"))


def table(long: pd.DataFrame, ranges: pd.DataFrame, settings: pd.DataFrame, fp32: pd.DataFrame,
          rules: list[str]) -> str:
    sep = ranges[ranges.separated].set_index(["rule", "setting", "metric"]).index
    info = settings.set_index("setting")
    f = fp32.set_index("rule")
    heads = {CP2.RULE_A: r"Rule A ($\tau_{FP32}=" + f"{f.loc[CP2.RULE_A, 'threshold']:.3f}" + r"$)",
             CP2.RULE_B: "Rule B (engine dev EER)"}
    heads.update({r: f"Rule C (dev BPCER {int(round(100 * float(r.split('bpcer')[1]) / 100))}\\%)"
                  for r in rules if r.startswith("C_")})
    ncols = {r: 3 if r == CP2.RULE_A else 4 for r in rules}
    spec = "lrr" + "".join("ccc" if r == CP2.RULE_A else "cccc" for r in rules)
    out = [r"\begin{tabular}{" + spec + r"}\toprule",
           " & & & " + " & ".join(rf"\multicolumn{{{ncols[r]}}}{{c}}{{{heads[r]}}}" for r in rules) + r"\\"]
    col, rules_line = 4, []
    for r in rules:
        rules_line.append(rf"\cmidrule(lr){{{col}-{col + ncols[r] - 1}}}")
        col += ncols[r]
    out.append("".join(rules_line))
    out.append("Setting & Attack & Images & " + " & ".join(
        ("P & R & BP" if r == CP2.RULE_A else r"$\tau$ & P & R & BP") for r in rules) + r"\\\midrule")
    fp = []
    for r in rules:
        if r != CP2.RULE_A:
            fp.append(f"{f.loc[r, 'threshold']:.3f}")
        fp += [str(int(f.loc[r, c])) for c, _ in METRICS]
    out.append("FP32 baseline & -- & -- & " + " & ".join(fp) + r"\\\midrule")
    for s in settings.setting:
        g = long[long.setting == s]
        cells = []
        for r in rules:
            v = g[g.rule == r]
            if r != CP2.RULE_A:
                d = 3 if r.startswith("C_") else 2          # rule C thresholds all lie in 0.97-1.00
                lo, hi = f"{v.threshold.min():.{d}f}", f"{v.threshold.max():.{d}f}"
                cells.append(lo if lo == hi else f"{lo}--{hi}")
            for c, metric in METRICS:
                txt = CP2.rng(v[c])
                cells.append(rf"\textbf{{{txt}}}$^*$" if (r, s, metric) in sep else txt)
        name = s.replace("attack", "attack ").replace("images", "images ") if s != "natural" else "natural"
        out.append(f"{name} & {info.loc[s, 'attack_pct']:.0f}\\% & {info.loc[s, 'images']} & " + " & ".join(cells)
                   + r"\\")
    out.append(r"\bottomrule\end{tabular}")
    return "\n".join(out) + "\n"


def main() -> None:
    cfg = load_config(REPO / "configs")["int8"]
    acfg = cfg["ablation"]
    targets = [float(t) for t in acfg["bpcer_targets"]]
    dirs = CP2.result_dirs(acfg)
    settings = AB.settings_table(acfg, int(cfg["calibration_budget"]["frames_per_video"]),
                                 int(cfg["calibration_method"]["calibration_batch_size"]))
    long = AB.collect(dirs, targets)
    ranges = AB.setting_ranges(long, acfg["baseline"])
    thr = json.loads((CP2.FP32 / "threshold.json").read_text())["threshold"]
    fp32 = AB.rule_metrics(CP2.videos(CP2.FP32, "dev"), CP2.videos(CP2.FP32, "test"),
                           {CP2.RULE_A: thr, CP2.RULE_B: thr}, targets)
    rules = [CP2.RULE_A, CP2.RULE_B, *[AB.bpcer_rule(t) for t in targets]]
    OUT.write_text(table(long, ranges, settings, fp32, rules))
    print(OUT)


if __name__ == "__main__":
    main()
