"""Figures, tables and number macros of the Checkpoint 2 report, from result files in this repository.

Reads only committed per-video scores (no images, no GPU):
  reports/fp32_baseline/results/      FP32 dev/test video scores and the frozen threshold (notebook 05)
  reports/int8_ablation/results/      24 INT8 engines of the one-factor ablation (notebooks 08, 08b)
  reports/int8_pilot/results/         pilot diagnostics (notebooks 07, 07b, 07c)
Writes reports/checkpoint2/{figures,tables}/.

    python scripts/build_checkpoint2_assets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from qpad import ablation as AB  # noqa: E402
from qpad.config import load_config  # noqa: E402
from qpad.plotting import NEUTRAL, _plt, finalize, save_figure  # noqa: E402

FP32 = REPO / "reports/fp32_baseline/results"
ABL = REPO / "reports/int8_ablation/results"
PILOT = REPO / "reports/int8_pilot/results"
OUT = REPO / "reports/checkpoint2"
SETTING_COLORS = {"natural": "#2a78d6", "attack0": "#eb6834", "images20": "#1baf7a"}
SETTING_STYLES = {"natural": "-", "attack0": "--", "images20": ":"}
SETTING_LABELS = {"natural": "INT8 natural (67% attack, 600 img.)", "attack0": "INT8 0% attack",
                  "images20": "INT8 20 images"}
RULE_A, RULE_B = "A_fp32", "B_dev_eer"


def videos(d: Path, split: str) -> pd.DataFrame:
    return pd.read_csv(d / f"{split}_video_scores.csv", dtype={"video_id": str})


def result_dirs(acfg) -> dict[tuple[str, int], Path]:
    dirs = {(s, seed): ABL / f"int8_entropy_{s}_s{seed}" for s in acfg["settings"] for seed in acfg["seeds"]}
    missing = [str(d) for d in dirs.values() if not (d / "metrics.json").is_file()]
    if missing:
        raise FileNotFoundError(f"missing ablation results: {missing}")
    return dirs


def det_points(v: pd.DataFrame, attack: str) -> tuple[np.ndarray, np.ndarray]:
    """APCER and BPCER at every candidate threshold (score >= t means bona fide)."""
    bona = np.sort(v.loc[v["class"] == "bona_fide", "score"].to_numpy())
    att = np.sort(v.loc[v["class"] == attack, "score"].to_numpy())
    t = np.unique(np.r_[bona, att, 1.01])
    apcer = 1 - np.searchsorted(att, t, side="left") / len(att)
    bpcer = np.searchsorted(bona, t, side="left") / len(bona)
    return apcer, bpcer


def operating_point(v: pd.DataFrame, attack: str, thr: float) -> tuple[float, float]:
    a = v.loc[v["class"] == attack, "score"].to_numpy()
    b = v.loc[v["class"] == "bona_fide", "score"].to_numpy()
    return float((a >= thr).mean()), float((b < thr).mean())


def fig_det(dirs, thr_fp32: float, thresholds: pd.DataFrame) -> dict:
    from statistics import NormalDist

    plt = _plt()
    floor = 0.002
    probit = np.vectorize(lambda p: NormalDist().inv_cdf(float(np.clip(p, floor, 1 - floor))))
    ticks = [0.5, 1, 2, 5, 10, 20]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    fp32_test = videos(FP32, "test")
    for ax, attack in zip(axes, ("print", "replay")):
        a, b = det_points(fp32_test, attack)
        ax.plot(probit(b), probit(a), color="#0b0b0b", lw=1.6, ls="-.", label="FP32", zorder=4)
        for s in SETTING_COLORS:
            for i, seed in enumerate(sorted({k[1] for k in dirs})):
                v = videos(dirs[(s, seed)], "test")
                a, b = det_points(v, attack)
                ax.plot(probit(b), probit(a), color=SETTING_COLORS[s], ls=SETTING_STYLES[s], lw=1.0, alpha=0.9,
                        label=SETTING_LABELS[s] if i == 0 else None)
                rule = {"natural": RULE_A, "attack0": RULE_B}.get(s)
                if rule:
                    thr = thr_fp32 if rule == RULE_A else float(
                        thresholds[(thresholds.setting == s) & (thresholds.seed == seed)][rule].iloc[0])
                    pa, pb = operating_point(v, attack, thr)
                    ax.scatter(probit(pb), probit(pa), s=26, marker="o" if rule == RULE_A else "X",
                               color=SETTING_COLORS[s], edgecolor="white", linewidth=0.6, zorder=5,
                               label=("rule A point, natural" if rule == RULE_A else "rule B point, 0% attack")
                               if i == 0 else None)
        pa, pb = operating_point(fp32_test, attack, thr_fp32)
        ax.scatter(probit(pb), probit(pa), s=34, marker="s", color="#0b0b0b", edgecolor="white", zorder=6,
                   label="FP32 at $\\tau_{FP32}$")
        ax.set_xticks(probit(np.array(ticks) / 100), [f"{t:g}" for t in ticks])
        ax.set_yticks(probit(np.array(ticks) / 100), [f"{t:g}" for t in ticks])
        lim = probit(np.array([0.003, 0.30]))
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        finalize(ax, f"{attack.capitalize()} attacks (test)", "BPCER (%)", f"{attack.capitalize()} APCER (%)",
                 legend=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    return save_figure(fig, OUT / "figures", "det_fp32_int8",
                       "DET curves on the test set (probit axes): FP32 and INT8 engines of three calibration "
                       "settings, three seeds each. The curves overlap; what moves is the operating point.")


def fig_ablation(long: pd.DataFrame, table: pd.DataFrame, lines, fp32_replay: float) -> dict:
    plt = _plt()
    info = table.set_index("setting")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True,
                             gridspec_kw={"width_ratios": [len(lines["attack_share"]), len(lines["images"])]})
    rules = ((RULE_A, "#2a78d6", "o", "rule A: fixed FP32 threshold"),
             (RULE_B, "#eb6834", "X", "rule B: engine's own dev-EER threshold"))
    for ax, line in zip(axes, ("attack_share", "images")):
        levels = lines[line]
        for off, (rule, color, marker, label) in zip((-0.12, 0.12), rules):
            for i, s in enumerate(levels):
                v = long[(long.setting == s) & (long.rule == rule)]["replay_apcer_pct"].to_numpy()
                ax.vlines(i + off, v.min(), v.max(), color=color, lw=2)
                ax.scatter(np.full(len(v), i + off), v, s=18, marker=marker, color=color, edgecolor="white",
                           linewidth=0.5, zorder=3, label=label if i == 0 else None)
        ax.axhline(fp32_replay, color="#0b0b0b", ls="-.", lw=1.0, label="FP32 model")
        xl = [f"{info.loc[s, 'attack_pct']:.0f}%" if line == "attack_share" else f"{info.loc[s, 'images']}"
              for s in levels]
        ax.set_xticks(range(len(levels)), xl)
        finalize(ax, "Attack share (600 images)" if line == "attack_share" else "Calibration images",
                 "Attack images in calibration set" if line == "attack_share" else "Images (67% attack; 50% at 20)",
                 "Replay APCER (%)", legend=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
    return save_figure(fig, OUT / "figures", "ablation_replay",
                       "Test replay APCER of every ablation engine (dots: seeds 1-3, bar: range). Under the fixed "
                       "threshold no setting leaves the natural range; under rule B, 0% attack does.")


def rng(v: pd.Series) -> str:
    lo, hi = int(v.min()), int(v.max())
    return f"{lo}" if lo == hi else f"{lo}--{hi}"


def results_table(long: pd.DataFrame, ranges: pd.DataFrame, table: pd.DataFrame, fp32: pd.DataFrame) -> str:
    sep = ranges[ranges.separated].set_index(["rule", "setting", "metric"]).index
    info = table.set_index("setting")
    f = fp32.set_index("rule")
    rows = [r"\begin{tabular}{lrr ccc c ccc}\toprule",
            r" & & & \multicolumn{3}{c}{Rule A ($\tau_{FP32}=" + f"{f.loc[RULE_A, 'threshold']:.3f}" + r"$)} & "
            r"\multicolumn{4}{c}{Rule B (engine's own dev EER)}\\",
            r"\cmidrule(lr){4-6}\cmidrule(lr){7-10}",
            r"Setting & Attack & Images & Print & Replay & BPCER & $\tau$ & Print & Replay & BPCER\\\midrule",
            r"FP32 baseline & -- & -- & " + " & ".join(str(int(f.loc[RULE_A, c])) for c in
                                                     ("print_apcer_errors", "replay_apcer_errors", "bpcer_errors"))
            + f" & {f.loc[RULE_B, 'threshold']:.3f} & " + " & ".join(
                str(int(f.loc[RULE_B, c])) for c in ("print_apcer_errors", "replay_apcer_errors", "bpcer_errors"))
            + r"\\\midrule"]
    for s in table.setting:
        g = long[long.setting == s]
        cells = []
        for rule in (RULE_A, RULE_B):
            r = g[g.rule == rule]
            if rule == RULE_B:
                cells.append(f"{r.threshold.min():.2f}--{r.threshold.max():.2f}")
            for c, metric in (("print_apcer_errors", "print_apcer_pct"), ("replay_apcer_errors", "replay_apcer_pct"),
                              ("bpcer_errors", "bpcer_pct")):
                txt = rng(r[c])
                cells.append(rf"\textbf{{{txt}}}$^*$" if (rule, s, metric) in sep else txt)
        name = s.replace("attack", "attack ").replace("images", "images ") if s != "natural" else "natural (baseline)"
        rows.append(f"{name} & {info.loc[s, 'attack_pct']:.0f}\\% & {info.loc[s, 'images']} & " + " & ".join(cells)
                    + r"\\")
    rows += [r"\bottomrule\end{tabular}"]
    return "\n".join(rows) + "\n"


def macros(values: dict[str, str]) -> str:
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in values.items())


def main() -> None:
    cfg = load_config(REPO / "configs")["int8"]
    acfg = cfg["ablation"]
    targets = [float(t) for t in acfg["bpcer_targets"]]
    dirs = result_dirs(acfg)
    table = AB.settings_table(acfg, int(cfg["calibration_budget"]["frames_per_video"]),
                              int(cfg["calibration_method"]["calibration_batch_size"]))
    long = AB.collect(dirs, targets)
    ranges = AB.setting_ranges(long, acfg["baseline"])
    thr_fp32 = json.loads((FP32 / "threshold.json").read_text())["threshold"]
    fp32 = AB.rule_metrics(videos(FP32, "dev"), videos(FP32, "test"), {RULE_A: thr_fp32, RULE_B: thr_fp32}, targets)
    thresholds = long.pivot_table(index=["setting", "seed"], columns="rule", values="threshold").reset_index()

    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables/int8_results.tex").write_text(results_table(long, ranges, table, fp32))
    print(fig_det(dirs, thr_fp32, thresholds)["pdf"])
    fp32_replay = float(fp32.set_index("rule").loc[RULE_A, "replay_apcer_pct"])
    print(fig_ablation(long, table, acfg["lines"], fp32_replay)["pdf"])

    # Numbers quoted in the text.
    n_test = int((videos(FP32, "test")["class"] == "replay").sum())
    a = long[long.rule == RULE_A]
    spread = long.groupby("rule").threshold.agg(lambda t: t.max() - t.min())
    b0 = long[(long.rule == RULE_B) & (long.setting == "attack0")]
    bn = long[(long.rule == RULE_B) & (long.setting == "natural")]
    c10, c15 = AB.bpcer_rule(targets[0]), AB.bpcer_rule(targets[1])
    # Persistent and borderline test replay errors over all 24 engines at the fixed threshold.
    acc = pd.DataFrame({k: videos(d, "test").set_index("video_id").score >= thr_fp32 for k, d in dirs.items()})
    meta = videos(FP32, "test").set_index("video_id")
    n_acc = acc.sum(axis=1)
    rep = meta["class"] == "replay"
    always = rep & (n_acc == len(dirs))
    some = rep & (n_acc > 0) & (n_acc < len(dirs))
    # Rule B: the dev-EER threshold equals the second-lowest bona fide development score.
    second_low = {k: float(np.sort(videos(d, "dev").query("`class` == 'bona_fide'").score)[1]) for k, d in dirs.items()}
    matches = sum(abs(second_low[(r.setting, r.seed)] - r.threshold) < 1e-9
                  for r in long[long.rule == RULE_B].itertuples())
    # Extra attacks accepted by 0%-attack engines under rule B, against natural of the same seed.
    extra = []
    for seed in acfg["seeds"]:
        def accepted(s):
            v = videos(dirs[(s, seed)], "test")
            t = float(long[(long.setting == s) & (long.seed == seed) & (long.rule == RULE_B)].threshold.iloc[0])
            return set(v[(v.score >= t) & (v["class"] != "bona_fide")].video_id)
        extra.append(len(accepted("attack0") - accepted("natural")))
    dev_fp32 = videos(FP32, "dev").query("`class` == 'bona_fide'").score
    test_fp32 = videos(FP32, "test").query("`class` == 'bona_fide'").score
    prec = pd.read_csv(PILOT / "diagnostics/precision_summary.csv").set_index("precision")
    noise = json.loads((PILOT / "diagnostics/rebuild_noise.json").read_text())
    shifts = AB.score_shifts_vs_baseline(dirs, acfg["baseline"])
    attacks = shifts[shifts["class"] != "bona_fide"]
    f = fp32.set_index("rule")
    pct = lambda x: f"{x:.1f}\\%"  # noqa: E731
    vals = {
        "QPADNumEngines": str(len(dirs)), "QPADNumSeeds": str(len(acfg["seeds"])),
        "QPADNumSettings": str(len(acfg["settings"])), "QPADNTest": str(n_test),
        "QPADFPThr": f"{thr_fp32:.3f}",
        "QPADAPrint": f"{a.print_apcer_pct.min():.1f}--{a.print_apcer_pct.max():.1f}\\%",
        "QPADAReplay": f"{a.replay_apcer_pct.min():.1f}--{a.replay_apcer_pct.max():.1f}\\%",
        "QPADABPCER": f"{a.bpcer_pct.min():.1f}--{a.bpcer_pct.max():.1f}\\%",
        "QPADFPPrint": pct(f.loc[RULE_A, "print_apcer_pct"]), "QPADFPReplay": pct(fp32_replay),
        "QPADFPBPCER": pct(f.loc[RULE_A, "bpcer_pct"]),
        "QPADSpreadB": f"{spread[RULE_B]:.2f}", "QPADSpreadCten": f"{spread[c10]:.3f}",
        "QPADSpreadCfifteen": f"{spread[c15]:.3f}",
        "QPADBzeroThr": f"{b0.threshold.min():.2f}--{b0.threshold.max():.2f}",
        "QPADBnatThr": f"{bn.threshold.min():.2f}--{bn.threshold.max():.2f}",
        "QPADBzeroReplay": f"{b0.replay_apcer_pct.min():.1f}--{b0.replay_apcer_pct.max():.1f}\\%",
        "QPADBnatReplay": f"{bn.replay_apcer_pct.min():.1f}--{bn.replay_apcer_pct.max():.1f}\\%",
        "QPADBzeroPrint": f"{b0.print_apcer_pct.min():.1f}--{b0.print_apcer_pct.max():.1f}\\%",
        "QPADBzeroBPCER": f"{b0.bpcer_pct.min():.1f}--{b0.bpcer_pct.max():.1f}\\%",
        "QPADBzeroExtra": f"{min(extra)}--{max(extra)}",
        "QPADBSecondLow": f"{matches}/{len(dirs)}",
        "QPADCtenThr": f"{long[long.rule == c10].threshold.min():.3f}--{long[long.rule == c10].threshold.max():.3f}",
        "QPADCtenBPCER": f"{long[long.rule == c10].bpcer_pct.min():.1f}--{long[long.rule == c10].bpcer_pct.max():.1f}\\%",
        "QPADCfifteenBPCER": f"{long[long.rule == c15].bpcer_pct.min():.1f}--{long[long.rule == c15].bpcer_pct.max():.1f}\\%",
        "QPADCtenFPBPCER": f"{int(f.loc[c10, 'bpcer_errors'])}/{n_test}",
        "QPADCfifteenFPBPCER": f"{int(f.loc[c15, 'bpcer_errors'])}/{n_test}",
        "QPADDevBonaTen": f"{dev_fp32.quantile(0.10):.3f}", "QPADTestBonaTen": f"{test_fp32.quantile(0.10):.3f}",
        "QPADAlwaysReplay": str(int(always.sum())),
        "QPADAlwaysPhoneTwo": str(int((always & (meta.phone == 2)).sum())),
        "QPADAlwaysSessionOne": str(int((always & (meta.session == 1)).sum())),
        "QPADSomeReplay": str(int(some.sum())),
        "QPADSomeFPMin": f"{meta.loc[some, 'score'].min():.2f}", "QPADSomeFPMax": f"{meta.loc[some, 'score'].max():.2f}",
        "QPADPrecInt": f"{int(prec.loc['INT8', 'layers'])}",
        "QPADPrecAll": f"{int(prec.layers.sum())}",
        "QPADRebuildReplayPP": f"{noise['metric_movement_pp']['replay_apcer']:.2f}",
        "QPADRebuildFlips": str(noise["videos_with_decision_flip"]),
        "QPADRebuildMaxMove": f"{noise['max_score_movement']:.3f}",
        "QPADShiftMaxMean": f"{shifts.mean_delta.abs().max():.3f}",
        "QPADShiftZeroReplay": "{:.3f} to {:.3f}".format(*attacks[(attacks.setting == "attack0") & (
            attacks["class"] == "replay")].mean_delta.agg(["min", "max"])),
        "QPADShiftMaxVideoSmall": f"{shifts[shifts.setting == 'images20'].max_abs_delta.max():.2f}",
        "QPADShiftMaxVideoForty": f"{shifts[shifts.setting == 'attack40'].max_abs_delta.max():.2f}",
    }
    (OUT / "tables/cp2_values.tex").write_text("% Generated by scripts/build_checkpoint2_assets.py; do not edit.\n"
                                               + macros(vals))
    sep = ranges[ranges.separated & ranges.rule.isin([RULE_A, c10, c15])
                 & ranges.metric.isin(["print_apcer_pct", "replay_apcer_pct", "bpcer_pct"])]
    print(sep[["rule", "setting", "metric", "min", "max", "baseline_min", "baseline_max"]].to_string(index=False))
    for k, v in vals.items():
        print(f"{k:22s} {v}")


if __name__ == "__main__":
    main()
