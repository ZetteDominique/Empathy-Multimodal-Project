"""End-to-end telemetry flattening, mixed-effects statistical analysis, and publication plots.

Usage:
  python analysis/analyze.py                              # analyze data/raw/*.jsonl -> data/processed/
  python analysis/analyze.py --input-dir path --out-dir p # custom paths
  python analysis/analyze.py --demo-synthetic 24          # generate synthetic study data & test pipeline
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import statsmodels.formula.api as smf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed"

CONDITION_ORDER = ["control", "verbal", "implicit"]
CONDITION_LABELS = {
    "control": "Control\n(Neutral)",
    "verbal": "Verbal\nSympathy",
    "implicit": "Implicit\nReadability",
}


def load_jsonl_files(raw_dir: Path, include_demo: bool = False) -> list[dict]:
    records: list[dict] = []
    if not raw_dir.exists():
        return records
    demo_sessions: set[str] = set()
    all_rows: list[dict] = []
    for path in sorted(raw_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "session_start" and rec.get("demo_mode"):
                demo_sessions.add(str(rec.get("session_id")))
            all_rows.append(rec)
    for rec in all_rows:
        if not include_demo and (
            str(rec.get("session_id")) in demo_sessions or rec.get("expertise_group") == "demo"
        ):
            continue
        records.append(rec)
    return records


def build_tables(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Flatten JSONL event stream into (trials_df, blocks_df, interventions_df)."""
    by_session: dict[str, list[dict]] = {}
    for rec in records:
        by_session.setdefault(str(rec.get("session_id")), []).append(rec)

    trial_rows: list[dict] = []
    block_rows: list[dict] = []
    interv_rows: list[dict] = []

    for sid, evs in by_session.items():
        evs.sort(key=lambda r: (r.get("t_session_ms", 0), r.get("ts_utc", "")))
        pid = evs[0].get("participant_id")
        # Resolve final expertise group (after pretest if initially pending)
        exp_group = "unknown"
        cond_order: list[str] = []
        pretest_score = None
        for r in evs:
            eg = r.get("expertise_group")
            if eg in ("novice", "intermediate"):
                exp_group = eg
            if r.get("condition_order"):
                cond_order = list(r["condition_order"])
            if r.get("event") == "pretest_submitted":
                pretest_score = r.get("pretest_score")

        # Preference rankings keyed by condition
        cond_ranks: dict[str, int] = {}
        for r in evs:
            if r.get("event") == "preference":
                cr = r.get("condition_ranking") or {}
                for rank_key, cond_val in cr.items():
                    if rank_key.startswith("rank_"):
                        cond_ranks[cond_val] = int(rank_key.split("_")[1])

        # Group events by (block, task_id, trial_index) for study blocks (block >= 1)
        trial_groups: dict[tuple[int, str, int], list[dict]] = {}
        block_groups: dict[int, list[dict]] = {}
        for r in evs:
            blk = int(r.get("block") or 0)
            if blk >= 1:
                block_groups.setdefault(blk, []).append(r)
                tid = r.get("task_id")
                tidx = int(r.get("trial_index") or 0)
                if tid:
                    trial_groups.setdefault((blk, tid, tidx), []).append(r)

        # Build interventions table & trial summaries
        for (blk, tid, tidx), tevs in sorted(trial_groups.items()):
            cond = tevs[0].get("condition")
            tset = tevs[0].get("task_set")
            task_end = next((e for e in reversed(tevs) if e.get("event") == "task_end"), None)
            frust_ev = next(
                (e for e in tevs if e.get("event") == "questionnaire" and e.get("instrument") == "task_frustration"),
                None,
            )
            dismisses = [e for e in tevs if e.get("event") == "intervention_dismissed"]
            mutes = [e for e in tevs if e.get("event") == "assistant_muted"]
            voice_toggles = [e for e in tevs if e.get("event") == "voice_toggled"]
            voice_replays = [e for e in tevs if e.get("event") == "voice_replayed"]
            intervs = [e for e in tevs if e.get("event") == "intervention_shown"]
            struggles = [e for e in tevs if e.get("event") == "struggle_detected"]
            recoveries = [e for e in tevs if e.get("event") == "post_intervention_recovery"]
            runs = [e for e in tevs if e.get("event") == "run"]

            # Pre/post-intervention multimodal reactions & per-intervention effectiveness
            post_gaze_away: list[int] = []
            post_brow: list[float] = []
            brow_deltas: list[float] = []
            dismiss_by_id = {d.get("message_id"): d for d in dismisses if d.get("message_id")}
            rec_by_id = {r.get("last_intervention_id"): r for r in recoveries if r.get("last_intervention_id")}

            for iv in intervs:
                iv_t = iv.get("t_session_ms") or 0
                mid = iv.get("message_id")
                d = dismiss_by_id.get(mid) if mid else None
                rec_ev = rec_by_id.get(mid) if mid else None

                pre_b = [
                    float(e["brow_down_score"])
                    for e in tevs
                    if (iv_t - 5_000) <= (e.get("t_session_ms") or 0) <= iv_t
                    and e.get("brow_down_score") is not None
                ]
                iv_post_b: list[float] = []
                for e in tevs:
                    et = e.get("t_session_ms") or 0
                    if iv_t < et <= iv_t + 10_000:
                        if e.get("looking_at_screen") is not None:
                            post_gaze_away.append(0 if e["looking_at_screen"] else 1)
                        if e.get("brow_down_score") is not None:
                            bval = float(e["brow_down_score"])
                            post_brow.append(bval)
                            iv_post_b.append(bval)

                pre_b_mean = round(float(np.mean(pre_b)), 3) if pre_b else None
                post_b_mean = round(float(np.mean(iv_post_b)), 3) if iv_post_b else None
                b_delta = round(post_b_mean - pre_b_mean, 3) if (pre_b_mean is not None and post_b_mean is not None) else None
                if b_delta is not None:
                    brow_deltas.append(b_delta)

                # Did the very next compile/run after this intervention pass?
                next_run = next((r for r in runs if (r.get("t_session_ms") or 0) > iv_t), None)
                next_run_passed = (next_run.get("outcome") == "pass") if next_run is not None else None

                interv_rows.append({
                    "participant_id": pid,
                    "session_id": sid,
                    "expertise_group": exp_group,
                    "block": blk,
                    "condition": cond,
                    "task_id": tid,
                    "trial_index": tidx,
                    "t_session_ms": iv_t,
                    "trigger": iv.get("trigger"),
                    "severity": iv.get("severity"),
                    "clue_level": iv.get("clue_level", 0),
                    "target_line": iv.get("target_line"),
                    "message_id": mid,
                    "spoke_tts": iv.get("spoke_tts"),
                    "tts_voice": iv.get("tts_voice"),
                    "adaptation_level": iv.get("adaptation_level", 0),
                    "dismissed": d is not None,
                    "dismiss_latency_ms": d.get("dismiss_latency_ms") if d else None,
                    "recovery_latency_ms": rec_ev.get("recovery_latency_ms") if rec_ev else None,
                    "next_run_passed": next_run_passed,
                    "looking_at_screen": iv.get("looking_at_screen"),
                    "pre_brow_down": pre_b_mean,
                    "post_brow_down": post_b_mean,
                    "brow_delta": b_delta,
                })

            all_brow = [float(e["brow_down_score"]) for e in tevs if e.get("brow_down_score") is not None]
            latencies = [d["dismiss_latency_ms"] for d in dismisses if d.get("dismiss_latency_ms") is not None]
            rec_lats = [r["recovery_latency_ms"] for r in recoveries if r.get("recovery_latency_ms") is not None]
            voice_off = any(vt.get("tts_enabled") is False for vt in voice_toggles)
            trig_counts = (task_end.get("trigger_counts") or {}) if task_end else {}

            trial_rows.append({
                "participant_id": pid,
                "session_id": sid,
                "expertise_group": exp_group,
                "pretest_score": pretest_score,
                "condition_order": ">".join(cond_order),
                "block": blk,
                "condition": cond,
                "task_id": tid,
                "task_set": tset,
                "trial_index": tidx,
                "solved": bool(task_end.get("solved")) if task_end else False,
                "timed_out": bool(task_end.get("timed_out")) if task_end else False,
                "skipped": bool(task_end.get("skipped")) if task_end else False,
                "time_on_task_sec": task_end.get("time_on_task_sec") if task_end else None,
                "time_to_first_compile_pass_sec": task_end.get("time_to_first_compile_pass_sec") if task_end else None,
                "n_runs": task_end.get("n_runs", len(runs)) if task_end else len(runs),
                "n_compile_errors": task_end.get("n_compile_errors", 0) if task_end else 0,
                "n_logic_mismatches": task_end.get("n_logic_mismatches", 0) if task_end else 0,
                "n_runtime_errors": task_end.get("n_runtime_errors", 0) if task_end else 0,
                "n_timeouts": task_end.get("n_timeouts", 0) if task_end else 0,
                "max_fail_streak": task_end.get("max_fail_streak", 0) if task_end else 0,
                "max_clue_level_reached": task_end.get("max_clue_level_reached", 0) if task_end else 0,
                "n_struggles": len(struggles),
                "n_interventions": len(intervs),
                "error_quotient": task_end.get("error_quotient") if task_end else None,
                "n_undos": task_end.get("n_undos", 0) if task_end else 0,
                "total_chars_inserted": task_end.get("total_chars_inserted", 0) if task_end else 0,
                "total_chars_deleted": task_end.get("total_chars_deleted", 0) if task_end else 0,
                "n_code_resets": task_end.get("n_code_resets", 0) if task_end else 0,
                "paste_count": task_end.get("paste_count", 0) if task_end else 0,
                "blur_count": task_end.get("blur_count", 0) if task_end else 0,
                "muted": bool(task_end.get("muted")) if task_end else (len(mutes) > 0),
                "n_mutes": len(mutes),
                "voice_turned_off": voice_off,
                "n_voice_toggles": len(voice_toggles),
                "n_voice_replays": len(voice_replays),
                "n_dismisses": len(dismisses),
                "mean_dismiss_latency_ms": round(float(np.mean(latencies)), 1) if latencies else None,
                "mean_recovery_latency_ms": round(float(np.mean(rec_lats)), 1) if rec_lats else None,
                "n_vocal_sighs": trig_counts.get("vocal_sigh", sum(1 for iv in intervs if iv.get("trigger") == "vocal_sigh")),
                "n_vocal_exclamations": trig_counts.get("vocal_exclamation", sum(1 for iv in intervs if iv.get("trigger") == "vocal_exclamation")),
                "n_facial_frustrations": trig_counts.get("facial_frustration", sum(1 for iv in intervs if iv.get("trigger") == "facial_frustration")),
                "task_gaze_away_sec": task_end.get("gaze_away_sec") if task_end else None,
                "task_longest_gaze_away_sec": task_end.get("longest_gaze_away_sec") if task_end else None,
                "task_gaze_streak_count": task_end.get("gaze_away_streak_count") if task_end else None,
                "task_mean_brow_down": round(float(np.mean(all_brow)), 3) if all_brow else None,
                "task_max_brow_down": round(float(np.max(all_brow)), 3) if all_brow else None,
                "task_speech_sec": task_end.get("audio_speech_sec") if task_end else None,
                "post_interv_gaze_away_rate": round(float(np.mean(post_gaze_away)), 3) if post_gaze_away else None,
                "mean_post_interv_brow_down": round(float(np.mean(post_brow)), 3) if post_brow else None,
                "mean_brow_delta": round(float(np.mean(brow_deltas)), 3) if brow_deltas else None,
                "task_frustration": (frust_ev.get("responses") or {}).get("task_frustration") if frust_ev else None,
            })

        # Build block-level rows (combining surveys + aggregated behavioral metrics)
        for blk, bevs in sorted(block_groups.items()):
            cond = bevs[0].get("condition")
            pre_sam = next(
                (e for e in bevs if e.get("event") == "questionnaire" and e.get("instrument") == "pre_block_sam"),
                None,
            )
            survey = next(
                (e for e in bevs if e.get("event") == "questionnaire" and e.get("instrument") == "block_survey"),
                None,
            )
            resp = (survey.get("responses") or {}) if survey else {}
            pre_r = (pre_sam.get("responses") or {}) if pre_sam else {}

            def mean_keys(keys: list[str]) -> float | None:
                vals = [resp[k] for k in keys if k in resp and resp[k] is not None]
                return round(float(np.mean(vals)), 3) if vals else None

            blk_trials = [t for t in trial_rows if t["session_id"] == sid and t["block"] == blk]
            times = [t["time_on_task_sec"] for t in blk_trials if t["time_on_task_sec"] is not None]
            pre_v, post_v = pre_r.get("sam_valence"), resp.get("post_valence")
            pre_a, post_a = pre_r.get("sam_arousal"), resp.get("post_arousal")

            block_rows.append({
                "participant_id": pid,
                "session_id": sid,
                "expertise_group": exp_group,
                "pretest_score": pretest_score,
                "block": blk,
                "condition": cond,
                "pre_valence": pre_v,
                "pre_arousal": pre_a,
                "post_valence": post_v,
                "post_arousal": post_a,
                "valence_delta": (post_v - pre_v) if (pre_v is not None and post_v is not None) else None,
                "arousal_delta": (post_a - pre_a) if (pre_a is not None and post_a is not None) else None,
                "pets_mean": mean_keys(["pets_1", "pets_2", "pets_3", "pets_4"]),
                "intrusiveness_mean": mean_keys(["intrus_1", "intrus_2", "intrus_3", "annoy_1"]),
                "annoy_direct": resp.get("annoy_1"),
                "tlx_mental": resp.get("tlx_mental"),
                "tlx_effort": resp.get("tlx_effort"),
                "tlx_frustration": resp.get("tlx_frustration"),
                "cl_extraneous": resp.get("cl_extraneous"),
                "useful_1": resp.get("useful_1"),
                "wtc_1": resp.get("wtc_1"),
                "mc_verbal": resp.get("mc_verbal"),
                "mc_implicit": resp.get("mc_implicit"),
                "block_solved_rate": float(np.mean([t["solved"] for t in blk_trials])) if blk_trials else None,
                "block_time_mean": float(np.mean(times)) if times else None,
                "block_interventions": int(sum(t["n_interventions"] for t in blk_trials)),
                "block_muted": any(t["muted"] for t in blk_trials),
                "preference_rank": cond_ranks.get(cond),
                "comment": survey.get("comment", "") if survey else "",
            })

    return pd.DataFrame(trial_rows), pd.DataFrame(block_rows), pd.DataFrame(interv_rows)


def _cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    sd = np.std(diff, ddof=1)
    return float(np.mean(diff) / sd) if sd > 1e-9 else 0.0


def run_statistics(trials_df: pd.DataFrame, blocks_df: pd.DataFrame) -> str:
    lines: list[str] = ["=== EMPATHY Study Statistical Analysis Report ===", ""]
    if blocks_df.empty:
        lines.append("No completed study blocks found.")
        return "\n".join(lines)

    n_part = blocks_df["participant_id"].nunique()
    grp_counts = blocks_df.drop_duplicates("participant_id")["expertise_group"].value_counts().to_dict()
    lines.append(f"Participants: N = {n_part}  |  Groups: {grp_counts}")
    lines.append(f"Completed blocks: {len(blocks_df)}  |  Study trials: {len(trials_df)}")
    lines.append("")

    dvs = [
        ("intrusiveness_mean", "Annoyance / Intrusiveness (1-7)"),
        ("pets_mean", "Perceived Empathy — PETS (1-7)"),
        ("cl_extraneous", "Extraneous Cognitive Load (1-7)"),
        ("tlx_frustration", "Frustration — NASA-TLX (1-7)"),
        ("wtc_1", "Willingness to Continue (1-7)"),
        ("mc_verbal", "Manipulation Check: Verbal (1-7)"),
        ("mc_implicit", "Manipulation Check: Implicit UI (1-7)"),
        ("block_solved_rate", "Solve Rate (0-1)"),
        ("block_time_mean", "Mean Time-to-Solve (sec)"),
    ]

    # 1. Descriptive summary table
    lines.append("--- 1. Descriptives (Mean ± SD by Expertise x Condition) ---")
    for col, label in dvs:
        if col not in blocks_df.columns or blocks_df[col].dropna().empty:
            continue
        lines.append(f"\n[{label}]")
        grp = blocks_df.groupby(["expertise_group", "condition"])[col].agg(["count", "mean", "std"])
        lines.append(grp.round(3).to_string())

    # 2. Linear Mixed-Effects Models: DV ~ Condition * Expertise + (1 | participant_id)
    lines.append("\n\n--- 2. Linear Mixed-Effects Models (DV ~ Condition * Expertise + (1|participant)) ---")
    primary_dvs = ["intrusiveness_mean", "annoy_direct", "pets_mean", "cl_extraneous", "wtc_1"]
    for dv in primary_dvs:
        sub = blocks_df.dropna(subset=[dv, "condition", "expertise_group", "participant_id"]).copy()
        sub = sub[sub["expertise_group"].isin(["novice", "intermediate"])]
        if len(sub) < 12 or sub["expertise_group"].nunique() < 2 or sub["condition"].nunique() < 2:
            lines.append(f"\n[{dv}] Skipped LMM (insufficient data or groups: n={len(sub)}).")
            continue
        formula = f"{dv} ~ C(condition, Treatment('control')) * C(expertise_group, Treatment('novice'))"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = smf.mixedlm(formula, sub, groups=sub["participant_id"]).fit(reml=True)
            lines.append(f"\n[{dv}] (n={len(sub)}, groups={sub['participant_id'].nunique()})")
            coef_df = pd.DataFrame({
                "coef": model.fe_params,
                "se": model.bse_fe,
                "z": model.tvalues[model.fe_params.index],
                "p": model.pvalues[model.fe_params.index],
            })
            lines.append(coef_df.round(4).to_string())
        except Exception as exc:
            lines.append(f"\n[{dv}] MixedLM error: {exc}")

    # 3. Within-group Holm-corrected paired contrasts (Verbal vs Implicit, Verbal vs Control, Implicit vs Control)
    lines.append("\n\n--- 3. Pairwise Paired Contrasts Within Each Expertise Group (Holm-corrected) ---")
    pairs = [("verbal", "implicit"), ("verbal", "control"), ("implicit", "control")]
    for dv in ["intrusiveness_mean", "pets_mean", "cl_extraneous", "wtc_1"]:
        lines.append(f"\n[{dv}]")
        for exp in ["novice", "intermediate"]:
            sub = blocks_df[blocks_df["expertise_group"] == exp]
            piv = sub.pivot_table(index="participant_id", columns="condition", values=dv, aggfunc="mean")
            raw_rows = []
            for c1, c2 in pairs:
                if c1 in piv.columns and c2 in piv.columns:
                    paired = piv[[c1, c2]].dropna()
                    if len(paired) >= 3:
                        t_stat, p_val = stats.ttest_rel(paired[c1], paired[c2])
                        d_val = _cohens_d_paired(paired[c1].to_numpy(), paired[c2].to_numpy())
                        raw_rows.append((c1, c2, len(paired), float(paired[c1].mean() - paired[c2].mean()), float(t_stat), float(p_val), d_val))
            if not raw_rows:
                continue
            # Holm-Bonferroni correction across the 3 pairs
            order = np.argsort([r[5] for r in raw_rows])
            m = len(raw_rows)
            p_adj = [0.0] * m
            running_max = 0.0
            for rank, idx in enumerate(order):
                val = min(1.0, raw_rows[idx][5] * (m - rank))
                running_max = max(running_max, val)
                p_adj[idx] = running_max
            for (c1, c2, n, diff, t_stat, p_raw, d_val), pa in zip(raw_rows, p_adj):
                lines.append(
                    f"  {exp:12s} | {c1:8s} - {c2:8s}: n={n:2d}, diff={diff:+.2f}, t={t_stat:+.2f}, "
                    f"p_raw={p_raw:.4f}, p_holm={pa:.4f}, d={d_val:+.2f}"
                )

    # 4. RQ3: Behavioral struggle detector validation against per-task self-reported frustration
    lines.append("\n\n--- 4. RQ3: Struggle Detector vs. Self-Reported Task Frustration ---")
    t_sub = trials_df.dropna(subset=["task_frustration", "n_struggles"]) if not trials_df.empty else pd.DataFrame()
    if len(t_sub) >= 6:
        y_true = (t_sub["task_frustration"] >= 4).astype(int)
        y_pred = (t_sub["n_struggles"] >= 2).astype(int)  # beyond guaranteed first error
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)
        rho, rho_p = stats.spearmanr(t_sub["n_struggles"], t_sub["task_frustration"])
        lines.append(f"Trials with frustration ratings: n={len(t_sub)}")
        lines.append(f"Struggle (>=2 signals) vs Frustrated (>=4/7): Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}")
        lines.append(f"Spearman correlation (n_struggles vs task_frustration): rho={rho:.3f}, p={rho_p:.4f}")
    else:
        lines.append("Insufficient trial frustration data for RQ3 validation.")

    return "\n".join(lines)


def make_plots(trials_df: pd.DataFrame, blocks_df: pd.DataFrame, fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    if blocks_df.empty:
        return created

    sns.set_theme(style="whitegrid", font_scale=1.05)
    df = blocks_df[blocks_df["expertise_group"].isin(["novice", "intermediate"])].copy()
    if df.empty:
        df = blocks_df.copy()
    df["condition_label"] = df["condition"].map(CONDITION_LABELS).fillna(df["condition"])
    df["Expertise"] = df["expertise_group"].str.title()
    ordered_labels = [CONDITION_LABELS[c] for c in CONDITION_ORDER if c in df["condition"].unique()]

    # Figure 1: Headline Expertise x Condition Interaction Plot (Annoyance + Perceived Empathy)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, col, title in [
        (axes[0], "intrusiveness_mean", "Perceived Annoyance & Intrusiveness"),
        (axes[1], "pets_mean", "Perceived Empathy (PETS)"),
    ]:
        if col in df.columns and not df[col].dropna().empty:
            sns.pointplot(
                data=df, x="condition_label", y=col, hue="Expertise",
                order=ordered_labels, dodge=0.18, errorbar=("ci", 95),
                markers=["o", "s"], linestyles=["-", "--"], ax=ax,
                palette={"Novice": "#2563eb", "Intermediate": "#dc2626"},
            )
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("Rating (1–7 Likert)")
            ax.set_ylim(1, 7.2)
    axes[0].legend(title="Expertise", loc="upper right")
    if axes[1].get_legend():
        axes[1].get_legend().remove()
    fig.suptitle("Expertise × Empathic Response Condition Interaction", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    p1 = fig_dir / "interaction_annoyance_empathy.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    created.append(p1)

    # Figure 2: Manipulation Check
    mc_cols = [c for c in ("mc_verbal", "mc_implicit") if c in df.columns and not df[c].dropna().empty]
    if mc_cols:
        melted = df.melt(
            id_vars=["condition_label"], value_vars=mc_cols,
            var_name="Check", value_name="Rating",
        )
        melted["Check"] = melted["Check"].map({
            "mc_verbal": "Perceived Verbal Empathy",
            "mc_implicit": "Perceived Visual UI Adaptation",
        })
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        sns.barplot(data=melted, x="condition_label", y="Rating", hue="Check", order=ordered_labels, errorbar="se", ax=ax)
        ax.set_ylim(1, 7.2)
        ax.set_xlabel("")
        ax.set_ylabel("Manipulation Check Rating (1–7)")
        ax.set_title("Manipulation Check Across Conditions", fontweight="bold")
        fig.tight_layout()
        p2 = fig_dir / "manipulation_check.png"
        fig.savefig(p2, dpi=220, bbox_inches="tight")
        plt.close(fig)
        created.append(p2)

    # Figure 3: Behavioral Outcomes (Extraneous Load, Solve Rate, Mute Rate)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    specs = [
        ("cl_extraneous", "Extraneous Cognitive Load (1–7)", (1, 7.2)),
        ("block_solved_rate", "Task Solve Rate", (0, 1.08)),
        ("block_muted", "Assistant Mute Rate", (0, 1.08)),
    ]
    for ax, (col, title, ylim) in zip(axes, specs):
        if col in df.columns and not df[col].dropna().empty:
            plot_df = df.copy()
            plot_df[col] = plot_df[col].astype(float)
            sns.barplot(
                data=plot_df, x="condition_label", y=col, hue="Expertise",
                order=ordered_labels, errorbar="se", ax=ax,
                palette={"Novice": "#2563eb", "Intermediate": "#dc2626"},
            )
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_ylim(*ylim)
    for ax in axes[1:]:
        if ax.get_legend():
            ax.get_legend().remove()
    fig.tight_layout()
    p3 = fig_dir / "behavioral_outcomes.png"
    fig.savefig(p3, dpi=220, bbox_inches="tight")
    plt.close(fig)
    created.append(p3)

    return created


def generate_synthetic_dataset(out_raw_dir: Path, n_participants: int = 24, seed: int = 42) -> Path:
    """Generate realistic synthetic JSONL logs matching Telemetry Schema v2 (for testing the pipeline)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out_raw_dir.mkdir(parents=True, exist_ok=True)
    orders = [
        ["control", "verbal", "implicit"],
        ["control", "implicit", "verbal"],
        ["verbal", "control", "implicit"],
        ["verbal", "implicit", "control"],
        ["implicit", "control", "verbal"],
        ["implicit", "verbal", "control"],
    ]
    task_sets = {"A": ["A1_array_sum", "A2_average"], "B": ["B1_count_evens", "B2_find_max"], "C": ["C1_digit_sum", "C2_letter_grade"]}
    set_orders = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]

    def clip7(val: float) -> int:
        return int(min(7, max(1, round(val))))

    for i in range(n_participants):
        exp = "novice" if i % 2 == 0 else "intermediate"
        grp_n = i // 2
        pid = f"SYN_{i + 1:03d}"
        sid = f"syn{i + 1:04d}"
        cond_order = orders[grp_n % 6]
        set_order = set_orders[(grp_n + grp_n // 6) % 3]
        p_bias = float(np_rng.normal(0, 0.4))
        t_ms = 0
        rows: list[dict] = []

        def emit(ev: str, blk: int = 0, cond: str = "none", tid: str | None = None, tset: str | None = None, tidx: int = 0, **kw):
            nonlocal t_ms
            t_ms += rng.randint(500, 4000)
            rows.append({
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "t_session_ms": t_ms,
                "participant_id": pid,
                "session_id": sid,
                "expertise_group": exp,
                "condition_order": cond_order,
                "task_set_order": set_order,
                "block": blk,
                "condition": cond,
                "task_id": tid,
                "task_set": tset,
                "trial_index": tidx,
                "struggle_severity": kw.pop("severity", 0),
                "event": ev,
                **kw,
            })

        emit("session_start", demo_mode=False)
        emit("pretest_submitted", pretest_score=(rng.randint(1, 3) if exp == "novice" else rng.randint(4, 6)))
        trial_idx = 0

        for b_idx, (cond, sname) in enumerate(zip(cond_order, set_order), start=1):
            emit("questionnaire", blk=b_idx, cond=cond, instrument="pre_block_sam",
                 responses={"sam_valence": clip7(4.5 + np_rng.normal(0, 0.7)), "sam_arousal": clip7(3.2 + np_rng.normal(0, 0.7))})

            for tid in task_sets[sname]:
                trial_idx += 1
                emit("task_start", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx)
                n_struggles = rng.randint(2, 5) if exp == "novice" else rng.randint(1, 3)
                n_interv = min(3, n_struggles)
                for k in range(n_struggles):
                    emit("struggle_detected", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx,
                         trigger="guaranteed_first_error" if k == 0 else "fail_streak", severity=min(3, k + 1))
                for k in range(n_interv):
                    mid = f"{cond}:fail_streak:{k}" if cond != "implicit" else None
                    emit("intervention_shown", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx,
                         trigger="fail_streak", severity=min(3, k + 1), message_id=mid,
                         adaptation_level=(min(3, k + 1) if cond == "implicit" else 0))
                    if cond == "verbal" and exp == "intermediate" and rng.random() < 0.65:
                        emit("intervention_dismissed", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx,
                             message_id=mid, dismiss_latency_ms=rng.randint(900, 3200))

                muted = (cond == "verbal" and exp == "intermediate" and rng.random() < 0.45) or (rng.random() < 0.08)
                if muted:
                    emit("assistant_muted", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx)

                base_time = (240 if exp == "novice" else 145) - (35 if cond == "implicit" else 0)
                solved = rng.random() < ((0.70 if exp == "novice" else 0.90) + (0.08 if cond == "implicit" else 0.0))
                emit("task_end", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx,
                     solved=solved, timed_out=not solved, skipped=False,
                     time_on_task_sec=round(max(35.0, min(420.0, float(np_rng.normal(base_time, 45)))), 1),
                     n_runs=rng.randint(2, 8), n_interventions=n_interv,
                     error_quotient=round(rng.uniform(0.1, 0.7), 2), muted=muted)
                frust = clip7(2.0 + 0.85 * n_struggles + np_rng.normal(0, 0.7))
                emit("questionnaire", blk=b_idx, cond=cond, tid=tid, tset=sname, tidx=trial_idx,
                     instrument="task_frustration", responses={"task_frustration": frust})

            # Block survey reflecting hypothesized expertise x condition interaction
            annoy_mu = {
                ("novice", "control"): 3.2, ("novice", "verbal"): 2.7, ("novice", "implicit"): 2.4,
                ("intermediate", "control"): 3.1, ("intermediate", "verbal"): 5.4, ("intermediate", "implicit"): 2.3,
            }[(exp, cond)] + p_bias
            pets_mu = {
                ("novice", "control"): 3.1, ("novice", "verbal"): 5.7, ("novice", "implicit"): 4.6,
                ("intermediate", "control"): 2.9, ("intermediate", "verbal"): 4.1, ("intermediate", "implicit"): 4.8,
            }[(exp, cond)] + p_bias
            cl_mu = 2.6 if cond == "implicit" else (4.5 if (cond == "verbal" and exp == "intermediate") else 3.7)
            wtc_mu = {
                ("novice", "control"): 4.0, ("novice", "verbal"): 5.5, ("novice", "implicit"): 5.6,
                ("intermediate", "control"): 4.2, ("intermediate", "verbal"): 2.6, ("intermediate", "implicit"): 6.0,
            }[(exp, cond)]
            resp = {
                "post_valence": clip7(5.0 if cond == "implicit" else 4.2 + np_rng.normal(0, 0.7)),
                "post_arousal": clip7(3.2 + np_rng.normal(0, 0.8)),
                "pets_1": clip7(pets_mu + np_rng.normal(0, 0.6)),
                "pets_2": clip7(pets_mu + np_rng.normal(0, 0.6)),
                "pets_3": clip7(pets_mu + np_rng.normal(0, 0.6)),
                "pets_4": clip7(pets_mu + np_rng.normal(0, 0.6)),
                "intrus_1": clip7(annoy_mu + np_rng.normal(0, 0.6)),
                "intrus_2": clip7(annoy_mu + np_rng.normal(0, 0.6)),
                "intrus_3": clip7(annoy_mu + np_rng.normal(0, 0.6)),
                "annoy_1": clip7(annoy_mu + np_rng.normal(0, 0.6)),
                "tlx_mental": clip7((4.8 if exp == "novice" else 3.3) + np_rng.normal(0, 0.8)),
                "tlx_effort": clip7((4.6 if exp == "novice" else 3.2) + np_rng.normal(0, 0.8)),
                "tlx_frustration": clip7((3.8 if cond != "implicit" else 2.8) + np_rng.normal(0, 0.8)),
                "cl_extraneous": clip7(cl_mu + np_rng.normal(0, 0.7)),
                "useful_1": clip7((5.8 if cond == "implicit" else 4.0) + np_rng.normal(0, 0.8)),
                "wtc_1": clip7(wtc_mu + np_rng.normal(0, 0.7)),
                "mc_verbal": clip7((6.2 if cond == "verbal" else 1.8) + np_rng.normal(0, 0.6)),
                "mc_implicit": clip7((6.1 if cond == "implicit" else 1.7) + np_rng.normal(0, 0.6)),
            }
            emit("questionnaire", blk=b_idx, cond=cond, instrument="block_survey", responses=resp, comment="")

        pref = ["implicit", "verbal", "control"] if exp == "novice" else ["implicit", "control", "verbal"]
        emit("preference", condition_ranking={"rank_1": pref[0], "rank_2": pref[1], "rank_3": pref[2]})
        emit("session_end")

        out_file = out_raw_dir / f"{pid}_{sid}.jsonl"
        out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return out_raw_dir


def _unpivot_wide_google_form(raw_df: pd.DataFrame) -> pd.DataFrame | None:
    """Convert a wide 5-section Google Form export (with '[Block 1..3]' columns) to 1 row per (participant_id, block)."""
    pid_col = next((c for c in raw_df.columns if "participant id" in c.lower()), None)
    if pid_col is None:
        return None
    has_block_cols = any("[block 1]" in c.lower() for c in raw_df.columns)
    if not has_block_cols:
        return None

    exp_col = next((c for c in raw_df.columns if "programming experience group" in c.lower()), None)
    ccprog_col = next((c for c in raw_df.columns if "highest ccprog" in c.lower()), None)
    se_col = next((c for c in raw_df.columns if "debugging confidence" in c.lower()), None)
    pref_col = next((c for c in raw_df.columns if "prefer the most" in c.lower()), None)
    annoy_most_col = next((c for c in raw_df.columns if "annoyed you or got in your way" in c.lower()), None)
    q_help_col = next((c for c in raw_df.columns if "genuinely helpful" in c.lower()), None)
    q_comp_col = next((c for c in raw_df.columns if "spoken/written emotional" in c.lower()), None)

    long_rows: list[dict] = []
    for _, row in raw_df.iterrows():
        pid = str(row.get(pid_col, "")).strip()
        if not pid or pid.lower() == "nan":
            continue
        exp_raw = str(row.get(exp_col, "")).lower() if exp_col else ""
        form_exp = "intermediate" if exp_raw.startswith("intermediate") else ("novice" if exp_raw.startswith("novice") else None)
        best_blk = str(row.get(pref_col, "")) if pref_col else ""
        worst_blk = str(row.get(annoy_most_col, "")) if annoy_most_col else ""

        for blk in (1, 2, 3):
            prefix = f"[block {blk}]"
            blk_cols = {c.lower(): row[c] for c in raw_df.columns if prefix in c.lower()}
            if not blk_cols:
                continue

            def pick_num(substr: str) -> float | None:
                for k, v in blk_cols.items():
                    if substr in k:
                        val = pd.to_numeric(v, errors="coerce")
                        return float(val) if pd.notna(val) else None
                return None

            def pick_str(substr: str) -> str:
                for k, v in blk_cols.items():
                    if substr in k and pd.notna(v):
                        return str(v).strip()
                return ""

            p1 = pick_num("supportive and understanding")
            p2 = pick_num("felt empathetic")
            i1 = pick_num("intrusive or distracting")
            a1 = pick_num("annoyed me")
            cl = pick_num("harder to focus")
            fr = pick_num("frustrated, irritated")
            wtc = pick_num("would want to use")
            mc_txt = pick_str("manipulation check").lower()

            pets_vals = [x for x in (p1, p2) if x is not None]
            intr_vals = [x for x in (i1, a1) if x is not None]
            mc_verbal = 7.0 if "emotional encouragement" in mc_txt else (1.0 if mc_txt else None)
            mc_implicit = 7.0 if "silent visual" in mc_txt else (1.0 if mc_txt else None)
            rank = 1 if f"block {blk}" in best_blk.lower() else (3 if f"block {blk}" in worst_blk.lower() else 2)

            long_rows.append({
                "participant_id": pid,
                "block": blk,
                "form_expertise": form_exp,
                "highest_ccprog": str(row.get(ccprog_col, "")).strip() if ccprog_col else "",
                "self_efficacy": float(pd.to_numeric(row.get(se_col), errors="coerce")) if se_col and pd.notna(pd.to_numeric(row.get(se_col), errors="coerce")) else None,
                "pets_mean": round(float(np.mean(pets_vals)), 3) if pets_vals else None,
                "intrusiveness_mean": round(float(np.mean(intr_vals)), 3) if intr_vals else None,
                "annoy_direct": a1,
                "cl_extraneous": cl,
                "tlx_frustration": fr,
                "wtc_1": wtc,
                "mc_verbal": mc_verbal,
                "mc_implicit": mc_implicit,
                "preference_rank": rank,
                "qual_helpful_vs_annoying": str(row.get(q_help_col, "")).strip() if q_help_col and pd.notna(row.get(q_help_col)) else "",
                "qual_verbal_vs_visual": str(row.get(q_comp_col, "")).strip() if q_comp_col and pd.notna(row.get(q_comp_col)) else "",
            })
    return pd.DataFrame(long_rows) if long_rows else None


def merge_google_forms_csv(blocks_df: pd.DataFrame, survey_csv: Path) -> pd.DataFrame:
    """Merge exported Google Forms CSV (either wide 5-section format or long participant_id+block format)."""
    if blocks_df.empty or not survey_csv.exists():
        return blocks_df
    raw_sf = pd.read_csv(survey_csv)
    wide = _unpivot_wide_google_form(raw_sf)
    if wide is not None:
        sf = wide
    else:
        sf = raw_sf.copy()
        sf.columns = [c.strip().lower().replace(" ", "_") for c in sf.columns]
        if "participant_id" not in sf.columns or "block" not in sf.columns:
            return blocks_df
        sf["participant_id"] = sf["participant_id"].astype(str).str.strip()
        sf["block"] = pd.to_numeric(sf["block"], errors="coerce")
        for out_col, parts in [
            ("pets_mean", ["pets_1", "pets_2", "pets_3", "pets_4"]),
            ("intrusiveness_mean", ["intrus_1", "intrus_2", "intrus_3", "annoy_1"]),
        ]:
            present = [p for p in parts if p in sf.columns]
            if present and out_col not in sf.columns:
                sf[out_col] = sf[present].mean(axis=1).round(3)
        if "annoy_1" in sf.columns and "annoy_direct" not in sf.columns:
            sf["annoy_direct"] = sf["annoy_1"]

    overlap = [c for c in sf.columns if c in blocks_df.columns and c not in ("participant_id", "block")]
    merged = blocks_df.drop(columns=overlap, errors="ignore").merge(sf, on=["participant_id", "block"], how="left")
    if "form_expertise" in merged.columns:
        mask = merged["form_expertise"].isin(["novice", "intermediate"])
        merged.loc[mask, "expertise_group"] = merged.loc[mask, "form_expertise"]
    return merged


def analyze(
    raw_dir: Path,
    out_dir: Path,
    include_demo: bool = False,
    survey_csv: Path | None = None,
) -> dict:
    records = load_jsonl_files(raw_dir, include_demo=include_demo)
    trials_df, blocks_df, interv_df = build_tables(records)
    if survey_csv is not None:
        blocks_df = merge_google_forms_csv(blocks_df, survey_csv)

    out_dir.mkdir(parents=True, exist_ok=True)
    trials_df.to_csv(out_dir / "trials.csv", index=False)
    blocks_df.to_csv(out_dir / "blocks.csv", index=False)
    interv_df.to_csv(out_dir / "interventions.csv", index=False)

    report = run_statistics(trials_df, blocks_df)
    (out_dir / "summary_report.txt").write_text(report, encoding="utf-8")
    plots = make_plots(trials_df, blocks_df, out_dir / "figures")
    return {"trials": trials_df, "blocks": blocks_df, "interventions": interv_df, "report": report, "plots": plots}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze EMPATHY study JSONL telemetry logs.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--survey-csv", type=Path, default=None,
                        help="Optional Google Forms CSV export (with participant_id and block columns) to merge.")
    parser.add_argument("--include-demo", action="store_true")
    parser.add_argument("--demo-synthetic", type=int, default=0,
                        help="Generate N synthetic participants into data/synthetic_test and analyze them.")
    args = parser.parse_args()

    if args.demo_synthetic > 0:
        syn_raw = PROJECT_ROOT / "data" / "synthetic_test" / "raw"
        syn_out = PROJECT_ROOT / "data" / "synthetic_test" / "processed"
        generate_synthetic_dataset(syn_raw, n_participants=args.demo_synthetic)
        res = analyze(syn_raw, syn_out, include_demo=False)
        print(res["report"])
        print(f"\nSynthetic CSVs & plots written to: {syn_out}")
        return

    res = analyze(args.input_dir, args.out_dir, include_demo=args.include_demo, survey_csv=args.survey_csv)
    print(res["report"])
    print(f"\nOutputs written to: {args.out_dir}")
    for p in res["plots"]:
        print(f"  Plot: {p}")


if __name__ == "__main__":
    main()
