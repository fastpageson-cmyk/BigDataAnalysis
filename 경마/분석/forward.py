"""Score an unseen date window with the frozen lightgbm_base pipeline.

Training (2023-2024), calibration (2025 H1) and the model are fixed exactly as in
compare_models.py. The window's answers go to a separate file so that orders can be
written before any result is joined.
"""
import argparse
from pathlib import Path

# compare_models loads the tree libraries before torch; importing torch first crashes on macOS.
from compare_models import ADVANCED, KEYS, ODDS, PRIOR_DOMAIN, TARGET, WORKOUTS, ready, score_models
import pandas as pd
import torch

from rank_form import FEATURES

LAST_SEEN = "2026-11-22"  # Last date used by any earlier experiment.
LABELS = ["won", "top3", "finish_rank", "finish_seconds",
          "first_200_seconds", "last_600_seconds", "official_win_dividend"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("features", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--replay", action="store_true",
                    help="Allow a window that earlier experiments have already seen (reproduction check).")
    args = ap.parse_args()
    if args.start <= LAST_SEEN and not args.replay:
        ap.error(f"--start must be after {LAST_SEEN}; use --replay only to check reproduction.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)

    fields = list(dict.fromkeys(KEYS + ODDS + ["body", "body_change"] +
                                [f for f in FEATURES if f not in ("relative_weight", "relative_body", "body_change_pct")] +
                                PRIOR_DOMAIN + ADVANCED + WORKOUTS + LABELS))
    raw = pd.read_csv(args.features, usecols=fields, low_memory=False)
    raw = raw[raw["track"].ne("영천") & raw["date"].ge("2023-01-01")]
    window = raw[raw["date"].between(args.start, args.end)]
    if window.empty:
        raise SystemExit("No races in the requested window.")
    window[KEYS + LABELS].to_csv(args.output / "labels.csv", index=False)

    dev = ready(raw[raw["date"].lt("2026-01-01")].drop(columns=[c for c in LABELS if c not in TARGET]))
    unseen = ready(window.drop(columns=LABELS))
    train = dev[dev["date"].lt("2025-01-01") & dev.groupby("race")["won"].transform("sum").eq(1)]
    valid = dev[dev["date"].ge("2025-01-01")]
    base = FEATURES + PRIOR_DOMAIN + ["log_win", "log_place"]
    _, forecast = score_models(train, valid, unseen, [("lightgbm_base", base)], KEYS + ODDS, ensemble=False)
    forecast.to_csv(args.output / "probabilities.csv", index=False)
    print(f"{forecast['race'].nunique()} races, {len(forecast)} starters, "
          f"{forecast['date'].min()}–{forecast['date'].max()} → {args.output}")


if __name__ == "__main__":
    main()
