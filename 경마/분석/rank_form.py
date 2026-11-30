"""Produce chronological, race-grouped LambdaRank form scores."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

CATEGORICAL = ["track", "sex", "grade", "weight_rule", "going"]
FEATURES = CATEGORICAL + [
    "age", "gate", "weight", "n", "distance", "moisture", "rating_rel",
    "unrated", "history_n", "rest_days", "last_finish", "recent_finish",
    "n30", "n60", "n90", "form_trend", "recent_speed", "matched_speed_shift",
    "recent_early", "recent_late", "matched_late_shift", "jockey_form",
    "trainer_form", "pair_form_shift", "grade_shift", "distance_shift",
    "going_fit", "elo_rel", "past_market_n", "past_market_p", "past_market_residual",
    "relative_weight", "relative_body", "body_change_pct",
]


def ready_rows(path):
    data = pd.read_csv(path, low_memory=False)
    data = data[(data["track"] != "영천") & (data["date"] >= "2023-01-01")].copy()
    clean_odds = (data[["win_odds", "place_odds"]].ge(1) &
                  np.isfinite(data[["win_odds", "place_odds"]])).all(axis=1)
    has_odds = clean_odds.groupby(data["race"]).transform("all")
    single_winner = data.groupby("race")["won"].transform("sum").eq(1)
    data = data[has_odds & single_winner].sort_values(["race", "gate"]).copy()
    assert not data.duplicated(["race", "gate"]).any()
    assert data["n"].eq(data.groupby("race")["gate"].transform("size")).all()
    data["relative_weight"] = data["weight"] - data.groupby("race")["weight"].transform("mean")
    data["relative_body"] = data["body"] - data.groupby("race")["body"].transform("mean")
    data["body_change_pct"] = 100 * data["body_change"].where(data["body_change"].abs() <= 60, 0) / data["body"]
    for field in CATEGORICAL:
        data[field] = data[field].astype("category")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = ready_rows(args.features)
    results = []
    for year in (2024, 2025, 2026):
        cutoff = f"{year}-01-01"
        train = data[data["date"] < cutoff]
        test = data[data["date"].str.startswith(str(year))]
        assert not train.empty and not test.empty and train["date"].max() < test["date"].min()
        race_sizes = train.groupby("race", sort=False).size().to_numpy()
        dataset = lgb.Dataset(
            train[FEATURES], label=train["top3"] + train["won"], group=race_sizes,
            categorical_feature=CATEGORICAL,
        )
        model = lgb.train(
            {
                "objective": "lambdarank",
                "learning_rate": 0.04,
                "num_leaves": 15,
                "min_data_in_leaf": 120,
                "lambda_l2": 2.0,
                "verbosity": -1,
                "num_threads": 2,
                "deterministic": True,
                "force_col_wise": True,
                "seed": 42,
            },
            dataset,
            num_boost_round=180,
        )
        result = test[["race", "gate"]].copy()
        result["rank_form"] = model.predict(test[FEATURES])
        assert np.isfinite(result["rank_form"]).all()
        results.append(result)
        print(f"{year}: train {len(train)} rows, score {len(test)} rows / {test['race'].nunique()} races")
    pd.concat(results, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
