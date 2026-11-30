"""Compare horse-race probability models with chronological calibration and blind test features."""
import argparse
from pathlib import Path

from catboost import CatBoostClassifier
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from xgboost import XGBClassifier

from rank_form import FEATURES, CATEGORICAL

KEYS = ["date", "race", "gate"]
ODDS = ["track", "n", "win_odds", "place_odds"]
TARGET = ["won", "top3", "official_win_dividend"]
PRIOR_DOMAIN = [
    "pace_pressure_early", "pace_pressure_late", "pace_outer_early", "matched_context_speed",
    "matched_context_n", "carried_body_pct", "weight_vs_prior", "body_vs_typical",
]
ADVANCED = [
    "speed_class_par", "speed_distance_par", "speed_common_par", "prior_class_level",
    "corner_front", "corner_hold", "corner_fade", "corner_closer", "corner_gain",
    "corner_n", "corner_pressure", "lead_pressure", "chase_pressure", "wide_leader",
    "promotion", "promotion_weight", "first_after_layoff", "second_after_layoff",
]
WORKOUTS = [f"workout_{kind}_{n}" for n in (7, 14)
            for kind in ("count", "minutes", "days_available")]
BOOL = ["promotion", "first_after_layoff", "second_after_layoff"]
THREADS = 4
SEED = 27


def split_data(input_path, output):
    fields = list(dict.fromkeys(KEYS + ODDS + ["body", "body_change"] +
                                [f for f in FEATURES if f not in ("relative_weight", "relative_body", "body_change_pct")] +
                                PRIOR_DOMAIN + ADVANCED + WORKOUTS + TARGET))
    raw = pd.read_csv(input_path, usecols=fields, low_memory=False)
    raw = raw[raw["track"].ne("영천") & raw["date"].ge("2023-01-01")]
    test = raw["date"].ge("2026-01-01")
    raw.loc[~test].to_csv(output / "dev_inputs.csv", index=False)
    raw.loc[test].drop(columns=TARGET).to_csv(output / "test_inputs.csv", index=False)


def ready(data):
    has_quote = data[["win_odds", "place_odds"]].ge(1).all(axis=1)
    good = has_quote.groupby(data["race"]).transform("all")
    data = data[good].sort_values(["race", "gate"]).copy()
    assert not data.duplicated(KEYS).any()
    assert data.groupby("race")["gate"].transform("size").eq(data["n"]).all()
    by_race = data.groupby("race")
    data["relative_weight"] = data["weight"] - by_race["weight"].transform("mean")
    data["relative_body"] = data["body"] - by_race["body"].transform("mean")
    data["body_change_pct"] = 100 * data["body_change"].where(data["body_change"].abs() <= 60, 0) / data["body"]
    data["log_win"] = -np.log(data["win_odds"])
    data["log_place"] = -np.log(data["place_odds"])
    data["market"] = 1 / data["win_odds"]
    data["market"] /= by_race["market"].transform("sum")
    data[BOOL] = data[BOOL].replace({"True": 1, "False": 0}).astype(float)
    return data


class Races:
    def __init__(self, data):
        ids = data["race"].to_numpy()
        self.starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        self.sizes = np.diff(self.starts, append=len(data))
        self.groups = np.repeat(np.arange(len(self.starts)), self.sizes)
        self.market = np.log(data["market"].to_numpy())

    def prob(self, scores):
        shifted = scores - np.maximum.reduceat(scores, self.starts)[self.groups]
        exp = np.exp(shifted)
        return exp / np.add.reduceat(exp, self.starts)[self.groups]

    def pad(self, values):
        columns = np.arange(len(self.groups)) - self.starts[self.groups]
        shape = (len(self.sizes), self.sizes.max(), *values.shape[1:])
        out = np.zeros(shape, dtype=values.dtype)
        out[self.groups, columns] = values
        return torch.from_numpy(out)


def listwise(train_x, y, races):
    def objective(pred, _):
        p = races.prob(races.market + pred)
        return p - y, np.maximum(p * (1 - p), .02)
    return lgb.train(
        dict(objective=objective, learning_rate=.035, num_leaves=15, min_data_in_leaf=140,
             lambda_l2=12, verbosity=-1, num_threads=THREADS, deterministic=True,
             force_col_wise=True, seed=SEED),
        lgb.Dataset(train_x, label=y), num_boost_round=220,
    ).predict


class RaceNet(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU(),
                                    nn.Dropout(.15), nn.Linear(64, 48), nn.GELU())
        self.attention = nn.MultiheadAttention(48, 4, dropout=.12, batch_first=True) if attention else None
        self.output = nn.Sequential(nn.Linear(96, 32), nn.GELU(), nn.Dropout(.18), nn.Linear(32, 1))

    def forward(self, x, present):
        horse = self.encode(x)
        if self.attention is not None:
            context = self.attention(horse, horse, horse, key_padding_mask=~present, need_weights=False)[0]
        else:
            average = (horse * present[..., None]).sum(1) / present.sum(1, keepdim=True)
            context = average[:, None, :].expand_as(horse)
        return self.output(torch.cat((horse, context), dim=-1)).squeeze(-1)


def neural(x, y, races, attention):
    torch.manual_seed(SEED)
    norm = StandardScaler().fit(x)
    model = RaceNet(x.shape[1], attention)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    entries = races.pad(norm.transform(x).clip(-8, 8).astype("float32"))
    prior = races.pad(races.market.astype("float32"))
    mask = races.pad(np.ones(len(x), dtype=bool))
    winners = races.pad(y).argmax(1)
    for _ in range(18):
        model.train()
        for ids in torch.randperm(len(entries)).split(96):
            opt.zero_grad()
            logits = (model(entries[ids], mask[ids]) + prior[ids]).masked_fill(~mask[ids], -1e9)
            nn.functional.cross_entropy(logits, winners[ids]).backward()
            opt.step()
    model.eval()

    def predict(test_x, test_races):
        xx = test_races.pad(norm.transform(test_x).clip(-8, 8).astype("float32"))
        present = test_races.pad(np.ones(len(test_x), dtype=bool))
        with torch.no_grad():
            parts = [model(vals, masks)[masks].numpy() for vals, masks in zip(xx.split(256), present.split(256))]
        return np.concatenate(parts)

    return predict


def conditional_logit(x, y, races, l2=1.0):
    """Benter식 1단계 모델: 피처의 선형 결합을 경주 안에서 소프트맥스(시장 미포함, L2 벌점).
    시장과의 결합은 2단계(calibrate)에서 한다."""
    mean, sd = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / sd
    won = y == 1

    def loss(w):
        s = z @ w
        p = races.prob(s)
        g = z.T @ (p - y) / len(races.sizes) + l2 * w / len(races.sizes)
        return -np.log(np.clip(p[won], 1e-20, 1)).sum() / len(races.sizes) + .5 * l2 * w @ w / len(races.sizes), g
    w = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda data, _: ((data - mean) / sd) @ w


def estimator(name, x, train, races):
    y = train["won"].to_numpy().astype(int)
    if name.startswith("ensemble:"):
        # 여러 모델 점수를 학습 구간 표준편차로 맞춰 평균한다. 예: ensemble:lightgbm_base+xgboost+raceboost
        parts = []
        for part in name.split(":", 1)[1].split("+"):
            f = estimator(part, x, train, races)
            parts.append((f, np.std(f(x, races)) + 1e-9))
        return lambda data, r: np.mean([f(data, r) / s for f, s in parts], axis=0)
    if name == "clogit":
        return conditional_logit(x, y, races)
    if name in ("deepsets", "attention"):
        return neural(x, y, races, name == "attention")
    if name.startswith("raceboost"):
        return lambda_apply(listwise(x, y, races))
    if name == "lambdarank":
        fit = lgb.LGBMRanker(n_estimators=220, learning_rate=.035, num_leaves=15, min_child_samples=130,
                             reg_lambda=5, verbosity=-1, n_jobs=THREADS, random_state=SEED)
        # Ranking signals come from form. Market is added only during calibration.
        fit.fit(x, y + train["top3"].to_numpy().astype(int), group=races.sizes)
        return lambda data, _: fit.predict(pd.DataFrame(data, columns=fit.feature_name_))
    if name.startswith("lightgbm"):
        fit = lgb.LGBMClassifier(n_estimators=240, learning_rate=.04, num_leaves=15, min_child_samples=130,
                                 reg_lambda=5, verbosity=-1, n_jobs=THREADS, random_state=SEED)
    elif name == "catboost":
        fit = CatBoostClassifier(iterations=430, depth=6, learning_rate=.045, l2_leaf_reg=7,
                                 verbose=False, allow_writing_files=False, thread_count=THREADS, random_seed=SEED)
    elif name == "xgboost":
        fit = XGBClassifier(n_estimators=260, max_depth=5, learning_rate=.04, min_child_weight=12,
                             reg_lambda=8, subsample=.85, colsample_bytree=.85, n_jobs=THREADS, random_state=SEED)
    else:
        fit = ExtraTreesClassifier(n_estimators=320, min_samples_leaf=28, max_features=.60,
                                    n_jobs=THREADS, random_state=SEED)
    fit.fit(x, y)
    if name.startswith("lightgbm"):
        return lambda test, _: logit(np.clip(fit.predict_proba(pd.DataFrame(test, columns=fit.feature_name_))[:, 1],
                                            1e-5, 1 - 1e-5))
    return lambda test, _: logit(np.clip(fit.predict_proba(test)[:, 1], 1e-5, 1 - 1e-5))


def lambda_apply(predict):
    return lambda data, _: predict(data)


def calibrate(races, scores, won):
    def loss(weights):
        proba = races.prob(weights[0] * races.market + weights[1] * scores)
        return -np.mean(np.log(np.clip(proba[won], 1e-20, 1)))
    fit = minimize(loss, [1., .5], bounds=[(.15, 2.5), (0, 2.5)], method="L-BFGS-B")
    assert fit.success, fit.message
    return fit.x


def score_models(train, valid, test, model_specs, key_columns, ensemble=True):
    data = (train, valid, test)
    cols = list(dict.fromkeys(field for _, fields in model_specs for field in fields))
    categories = {name: pd.Index(train[name].dropna().unique()) for name in CATEGORICAL}
    matrices = []
    for frame in data:
        numeric = frame[cols].copy()
        for name in CATEGORICAL:
            numeric[name] = categories[name].get_indexer(frame[name])
        matrices.append(numeric.fillna(0).replace([np.inf, -np.inf], 0).astype("float32"))
    r_train, r_valid, r_test = [Races(frame) for frame in data]
    mask_early = valid["date"].lt("2025-07-01")
    early_data = valid.loc[mask_early]
    has_one = early_data.groupby("race")["won"].transform("sum").eq(1)
    early = (mask_early & valid["race"].isin(early_data.loc[has_one, "race"])).to_numpy()
    r_cal = Races(valid.loc[early])
    winners = valid.loc[early, "won"].to_numpy() == 1
    validation = valid[key_columns].copy()
    unknown = test[key_columns].copy()
    selection_losses = {}
    for name, fields in model_specs:
        a, b, c = (m[fields].to_numpy() for m in matrices)
        start = estimator(name, a, train, r_train)
        val_scores, test_scores = start(b, r_valid), start(c, r_test)
        params = calibrate(r_cal, val_scores[early], winners)
        validation[name] = r_valid.prob(params[0] * r_valid.market + params[1] * val_scores)
        unknown[name] = r_test.prob(params[0] * r_test.market + params[1] * test_scores)
        selection_losses[name] = -np.mean(np.log(validation[name].to_numpy()[early][winners]))
        print(f"{name}: calibration weights {params.round(3)}, Jan-Jun log loss {selection_losses[name]:.5f}", flush=True)
    members = sorted(selection_losses, key=selection_losses.get)[:3]
    if ensemble and len(members) == 3:
        validation["ensemble"] = validation[members].mean(axis=1)
        unknown["ensemble"] = unknown[members].mean(axis=1)
        print("Ensemble:", members, flush=True)
    return validation, unknown


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("features", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--ablations", action="store_true")
    args = ap.parse_args()
    # Keep PyTorch's CPU thread pool separate from the tree libraries' OpenMP pools.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(exist_ok=True, parents=True)
    if not args.ablations:
        split_data(args.features, args.output)
    dev = ready(pd.read_csv(args.output / "dev_inputs.csv", low_memory=False))
    test = ready(pd.read_csv(args.output / "test_inputs.csv", low_memory=False))
    assert not set(TARGET) & set(test.columns)
    train = dev[dev["date"].lt("2025-01-01") & dev.groupby("race")["won"].transform("sum").eq(1)]
    valid = dev[dev["date"].ge("2025-01-01")]
    base = FEATURES + PRIOR_DOMAIN + ["log_win", "log_place"]
    full = base + ADVANCED
    form = FEATURES + PRIOR_DOMAIN + ADVANCED
    keys = KEYS + ODDS
    if args.ablations:
        groups = {"par": ADVANCED[:4], "style": ADVANCED[4:14], "fitness": ADVANCED[14:]}
        specs = [(f"raceboost_without_{name}", [col for col in full if col not in group])
                 for name, group in groups.items()]
        val, forecast = score_models(train, valid, test, specs, keys, ensemble=False)
        val[TARGET] = valid[TARGET]
        val.to_csv(args.output / "valid_ablations.csv", index=False)
        forecast.to_csv(args.output / "test_ablations.csv", index=False)
        return
    models = ["lightgbm", "xgboost", "catboost", "extra_trees", "raceboost", "deepsets", "attention"]
    specs = [(name, full) for name in models]
    specs += [("lambdarank", form), ("lightgbm_base", base), ("raceboost_base", base)]
    val, forecast = score_models(train, valid, test, specs, keys)
    val[TARGET] = valid[TARGET]
    val.to_csv(args.output / "valid_probabilities.csv", index=False)
    forecast.to_csv(args.output / "test_probabilities.csv", index=False)
    # Same architecture and same Seoul sample for the workout comparison.
    if train["workout_days_available_14"].gt(0).any():
        scoped = [f[f["track"].eq("서울")] for f in (train, valid, test)]
        val, forecast = score_models(*scoped, [("raceboost_seoul", full),
                                              ("raceboost_seoul_workouts", full + WORKOUTS)], keys)
        val[TARGET] = scoped[1][TARGET]
        val.to_csv(args.output / "valid_seoul.csv", index=False)
        forecast.to_csv(args.output / "test_seoul.csv", index=False)


if __name__ == "__main__":
    main()
