"""
Seahawks run vs pass: logistic regression vs a simple MLP, with all the charts.
One script, one MLP run. Put the nflverse play-by-play files (play_by_play_2012.csv ... .csv.gz is
fine) in a folder called pbp_files next to this script, then run it.
Needs: pandas, numpy, matplotlib, scikit-learn, tensorflow.
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, roc_curve,
                             ConfusionMatrixDisplay)

DATA_DIR, TEAM = "pbp_files", "SEA"
TRAIN_END, VAL_END = 2021, 2023          # train <= 2021, validation 2022-2023, test 2024+
NAVY, GREEN = "#002244", "#69BE28"
os.makedirs("figures", exist_ok=True)
tf.keras.utils.set_random_seed(42)


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------ 1. load, filter, clean
USECOLS = ["season", "season_type", "week", "game_id", "drive", "play_id", "posteam", "play_type",
           "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
           "score_differential", "posteam_timeouts_remaining", "shotgun", "no_huddle", "yards_gained", "result", "posteam_type"]
df = pd.read_csv("pbp_files.csv", usecols=USECOLS, low_memory=False)

df = df[(df.posteam == TEAM) & (df.season_type == "REG") & df.play_type.isin(["run", "pass"])]
df = df.dropna(subset=["down", "drive", "yardline_100", "game_seconds_remaining",
                       "score_differential", "posteam_timeouts_remaining"])
df = df.sort_values(["game_id", "drive", "play_id"]).reset_index(drop=True)
df["is_pass"] = (df.play_type == "pass").astype(int)               # 1 = pass, 0 = run
df["era"] = np.where(df.season >= 2024, "Macdonald", "Carroll")
df[["shotgun", "no_huddle", "yards_gained"]] = df[["shotgun", "no_huddle", "yards_gained"]].fillna(0)
df["ydstogo"] = df.ydstogo.clip(upper=20)                          # cap the long tail
df.to_csv("seahawks_run_pass.csv", index=False)                    # the single CSV for the assignment

# Drive features: only what happened EARLIER in the drive (never the current play)
g = df.groupby(["game_id", "drive"])
df["plays_in_drive"] = g.cumcount()
df["yards_so_far"] = g.yards_gained.transform(lambda s: s.cumsum().shift(1, fill_value=0))
df["last_play_pass"] = g.is_pass.shift(1).fillna(0)
df["last_play_yards"] = g.yards_gained.shift(1).fillna(0)

# ------------------------------------------------------------------ 2. split by season, scale on train only
train, val, test =  df.season <= TRAIN_END, df.season.between(TRAIN_END + 1, VAL_END), df.season > VAL_END
NUM = ["ydstogo", "yardline_100", "game_seconds_remaining", "score_differential",
       "posteam_timeouts_remaining", "plays_in_drive", "yards_so_far", "last_play_yards"]
mu, sd = df.loc[train, NUM].mean(), df.loc[train, NUM].std()
scaled = df.copy()
scaled[NUM] = (df[NUM] - mu) / sd

onehot = pd.concat([pd.get_dummies(df.down.astype(int), prefix="down"),
                    pd.get_dummies(df.qtr.astype(int), prefix="qtr")], axis=1).astype(float)
X = pd.concat([scaled[NUM + ["shotgun", "no_huddle", "last_play_pass"]], onehot], axis=1).to_numpy("float32")
y = df.is_pass.to_numpy("float32")
y_test = y[test]
print(f"{len(df)} plays | train {train.sum()}, val {val.sum()}, test {test.sum()} | pass share {y.mean():.3f}")

# ------------------------------------------------------------------ 3. models
lr = LogisticRegression(max_iter=1000).fit(X[train], y[train])
p_lr = lr.predict_proba(X[test])[:, 1]

mlp = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
mlp.compile(optimizer="adam", loss="binary_crossentropy")
stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
history = mlp.fit(X[train], y[train], validation_data=(X[val], y[val]),
                  epochs=250, batch_size=64, callbacks=[stop], verbose=0).history
p_mlp = mlp.predict(X[test], verbose=0).ravel()



MODELS = {"Logistic regression": p_lr, "MLP": p_mlp}
rows = [{"model": n, "accuracy": accuracy_score(y_test, p >= 0.5), "auc": roc_auc_score(y_test, p),
         "f1_pass": f1_score(y_test, p >= 0.5)} for n, p in MODELS.items()]
table = pd.DataFrame(rows)
print("\nAlways guessing the common class:", round(max(y[train].mean(), 1 - y[train].mean()), 3))
print(table.round(3).to_string(index=False))
table.to_csv("results.csv", index=False)

# ------------------------------------------------------------------ 4. visuals
# 1. Class balance
plt.figure(figsize=(4, 3))
df.is_pass.map({0: "Run", 1: "Pass"}).value_counts().plot.bar(color=[NAVY, GREEN])
plt.title("Class balance"); plt.ylabel("Plays"); plt.xticks(rotation=0)


# 2. Scaling before / after (one column per row so each reads clearly)
fig, ax = plt.subplots(2, 2, figsize=(8, 5))
ax[0, 0].hist(df.ydstogo, bins=range(1, 22), color=NAVY); ax[0, 0].set_title("Yards to go (raw)")
ax[0, 1].hist(scaled.ydstogo, bins=20, color=GREEN); ax[0, 1].set_title("Yards to go (scaled)")
ax[1, 0].hist(df.game_seconds_remaining, bins=30, color=NAVY); ax[1, 0].set_title("Seconds left (raw)")
ax[1, 1].hist(scaled.game_seconds_remaining, bins=30, color=GREEN); ax[1, 1].set_title("Seconds left (scaled)")


# 3. Outliers in the drive features (before capping or scaling)
fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
ax[0].boxplot(df.yards_so_far, vert=False); ax[0].set_title("Yards so far in drive")
ax[1].boxplot(df.last_play_yards, vert=False); ax[1].set_title("Yards on previous play")


# 4. Training curves for the MLP
plt.figure(figsize=(5, 3.5))
plt.plot(history["loss"], color=NAVY, label="train"); plt.plot(history["val_loss"], color=GREEN, label="validation")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("MLP training"); plt.legend()


# 5. Metric comparison
ax = table.set_index("model")[["accuracy", "auc", "f1_pass"]].plot.bar(
    figsize=(6, 3.5), color=[NAVY, GREEN, "#A5ACAF"], rot=0)
ax.set_ylim(0.4, 1); ax.set_title("Test results: logistic regression vs MLP")
ax.axhline(max(y[train].mean(), 1 - y[train].mean()), ls="--", color="gray")   # common-class baseline


# 6. ROC curves
plt.figure(figsize=(4.8, 4.2))
for (n, p), c in zip(MODELS.items(), [NAVY, GREEN]):
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, color=c, label=f"{n} (AUC {roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curves"); plt.legend()


# 7. Confusion matrices side by side
fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
for a, (n, p) in zip(ax, MODELS.items()):
    ConfusionMatrixDisplay.from_predictions(y_test, p >= 0.5, display_labels=["Run", "Pass"],
                                            ax=a, cmap="Blues", colorbar=False)
    a.set_title(n)


# 8. Predicted vs actual pass rate by situation
t = df[test].copy()
t["lr"], t["mlp"] = p_lr, p_mlp
t["dist"] = pd.cut(t.ydstogo, [0, 3, 6, 10, 20], labels=["1-3", "4-6", "7-10", "11+"])
s = t.groupby(["down", "dist"], observed=True).agg(actual=("is_pass", "mean"), lr=("lr", "mean"),
                                                    mlp=("mlp", "mean"), n=("is_pass", "size"))
s = s[s.n >= 15]                                                    # skip tiny, noisy groups
x = np.arange(len(s))
plt.figure(figsize=(10, 3.8))
plt.bar(x - 0.27, s.actual, 0.27, color=NAVY, label="Actual")
plt.bar(x, s.lr, 0.27, color="#A5ACAF", label="Logistic regression")
plt.bar(x + 0.27, s.mlp, 0.27, color=GREEN, label="MLP")
plt.xticks(x, [f"{d}&{r}" for d, r in s.index], rotation=45)
plt.ylabel("Pass rate"); plt.xlabel("Down & yards to go"); plt.title("Predicted vs actual pass rate"); plt.legend()


# 9. Calibration
plt.figure(figsize=(4.8, 4.2))
plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
for (n, p), c in zip(MODELS.items(), [NAVY, GREEN]):
    frac, mean_pred = calibration_curve(y_test, p, n_bins=8)
    plt.plot(mean_pred, frac, marker="o", color=c, label=n)
plt.xlabel("Predicted pass probability"); plt.ylabel("Actual pass rate"); plt.title("Calibration"); plt.legend()


# 10. What the MLP said, split by what actually happened
plt.figure(figsize=(5.5, 3.5))
plt.hist(p_mlp[y_test == 0], bins=25, alpha=0.65, color=NAVY, label="Actual run")
plt.hist(p_mlp[y_test == 1], bins=25, alpha=0.65, color=GREEN, label="Actual pass")
plt.xlabel("Predicted pass probability"); plt.ylabel("Plays"); plt.title("MLP: prediction by actual play"); plt.legend()


# 11. One game, play by play (the test game with the most plays)
out = df[test][["season", "week", "game_id", "qtr", "down", "ydstogo", "yardline_100",
                "score_differential"]].copy()
out["actual"] = np.where(y_test == 1, "pass", "run")
out["lr_pass_prob"], out["mlp_pass_prob"] = p_lr.round(3), p_mlp.round(3)
out["mlp_predicted"] = np.where(p_mlp >= 0.5, "pass", "run")
out["mlp_correct"] = out.actual == out.mlp_predicted
out.to_csv("play_by_play_predictions.csv", index=False)

gid = out.game_id.value_counts().index[0]
game = out[out.game_id == gid].reset_index(drop=True)
plt.figure(figsize=(9, 3.6))
plt.plot(game.index, game.lr_pass_prob, color="#A5ACAF", label="Logistic regression")
plt.plot(game.index, game.mlp_pass_prob, color=NAVY, label="MLP")
plt.scatter(game.index, (game.actual == "pass").astype(int), color=GREEN, zorder=3, label="Actual (1 = pass, 0 = run)")
plt.axhline(0.5, ls="--", color="gray")
plt.xlabel("Play number in game"); plt.ylabel("Pass probability"); plt.title(f"One game, play by play ({gid})"); plt.legend()

print("\nAccuracy by test game:\n", out.groupby("game_id").mlp_correct.mean().round(3).to_string())

# 12. Pass rate by down and distance, per era
data = pd.read_csv("seahawks_run_pass.csv")
data["dist"] = pd.cut(data.ydstogo, [0, 3, 6, 10, 20], labels=["1-3", "4-6", "7-10", "11+"])
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
for a, (e, grp) in zip(axes, data.groupby("era")):
    pv = grp.pivot_table(index="down", columns="dist", values="is_pass", aggfunc="mean", observed=False)
    im = a.imshow(pv.values, vmin=0, vmax=1, cmap="RdYlGn")
    a.set_xticks(range(len(pv.columns)), pv.columns); a.set_yticks(range(len(pv.index)), pv.index.astype(int))
    a.set_title(f"{e}: pass rate"); a.set_xlabel("Yards to go")
axes[0].set_ylabel("Down"); fig.colorbar(im, ax=axes, shrink=0.8) 

print("\nSaved results.csv, play_by_play_predictions.csv and 12 charts in figures/")

MIN_PLAYS = 10                                  # hide cells with fewer plays than this
cmap = plt.get_cmap("RdYlGn").copy()
cmap.set_bad("#E6E6E6")                         # empty or hidden cells show as light gray

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for a, (e, grp) in zip(axes, data.groupby("era")):
    rate = grp.pivot_table(index="down", columns="dist", values="is_pass", aggfunc="mean", observed=False)
    n = grp.pivot_table(index="down", columns="dist", values="is_pass", aggfunc="size", observed=False).fillna(0)
    rate = rate.where(n >= MIN_PLAYS)           # NaN out the cells with too few plays
    im = a.imshow(np.ma.masked_invalid(rate.values), vmin=0, vmax=1, cmap=cmap)
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            label = "n/a" if np.isnan(rate.values[i, j]) else f"{rate.values[i, j]:.0%}"
            a.text(j, i, f"{label}\n({int(n.values[i, j])})", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(rate.columns)), rate.columns)
    a.set_yticks(range(len(rate.index)), rate.index.astype(int))
    a.set_title(f"{e}: pass rate (plays)"); a.set_xlabel("Yards to go")
axes[0].set_ylabel("Down")
fig.colorbar(im, ax=axes, shrink=0.8)
plt.savefig("figures/12_era_heatmaps.png", dpi=200, bbox_inches="tight")

# Accuracy per game (test seasons only, so the model has never seen these games)
g = df[test][["season", "week", "game_id"]].copy()
g["correct"] = (p_mlp >= 0.5) == (y_test == 1)

per_game = (g.groupby(["season", "week", "game_id"])
              .agg(accuracy=("correct", "mean"), plays=("correct", "size"))
              .reset_index()
              .sort_values(["season", "week"])
              .reset_index(drop=True))
per_game["label"] = per_game.season.astype(str).str[-2:] + " W" + per_game.week.astype(int).astype(str)
overall = g.correct.mean()

plt.figure(figsize=(10, 3.8))
colors = np.where(per_game.accuracy >= overall, GREEN, NAVY)        # green = above average game
plt.bar(per_game.index, per_game.accuracy, color=colors)
plt.axhline(overall, ls="--", color="gray", label=f"Overall accuracy ({overall:.0%})")
plt.xticks(per_game.index, per_game.label, rotation=90, fontsize=8)
plt.ylim(0, 1); plt.ylabel("Share of plays predicted correctly")
plt.title("MLP accuracy by game (test seasons)"); plt.legend()
plt.tight_layout()
plt.savefig("figures/13_accuracy_by_game.png", dpi=200, bbox_inches="tight")

print(per_game.sort_values("accuracy")[["label", "accuracy", "plays"]].round(3).to_string(index=False))

from matplotlib.patches import Patch

g = df[test][["season", "week", "game_id", "result", "posteam_type"]].copy()
g["correct"] = (p_mlp >= 0.5) == (y_test == 1)
g["margin"] = np.where(g.posteam_type == "home", g.result, -g.result)   # Seattle points minus opponent

per_game = (g.groupby(["season", "week", "game_id"])
              .agg(accuracy=("correct", "mean"), plays=("correct", "size"), margin=("margin", "first"))
              .reset_index().sort_values(["season", "week"]).reset_index(drop=True))
per_game["outcome"] = np.select([per_game.margin > 0, per_game.margin < 0], ["Win", "Loss"], "Tie")
per_game["label"] = per_game.season.astype(str).str[-2:] + " W" + per_game.week.astype(int).astype(str)
OUT_COLORS = {"Win": GREEN, "Loss": NAVY, "Tie": "#A5ACAF"}

fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]})

# left: every game, colored by result
ax[0].bar(per_game.index, per_game.accuracy, color=per_game.outcome.map(OUT_COLORS))
ax[0].axhline(per_game.accuracy.mean(), ls="--", color="gray")
ax[0].set_xticks(per_game.index, per_game.label, rotation=90, fontsize=8)
ax[0].set_ylim(0, 1); ax[0].set_ylabel("Share of plays predicted correctly")
ax[0].set_title("MLP accuracy by game")
ax[0].legend(handles=[Patch(color=c, label=o) for o, c in OUT_COLORS.items() if o in set(per_game.outcome)])

# right: average accuracy for wins vs losses, with each game as a dot
rng = np.random.default_rng(0)
for i, o in enumerate([o for o in ["Win", "Loss"] if o in set(per_game.outcome)]):
    vals = per_game.loc[per_game.outcome == o, "accuracy"]
    ax[1].scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color=OUT_COLORS[o], alpha=0.8, zorder=3)
    ax[1].hlines(vals.mean(), i - 0.3, i + 0.3, color="black", lw=2)
ax[1].set_xticks([0, 1][:per_game.outcome.isin(["Win", "Loss"]).sum() and 2],
                 [o for o in ["Win", "Loss"] if o in set(per_game.outcome)])
ax[1].set_ylim(0, 1); ax[1].set_title("Wins vs losses (line = average)")

plt.tight_layout()
plt.savefig("figures/14_accuracy_vs_win.png", dpi=200, bbox_inches="tight")

print(per_game.groupby("outcome").accuracy.agg(["mean", "std", "count"]).round(3))
print("Correlation between accuracy and Seattle's winning margin:",
      round(per_game.accuracy.corr(per_game.margin), 3))

# Predicted pass probability for every play (all seasons), then average by down, distance, and era
d = df.copy()
d["pred"] = mlp.predict(X, verbose=0).ravel()
d["dist"] = pd.cut(d.ydstogo, [0, 3, 6, 10, 20], labels=["1-3", "4-6", "7-10", "11+"])

MIN_PLAYS = 10                                   # hide cells with too few plays
cmap = plt.get_cmap("RdYlGn").copy()
cmap.set_bad("#E6E6E6")                          # empty or hidden cells show as light gray

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for a, (e, grp) in zip(axes, d.groupby("era")):
    rate = grp.pivot_table(index="down", columns="dist", values="pred", aggfunc="mean", observed=False)
    n = grp.pivot_table(index="down", columns="dist", values="pred", aggfunc="size", observed=False).fillna(0)
    rate = rate.where(n >= MIN_PLAYS)
    im = a.imshow(np.ma.masked_invalid(rate.values), vmin=0, vmax=1, cmap=cmap)
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            label = "n/a" if np.isnan(rate.values[i, j]) else f"{rate.values[i, j]:.0%}"
            a.text(j, i, f"{label}\n({int(n.values[i, j])})", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(rate.columns)), rate.columns)
    a.set_yticks(range(len(rate.index)), rate.index.astype(int))
    a.set_title(f"{e}: predicted pass rate"); a.set_xlabel("Yards to go")
axes[0].set_ylabel("Down")
fig.colorbar(im, ax=axes, shrink=0.8)
plt.savefig("figures/15_era_heatmaps_predicted.png", dpi=200, bbox_inches="tight")
