import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
os.makedirs("build", exist_ok=True)

file_path = "data/processed/events_dataset.parquet"
df = pd.read_parquet(file_path)

df["category"] = df["category"].astype(str).str.strip()
invalid_cats = {"", "none", "nan", "null", "unknown"}
df = df[~df["category"].str.lower().isin(invalid_cats)].copy()

unique_users = df["user_id"].unique()
if len(df) > 2_000_000 and len(unique_users) > 150_000:
    rng = np.random.default_rng(42)
    sampled_users = rng.choice(unique_users, size=150_000, replace=False)
    df = df[df["user_id"].isin(sampled_users)].copy()

print(f"Working with {len(df):,} valid interactions across {df['user_id'].nunique():,} users.")

df = df.sort_values(by=["user_id", "timestamp"]).reset_index(drop=True)
df["next_category"] = df.groupby("user_id")["category"].shift(-1)
df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
df["days_to_next"] = (
    df.groupby("user_id")["datetime"].shift(-1) - df["datetime"]
).dt.total_seconds() / 86400.0

#Top 10 Product Categories
plt.figure(figsize=(10, 6))
top_cats = df["category"].value_counts().head(10)
ax = sns.barplot(
    x=top_cats.values,
    y=top_cats.index,
    hue=top_cats.index,
    palette="crest",
    legend=False,
)
for container in ax.containers:
    ax.bar_label(container, fmt="{:,.0f}", padding=4, fontsize=9)
plt.xlim(0, top_cats.values.max() * 1.15)
plt.title("Top 10 Product Categories by Interaction Volume", fontsize=13, fontweight="bold")
plt.xlabel("Interaction Count", fontsize=11)
plt.ylabel("Category", fontsize=11)
plt.tight_layout()
plt.savefig("build/top_categories.png", dpi=300, bbox_inches="tight")
plt.close()

#Category Transition Probabilities (Top 8 Valid Categories)
top_8 = df["category"].value_counts().head(8).index.tolist()
valid_transitions = df.dropna(subset=["next_category"])
filtered_transitions = valid_transitions[
    valid_transitions["category"].isin(top_8)
    & valid_transitions["next_category"].isin(top_8)
]

transition_matrix = pd.crosstab(
    filtered_transitions["category"],
    filtered_transitions["next_category"],
    normalize="index",
)

plt.figure(figsize=(10, 8))
sns.heatmap(transition_matrix, annot=True, fmt=".2f", cmap="Blues", cbar=True)
plt.title("Category Transition Probabilities", fontsize=13, fontweight="bold")
plt.xlabel("Next Category", fontsize=11)
plt.ylabel("Current Category", fontsize=11)
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("build/category_transitions.png", dpi=300, bbox_inches="tight")
plt.close()

#Category Transition Lift (Controls for Popular-Category Bias)
next_marginal = filtered_transitions["next_category"].value_counts(normalize=True)
lift_matrix = transition_matrix.div(next_marginal, axis=1)

plt.figure(figsize=(10, 8))
sns.heatmap(lift_matrix, annot=True, fmt=".2f", cmap="YlOrBr", cbar=True)
plt.title("Category Transition Lift", fontsize=13, fontweight="bold")
plt.xlabel("Next Category", fontsize=11)
plt.ylabel("Current Category", fontsize=11)
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("build/category_transition_lift.png", dpi=300, bbox_inches="tight")
plt.close()

#Clean Monthly Interaction Timeline
monthly = (
    df.set_index("datetime")
    .resample("MS")
    .size()
    .rename("count")
    .reset_index()
)
# Trim the incomplete trailing month if it drops >50% below the prior month
if len(monthly) > 2 and monthly["count"].iloc[-1] < 0.5 * monthly["count"].iloc[-2]:
    monthly = monthly.iloc[:-1]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(monthly["datetime"], monthly["count"], color="#007185", linewidth=2)
ax.fill_between(monthly["datetime"], monthly["count"], color="#007185", alpha=0.12)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_title("Monthly Interaction Volume Over Time", fontsize=13, fontweight="bold")
ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel("Monthly Interactions", fontsize=11)
plt.tight_layout()
plt.savefig("build/temporal_trend.png", dpi=300, bbox_inches="tight")
plt.close()

#User Interaction Frequency Distribution (Whole-User Sample)
user_freq = df.groupby("user_id").size()
capped_freq = user_freq.clip(upper=50)

plt.figure(figsize=(10, 5))
sns.histplot(capped_freq, bins=46, discrete=True, color="#ff9900", edgecolor="white")
plt.axvline(user_freq.median(), color="#232f3e", linestyle="--", linewidth=1.8,
            label=f"Median: {user_freq.median():.0f} interactions")
plt.title("Distribution of Interactions per User (Capped at 50)", fontsize=13, fontweight="bold")
plt.xlabel("Interactions per User", fontsize=11)
plt.ylabel("Number of Users", fontsize=11)
plt.legend()
plt.tight_layout()
plt.savefig("build/user_activity_distribution.png", dpi=300, bbox_inches="tight")
plt.close()

#Repeat vs. Switch Category Behavior
repeat_counts = (
    (valid_transitions["category"] == valid_transitions["next_category"])
    .value_counts(normalize=True)
    .reindex([True, False], fill_value=0)
    * 100
)

plt.figure(figsize=(6.5, 5))
ax = sns.barplot(
    x=["Same Category (Repeat)", "Different Category (Switch)"],
    y=repeat_counts.values,
    hue=["Same Category (Repeat)", "Different Category (Switch)"],
    palette=["#007185", "#ff9900"],
    legend=False,
)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=4, fontsize=10, fontweight="bold")
plt.ylim(0, 100)
plt.title("Customer Category Transition Behavior", fontsize=13, fontweight="bold")
plt.ylabel("Percentage of Transitions (%)", fontsize=11)
plt.tight_layout()
plt.savefig("build/repeat_vs_switch.png", dpi=300, bbox_inches="tight")
plt.close()

print("All updated graphs saved to build/ successfully.")
