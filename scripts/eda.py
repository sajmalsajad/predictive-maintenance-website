from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/raw/ai4i2020.csv"
OUTPUT_DIR = ROOT / "app/static/images/eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)

# Check that the required columns exist.
required = [
    "Machine failure",
    "Air temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Process temperature [K]",
]

missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

sns.set_theme(style="whitegrid")

# Chart 1: Machine failure distribution
counts = df["Machine failure"].value_counts().reindex(
    [0, 1], fill_value=0
)


# NEXUS dark chart theme v1
sns.set_theme(style="darkgrid", context="notebook")
sns.set_palette([
    "#22d3e6", "#8b7cff", "#ff914d",
    "#47ddb0", "#f05cac"
])
plt.rcParams.update({
    "figure.facecolor": "#080e1b",
    "figure.edgecolor": "#080e1b",
    "axes.facecolor": "#101c2e",
    "axes.edgecolor": "#344761",
    "axes.labelcolor": "#d9e6f7",
    "axes.titlecolor": "#eff6ff",
    "text.color": "#eaf2ff",
    "xtick.color": "#a6bad4",
    "ytick.color": "#a6bad4",
    "grid.color": "#2a3e57",
    "grid.alpha": 0.55,
    "axes.axisbelow": True,
    "savefig.facecolor": "#080e1b",
    "savefig.edgecolor": "#080e1b",
})

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(
    ["Normal Operation", "Failure"],
    counts.values,
    color=["#2196A3", "#E85D5D"],
)

ax.set_title("Machine Failure Distribution")
ax.set_ylabel("Number of Records")

for bar, count in zip(bars, counts.values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}",
        ha="center",
        va="bottom",
    )

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "failure_distribution.png", dpi=150)
plt.close(fig)


# Chart 2: Air temperature distribution
fig, ax = plt.subplots(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Air temperature [K]",
    bins=30,
    kde=True,
    ax=ax,
)

ax.set_title("Air Temperature Distribution")
ax.set_xlabel("Air Temperature (K)")
ax.set_ylabel("Number of Records")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "air_temperature_distribution.png", dpi=150)
plt.close(fig)


# Chart 3: Rotational speed versus torque
fig, ax = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Rotational speed [rpm]",
    y="Torque [Nm]",
    hue="Machine failure",
    palette={0: "#2196A3", 1: "#E85D5D"},
    alpha=0.65,
    s=24,
    ax=ax,
)

ax.set_title("Rotational Speed vs Torque")
ax.set_xlabel("Rotational Speed (rpm)")
ax.set_ylabel("Torque (Nm)")
ax.legend(title="Machine Failure", labels=["Normal", "Failure"])

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "speed_vs_torque.png", dpi=150)
plt.close(fig)


# Chart 4: Correlation heatmap of operating parameters
correlation_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]

correlation = df[correlation_columns].corr()

fig, ax = plt.subplots(figsize=(9, 7))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    ax=ax,
)

ax.set_title("Operating Parameters Correlation Heatmap")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
plt.close(fig)


print("EDA completed successfully.")
print(f"Dataset records: {len(df):,}")
print(f"Failure records: {int(counts.loc[1]):,}")
print(f"Normal records: {int(counts.loc[0]):,}")
print("\nGenerated charts:")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"- {file.relative_to(ROOT)} ({file.stat().st_size:,} bytes)")
