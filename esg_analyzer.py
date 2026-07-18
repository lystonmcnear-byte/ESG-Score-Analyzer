"""
============================================================
ESG SCORE ANALYZER
============================================================
Analyzes ESG (Environmental, Social, Governance) ratings
for 40 large-cap companies and their relationship to
financial performance.

Features:
  - K-means clustering of companies by ESG profile
  - Optimal cluster selection via elbow method + silhouette
  - ESG vs. financial performance regression (ROE, P/E)
  - Sector-level ESG comparison
  - ESG leader/laggard identification
  - 6-panel visual report

Usage:
  python esg_analyzer.py
  python esg_analyzer.py --clusters 4
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from scipy import stats
import argparse
import warnings
warnings.filterwarnings("ignore")

from esg_data import load_esg_data

PURPLE = "#605ca8"
GREEN  = "#27ae60"
RED    = "#e74c3c"
BLUE   = "#2980b9"
ORANGE = "#e67e22"

CLUSTER_COLORS = ["#27ae60", "#2980b9", "#e67e22", "#e74c3c", "#8e44ad", "#16a085"]


# ============================================================
# CLUSTERING
# ============================================================
def find_optimal_clusters(X_scaled: np.ndarray,
                           k_range: range = range(2, 9)) -> dict:
    """
    Determine optimal cluster count using:
      1. Elbow method (within-cluster sum of squares)
      2. Silhouette score (cluster separation quality)
    """
    inertias    = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    best_k = list(k_range)[int(np.argmax(silhouettes))]

    return {
        "k_range"     : list(k_range),
        "inertias"    : inertias,
        "silhouettes" : silhouettes,
        "best_k"      : best_k,
    }


def cluster_companies(df: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """
    K-means clustering on E, S, G pillar scores.
    Adds 'cluster' and 'cluster_label' columns.
    """
    features = ["env_score", "social_score", "gov_score"]
    X        = df[features].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df     = df.copy()
    df["cluster"] = km.fit_predict(X_scaled)

    # Label clusters by average total ESG (descending)
    cluster_means = df.groupby("cluster")["esg_total"].mean().sort_values(ascending=False)
    label_names   = ["ESG Leaders", "Above Average", "Below Average",
                     "ESG Laggards", "Tier 5", "Tier 6"][:n_clusters]
    label_map     = {c: label_names[i] for i, c in enumerate(cluster_means.index)}
    df["cluster_label"] = df["cluster"].map(label_map)

    return df, X_scaled, km


# ============================================================
# STATISTICAL ANALYSIS
# ============================================================
def esg_performance_regression(df: pd.DataFrame) -> dict:
    """
    OLS regression: does ESG score predict financial performance?

    Tests:
      ROE ~ ESG_total
      P/E ~ ESG_total
      1yr Return ~ ESG_total
    """
    results = {}
    for target in ["roe", "pe_ratio", "return_1y"]:
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            df["esg_total"], df[target])
        results[target] = {
            "slope"     : slope,
            "intercept" : intercept,
            "r_squared" : r_value**2,
            "p_value"   : p_value,
            "significant": p_value < 0.05,
        }
    return results


def sector_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Sector-level ESG and financial averages."""
    return (df.groupby("sector")
              .agg(companies    = ("ticker", "count"),
                   avg_esg      = ("esg_total", "mean"),
                   avg_env      = ("env_score", "mean"),
                   avg_social   = ("social_score", "mean"),
                   avg_gov      = ("gov_score", "mean"),
                   avg_roe      = ("roe", "mean"),
                   avg_return   = ("return_1y", "mean"))
              .round(1)
              .sort_values("avg_esg", ascending=False))


# ============================================================
# VISUALIZATION
# ============================================================
def build_report(df: pd.DataFrame, X_scaled: np.ndarray,
                 km: KMeans, opt: dict, reg: dict,
                 save_path: str = "esg_report.png"):
    """6-panel ESG analysis report."""

    fig = plt.figure(figsize=(16, 14), facecolor="#f8f9fa")
    fig.suptitle("ESG Score Analysis — 40 Large-Cap Companies",
                 fontsize=16, fontweight="bold", color="#2c3e50", y=0.98)

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.3,
                           top=0.93, bottom=0.06, left=0.07, right=0.96)

    # ── Panel 1: Cluster scatter (E vs S, sized by G) ────────
    ax1 = fig.add_subplot(gs[0, 0])
    for i, label in enumerate(df["cluster_label"].unique()):
        sub = df[df["cluster_label"] == label]
        ax1.scatter(sub["env_score"], sub["social_score"],
                    s=sub["gov_score"] * 3,
                    color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
                    alpha=0.7, edgecolor="white", linewidth=1, label=label)
    for _, row in df.iterrows():
        ax1.annotate(row["ticker"], (row["env_score"], row["social_score"]),
                     fontsize=6, alpha=0.7, ha="center", va="bottom",
                     xytext=(0, 4), textcoords="offset points")
    ax1.set_title("K-Means Clusters (bubble size = Governance)", fontweight="bold")
    ax1.set_xlabel("Environmental Score")
    ax1.set_ylabel("Social Score")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor("white")

    # ── Panel 2: Elbow + silhouette ──────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(opt["k_range"], opt["inertias"], "o-", color=PURPLE,
             linewidth=1.5, label="Inertia (elbow)")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Within-Cluster SS", color=PURPLE)
    ax2.tick_params(axis="y", labelcolor=PURPLE)
    ax2b = ax2.twinx()
    ax2b.plot(opt["k_range"], opt["silhouettes"], "s--", color=GREEN,
              linewidth=1.5, label="Silhouette")
    ax2b.set_ylabel("Silhouette Score", color=GREEN)
    ax2b.tick_params(axis="y", labelcolor=GREEN)
    ax2b.axvline(opt["best_k"], color=RED, linestyle=":",
                 label=f"Optimal k={opt['best_k']}")
    ax2.set_title("Optimal Cluster Selection", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor("white")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")

    # ── Panel 3: ESG vs ROE regression ───────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    r = reg["roe"]
    ax3.scatter(df["esg_total"], df["roe"], color=BLUE, alpha=0.6,
                s=50, edgecolor="white")
    x_line = np.linspace(df["esg_total"].min(), df["esg_total"].max(), 50)
    ax3.plot(x_line, r["slope"] * x_line + r["intercept"],
             color=RED, linewidth=2,
             label=f"R²={r['r_squared']:.3f}, p={r['p_value']:.3f}")
    ax3.set_title("ESG Score vs. Return on Equity", fontweight="bold")
    ax3.set_xlabel("Total ESG Score")
    ax3.set_ylabel("ROE (%)")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_facecolor("white")

    # ── Panel 4: ESG vs 1yr return ───────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    r = reg["return_1y"]
    colors = [GREEN if v >= 0 else RED for v in df["return_1y"]]
    ax4.scatter(df["esg_total"], df["return_1y"], c=colors, alpha=0.6,
                s=50, edgecolor="white")
    ax4.plot(x_line, r["slope"] * x_line + r["intercept"],
             color=PURPLE, linewidth=2,
             label=f"R²={r['r_squared']:.3f}, p={r['p_value']:.3f}")
    ax4.axhline(0, color="black", linewidth=0.8)
    ax4.set_title("ESG Score vs. 1-Year Stock Return", fontweight="bold")
    ax4.set_xlabel("Total ESG Score")
    ax4.set_ylabel("1yr Return (%)")
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    ax4.set_facecolor("white")

    # ── Panel 5: Sector ESG comparison ───────────────────────
    ax5 = fig.add_subplot(gs[2, 0])
    sect = df.groupby("sector")[["env_score", "social_score", "gov_score"]].mean()
    sect = sect.sort_values("env_score", ascending=True)
    y    = np.arange(len(sect))
    h    = 0.25
    ax5.barh(y - h, sect["env_score"],    height=h, color=GREEN,  label="Environmental")
    ax5.barh(y,     sect["social_score"], height=h, color=BLUE,   label="Social")
    ax5.barh(y + h, sect["gov_score"],    height=h, color=ORANGE, label="Governance")
    ax5.set_yticks(y)
    ax5.set_yticklabels(sect.index, fontsize=8)
    ax5.set_title("Average Pillar Scores by Sector", fontweight="bold")
    ax5.set_xlabel("Score (0–100)")
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3, axis="x")
    ax5.set_facecolor("white")

    # ── Panel 6: Leaders & laggards ──────────────────────────
    ax6 = fig.add_subplot(gs[2, 1])
    top5    = df.nlargest(5, "esg_total")
    bottom5 = df.nsmallest(5, "esg_total")
    combo   = pd.concat([top5, bottom5]).sort_values("esg_total")
    colors6 = [GREEN if v >= df["esg_total"].median() else RED
               for v in combo["esg_total"]]
    ax6.barh(combo["ticker"], combo["esg_total"], color=colors6, alpha=0.8)
    ax6.axvline(df["esg_total"].mean(), color="black", linestyle="--",
                linewidth=1, label=f"Mean: {df['esg_total'].mean():.0f}")
    ax6.set_title("ESG Leaders (top 5) & Laggards (bottom 5)", fontweight="bold")
    ax6.set_xlabel("Total ESG Score")
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3, axis="x")
    ax6.set_facecolor("white")

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_path


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="ESG Score Analyzer")
    parser.add_argument("--clusters", type=int, default=0,
                        help="Number of clusters (0 = auto-select)")
    args = parser.parse_args()

    print(f"\n{'='*62}")
    print(f"  ESG SCORE ANALYZER")
    print(f"{'='*62}\n")

    # ── Load data ────────────────────────────────────────────
    df = load_esg_data()
    print(f"  Loaded {len(df)} companies across {df['sector'].nunique()} sectors\n")

    # ── Optimal clustering ───────────────────────────────────
    features = ["env_score", "social_score", "gov_score"]
    X_scaled = StandardScaler().fit_transform(df[features].values)
    opt      = find_optimal_clusters(X_scaled)
    k        = args.clusters if args.clusters > 0 else opt["best_k"]

    print(f"  CLUSTER SELECTION:")
    print(f"  Optimal k (silhouette): {opt['best_k']}")
    print(f"  Using k = {k}\n")

    # ── Cluster ──────────────────────────────────────────────
    df, X_scaled, km = cluster_companies(df, k)

    print(f"  CLUSTER SUMMARY:")
    summary = (df.groupby("cluster_label")
                 .agg(n=("ticker", "count"),
                      avg_esg=("esg_total", "mean"),
                      avg_roe=("roe", "mean"),
                      avg_return=("return_1y", "mean"))
                 .round(1)
                 .sort_values("avg_esg", ascending=False))
    print(summary.to_string())
    print()

    # ── Regressions ──────────────────────────────────────────
    reg = esg_performance_regression(df)
    print(f"  ESG → FINANCIAL PERFORMANCE REGRESSIONS:")
    for target, label in [("roe", "ROE"), ("pe_ratio", "P/E Ratio"),
                          ("return_1y", "1yr Return")]:
        r = reg[target]
        sig = "SIGNIFICANT" if r["significant"] else "not significant"
        print(f"  {label:<12} R²={r['r_squared']:.3f}  p={r['p_value']:.4f}  ({sig})")
    print()

    # ── Sector summary ───────────────────────────────────────
    print(f"  SECTOR ESG RANKING:")
    print(sector_summary(df).to_string())
    print()

    # ── Leaders & laggards ───────────────────────────────────
    print(f"  TOP 5 ESG LEADERS:")
    for _, row in df.nlargest(5, "esg_total").iterrows():
        print(f"    {row['ticker']:<6} {row['company']:<28} ESG: {row['esg_total']:.0f}")
    print(f"\n  BOTTOM 5 ESG LAGGARDS:")
    for _, row in df.nsmallest(5, "esg_total").iterrows():
        print(f"    {row['ticker']:<6} {row['company']:<28} ESG: {row['esg_total']:.0f}")

    # ── Report ───────────────────────────────────────────────
    print(f"\n  Generating visual report...")
    build_report(df, X_scaled, km, opt, reg, "esg_report.png")
    print(f"  ✅ Report saved: esg_report.png")

    # ── Export clustered data ────────────────────────────────
    df.to_csv("esg_clustered_output.csv", index=False)
    print(f"  ✅ Data exported: esg_clustered_output.csv")

    print(f"\n✅ Analysis complete!")


if __name__ == "__main__":
    main()
