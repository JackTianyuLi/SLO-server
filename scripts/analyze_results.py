import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def load_experiments(
    results_dir: Path
) -> pd.DataFrame:

    rows = []

    for path in sorted(results_dir.glob("*.json")):

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        config = data["config"]
        metrics = data["metrics"]

        row = {
            "policy": config["policy"],
            "capacity": config["capacity"],
            "request_rate": config["request_rate"],
            "seed": config["seed"],
            "total_time": data["total_time"],
            **metrics
        }

        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    groups = ["policy", "capacity", "request_rate"]
    metrics = [
        "goodput",
        "request_throughput",
        "token_throughput",
        "slo_attainment",
        "p95_ttft",
        "p95_tpot",
        "success_rate",
        "admission_timeout_rate",
    ]
    summary = df.groupby(groups, dropna=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()

def plot_metric(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    scale: float = 1.0,
    slo: float | None = None
) -> None:

    colors = {
        "direct": "gray",
        "fixed": "tab:blue",
        "token": "tab:green"
    }

    fig, ax = plt.subplots(figsize=(8, 5))

    for policy, group in summary.groupby("policy"):

        group = group.sort_values("request_rate")

        ax.errorbar(
            x=group["request_rate"],
            y=group[f"{metric}_mean"] * scale,
            yerr=group[f"{metric}_std"] * scale,
            label=policy.capitalize(),
            color=colors[policy],
            marker="o",
            capsize=4,
            linewidth=2
        )

    if slo is not None:
        ax.axhline(
            y=slo,
            color="red",
            linestyle="--",
            label="SLO Threshold"
        )

    ax.set_xlabel("Offered Request Rate (req/s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(sorted(summary["request_rate"].unique()))
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def plot_request_outcomes(
    summary: pd.DataFrame,
    request_rate: float,
    output_path: Path
) -> None:

    data = summary[
        summary["request_rate"] == request_rate
    ].set_index("policy")

    data = data.loc[["direct", "fixed", "token"]]

    slo_met = data["slo_attainment_mean"] * 100

    slo_violated = (
        data["success_rate_mean"]
        - data["slo_attainment_mean"]
    ) * 100

    timeout = data["admission_timeout_rate_mean"] * 100

    other = (
        100
        - slo_met
        - slo_violated
        - timeout
    ).clip(lower=0)

    labels = ["Direct", "Fixed", "Token"]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        labels,
        slo_met,
        label="SLO Met",
        color="tab:green"
    )

    ax.bar(
        labels,
        slo_violated,
        bottom=slo_met,
        label="SLO Violated",
        color="tab:orange"
    )

    ax.bar(
        labels,
        timeout,
        bottom=slo_met + slo_violated,
        label="Admission Timeout",
        color="gray"
    )

    ax.bar(
        labels,
        other,
        bottom=slo_met + slo_violated + timeout,
        label="Other Unsuccessful",
        color="tab:red"
    )

    ax.set_ylabel("Percentage of Offered Requests (%)")
    ax.set_title(
        f"Request Outcomes at {request_rate:g} req/s"
    )
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    df = load_experiments(Path("results/formal"))
    summary = aggregate_results(df)
    summary.to_csv("results/summary.csv", index=False)
    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_metric(
    summary,
    metric="goodput",
    ylabel="SLO Goodput (req/s)",
    title="SLO Goodput under Different Request Rates",
    output_path=figures_dir / "goodput.png"
    )

    plot_metric(
    summary,
    metric="request_throughput",
    ylabel="Request Throughput (req/s)",
    title="Request Throughput Comparison",
    output_path=figures_dir / "throughput.png"
    )

    plot_metric(
    summary,
    metric="slo_attainment",
    ylabel="SLO Attainment (%)",
    title="SLO Attainment under Different Request Rates",
    output_path=figures_dir / "slo_attainment.png",
    scale=100
    )

    plot_metric(
        summary,
        metric="p95_ttft",
        ylabel="95th Percentile TTFT (s)",
        title="95th Percentile TTFT Comparison",
        output_path=figures_dir / "p95_ttft.png",
        scale=1000,
        slo=500
    )

    plot_metric(
        summary,
        metric="p95_tpot",
        ylabel="95th Percentile TPOT (s)",
        title="95th Percentile TPOT Comparison",
        output_path=figures_dir / "p95_tpot.png",
        scale=1000,
        slo=50
    )
    plot_request_outcomes(
    summary,
    request_rate=64.0,
    output_path=figures_dir / "request_outcomes.png"
    )