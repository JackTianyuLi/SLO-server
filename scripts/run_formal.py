import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="results/reproduced"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if not args.dry_run and any(output_dir.glob("*.json")):
        raise RuntimeError(
            "Output directory already contains benchmark results."
        )

    configs = [
        ("direct", None),
        ("fixed", 32),
        ("token", 21760)
    ]

    seeds = [202, 303, 404]
    rates = [16, 32, 64]

    for i, seed in enumerate(seeds):
        for j, rate in enumerate(rates):

            offset = (i + j) % len(configs)
            ordered_configs = (
                configs[offset:] + configs[:offset]
            )

            for policy, capacity in ordered_configs:

                cmd = [
                    sys.executable,
                    "-m", "scripts.run_benchmark",
                    "--policy", policy,
                    "--num-requests", "200",
                    "--request-rate", str(rate),
                    "--seed", str(seed),
                    "--queue-timeout", "0.4",
                    "--ttft-slo", "0.5",
                    "--tpot-slo", "0.05",
                    "--output-dir", str(output_dir)
                ]

                if capacity is not None:
                    cmd.extend([
                        "--capacity", str(capacity)
                    ])

                print(" ".join(cmd), flush=True)

                if not args.dry_run:
                    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()