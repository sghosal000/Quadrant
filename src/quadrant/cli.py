import argparse
from pathlib import Path

import numpy as np

from quadrant.catalog.load import load_hyg
from quadrant.config import load_config


def cmd_stats(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    csv_path = args.catalog if args.catalog is not None else config.catalog.path
    mag_limit = args.mag_limit if args.mag_limit is not None else config.catalog.mag_limit

    if not Path(csv_path).exists():
        raise SystemExit(
            f"Catalog not found: {csv_path}\n"
            "Download the HYG CSV into data/"
        )

    cat = load_hyg(csv_path, mag_limit, config.catalog.columns)
    total = len(cat.mag)
    print(f"Catalog : {csv_path}")
    print(f"Stars (mag <= {mag_limit}): {total}")
    if total == 0:
        return


    lo = int(np.floor(cat.mag.min()))
    hi = int(np.floor(cat.mag.max()))
    edges = np.arange(lo, hi + 2)
    counts, _ = np.histogram(cat.mag, bins=edges)
    print("By magnitude bin:")
    for left, count in zip(edges[:-1], counts, strict=True):
        if count == 0:
            continue  # skip empty bins
        print(f"  [{left:+d}, {left + 1:+d}): {count}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="quadrant", description="A star catalog query tool.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("quadrant.toml"),
        help="Path to the config file (default: quadrant.toml)"
    )
    subparsers = parser.add_subparsers(required=True)

    stats_parser = subparsers.add_parser("stats", help="Shows Catalog summary")
    stats_parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="override [catalog].path"
    )
    stats_parser.add_argument(
        "--mag-limit",
        type=float,
        default=None,
        help="override [catalog].mag_limit"
    )
    stats_parser.set_defaults(func=cmd_stats)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
