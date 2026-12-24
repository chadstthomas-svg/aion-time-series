"""Command-line interface for AION time-series forecasting."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import pandas as pd

from .pipeline import AionPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aion-forecast",
        description="Zero-shot probabilistic time-series forecasting from CSV files.",
    )
    parser.add_argument("input", help="Path to input CSV file.")
    parser.add_argument("--horizon", type=int, default=24, help="Forecast horizon (steps).")
    parser.add_argument("--output", default="forecast.csv", help="Path to output CSV file.")
    parser.add_argument("--model", default="small", help="Size alias (tiny..large), local path, or HF repo ID.")
    parser.add_argument("--id-col", default="item_id", help="Series ID column name.")
    parser.add_argument("--time-col", default="timestamp", help="Timestamp column name.")
    parser.add_argument("--target", default="target", help="Target column name.")
    parser.add_argument("--freq", default=None, help="Optional pandas frequency string (auto-inferred if omitted).")
    parser.add_argument("--quantiles", default="0.1,0.5,0.9", help="Comma-separated quantile levels.")
    parser.add_argument("--device-map", default="auto", help="Device map passed to AionPipeline.")
    parser.add_argument("--experts", default="core", choices=("anchor", "core", "full"), help="Expert pool.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    q_levels = tuple(float(tok.strip()) for tok in args.quantiles.split(",") if tok.strip())
    df = pd.read_csv(args.input)
    pipeline = AionPipeline.from_pretrained(args.model, device_map=args.device_map, experts=args.experts)
    pred = pipeline.predict_df(
        df,
        prediction_length=args.horizon,
        quantile_levels=q_levels,
        id_column=args.id_col,
        timestamp_column=args.time_col,
        target=args.target,
        freq=args.freq,
    )
    pred.to_csv(args.output, index=False)
    print(f"Wrote {len(pred)} forecast rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
