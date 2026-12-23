"""Minimal Gradio Space for AION zero-shot probabilistic time-series forecasting."""

from __future__ import annotations

import io
import tempfile

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from aion import AionPipeline


def run_forecast(
    csv_file: str | None,
    size: str,
    horizon: int,
    id_col: str,
    time_col: str,
    target_col: str,
):
    if csv_file is None:
        return None, None, None, "Please upload a CSV file."
    df = pd.read_csv(csv_file)
    pipeline = AionPipeline.from_pretrained(size)
    pred = pipeline.predict_df(
        df,
        prediction_length=int(horizon),
        quantile_levels=(0.1, 0.5, 0.9),
        id_column=id_col,
        timestamp_column=time_col,
        target=target_col,
    )

    # Plot first series
    first_id = df[id_col].iloc[0]
    hist = df[df[id_col] == first_id].copy()
    hist[time_col] = pd.to_datetime(hist[time_col])
    hist = hist.sort_values(time_col).tail(min(len(hist), 120))
    fc = pred[pred[id_col] == first_id].copy()
    fc[time_col] = pd.to_datetime(fc[time_col])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hist[time_col], hist[target_col], label="History", color="#1f77b4", linewidth=1.8)
    ax.plot(fc[time_col], fc["predictions"], label="AION Median (0.5)", color="#ff7f0e", linewidth=2.0)
    ax.fill_between(
        fc[time_col],
        fc["0.1"],
        fc["0.9"],
        color="#ff7f0e",
        alpha=0.22,
        label="80% Interval (0.1–0.9)",
    )
    ax.set_title(f"AION ({size}) Forecast — Series: {first_id}")
    ax.set_xlabel(time_col)
    ax.set_ylabel(target_col)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    pred.to_csv(tmp.name, index=False)
    buf = io.StringIO()
    pred.head(20).to_csv(buf, index=False)
    return fig, pred.head(50), tmp.name, f"Generated {len(pred)} forecast rows using aion-{size}."


with gr.Blocks(title="AION Time-Series Forecasting") as demo:
    gr.Markdown(
        "# AION Zero-Shot Probabilistic Forecasting\n"
        "Upload a CSV with `item_id`, `timestamp`, and `target` columns to generate probabilistic forecasts "
        "with strict causality and pure Apache-2.0 licensing."
    )
    with gr.Row():
        csv_in = gr.File(label="Upload CSV", file_types=[".csv"], type="filepath")
        with gr.Column():
            size_in = gr.Dropdown(["tiny", "mini", "small", "base", "large"], value="small", label="Model Size")
            horizon_in = gr.Slider(1, 168, value=24, step=1, label="Forecast Horizon")
            id_in = gr.Textbox(value="item_id", label="ID Column")
            time_in = gr.Textbox(value="timestamp", label="Timestamp Column")
            target_in = gr.Textbox(value="target", label="Target Column")
    btn = gr.Button("Forecast", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    plot_out = gr.Plot(label="Forecast Plot (first series)")
    table_out = gr.Dataframe(label="Forecast Preview (top 50 rows)")
    file_out = gr.File(label="Download Full Forecast CSV")
    btn.click(
        run_forecast,
        inputs=[csv_in, size_in, horizon_in, id_in, time_in, target_in],
        outputs=[plot_out, table_out, file_out, status],
    )

if __name__ == "__main__":
    demo.launch()
