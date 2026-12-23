"""Drop-in AutoGluon-TimeSeries wrapper for ``AionPipeline``.

Install optional dependency with:
    pip install "aion-forecast[autogluon]"

Usage with AutoGluon:
    from autogluon.timeseries import TimeSeriesPredictor
    from aion.integrations import AionAutoGluonModel

    predictor = TimeSeriesPredictor(prediction_length=24, eval_metric="MASE")
    predictor.fit(train_data, hyperparameters={AionAutoGluonModel: {"model": "small"}})
"""

from __future__ import annotations

from typing import Any

from ..pipeline import AionPipeline

try:  # pragma: no cover - optional dependency
    from autogluon.timeseries.models.abstract import AbstractTimeSeriesModel  # type: ignore[import-not-found]
    from autogluon.timeseries.dataset import TimeSeriesDataFrame  # type: ignore[import-not-found]

    _HAS_AUTOGLUON = True
except ImportError:
    AbstractTimeSeriesModel = object  # type: ignore[assignment,misc]
    TimeSeriesDataFrame = Any  # type: ignore[assignment,misc]
    _HAS_AUTOGLUON = False


if _HAS_AUTOGLUON:  # pragma: no cover - optional dependency

    class AionAutoGluonModel(AbstractTimeSeriesModel):
        """AutoGluon-TimeSeries adapter wrapping ``AionPipeline``."""

        def _fit(self, train_data: Any, time_limit: float | None = None, **kwargs: Any) -> "AionAutoGluonModel":
            del train_data, time_limit, kwargs
            params = self._get_model_params()
            model_id = params.get("model", "small")
            device_map = params.get("device_map", "auto")
            self._pipeline = AionPipeline.from_pretrained(model_id, device_map=device_map)
            return self

        def _predict(self, data: Any, known_covariates: Any = None, **kwargs: Any) -> Any:
            del known_covariates, kwargs
            df = data.reset_index()
            pred = self._pipeline.predict_df(
                df,
                prediction_length=self.prediction_length,
                quantile_levels=self.quantile_levels,
                id_column="item_id",
                timestamp_column="timestamp",
                target=self.target,
                freq=self.freq,
            )
            rename_map = {"predictions": "mean"}
            for q in self.quantile_levels:
                rename_map[f"{q:g}"] = str(q)
            pred = pred.rename(columns=rename_map)
            return TimeSeriesDataFrame.from_data_frame(pred, id_column="item_id", timestamp_column="timestamp")

else:

    class AionAutoGluonModel:  # type: ignore[no-redef]
        """Placeholder raising an informative ImportError when AutoGluon is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "AionAutoGluonModel requires AutoGluon-TimeSeries. "
                "Install it with: pip install 'aion-forecast[autogluon]'"
            )
