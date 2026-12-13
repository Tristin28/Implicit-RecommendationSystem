"""MLflow model entry point. Each input row is one recommendation request."""

import joblib
from mlflow.models import set_model
from mlflow.pyfunc import PythonModel
import pandas as pd

from recs.serve import serve


class RecommendationModel(PythonModel):
    def load_context(self, context):
        self.serve_kwargs = joblib.load(context.artifacts["bundle"])["serve_kwargs"]

    def predict(self, model_input: pd.DataFrame):
        history = model_input.get("history", [None] * len(model_input))
        recommendations = [
            [int(item) for item in serve(int(seed), () if prior is None else prior, **self.serve_kwargs)]
            for seed, prior in zip(model_input["seed"], history, strict=True)
        ]
        return pd.DataFrame({"recommendations": recommendations}, index=model_input.index)


set_model(RecommendationModel())
