from functools import lru_cache

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field, FiniteFloat

from .pipeline import session

app = FastAPI()


class Request(BaseModel):
    features: list[FiniteFloat] = Field(min_length=6, max_length=6)


@lru_cache
def runtime():
    return session("outputs/x/model.onnx")


@app.post("/predict")
def predict(data: Request):
    x = data.features
    arr = np.array([[*x, x[0] * x[1]]], dtype=np.float32)
    model = runtime()
    return {
        "probabilities": model.run(None, {model.get_inputs()[0].name: arr})[1][
            0
        ].tolist()
    }
