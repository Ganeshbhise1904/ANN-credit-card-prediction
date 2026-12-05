"""
Credit Card Balance Predictor - Flask app around a pre-trained Keras ANN.

Model facts (read from the uploaded PKL):
  * Keras 3.13.2 Sequential (pickled), REGRESSION model
  * Input shape (None, 10) -> Dense(8, relu) -> Dense(15, relu) -> Dense(20, relu) -> Dense(1, linear)
  * Loss: MSE.  Output: a single continuous number = predicted Balance.
  * The PKL stores only the network - no scaler / encoder. The optimizer state inside it
    shows it was trained on RAW (unscaled) numeric values, so none is applied here.
"""
import logging
import math
import os
import pickle
import threading
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "ann_model.pkl"))
MODEL_NAME = "Credit Balance ANN"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("balance-app")

# --------------------------------------------------------------------------
# Feature schema. ORDER MATTERS: this is the exact column order of the model.
# --------------------------------------------------------------------------
FEATURE_ORDER = ["Income", "Limit", "Rating", "Cards", "Age",
                 "Education", "Gender", "Student", "Married", "Ethnicity"]

NUMERIC_FIELDS = {
    # name: (label, hint, min, max, integer_only, step)
    "Income":    ("Income",    "Annual income in $ thousands", 0, 1000, False, 0.001),
    "Limit":     ("Limit",     "Credit limit in $",             0, 100000, False, 1),
    "Rating":    ("Rating",    "Credit rating score",           0, 2000, False, 1),
    "Cards":     ("Cards",     "Number of credit cards",        0, 20, True, 1),
    "Age":       ("Age",       "Age in years",                  18, 110, False, 1),
    "Education": ("Education", "Years of education",            0, 30, False, 1),
}

# Label encodings (alphabetical, as sklearn LabelEncoder produces on the
# standard ISLR "Credit" data, where the raw value is " Male" with a leading space).
# If your training notebook used a different mapping, change it HERE only.
CATEGORICAL_FIELDS = {
    "Gender":    ("Gender",    {"Male": 0, "Female": 1}),
    "Student":   ("Student",   {"No": 0, "Yes": 1}),
    "Married":   ("Married",   {"No": 0, "Yes": 1}),
    "Ethnicity": ("Ethnicity", {"African American": 0, "Asian": 1, "Caucasian": 2}),
}

# --------------------------------------------------------------------------
# Model loading (pickle, as requested) - once, thread-safe
# --------------------------------------------------------------------------
_model = None
_model_error = None
_lock = threading.Lock()


def load_model():
    global _model, _model_error
    with _lock:
        if _model is not None:
            return _model
        try:
            import keras  # noqa: F401  (registers Keras classes before unpickling)
            with open(MODEL_PATH, "rb") as fh:
                model = pickle.load(fh)
            shape = tuple(model.input_shape)
            if shape[-1] != len(FEATURE_ORDER):
                raise ValueError(f"Model expects {shape[-1]} features, app defines {len(FEATURE_ORDER)}")
            _model, _model_error = model, None
            log.info("Model loaded from %s (input_shape=%s)", MODEL_PATH, shape)
        except Exception as exc:  # keep the app alive; /health and /predict report it
            _model_error = f"{type(exc).__name__}: {exc}"
            log.exception("Model failed to load")
        return _model


def validate(payload):
    """Return (feature_vector, cleaned_inputs, errors)."""
    errors, vec, cleaned = {}, [], {}
    for name in FEATURE_ORDER:
        raw = payload.get(name)
        if name in NUMERIC_FIELDS:
            label, _, lo, hi, integer, _ = NUMERIC_FIELDS[name]
            if raw is None or str(raw).strip() == "":
                errors[name] = f"{label} is required."
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                errors[name] = f"{label} must be a number."
                continue
            if not math.isfinite(val):
                errors[name] = f"{label} must be a finite number."
            elif integer and val != int(val):
                errors[name] = f"{label} must be a whole number."
            elif not lo <= val <= hi:
                errors[name] = f"{label} must be between {lo:g} and {hi:g}."
            else:
                vec.append(val)
                cleaned[name] = int(val) if integer else val
        else:
            label, mapping = CATEGORICAL_FIELDS[name]
            if raw is None or str(raw).strip() == "":
                errors[name] = f"Please select {label}."
            elif raw not in mapping:
                errors[name] = f"Invalid {label}: choose one of {', '.join(mapping)}."
            else:
                vec.append(float(mapping[raw]))
                cleaned[name] = raw
    return vec, cleaned, errors


# --------------------------------------------------------------------------
app = Flask(__name__)


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_name=MODEL_NAME,
        numeric_fields=[(k, *v) for k, v in NUMERIC_FIELDS.items()],
        categorical_fields=[(k, v[0], list(v[1])) for k, v in CATEGORICAL_FIELDS.items()],
        feature_order=FEATURE_ORDER,
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(ok=False, error="Request body must be JSON."), 400

    vec, cleaned, errors = validate(payload)
    if errors:
        return jsonify(ok=False, error="Please fix the highlighted fields.", fields=errors), 422

    model = load_model()
    if model is None:
        return jsonify(ok=False, error="Model is not available on the server.", detail=_model_error), 503

    try:
        x = np.asarray([vec], dtype="float32")          # shape (1, 10), exact feature order
        with _lock:
            out = model.predict(x, verbose=0)
        value = float(np.asarray(out).reshape(-1)[0])
        if not math.isfinite(value):
            raise ValueError("Model returned a non-finite value.")
    except Exception as exc:
        log.exception("Prediction failed")
        return jsonify(ok=False, error="Prediction failed.", detail=str(exc)), 500

    return jsonify(ok=True, prediction=value, inputs=cleaned,
                   model={"name": MODEL_NAME, "type": "Regression (Keras ANN)", "target": "Balance"})


@app.route("/health")
def health():
    model = load_model()
    return jsonify(status="ok" if model is not None else "model_unavailable",
                   model_loaded=model is not None, error=_model_error,
                   features=FEATURE_ORDER), (200 if model is not None else 503)


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
else:
    load_model()  # load at gunicorn start-up so the first request is fast
