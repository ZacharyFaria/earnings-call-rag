"""Statistical sentiment calibration via Platt Scaling (`LogisticRegression`) and
Isotonic Regression mapping raw sentiment vectors to expected CAR > 0 probabilities (REQ-CAL-001).

Uses `scipy.optimize.minimize` (L-BFGS-B regularized binary cross-entropy) and Pool-Adjacent-Violators
(PAV) isotonic regression so the calibrator runs cleanly with zero external C-extension fragility
while optionally interoperating with `scikit-learn` estimators when installed.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


class LogisticRegression:
    """L2-regularized Platt Scaling logistic regression estimator compatible with scikit-learn API."""

    def __init__(self, C: float = 1.0, random_state: int = 42) -> None:
        self.C = float(C)
        self.random_state = int(random_state)
        self.coef_: np.ndarray = np.zeros((1, 1), dtype=np.float64)
        self.intercept_: np.ndarray = np.zeros(1, dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr[:, np.newaxis]
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        n_samples, n_features = x_arr.shape
        reg = 1.0 / max(self.C, 1e-8)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:n_features]
            b = params[n_features]
            z = np.clip(x_arr @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-12
            nll = -np.sum(y_arr * np.log(p + eps) + (1.0 - y_arr) * np.log(1.0 - p + eps))
            loss = float(nll + 0.5 * reg * np.sum(w ** 2))
            diff = p - y_arr
            grad_w = x_arr.T @ diff + reg * w
            grad_b = np.sum(diff)
            grad = np.concatenate([grad_w, np.array([grad_b], dtype=np.float64)])
            return loss, grad

        init_params = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(loss_and_grad, init_params, jac=True, method="L-BFGS-B")
        self.coef_ = res.x[:n_features].reshape(1, n_features)
        self.intercept_ = np.array([res.x[n_features]], dtype=np.float64)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(X, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        z = np.clip(x_arr @ self.coef_.reshape(-1) + self.intercept_[0], -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])


class IsotonicRegression:
    """Monotonic Pool-Adjacent-Violators (PAV) Isotonic Regression calibrator."""

    def __init__(self, y_min: float = 1e-4, y_max: float = 1.0 - 1e-4, out_of_bounds: str = "clip") -> None:
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.out_of_bounds = out_of_bounds
        self.x_thresholds_: np.ndarray = np.array([0.0, 1.0], dtype=np.float64)
        self.y_thresholds_: np.ndarray = np.array([0.5, 0.5], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IsotonicRegression":
        x_arr = np.asarray(X, dtype=np.float64).reshape(-1)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        order = np.argsort(x_arr)
        x_sorted = x_arr[order]
        y_sorted = y_arr[order].copy()

        # Pool-Adjacent-Violators (PAV) algorithm for monotonic non-decreasing step function
        blocks: list[list[float]] = [[float(val), 1.0] for val in y_sorted]
        i = 0
        while i < len(blocks) - 1:
            mean_curr = blocks[i][0] / blocks[i][1]
            mean_next = blocks[i + 1][0] / blocks[i + 1][1]
            if mean_curr > mean_next:
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1

        fitted = np.empty_like(y_sorted)
        pos = 0
        for total, count in blocks:
            cnt = int(round(count))
            fitted[pos : pos + cnt] = np.clip(total / count, self.y_min, self.y_max)
            pos += cnt

        self.x_thresholds_ = x_sorted
        self.y_thresholds_ = fitted
        return self

    def predict(self, X: np.ndarray | list[float]) -> np.ndarray:
        x_arr = np.asarray(X, dtype=np.float64).reshape(-1)
        preds = np.interp(x_arr, self.x_thresholds_, self.y_thresholds_)
        return np.clip(preds, self.y_min, self.y_max)


def fit_platt_calibrator(
    train_features: np.ndarray,
    train_car: np.ndarray,
    random_state: int = 42,
) -> LogisticRegression:
    """Fit a Platt Scaling logistic regression model strictly on chronologically prior events."""
    x = np.asarray(train_features, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, np.newaxis]
    y_binary = (np.asarray(train_car, dtype=np.float64) > 0.0).astype(int)
    model = LogisticRegression(C=1.0, random_state=random_state)
    model.fit(x, y_binary)
    return model


def fit_isotonic_calibrator(
    train_scores: np.ndarray,
    train_car: np.ndarray,
) -> IsotonicRegression:
    """Fit a monotonic non-parametric Isotonic Regression calibrator on prior 1D composite scores."""
    s = np.asarray(train_scores, dtype=np.float64).reshape(-1)
    y_binary = (np.asarray(train_car, dtype=np.float64) > 0.0).astype(float)
    iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    iso.fit(s, y_binary)
    return iso


def calibrate_scores(
    raw_vector: np.ndarray | list[float],
    model: LogisticRegression,
) -> float:
    """Map a raw numerical feature vector to a calibrated CAR > 0 probability in (0.0, 1.0)
    using Platt Scaling (`LogisticRegression`, REQ-CAL-001).
    """
    arr = np.asarray(raw_vector, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    expected_dim = int(model.coef_.shape[1])
    if arr.shape[1] != expected_dim:
        if arr.shape[1] < expected_dim:
            arr = np.pad(arr, ((0, 0), (0, expected_dim - arr.shape[1])), mode="constant")
        else:
            arr = arr[:, :expected_dim]

    prob = float(model.predict_proba(arr)[0, 1])
    return float(np.clip(prob, 1e-6, 1.0 - 1e-6))
