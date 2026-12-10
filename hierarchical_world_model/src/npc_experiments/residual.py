"""Residual time structure fitted within contiguous physical-driver histories."""

import numpy as np
from scipy.optimize import minimize


def driver_residuals(data, residual):
    identity = data["recording"].astype(np.int64) * 100000 + data["vehicle"]
    _, index = np.unique(identity, return_inverse=True)
    means = np.bincount(index, weights=residual) / np.bincount(index)
    return residual - means[index], means


def residual_correlations(data, residual, lags=(1, 2, 5, 10, 20)):
    order = np.lexsort((data["frame"], data["vehicle"], data["recording"]))
    recording, vehicle, frame = (
        data[key][order] for key in ("recording", "vehicle", "frame")
    )
    values = residual[order]
    rows = []
    for lag in lags:
        valid = (
            (recording[lag:] == recording[:-lag])
            & (vehicle[lag:] == vehicle[:-lag])
            & (frame[lag:] - frame[:-lag] == 5 * lag)
        )
        a, b = values[:-lag][valid], values[lag:][valid]
        covariance = np.dot(a, b)
        correlation = covariance / max(np.sqrt(np.dot(a, a) * np.dot(b, b)), 1e-12)
        rows.append(
            {
                "lag_seconds": lag * 0.2,
                "pairs": int(valid.sum()),
                "correlation": float(correlation),
            }
        )
    return rows


def autoregression_parameters(coefficients, *, time_scale=1.0, dt=0.04):
    """Keep fitted coarse AR(2) covariance and set a physical sampling interval."""
    poles = np.roots([1, -coefficients[0], -coefficients[1]]).astype(complex)
    a, b = map(float, coefficients)
    rho = a / (1 - b)
    rho2 = a * rho + b
    variance = 1 - a * rho - b * rho2
    if variance <= 0 or abs(rho) >= 1 or np.max(np.abs(poles)) >= 1:
        raise ValueError("Residual autoregression must have a stationary covariance")
    return {
        "source_coefficients": list(map(float, coefficients)),
        "coefficients": [a, b],
        "innovation_std": float(np.sqrt(variance)),
        "initial_correlation": rho,
        "dt_seconds": dt,
        "interval_seconds": 0.2 * time_scale,
        "time_scale": float(time_scale),
    }


def fit_autoregression(data, standardized):
    correlations = residual_correlations(data, standardized)
    order = np.lexsort((data["frame"], data["vehicle"], data["recording"]))
    recording, vehicle, frame = (
        data[key][order] for key in ("recording", "vehicle", "frame")
    )
    valid = (
        (recording[2:] == recording[:-2])
        & (vehicle[2:] == vehicle[:-2])
        & (frame[2:] - frame[1:-1] == 5)
        & (frame[1:-1] - frame[:-2] == 5)
    )
    values = np.asarray(standardized)[order]
    x = np.column_stack((values[1:-1][valid], values[:-2][valid]))
    target = values[2:][valid]
    gram, rhs = x.T @ x, x.T @ target

    def objective(partial):
        p, q = np.tanh(partial)
        coefficients = np.array([p * (1 - q), q])
        error = gram @ coefficients - rhs
        jacobian = np.array([[(1 - p * p) * (1 - q), -p * (1 - q * q)], [0, 1 - q * q]])
        return float(
            (0.5 * coefficients @ gram @ coefficients - coefficients @ rhs)
            / max(len(target), 1)
        ), jacobian.T @ error / max(len(target), 1)

    fit = minimize(
        objective, [0.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(-4, 4), (-4, 4)]
    )
    p, q = np.tanh(fit.x)
    coefficients = [float(p * (1 - q)), float(q)]
    parameters = autoregression_parameters(coefficients)
    return parameters, correlations
