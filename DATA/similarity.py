import numpy as np


def get_Gauss_Similarity(interaction_matrix, eps=1e-12):
    X = np.asarray(interaction_matrix, dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError("interaction_matrix contains NaN or Inf")

    denom = np.mean(X ** 2, axis=0).sum()
    delta = 1.0 / max(float(denom), eps)

    alpha = np.sum(X ** 2, axis=1, keepdims=True)
    dist = alpha + alpha.T - 2.0 * (X @ X.T)


    dist = np.maximum(dist, 0.0)

    result = np.exp(-delta * dist)
    result = np.nan_to_num(result, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(result, 0.0, 1.0).astype(np.float32)
