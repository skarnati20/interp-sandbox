from __future__ import annotations

from typing import Optional
import numpy as np

from ...store import ActivationDataset
from ..base import Steerer


class CentroidSteerer(Steerer):
    """
    Computes class centroid steering vectors across one or multiple layers:
        direction_l = mean(X[y == 1, l]) - mean(X[y == 0, l])
    Intervention shifts activations along the direction scaled by alpha:
        activation' = activation + alpha * direction
    """

    def __init__(self, alpha: float = 1.0, normalize: bool = False):
        self.alpha = alpha
        self.normalize = normalize
        self.steering_direction: Optional[np.ndarray] = None
        self.layer_ids: list[int] = []
        self.layer_deltas: dict[int, np.ndarray] = {}

    def fit(self, train_set: ActivationDataset) -> None:
        x = train_set.X
        y = np.asarray(train_set.y)

        pos_mask = (y == 1)
        neg_mask = (y == 0)

        if not np.any(pos_mask):
            raise ValueError("CentroidSteerer requires at least one positive (class 1) sample.")
        if not np.any(neg_mask):
            raise ValueError("CentroidSteerer requires at least one negative (class 0) sample.")

        pos_centroid = np.mean(x[pos_mask], axis=0)
        neg_centroid = np.mean(x[neg_mask], axis=0)

        direction = pos_centroid - neg_centroid

        if x.ndim == 3:
            # Multi-layer tensor: shape [L, hidden_dim]
            self.layer_ids = list(train_set.layer_ids) if train_set.layer_ids else list(range(direction.shape[0]))
            if self.normalize:
                norms = np.linalg.norm(direction, axis=-1, keepdims=True)
                direction = direction / np.maximum(norms, 1e-8)
            self.steering_direction = direction
            self.layer_deltas = {
                l_id: self.alpha * direction[i]
                for i, l_id in enumerate(self.layer_ids)
            }
        else:
            # Single-layer tensor: shape [hidden_dim]
            if self.normalize:
                norm = np.linalg.norm(direction)
                if norm > 1e-8:
                    direction = direction / norm
            self.steering_direction = direction
            l_id = train_set.layer_ids[0] if train_set.layer_ids else 20
            self.layer_ids = [l_id]
            self.layer_deltas = {l_id: self.alpha * direction}

    def get_layer_deltas(self) -> dict[int, np.ndarray]:
        if not self.layer_deltas:
            raise ValueError("CentroidSteerer has not been fitted yet. Call fit() first.")
        return self.layer_deltas

    def get_vector(self) -> np.ndarray:
        if self.steering_direction is None:
            raise ValueError("CentroidSteerer has not been fitted yet. Call fit() first.")
        if self.steering_direction.ndim == 2:
            return self.alpha * self.steering_direction[0]
        return self.alpha * self.steering_direction

    def intervene(self, activation: np.ndarray) -> np.ndarray:
        if self.steering_direction is None:
            raise ValueError("CentroidSteerer has not been fitted yet. Call fit() first.")
        if self.steering_direction.ndim == 2:
            if activation.ndim <= 2 and activation.shape[-1] == self.steering_direction.shape[-1]:
                return activation + self.alpha * self.steering_direction[0]
        return activation + self.alpha * self.steering_direction
