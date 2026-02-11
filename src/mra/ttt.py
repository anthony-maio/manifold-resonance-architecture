from __future__ import annotations

import numpy as np
from scipy.special import softmax


class TTTScoringLayer:
    """Test-Time Training layer for adaptive stress scoring.

    Adapts scoring weights during inference using low-rank fast weights.
    y = f(x; theta_fixed, theta_fast(x)) where theta_fast updates via dual-form gradients.

    Standard scoring:  stress = 0.5*nli + 0.3*(1-cos) + 0.2*jsd
    TTT scoring:       stress = w(x) . [nli, 1-cos, jsd]
                       where w(x) = softmax(theta_fixed + diag(A @ B))

    The low-rank matrices A and B are updated based on observed dissonance
    patterns and downstream utility signals. Channels that correlate with
    high-utility outcomes receive increased weight.

    Reference: "Learning to (Learn at Test Time)" (ICML 2024)
    """

    def __init__(
        self,
        base_weights: list[float],
        rank: int = 4,
        inner_lr: float = 0.01,
    ):
        base = np.array(base_weights, dtype=np.float64)
        # Store logits so that softmax(theta_fixed) recovers the desired base weights.
        # Since softmax(log(w)) = w / sum(w) = w when w sums to 1.
        self.theta_fixed = np.log(base)
        self.n_weights = len(base_weights)
        self.rank = rank
        self.inner_lr = inner_lr

        # Low-rank fast weight matrices
        self.A = np.zeros((self.n_weights, rank))
        self.B = np.zeros((rank, self.n_weights))

    def get_weights(self) -> np.ndarray:
        """Return adapted weights: softmax(theta_fixed + diag(A @ B))."""
        theta_fast = np.diag(self.A @ self.B)
        return softmax(self.theta_fixed + theta_fast)

    def adapt(self, signals: list[dict]) -> None:
        """Update fast weights using dual-form gradient computation.

        Each signal dict contains:
            - nli_contribution: float - NLI channel's contribution to stress
            - cosine_contribution: float - Cosine channel's contribution
            - jsd_contribution: float - JSD channel's contribution
            - utility: float - Downstream utility of the resulting inquiry

        Gradient pushes weights toward channels that correlated with high utility.

        Dual form: W_t = W_0 + lr * sum_{i<t} grad_i (via cumsum for parallelism)
        """
        if not signals:
            return

        grads = np.zeros((len(signals), self.n_weights))
        for i, sig in enumerate(signals):
            contributions = np.array([
                sig["nli_contribution"],
                sig["cosine_contribution"],
                sig["jsd_contribution"],
            ])
            utility = sig["utility"]
            grads[i] = contributions * utility

        # Dual form: cumulative sum of gradients
        cumulative_grads = np.cumsum(grads, axis=0)
        total_grad = cumulative_grads[-1]

        # Low-rank update
        self.A[:, 0] += self.inner_lr * total_grad
        self.B[0, :] += self.inner_lr * total_grad

    def reset(self) -> None:
        """Reset fast weights to zero (return to base weights)."""
        self.A = np.zeros((self.n_weights, self.rank))
        self.B = np.zeros((self.rank, self.n_weights))
