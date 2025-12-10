# AdamDAdapted.py
import math
from typing import Iterable, Tuple, Optional, Callable

import torch
from torch.optim import Optimizer


class AdamDAdapted(Optimizer):
    r"""
    Adam with D-Adaptation (Algorithm 5 in the D-Adaptation paper).

    State per parameter θ:

        m_k, v_k, s_k  (vectors like θ)
    State per param group:

        d_k (scalar learning-rate scale)
        r_k (scalar accumulator)

    For iteration k:

        g_k = ∇_θ f(x_k)
        m_{k+1} = β_1 m_k + (1 - β_1) d_k γ_k g_k
        v_{k+1} = β_2 v_k + (1 - β_2) g_k^2
        A_{k+1} = diag( sqrt(v_{k+1}) + ε )
        x_{k+1} = x_k - A_{k+1}^{-1} m_{k+1}

        s_{k+1} = √β_2 s_k + (1 - √β_2) d_k γ_k g_k
        r_{k+1} = √β_2 r_k + (1 - √β_2) d_k γ_k ⟨ g_k, s_k ⟩_{A_{k+1}^{-1}}

        \hat d_{k+1} = r_{k+1} / ( (1 - √β_2) ||s_{k+1}||_1 )
        d_{k+1} = max(d_k, \hat d_{k+1})

    The inner product ⟨g, s⟩_{A^{-1}} is ∑ (g * s / diag(A)).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        d0: float = 1e-6,
        gamma: float = 1.0,
    ):
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta1 value: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta2 value: {beta2}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if d0 <= 0.0:
            raise ValueError(f"Invalid initial d0 value: {d0}")
        if gamma <= 0.0:
            raise ValueError(f"Invalid gamma value: {gamma}")

        defaults = dict(betas=betas, eps=eps, d=d0, gamma=gamma, r=0.0)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        loss: Optional[float] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            gamma = group["gamma"]
            d_k = group["d"]
            r_k = group["r"]

            sqrt_beta2 = math.sqrt(beta2)

            # Accumulators for this group (scalars)
            inner_g_s_Ainv = 0.0
            l1_s_new = 0.0

            for p in group["params"]:
                if p.grad is None:
                    continue
                g_k = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state["m_k"] = torch.zeros_like(p)
                    state["v_k"] = torch.zeros_like(p)
                    state["s_k"] = torch.zeros_like(p)

                m_k = state["m_k"]
                v_k = state["v_k"]
                s_k = state["s_k"]

                # m_{k+1} = β1 m_k + (1 - β1) d_k γ_k g_k
                m_k.mul_(beta1).add_(g_k, alpha=(1.0 - beta1) * d_k * gamma)

                # v_{k+1} = β2 v_k + (1 - β2) g_k^2
                v_k.mul_(beta2).addcmul_(g_k, g_k, value=1.0 - beta2)

                # A_{k+1}^{-1} = 1 / (sqrt(v_{k+1}) + ε)
                Ainv = v_k.sqrt().add_(eps).reciprocal()

                # Parameter update: x_{k+1} = x_k - A^{-1} m_{k+1}
                p.addcmul_(m_k, Ainv, value=-1.0)

                # inner product ⟨g_k, s_k⟩_{A_{k+1}^{-1}} using *old* s_k
                inner_g_s_Ainv += torch.sum(g_k * s_k * Ainv).item()

                # s_{k+1} = √β2 s_k + (1 - √β2) d_k γ_k g_k
                s_k.mul_(sqrt_beta2).add_(g_k, alpha=(1.0 - sqrt_beta2) * d_k * gamma)

                # accumulate ||s_{k+1}||_1
                l1_s_new += s_k.abs().sum().item()

            # Update r_k and d_k at the group level
            if l1_s_new > 0.0:
                r_k = sqrt_beta2 * r_k + (1.0 - sqrt_beta2) * d_k * gamma * inner_g_s_Ainv
                d_hat = r_k / ((1.0 - sqrt_beta2) * l1_s_new)
                d_k = max(d_k, d_hat)

            group["r"] = r_k
            group["d"] = d_k

        return loss
