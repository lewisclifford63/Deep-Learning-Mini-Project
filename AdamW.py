# AdamW.py
import math
from typing import Iterable, Tuple, Optional, Callable

import torch
from torch.optim import Optimizer


class AdamW(Optimizer):
    r"""
    AdamW optimizer (Adam with decoupled weight decay).

    Algorithm (per parameter vector θ_t):

        g_t = ∇_θ f_t(θ_{t-1})
        m_t   = β_1 m_{t-1} + (1 - β_1) g_t
        v_t   = β_2 v_{t-1} + (1 - β_2) g_t^2
        \hat m_t = m_t / (1 - β_1^t)
        \hat v_t = v_t / (1 - β_2^t)

        θ_t = θ_{t-1} - η_t ( \hat m_t / (sqrt(\hat v_t) + ε) + λ θ_{t-1} )

    All operations are elementwise; λ is weight_decay.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 value: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 value: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        loss: Optional[float] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    state["m_t"] = torch.zeros_like(p)
                    state["v_t"] = torch.zeros_like(p)

                m_t = state["m_t"]
                v_t = state["v_t"]

                state["step"] += 1
                t = state["step"]

                # Update EMA of gradients and squared gradients
                m_t.mul_(beta1).add_(grad, alpha=1 - beta1)
                v_t.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias corrections
                bias_correction1 = 1.0 - beta1 ** t
                bias_correction2 = 1.0 - beta2 ** t

                # Compute step size
                step_size = lr * math.sqrt(bias_correction2) / bias_correction1

                # Decoupled weight decay
                if weight_decay != 0.0:
                    p.add_(p, alpha=-lr * weight_decay)

                # Parameter update
                denom = v_t.sqrt().add_(eps)
                p.addcdiv_(m_t, denom, value=-step_size)

        return loss
