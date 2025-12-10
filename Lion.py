# Lion.py
from typing import Iterable, Tuple, Optional, Callable

import torch
from torch.optim import Optimizer


class Lion(Optimizer):
    r"""
    Lion optimizer from "Symbolic Discovery of Optimization Algorithms".

    Given β_1, β_2, λ, η_t:

        g_t = ∇_θ f_t(θ_{t-1})
        c_t = β_1 m_{t-1} + (1 - β_1) g_t
        θ_t = θ_{t-1} - η_t (sign(c_t) + λ θ_{t-1})
        m_t = β_2 m_{t-1} + (1 - β_2) g_t

    Here λ is implemented as decoupled weight decay.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ):
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 value: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 value: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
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
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m_t"] = torch.zeros_like(p)

                m_t = state["m_t"]
                state["step"] += 1

                # Decoupled weight decay
                if weight_decay != 0.0:
                    p.add_(p, alpha=-lr * weight_decay)

                # c_t = β1 m_{t-1} + (1 - β1) g_t
                c_t = beta1 * m_t + (1.0 - beta1) * grad

                # θ_t = θ_{t-1} - η_t * sign(c_t)
                p.add_(c_t.sign(), alpha=-lr)

                # m_t = β2 m_{t-1} + (1 - β2) g_t
                m_t.mul_(beta2).add_(grad, alpha=1.0 - beta2)

        return loss
