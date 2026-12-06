# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# Ported (MARS-AdamW only) from the official MARS repository, https://github.com/AGI-Arena/MARS,
# file MARS/optimizers/mars.py (main branch, sha256 5bee9e72aea3f043b415022fd0e732b4995436bd4d3faea4c347c0d54ef273e0).
# Licensed under the Apache License, Version 2.0; you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Modifications: MARS-AdamW only (mars-lion / mars-shampoo dropped, no torch.compile'd Newton-Schulz); hyper-parameters
# read per param group (defaults identical to the reference constructor); `matrix_rule` option (reference rule "eq2" =
# MARS only for 2-D tensors is the default, "ge2" also routes conv kernels through MARS); `lr_1d=None` /
# `weight_decay_1d=None` = "same as the group"; the c_t norm clip is computed without a host sync (c / max(||c||, 1),
# bit-identical to the reference branch); the approximate last gradient is stored as a copy instead of an alias of
# p.grad (identical numbers, robust to zero_grad(set_to_none=False)); the grad-is-None print and the unused NumPy/os
# imports removed.
"""MARS-AdamW (Yuan, Liu, Wu, Zhou, Gu, "MARS: Unleashing the Power of Variance Reduction for Training Large Models",
ICML 2025, arXiv 2411.10438) -- pure-torch port of the official ``MARS/optimizers/mars.py``.

Update rule (exactly what :meth:`MARS.step` computes; ``t`` = per-parameter step count starting at 1, ``g_t`` = the
current gradient ``p.grad``, ``g_prev`` = state ``last_grad`` = the previous step's gradient (zeros at t = 1) in the
approximate form ``is_approx=True`` that the paper and the README use for all reported results):

*Matrix parameters* (``optimize_1d`` or the parameter counts as a matrix under ``matrix_rule``)::

    c_t   = g_t + gamma * beta1 / (1 - beta1) * (g_t - g_prev)          # scaled gradient correction
    c_t   = c_t / ||c_t||_2            if ||c_t||_2 > 1                  # per-tensor clip to norm 1
    m_t   = beta1 * m_{t-1} + (1 - beta1) * c_t
    v_t   = beta2 * v_{t-1} + (1 - beta2) * c_t ** 2                     # note: c_t, not g_t (as in the code)
    bc1   = 1 - beta1 ** t ;  bc2 = 1 - beta2 ** t
    denom = (sqrt(v_t) / sqrt(bc2) + eps) * bc1                          # amsgrad: sqrt(max_s v_s)
    p    <- p - lr * (weight_decay * p + m_t / denom)                    # decoupled weight decay (p before the update)

*Other parameters* (biases, norm scales; the reference "use AdamW for 1-D params" branch)::

    m_t   = b1 * m_{t-1} + (1 - b1) * g_t ;  v_t = b2 * v_{t-1} + (1 - b2) * g_t ** 2      # (b1, b2) = betas_1d
    denom = (sqrt(v_t) / sqrt(1 - b2 ** t) + eps) * (1 - b1 ** t)
    p    <- p - lr * lr_1d_factor * (weight_decay_1d * p + m_t / denom)

then (approximate form) ``last_grad <- g_t`` for every parameter. ``lr`` is the param group's *current* lr, so an
external LR scheduler scales both branches; ``lr_1d_factor = lr_1d / lr`` (constructor values, as in the reference).
The exact form (``is_approx=False``) needs a second gradient ``grad f(x_{t-1}, xi_t)`` per step; the reference API
(:meth:`update_previous_grad` / :meth:`update_last_grad`) is ported unchanged, but the training engine only uses the
approximate form.

``matrix_rule``: ``"eq2"`` (reference: ``len(grad.shape) == 2``, i.e. Linear weights only) or ``"ge2"`` (every tensor
with ``ndim >= 2``, so Conv1d/2d/3d kernels too -- what a 3-D CNN decoder needs, since it has no 2-D weights at all).

Reference-constructor defaults: lr 3e-3, betas (0.95, 0.99), eps 1e-8, weight_decay 0, amsgrad False, gamma 0.025,
is_approx True, mars_type "mars-adamw", optimize_1d False, lr_1d 3e-3, betas_1d (0.9, 0.95), weight_decay_1d 0.1.
The engine (``train.optimizer: mars``) overrides lr / weight_decay with the config values, sets ``lr_1d = lr``
(factor 1), ``weight_decay_1d = None`` (the group's weight decay) and ``matrix_rule = "ge2"`` unless
``train.optimizer_params`` says otherwise (see :func:`anvs.train.build_optimizer`).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Optional, Tuple

import torch
from torch.optim.optimizer import Optimizer

MATRIX_RULES = ("eq2", "ge2")


def _is_matrix(p: torch.Tensor, rule: str) -> bool:
    return p.dim() == 2 if rule == "eq2" else p.dim() >= 2


class MARS(Optimizer):
    """MARS-AdamW. See the module docstring for the exact update rule and the differences to the reference file."""

    def __init__(self, params: Iterable[Any], lr: float = 3e-3, betas: Tuple[float, float] = (0.95, 0.99),
                 eps: float = 1e-8, weight_decay: float = 0.0, amsgrad: bool = False, gamma: float = 0.025,
                 is_approx: bool = True, mars_type: str = "mars-adamw", optimize_1d: bool = False,
                 lr_1d: Optional[float] = 3e-3, betas_1d: Tuple[float, float] = (0.9, 0.95),
                 weight_decay_1d: Optional[float] = 0.1, matrix_rule: str = "eq2") -> None:
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        for i, b in enumerate(tuple(betas) + tuple(betas_1d)):
            if not 0.0 <= b < 1.0:
                raise ValueError(f"Invalid beta parameter at index {i}: {b}")
        if mars_type != "mars-adamw":
            raise ValueError(f"only mars_type='mars-adamw' is ported, got {mars_type!r}")
        if matrix_rule not in MATRIX_RULES:
            raise ValueError(f"matrix_rule must be one of {MATRIX_RULES}, got {matrix_rule!r}")
        if not 0.0 <= gamma:
            raise ValueError(f"Invalid gamma: {gamma}")
        lr_1d_factor = 1.0 if lr_1d is None else (float(lr_1d) / lr if lr > 0 else 1.0)
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, amsgrad=amsgrad, gamma=gamma,
                        optimize_1d=optimize_1d, lr_1d_factor=lr_1d_factor, betas_1d=tuple(betas_1d),
                        weight_decay_1d=weight_decay_1d, matrix_rule=matrix_rule)
        super().__init__(params, defaults)
        self.is_approx = bool(is_approx)
        self.mars_type = mars_type
        self.step_num = 0

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("amsgrad", False)

    # ------------------------------------------------------------- exact form (reference API, unused by the engine)
    @torch.no_grad()
    def update_last_grad(self) -> None:
        if not self.is_approx:
            for group in self.param_groups:
                for p in group["params"]:
                    state = self.state[p]
                    if "previous_grad" not in state:
                        continue
                    if "last_grad" not in state:
                        state["last_grad"] = torch.zeros_like(p)
                    state["last_grad"].copy_(state["previous_grad"])

    @torch.no_grad()
    def update_previous_grad(self) -> None:
        if not self.is_approx:
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "previous_grad" not in state:
                        state["previous_grad"] = torch.zeros_like(p)
                    state["previous_grad"].copy_(p.grad)

    # ------------------------------------------------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        step = self.step_num
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            beta1, beta2 = group["betas"]
            b1d, b2d = group["betas_1d"]
            eps, amsgrad, gamma = group["eps"], group["amsgrad"], group["gamma"]
            wd_1d = wd if group["weight_decay_1d"] is None else group["weight_decay_1d"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("MARS does not support sparse gradients")
                state = self.state[p]
                if "exp_avg" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if "last_grad" not in state:  # exact form: update_last_grad may have set it already
                        state["last_grad"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                step = state["step"]
                exp_avg, exp_avg_sq, last_grad = state["exp_avg"], state["exp_avg_sq"], state["last_grad"]
                if group["optimize_1d"] or _is_matrix(grad, group["matrix_rule"]):
                    c_t = (grad - last_grad).mul(gamma * (beta1 / (1.0 - beta1))).add(grad)
                    c_t = c_t / torch.norm(c_t).clamp_min(1.0)   # == c_t / ||c_t|| iff ||c_t|| > 1, else c_t / 1
                    exp_avg.mul_(beta1).add_(c_t, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(c_t, c_t, value=1.0 - beta2)
                    bc1, bc2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
                    lr_eff, wd_eff = lr, wd
                else:
                    exp_avg.mul_(b1d).add_(grad, alpha=1.0 - b1d)
                    exp_avg_sq.mul_(b2d).addcmul_(grad, grad, value=1.0 - b2d)
                    bc1, bc2 = 1.0 - b1d ** step, 1.0 - b2d ** step
                    lr_eff, wd_eff = lr * group["lr_1d_factor"], wd_1d
                if amsgrad:
                    torch.max(state["max_exp_avg_sq"], exp_avg_sq, out=state["max_exp_avg_sq"])
                    sq = state["max_exp_avg_sq"]
                else:
                    sq = exp_avg_sq
                denom = sq.sqrt().mul(1 / math.sqrt(bc2)).add(eps).mul(bc1)
                real_update = -lr_eff * torch.mul(p, wd_eff).add(exp_avg.div(denom))
                p.add_(real_update)
                if self.is_approx:
                    last_grad.copy_(grad)
        self.step_num = step
        return loss
