# Original GroovaMusic code: see LICENSE.txt (GroovaMusic Academic Research License).
# Multistep sampling additions adapted from NidAll/ComfyUI-GroovaMusic-INT8 (GPL-3.0);
# those modifications are GPL-3.0-only. See LICENSE and NOTICE.

"""Flow matching with history conditioning and adaptive projected guidance."""

import logging
import math
import time

import torch

from ..config import CfmConfig
from .flow_head import FlowHead

logger = logging.getLogger("GroovaMusic")

# Multistep solver constants: warp time toward the clean end of the trajectory and
# reuse the previous velocity for second-order accuracy.
_MULTISTEP_HOLD = 1.0 / 40.0
_MULTISTEP_POWER = 2.5
_SUPPORTED_SAMPLERS = ("euler", "multistep")


def _sway(u: float) -> float:
    return u + math.cos(math.pi * 0.5 * u) - 1.0 + u


def _multistep_schedule(steps: int, switch_ratio: float):
    """Return the evaluation times and projected-guidance flags for multistep sampling.

    The schedule starts at the reference hold time (1/40 of the trajectory already
    spent) and spaces the remaining steps so they get denser toward the data.
    """
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be positive")
    start = _sway(1.0 - _MULTISTEP_HOLD)
    times = [start * ((1.0 - i / steps) ** _MULTISTEP_POWER) for i in range(steps + 1)]
    switch_ratio = max(0.0, min(1.0, float(switch_ratio)))
    switch_time = _sway(switch_ratio) if switch_ratio < 1.0 else 0.0
    projected = [t <= switch_time for t in times[:-1]]
    if switch_ratio >= 1.0:
        projected = [False] * steps
    return times, projected


class MomentumBuffer:
    def __init__(self, momentum: float):
        self.momentum = momentum
        self.running_average: "torch.Tensor | float" = 0.0

    def update(self, update_value: torch.Tensor) -> None:
        self.running_average = update_value + self.momentum * self.running_average


class ConditionalFlowMatching(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        cfm_params: CfmConfig,
        estimator: FlowHead,
        mean_mode: bool = False,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.mean_mode = mean_mode

        self.estimator = estimator

        self.history_noise_enabled = cfm_params.history_noise_enabled
        self.history_noise_amax = cfm_params.history_noise_amax
        for name in ("mean", "std"):
            values = torch.tensor(getattr(cfm_params, f"history_noise_{name}"), dtype=torch.float32)
            if values.numel() not in (1, in_channels) or not torch.isfinite(values).all():
                raise ValueError(
                    f"history_noise_{name} must contain 1 or {in_channels} finite values"
                )
            if name == "std" and not (values > 0).all():
                raise ValueError("history_noise_std must be strictly positive")
            self.register_buffer(f"history_noise_{name}", values.view(1, -1, 1), persistent=False)

        # Optional manual CUDA graph for the Euler loop (enabled by the ComfyUI engine
        # after warm-up; falls back transparently if capture is not possible).
        self.use_cuda_graph = False
        self._graph_cache = {}

    def history_condition(self, cond, t, noise, cond_mask=None):
        """Apply the checkpoint noise schedule to valid history frames."""
        if not self.history_noise_enabled:
            return cond
        original_dtype = cond.dtype
        mean = self.history_noise_mean.float()
        std = self.history_noise_std.float()
        a = self.history_noise_amax * t.float().reshape(-1, 1, 1).clamp(0, 1)
        # Apply the noise schedule in latent space, leaving history unchanged at t=0.
        noisy = cond.float() + ((1 - a.square()).sqrt() - 1) * (cond.float() - mean)
        noisy = noisy + a * std * noise.float()
        if cond_mask is None:
            # Without an explicit mask, treat all-zero frames as padding.
            cond_mask = cond.ne(0).any(dim=1, keepdim=True)
        noisy = torch.where(cond_mask.bool(), noisy, torch.zeros_like(noisy))
        active_range = getattr(self.estimator, "cond_active_range", ())
        if active_range:
            channels = torch.arange(self.in_channels, device=cond.device)
            active = (channels >= active_range[0]) & (channels < active_range[1])
            noisy = noisy * active.view(1, -1, 1)
        return noisy.to(original_dtype)

    # Inference
    @torch.inference_mode()
    def forward(
        self,
        mu: torch.Tensor,
        n_timesteps: int,
        patch_size: int,
        cond: torch.Tensor,
        temperature: float = 1.0,
        cfg_value: float = 1.0,
        sway_sampling_coef: float = 1.0,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 1.0,
        apg_cfg_value: "float | None" = None,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        cond_mask: torch.Tensor | None = None,
        sampler: str = "euler",
    ):
        if sampler not in _SUPPORTED_SAMPLERS:
            raise ValueError(f"Unknown sampler {sampler!r}; expected one of {_SUPPORTED_SAMPLERS}")
        if int(n_timesteps) < 1:
            raise ValueError("steps must be positive")
        if sampler == "euler" and int(n_timesteps) < 2:
            raise ValueError(
                "The euler sampler requires at least 2 steps (with 1 step the reference time grid "
                "performs no model evaluations)."
            )
        b, _ = mu.shape
        t = patch_size
        z = torch.randn((b, self.in_channels, t), device=mu.device, dtype=mu.dtype) * temperature

        if sampler == "multistep":
            times, projected = _multistep_schedule(n_timesteps, apg_switch_ratio)
            times_t = torch.tensor(times, device=mu.device, dtype=mu.dtype)
            return self.solve_multistep(
                x=z,
                times=times_t,
                projected=projected,
                mu=mu,
                cond=cond,
                cfg_value=cfg_value,
                use_cfg_zero_star=use_cfg_zero_star,
                cond_mask=cond_mask,
            )

        t_span = torch.linspace(1, 0, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        t_span = t_span + sway_sampling_coef * (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)

        return self.solve_euler(
            x=z,
            t_span=t_span,
            mu=mu,
            cond=cond,
            cfg_value=cfg_value,
            use_cfg_zero_star=use_cfg_zero_star,
            apg_switch_ratio=apg_switch_ratio,
            apg_cfg_value=apg_cfg_value,
            apg_eta=apg_eta,
            apg_momentum=apg_momentum,
            apg_norm_threshold=apg_norm_threshold,
            cond_mask=cond_mask,
        )

    def optimized_scale(self, positive_flat: torch.Tensor, negative_flat: torch.Tensor):
        dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
        squared_norm = torch.sum(negative_flat**2, dim=1, keepdim=True) + 1e-8
        st_star = dot_product / squared_norm
        return st_star

    @staticmethod
    def apg_guidance(
        pred_cond: torch.Tensor,
        pred_uncond: torch.Tensor,
        guidance_scale: float,
        momentum_buffer: "MomentumBuffer | None" = None,
        eta: float = 0.0,
        norm_threshold: float = 0.0,
    ) -> torch.Tensor:
        dims = tuple(range(1, pred_cond.dim()))

        diff = pred_cond - pred_uncond
        if momentum_buffer is not None:
            momentum_buffer.update(diff)
            diff = momentum_buffer.running_average
        if norm_threshold > 0.0:
            diff_norm = diff.norm(p=2, dim=dims, keepdim=True)
            diff = diff * torch.clamp(norm_threshold / (diff_norm + 1e-8), max=1.0)

        guidance = diff.float()
        cond_direction = pred_cond.float()
        cond_direction = cond_direction / (cond_direction.norm(p=2, dim=dims, keepdim=True) + 1e-8)
        guidance_parallel = (guidance * cond_direction).sum(dim=dims, keepdim=True) * cond_direction

        # orthogonal + eta * parallel == guidance + (eta - 1) * parallel
        update = (guidance + (eta - 1.0) * guidance_parallel).to(pred_cond.dtype)
        return pred_cond + (guidance_scale - 1.0) * update

    def solve_euler(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float = 1.0,
        use_cfg_zero_star: bool = True,
        apg_switch_ratio: float = 1.0,
        apg_cfg_value: "float | None" = None,
        apg_eta: float = 0.0,
        apg_momentum: float = -0.5,
        apg_norm_threshold: float = 0.0,
        cond_mask: torch.Tensor | None = None,
    ):
        if self.use_cuda_graph and x.is_cuda and x.shape[0] == 1 and not torch.cuda.is_current_stream_capturing():
            try:
                return self._solve_euler_graph(
                    x, t_span, mu, cond, cfg_value, use_cfg_zero_star, apg_switch_ratio,
                    apg_cfg_value, apg_eta, apg_momentum, apg_norm_threshold, cond_mask,
                )
            except Exception as exc:
                logger.warning("GroovaMusic: flow CUDA graph disabled (%s); continuing eagerly", exc)
                self.use_cuda_graph = False
        history_noise = torch.randn_like(cond) if self.history_noise_enabled else None
        return self._solve_euler_impl(
            x, t_span, mu, cond, cfg_value, use_cfg_zero_star, apg_switch_ratio,
            apg_cfg_value, apg_eta, apg_momentum, apg_norm_threshold, cond_mask, history_noise,
        )

    def _solve_euler_graph(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float,
        use_cfg_zero_star: bool,
        apg_switch_ratio: float,
        apg_cfg_value: "float | None",
        apg_eta: float,
        apg_momentum: float,
        apg_norm_threshold: float,
        cond_mask: torch.Tensor | None,
    ):
        # Random history noise is drawn outside the graph so the RNG sequence matches
        # eager execution and can be copied into a static buffer before every replay.
        history_noise_live = torch.randn_like(cond) if self.history_noise_enabled else None
        key = (
            len(t_span), float(cfg_value), bool(use_cfg_zero_star), float(apg_switch_ratio),
            None if apg_cfg_value is None else float(apg_cfg_value), float(apg_eta),
            float(apg_momentum), float(apg_norm_threshold), cond_mask is not None,
            self.history_noise_enabled, tuple(x.shape), tuple(mu.shape), tuple(cond.shape),
            x.dtype, mu.dtype, cond.dtype, x.device.index,
        )
        entry = self._graph_cache.get(key)
        if entry is not None and entry.get("failed"):
            return self._solve_euler_impl(
                x, t_span, mu, cond, cfg_value, use_cfg_zero_star, apg_switch_ratio,
                apg_cfg_value, apg_eta, apg_momentum, apg_norm_threshold, cond_mask, history_noise_live,
            )

        if entry is None:
            x_buf = x.detach().clone()
            mu_buf = mu.detach().clone()
            cond_buf = cond.detach().clone()
            tspan_buf = t_span.detach().clone()
            noise_buf = history_noise_live.detach().clone() if history_noise_live is not None else None
            mask_buf = cond_mask.detach().clone() if cond_mask is not None else None
            entry = {
                "x": x_buf, "mu": mu_buf, "cond": cond_buf, "tspan": tspan_buf,
                "noise": noise_buf, "mask": mask_buf, "graph": None, "failed": False,
            }

            def load_live_inputs():
                x_buf.copy_(x)
                mu_buf.copy_(mu)
                cond_buf.copy_(cond)
                tspan_buf.copy_(t_span)
                if noise_buf is not None:
                    noise_buf.copy_(history_noise_live)
                if mask_buf is not None:
                    mask_buf.copy_(cond_mask)

            def run_impl():
                return self._solve_euler_impl(
                    x_buf, tspan_buf, mu_buf, cond_buf, cfg_value, use_cfg_zero_star,
                    apg_switch_ratio, apg_cfg_value, apg_eta, apg_momentum,
                    apg_norm_threshold, mask_buf, noise_buf,
                )

            try:
                capture_started = time.perf_counter()
                warm_stream = torch.cuda.Stream(device=x.device)
                warm_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm_stream):
                    # Warm up compiled kernels and allocate the graph's working memory.
                    for _ in range(2):
                        load_live_inputs()
                        run_impl()
                torch.cuda.current_stream().wait_stream(warm_stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                load_live_inputs()
                with torch.cuda.graph(graph):
                    run_impl()
                torch.cuda.synchronize()
                # x_buf was modified during capture; reload the real inputs and replay.
                load_live_inputs()
                graph.replay()
                entry["graph"] = graph
                entry["warm_stream"] = warm_stream
                self._graph_cache[key] = entry
                logger.info(
                    "GroovaMusic: captured flow CUDA graph for %d steps in %.1fs",
                    len(t_span) - 1, time.perf_counter() - capture_started,
                )
                return x_buf.clone()
            except Exception:
                entry["failed"] = True
                self._graph_cache[key] = entry
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                return self._solve_euler_impl(
                    x, t_span, mu, cond, cfg_value, use_cfg_zero_star, apg_switch_ratio,
                    apg_cfg_value, apg_eta, apg_momentum, apg_norm_threshold, cond_mask, history_noise_live,
                )

        entry["x"].copy_(x)
        entry["mu"].copy_(mu)
        entry["cond"].copy_(cond)
        entry["tspan"].copy_(t_span)
        if entry["noise"] is not None:
            entry["noise"].copy_(history_noise_live)
        if entry["mask"] is not None:
            entry["mask"].copy_(cond_mask)
        entry["graph"].replay()
        return entry["x"].clone()

    def solve_multistep(
        self,
        x: torch.Tensor,
        times: torch.Tensor,
        projected,
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float = 1.0,
        use_cfg_zero_star: bool = True,
        cond_mask: torch.Tensor | None = None,
    ):
        if self.use_cuda_graph and x.is_cuda and x.shape[0] == 1 and not torch.cuda.is_current_stream_capturing():
            try:
                return self._solve_multistep_graph(
                    x, times, tuple(bool(p) for p in projected), mu, cond,
                    cfg_value, use_cfg_zero_star, cond_mask,
                )
            except Exception as exc:
                logger.warning("GroovaMusic: flow CUDA graph disabled (%s); continuing eagerly", exc)
                self.use_cuda_graph = False
        history_noise = torch.randn_like(cond) if self.history_noise_enabled else None
        return self._solve_multistep_impl(
            x, times, projected, mu, cond, cfg_value, use_cfg_zero_star,
            cond_mask, history_noise,
        )

    def _solve_multistep_graph(
        self,
        x: torch.Tensor,
        times: torch.Tensor,
        projected: tuple[bool, ...],
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float,
        use_cfg_zero_star: bool,
        cond_mask: torch.Tensor | None,
    ):
        history_noise_live = torch.randn_like(cond) if self.history_noise_enabled else None
        key = (
            "multistep", len(projected), projected, float(cfg_value), bool(use_cfg_zero_star),
            cond_mask is not None, self.history_noise_enabled, tuple(x.shape),
            tuple(mu.shape), tuple(cond.shape), tuple(times.shape),
            x.dtype, mu.dtype, cond.dtype, times.dtype, x.device.index,
        )
        entry = self._graph_cache.get(key)
        if entry is not None and entry.get("failed"):
            return self._solve_multistep_impl(
                x, times, projected, mu, cond, cfg_value, use_cfg_zero_star,
                cond_mask, history_noise_live,
            )
        if entry is None:
            x_buf = x.detach().clone()
            times_buf = times.detach().clone()
            mu_buf = mu.detach().clone()
            cond_buf = cond.detach().clone()
            noise_buf = history_noise_live.detach().clone() if history_noise_live is not None else None
            mask_buf = cond_mask.detach().clone() if cond_mask is not None else None
            entry = {
                "x": x_buf, "times": times_buf, "mu": mu_buf, "cond": cond_buf,
                "noise": noise_buf, "mask": mask_buf, "graph": None, "failed": False,
            }

            def load_live_inputs():
                x_buf.copy_(x)
                times_buf.copy_(times)
                mu_buf.copy_(mu)
                cond_buf.copy_(cond)
                if noise_buf is not None:
                    noise_buf.copy_(history_noise_live)
                if mask_buf is not None:
                    mask_buf.copy_(cond_mask)

            def run_impl():
                result = self._solve_multistep_impl(
                    x_buf, times_buf, projected, mu_buf, cond_buf, cfg_value,
                    use_cfg_zero_star, mask_buf, noise_buf,
                )
                x_buf.copy_(result)
                return x_buf

            try:
                capture_started = time.perf_counter()
                warm_stream = torch.cuda.Stream(device=x.device)
                warm_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm_stream):
                    for _ in range(2):
                        load_live_inputs()
                        run_impl()
                torch.cuda.current_stream().wait_stream(warm_stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                load_live_inputs()
                with torch.cuda.graph(graph):
                    run_impl()
                torch.cuda.synchronize()
                load_live_inputs()
                graph.replay()
                entry["graph"] = graph
                entry["warm_stream"] = warm_stream
                self._graph_cache[key] = entry
                logger.info(
                    "GroovaMusic: captured multistep flow CUDA graph for %d steps in %.1fs",
                    len(projected), time.perf_counter() - capture_started,
                )
                return x_buf.clone()
            except Exception:
                entry["failed"] = True
                self._graph_cache[key] = entry
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                return self._solve_multistep_impl(
                    x, times, projected, mu, cond, cfg_value, use_cfg_zero_star,
                    cond_mask, history_noise_live,
                )

        entry["x"].copy_(x)
        entry["times"].copy_(times)
        entry["mu"].copy_(mu)
        entry["cond"].copy_(cond)
        if entry["noise"] is not None:
            entry["noise"].copy_(history_noise_live)
        if entry["mask"] is not None:
            entry["mask"].copy_(cond_mask)
        entry["graph"].replay()
        return entry["x"].clone()

    def _solve_multistep_impl(
        self,
        x: torch.Tensor,
        times: torch.Tensor,
        projected,
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float,
        use_cfg_zero_star: bool,
        cond_mask: torch.Tensor | None,
        history_noise: torch.Tensor | None,
    ):
        b = x.size(0)
        two_branches = float(cfg_value) != 1.0
        n = 2 * b if two_branches else b
        x_in = torch.zeros([n, self.in_channels, x.size(2)], device=x.device, dtype=x.dtype)
        mu_in = torch.zeros([n, mu.size(1)], device=x.device, dtype=x.dtype)
        t_in = torch.zeros([n], device=x.device, dtype=x.dtype)
        dt_in = torch.zeros([n], device=x.device, dtype=x.dtype)
        cond_in = torch.zeros([n, self.in_channels, cond.size(2)], device=x.device, dtype=x.dtype)
        mu_in[:b] = mu

        def dot(a, b_):
            dims = tuple(range(1, a.dim()))
            return (a * b_).sum(dim=dims, keepdim=True)

        def rescaled(cond_pred, uncond_pred):
            if use_cfg_zero_star:
                base = uncond_pred * (dot(cond_pred, uncond_pred) / (dot(uncond_pred, uncond_pred) + 1e-8))
            else:
                base = uncond_pred
            return base + cfg_value * (cond_pred - base)

        def projected_guidance(cond_pred, uncond_pred):
            diff = (cond_pred - uncond_pred) / 1.5
            parallel = cond_pred * (dot(diff, cond_pred) / (dot(cond_pred, cond_pred) + 1e-12))
            return cond_pred + (cfg_value - 1.0) * (diff - parallel)

        prev_v = prev_dt = prev_cond = prev_uncond = None
        for i in range(len(projected)):
            t = times[i]
            dt = t - times[i + 1]
            x_in[:b] = x
            if two_branches:
                x_in[b:] = x
            t_in.fill_(t)
            cond_t = self.history_condition(cond, t, history_noise, cond_mask)
            cond_in[:b] = cond_t
            if two_branches:
                cond_in[b:] = cond_t
            pred = self.estimator(x_in, mu_in, t_in, cond_in, dt_in)
            if not two_branches:
                v = pred
            else:
                pred_cond, pred_uncond = pred[:b], pred[b:]
                if projected[i]:
                    if i > 0 and not projected[i - 1] and prev_cond is not None:
                        prev_v = projected_guidance(prev_cond, prev_uncond)
                    v = projected_guidance(pred_cond, pred_uncond)
                else:
                    v = rescaled(pred_cond, pred_uncond)
            if prev_v is None:
                x = torch.sub(x, v, alpha=dt)
            else:
                ratio = dt / (2.0 * prev_dt)
                x = x - dt * ((1.0 + ratio) * v - ratio * prev_v)
            prev_v = v
            prev_dt = dt
            if two_branches:
                prev_cond, prev_uncond = pred_cond, pred_uncond
        return x

    def _solve_euler_impl(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        cond: torch.Tensor,
        cfg_value: float,
        use_cfg_zero_star: bool,
        apg_switch_ratio: float,
        apg_cfg_value: "float | None",
        apg_eta: float,
        apg_momentum: float,
        apg_norm_threshold: float,
        cond_mask: torch.Tensor | None,
        history_noise: torch.Tensor | None,
    ):
        t, _, dt = t_span[0], t_span[-1], t_span[0] - t_span[1]

        total_steps = len(t_span) - 1
        if apg_switch_ratio >= 1.0:
            last_cfg_step = total_steps
        else:
            last_cfg_step = max(0, int(total_steps * apg_switch_ratio))
        apg_scale = cfg_value if apg_cfg_value is None else apg_cfg_value
        momentum_buffer = MomentumBuffer(apg_momentum) if last_cfg_step < total_steps else None

        zero_init_steps = max(1, int(len(t_span) * 0.04))

        # Preallocate the stacked conditional/unconditional estimator inputs once per
        # patch instead of allocating them on every flow step.
        b = x.size(0)
        x_in = torch.zeros([2 * b, self.in_channels, x.size(2)], device=x.device, dtype=x.dtype)
        mu_in = torch.zeros([2 * b, mu.size(1)], device=x.device, dtype=x.dtype)
        t_in = torch.zeros([2 * b], device=x.device, dtype=x.dtype)
        dt_in = torch.zeros([2 * b], device=x.device, dtype=x.dtype)
        cond_in = torch.zeros(
            [2 * b, self.in_channels, cond.size(2)], device=x.device, dtype=x.dtype
        )
        mu_in[:b] = mu

        for step in range(1, len(t_span)):
            if not (use_cfg_zero_star and step <= zero_init_steps):
                # Evaluate the conditional and unconditional branches in one batch.
                torch.cat((x, x), dim=0, out=x_in)
                t_in.fill_(t)
                if self.mean_mode:
                    # Only mean-velocity prediction uses the integration step size.
                    dt_in.fill_(dt)
                cond_t = self.history_condition(cond, t, history_noise, cond_mask)
                torch.cat((cond_t, cond_t), dim=0, out=cond_in)

                pred_both = self.estimator(x_in, mu_in, t_in, cond_in, dt_in)
                pred_cond, pred_uncond = torch.split(pred_both, [b, b], dim=0)

                if step > last_cfg_step:
                    dphi_dt = self.apg_guidance(
                        pred_cond,
                        pred_uncond,
                        guidance_scale=apg_scale,
                        momentum_buffer=momentum_buffer,
                        eta=apg_eta,
                        norm_threshold=apg_norm_threshold,
                    )
                else:
                    if use_cfg_zero_star:
                        st_star = self.optimized_scale(
                            pred_cond.view(b, -1), pred_uncond.view(b, -1)
                        )
                        st_star = st_star.view(b, *([1] * (pred_cond.dim() - 1)))
                    else:
                        st_star = 1.0
                    dphi_dt = pred_uncond * st_star + cfg_value * (
                        pred_cond - pred_uncond * st_star
                    )

                x.sub_(dt * dphi_dt)

            t = t - dt
            if step < len(t_span) - 1:
                dt = t - t_span[step + 1]

        return x
