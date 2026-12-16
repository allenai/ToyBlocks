import torch


def tilted_softstep_kernel(x: torch.Tensor, t0: float, t1: float, beta: float) -> torch.Tensor:
    """(1 - beta) * soft step + beta * quadratic tilt: ~0.95 at t0, ~(1 - beta) / 2 at t1, and a
    gentle slope toward x = 0 below t0 (about 2 * beta * x / t1**2) instead of a flat free region."""
    width = (t1 - t0) / 2.94
    softstep = torch.sigmoid((t1 - x) / width)
    tilt = (1.0 - (x / t1).square()).clamp(min=0.0)
    return (1.0 - beta) * softstep + beta * tilt


def _smoothstep(x: torch.Tensor) -> torch.Tensor:
    return x * x * (3.0 - 2.0 * x)


def rate_kernel(
    rate: torch.Tensor,
    target: float,
    floor: float = 0.1,
    band: float | tuple[float, float] = 0.0,
    rise: float | None = None,
    fall: float | None = None,
    neg: float | None = None,
) -> torch.Tensor:
    """floor at rate 0, smoothstep up to 1 at target - band_lo, 1 across the band, smoothstep down
    to 0 over `fall` past target + band_hi; below 0 the floor fades to 0 over `neg`, so holding
    still beats moving away. `band` is a half-width or a (below, above) pair."""
    band_lo, band_hi = (band, band) if isinstance(band, (int, float)) else band
    rise = target - band_lo if rise is None else rise
    fall = 0.5 * rise if fall is None else fall
    neg = 0.1 * rise if neg is None else neg
    up = floor + (1.0 - floor) * _smoothstep((rate / rise).clamp(0.0, 1.0))
    down = 1.0 - _smoothstep(((rate - (target + band_hi)) / fall).clamp(0.0, 1.0))
    back = _smoothstep(((rate + neg) / neg).clamp(0.0, 1.0))
    return up * down * back


def progress_rate_kernel(
    gain: torch.Tensor,
    retreat: torch.Tensor,
    at_mark: torch.Tensor,
    target: float,
    floor: float = 0.1,
    band: float | tuple[float, float] = 0.0,
    fall: float | None = None,
    regress_scale: float = 1.2,
) -> torch.Tensor:
    """rate_kernel on `gain`, the progress rate beyond the episode's best-so-far, with the floor
    paid only while `at_mark`; `retreat`, the rate away from the goal, costs
    regress_scale * (1 - floor) / rise per unit rate (clamped to -1), above the kernel's best
    gain per unit distance, so leaving and coming back never nets positive."""
    band_lo = band if isinstance(band, (int, float)) else band[0]
    forward = rate_kernel(gain, target, floor, band, fall=fall)
    forward = torch.where(at_mark, forward, torch.zeros_like(forward))
    penalty = (regress_scale * (1.0 - floor) / (target - band_lo) * retreat).clamp(max=1.0)
    return torch.where(retreat > 0, -penalty, forward)


def speed_kernel(rate: torch.Tensor, target: float, fall: float) -> torch.Tensor:
    """efficiency of moving at `rate`: 1 up to `target`, then smoothstep down to 0 over `fall`."""
    return 1.0 - _smoothstep(((rate - target) / fall).clamp(0.0, 1.0))


def progress_kernel(
    progress: torch.Tensor, dt: float, target: float, fall: float, regress: float
) -> torch.Tensor:
    """`progress` is the error at the start of the step minus the error now. A forward step pays
    progress / (target * dt) times speed_kernel, so a step at the target rate pays 1 and no step
    pays more than 1 per target-step of distance; a retreat costs `regress` times that per unit
    distance, linear and unclamped, so leave-and-return nets <= 0 at any size or speed."""
    unit = target * dt
    forward = progress.clamp(min=0.0)
    retreat = (-progress).clamp(min=0.0)
    return forward / unit * speed_kernel(forward / dt, target, fall) - regress * retreat / unit