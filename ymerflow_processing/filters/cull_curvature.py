"""filter_27 and filter_28 — a transient changing its decay rate too fast.

**What it does to the dataset:** disables data whose local curvature falls
outside a plausible range, plus whatever the culling policy widens that to. It
changes no measurement, no uncertainty and no array shape (R6).

``01``: *"Where slope tests catch data decaying at an impossible rate, curvature
tests catch data changing its decay rate impossibly fast."*

That sentence is the whole reason both exist. A transient can pass a slope test
at every gate while lurching between rates from one gate to the next — each
individual slope plausible, the sequence of them not. Coupling to a nearby
conductor does exactly that.

The second derivative in log-log space, over surviving gates
-------------------------------------------------------------
Computed by the shared helper in ``core/transient.py``, using the non-uniform
three-point divided difference rather than ``y₀ − 2y₁ + y₂``. The familiar form
assumes even spacing; gates are logarithmic and culling makes the gaps variable
on top of that, so the familiar form is wrong twice over and silently.

Undefined at the ends, which ``01`` states
-------------------------------------------
*"Curvature is undefined at the first and last gate."* It is also undefined at
the first and last *surviving* gate, at a non-positive value, and in a sounding
with fewer than three survivors. All of those are ``NaN`` and none of them is an
objection — "the shape is unmeasurable here" is a different statement from "the
shape is wrong", and only the second may cull.

**There are no defaults**, for the same reason as the decay rate: where the
plausible band lies depends on the instrument and the ground.
"""

import logging

import numpy as np

from ..dataset import Dataset
from ..distribution import summarize
from ..mask import apply_policy, check_policy, cull, in_use, mark_step
from ..pipeline import Injected, StepReport
from ..transient import log_curvature

log = logging.getLogger(__name__)

CATEGORY = "cull gates"

STEP = "cull_by_curvature"

#: The first of the pair's numbers in ``building_plans/01``. filter_28 is the
#: other bound on the same measurement and shares it.
STEP_CODE = 27


def _check(own: dict) -> None:
    """Refuse one channel's bounds and policy before any mask is written."""
    max_curvature, min_curvature = own["max_curvature"], own["min_curvature"]
    if max_curvature is None and min_curvature is None:
        raise ValueError(
            "cull_by_curvature needs max_curvature or min_curvature. With "
            "neither it would do nothing, which is better said by leaving the "
            "step out.")
    if (max_curvature is not None and min_curvature is not None
            and min_curvature > max_curvature):
        raise ValueError(
            f"min_curvature ({min_curvature:g}) is above max_curvature "
            f"({max_curvature:g}); written that way round they exclude every "
            f"value.")
    check_policy(own)


def cull_by_curvature(dataset: Injected[Dataset],
                      max_curvature: dict[str, float] = {}, max_curvature_default: float | None = None,
                      min_curvature: dict[str, float] = {}, min_curvature_default: float | None = None,
                      start_gate: dict[str, int] = {}, start_gate_default: int = 0,
                      spread_earlier: dict[str, int] = {}, spread_earlier_default: int = 0,
                      disable_tail: dict[str, bool] = {}, disable_tail_default: bool = False):
    """Disable data whose local curvature is implausible.

    Every parameter is per channel, since on a dual-moment survey the high
    moment is far cleaner than the low one at the same gate times and one bound
    cannot serve both. Each is split in two: ``foo`` a mapping of per-channel
    overrides by channel key or moment name (``{"LM": 3.0, "HM": 0.75}``), and
    ``foo_default`` the value every channel the mapping does not name takes.

    Parameters
    ----------
    dataset : Dataset
        The dataset to cull; its in-use masks are written.
    max_curvature : dict
        Per-channel overrides: curvature above this is culled (filter_27).
    max_curvature_default : float | None
        The upper bound for every channel not named in ``max_curvature``.
    min_curvature : dict
        Per-channel overrides: curvature below this is culled (filter_28).
    min_curvature_default : float | None
        The lower bound for every channel not named in ``min_curvature``.
    start_gate : dict
        Per-channel overrides for where evaluation begins, 0-based, counted in
        each channel's own gates.
    start_gate_default : int
        The starting gate for every channel not named in ``start_gate``.
    spread_earlier : dict
        Per-channel overrides: also disable this many gates before each hit.
    spread_earlier_default : int
        The spread for every channel not named in ``spread_earlier``.
    disable_tail : dict
        Per-channel overrides: also disable everything after the earliest hit.
    disable_tail_default : bool
        The tail policy for every channel not named in ``disable_tail``.

    Returns
    -------
    tuple
        ``(dataset, StepReport)``.
    """
    report = StepReport(step=STEP)
    frame = dataset.flightlines
    report.soundings_total = 0 if frame is None else len(frame)

    max_curvature = dataset.with_default(max_curvature, max_curvature_default)
    min_curvature = dataset.with_default(min_curvature, min_curvature_default)
    start_gate = dataset.with_default(start_gate, start_gate_default)
    spread_earlier = dataset.with_default(spread_earlier, spread_earlier_default)
    disable_tail = dataset.with_default(disable_tail, disable_tail_default)

    settings = dataset.settings_per_channel(
        max_curvature=max_curvature, min_curvature=min_curvature,
        start_gate=start_gate, spread_earlier=spread_earlier,
        disable_tail=disable_tail)
    for own in settings.values():
        _check(own)

    per_channel, culled_any = {}, False
    for channel in dataset.channels:
        values = dataset.layer_data[channel.data_key].to_numpy(dtype=float)
        times = np.asarray(channel.axis.values, dtype=float)
        if times.size != values.shape[1]:
            continue

        own = settings[channel.key]
        live = in_use(dataset, channel)
        curvature = log_curvature(values, times, live)

        bad = np.zeros(values.shape, dtype=bool)
        if own["max_curvature"] is not None:
            bad |= curvature > own["max_curvature"]
        if own["min_curvature"] is not None:
            bad |= curvature < own["min_curvature"]
        bad &= np.isfinite(curvature) & live

        widened = apply_policy(bad, start_gate=own["start_gate"],
                               spread_earlier=own["spread_earlier"],
                               disable_tail=own["disable_tail"])
        direct = bad.copy()
        direct[:, :own["start_gate"]] = False

        outcome = {
            "implausible": int(direct.sum()),
            "unmeasurable": int((~np.isfinite(curvature) & live).sum()),
            "curvature": summarize(curvature[np.isfinite(curvature)]),
            "settings": own,
        }
        if widened.any():
            culled_any = True
            outcome.update(cull(dataset, channel, widened,
                                step_code=STEP_CODE, direct=direct))
        else:
            outcome["removed"] = 0
        per_channel[str(channel)] = outcome

    if culled_any:
        mark_step(dataset, STEP_CODE, STEP)

    removed = sum(c["removed"] for c in per_channel.values())
    report.gates_affected = removed       # gates, not soundings
    report.distributions = {
        "per_channel": per_channel,
        "removed": removed,
        "bounds": {"max_curvature": max_curvature,
                   "min_curvature": min_curvature},
        "policy": {"start_gate": start_gate, "spread_earlier": spread_earlier,
                   "disable_tail": disable_tail},
        "provenance_code": STEP_CODE,
    }
    log.info("%s: disabled %d gate-sample(s)", STEP, removed)
    return dataset, report
