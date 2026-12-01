"""filter_21 — enable or disable nominated gates outright.

**What it does to the dataset:** sets named gates in the in-use mask, either
direction, for whole channels at a time. It changes no measurement, no
uncertainty, and no array shape (R6).

``01`` calls this "a manual override rather than a criterion", which is exactly
right and worth keeping in view: every other culling filter derives its answer
from the data or the system description, and this one derives it from a person
having decided. That is a legitimate thing to want and a dangerous thing to
leave implicit, so what it did is recorded per datum like everything else.

**It is one of only two steps that may turn data back on**, the other being
filter_33's manual edit. Everything else only ever removes.

Why enabling matters
--------------------
filter_20 disables the early gates on the vendor's word, because they sit in the
transmitter turn-off and cannot be inverted without modeling the system primary
field. Someone doing exactly that modeling needs them back. Writing a mask rather
than removing data is what makes that possible at all, and this is the step that
does it.

The same applies in reverse for a delivery whose description is wrong in the
other direction — gates the vendor did not flag but which are visibly unusable.

Naming gates
------------
Per channel, and a **set or a range** rather than one gate — ``01`` says "one
nominated gate", which is a limit nobody wants and which R1 argues against
anyway. The form field is one string, the nomination DSL
(:func:`parse_gate_dsl`): comma-separated values, each a single index or an
inclusive ``first-last`` range, each either bare (every channel) or
``channel:``-prefixed (one channel). So:

``3``
    Gate 3, every channel.
``0, 1, 5``
    Those gates, every channel.
``0-4``
    Gates 0 through 4 **inclusive** — five gates, every channel.
``ch1: 0-4, ch2: 3``
    Each channel named separately.

A Python caller may still pass an ``int``, a ``list`` of indices and ranges, or
a per-channel ``dict`` directly; the string DSL is the one the form writes.

**A range is inclusive and a count is not**, and the two live one filter apart,
so it is worth stating: ``RemoveInitialGates: 5`` means five gates, 0 through 4,
and ``"0-4"`` names the same five. They agree on the outcome and differ in what
they are — a quantity against a span — which is why one is exclusive at the top
and the other is not.

Indices are positions in the delivered window, 0-based
------------------------------------------------------
The same origin as the gate-time axis: index 0 is the first delivered gate column
and the first row of the gate-time table, which are 1:1.

They are **not** the vendor's own gate numbers. ``libaarhusxyz`` normalizes the
origin away at parse time, so the vendor's numbering is not recoverable from a
loaded dataset and cannot be what this addresses.
"""

import logging

import numpy as np

from ..dataset import Dataset
from ..mask import cull, enable, mark_step
from ..pipeline import Injected, StepReport

log = logging.getLogger(__name__)

CATEGORY = "cull gates"

STEP = "set_inuse_gates"

#: This filter's number in ``building_plans/01``, used as its provenance code.
STEP_CODE = 21


def parse_gates(nominated, width: int) -> list[int]:
    """Gate indices from an int, a range string, or a list mixing both.

    Parameters
    ----------
    nominated : int | str | list
        A gate index, an inclusive range such as ``"0-5"``, or a list mixing
        the two.
    width : int
        How many gates the channel has; nominations are checked against it.

    Returns
    -------
    list[int]
        The nominated indices, in order, without duplicates.

    Raises
    ------
    ValueError
        On anything outside the delivered window, rather than clamping: a
        nomination naming a gate that does not exist is a mistake about the
        data, and silently doing four fifths of what was asked is how that
        goes unnoticed.
    """
    if isinstance(nominated, (int, np.integer)) or isinstance(nominated, str):
        nominated = [nominated]

    out: list[int] = []
    for entry in nominated:
        if isinstance(entry, str) and "-" in entry.strip().lstrip("-"):
            first, _, last = entry.strip().partition("-")
            try:
                low, high = int(first), int(last)
            except ValueError:
                raise ValueError(
                    f"Cannot read {entry!r} as a gate range. Use 'first-last', "
                    f"inclusive, e.g. '0-4' for the first five gates."
                ) from None
            if high < low:
                raise ValueError(
                    f"Gate range {entry!r} runs backwards; write it as "
                    f"'{high}-{low}' if that is what was meant."
                )
            out.extend(range(low, high + 1))       # inclusive: a span, not a count
        else:
            try:
                out.append(int(entry))
            except (TypeError, ValueError):
                raise ValueError(
                    f"Cannot read {entry!r} as a gate index or range."
                ) from None

    outside = sorted({g for g in out if g < 0 or g >= width})
    if outside:
        raise ValueError(
            f"Gate(s) {', '.join(map(str, outside))} are outside the delivered "
            f"window of {width} gates (0-{width - 1}). Indices are positions in "
            f"the delivered data, 0-based, not the vendor's own gate numbers."
        )
    return sorted(set(out))


def parse_gate_dsl(text, dataset) -> dict:
    """Gate nominations from the one-string DSL, as ``{channel_key: [gatespec]}``.

    A single string names gates across channels, so the form is one text field
    rather than an untitled ``int | str | list | dict`` union. The grammar::

        nomination := value ("," value)*          # whitespace allowed anywhere
        value      := [ channel ":" ] gatespec
        gatespec   := N  |  N "-" N                # single index, or range; 0-based

    A bare ``gatespec`` applies to every channel; a ``channel:``-prefixed one to
    that channel only. The whole string is the union of all of them; overlaps
    dedup. Gate indices are 0-based positions in the delivered data, exactly as
    :func:`parse_gates` reads them — the DSL does no re-basing. The channel token
    is resolved by :meth:`Dataset.channel`, which takes a key (``ch1``) or a name
    (``LM``), so key/name handling is identical to the mapping path.

    Each channel's value is the list of its ``gatespec`` strings, which
    :func:`parse_gates` then expands and width-checks unchanged — the only new
    work here is the split into per-channel lists.

    Parameters
    ----------
    text : str
        A DSL string, e.g. ``"0-4, ch1: 6"``.
    dataset : Dataset
        The dataset, for resolving channel tokens to keys.

    Returns
    -------
    dict
        Channel key to a list of gatespec strings, only for channels nominated.
    """
    broadcast: list = []
    per: dict = {}
    for value in str(text).split(","):
        value = value.strip()
        if not value:
            continue
        channel, sep, gatespec = value.partition(":")
        if sep:
            per.setdefault(dataset.channel(channel.strip()).key, []).append(gatespec.strip())
        else:
            broadcast.append(value)
    out: dict = {}
    for channel in dataset.channels:
        specs = broadcast + per.get(channel.key, [])
        if specs:
            out[channel.key] = list(specs)
    return out


def resolve_nominations(dataset, value) -> dict:
    """A gate nomination as ``{channel_key: nomination}``, however it was given.

    Dispatches on type so the declared ``str`` the form fills in and the
    ``int`` / ``list`` / ``dict`` a Python caller may pass all reach
    :func:`parse_gates` the same way:

    * ``None`` or ``""`` — the sentinel, no nomination (an empty mapping).
    * ``str`` — the DSL, parsed by :func:`parse_gate_dsl`.
    * anything else (``int`` / ``list`` / ``dict``) — broadcast or mapped by
      :meth:`Dataset.resolve_per_channel`, exactly as before.
    """
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        return parse_gate_dsl(value, dataset)
    return dataset.resolve_per_channel(value)


def set_inuse_gates(dataset: Injected[Dataset], enable_gates: str = None,
                    disable_gates: str = None):
    """Set named gates in the mask, either direction, per channel.

    Parameters
    ----------
    dataset : Dataset
        The dataset to edit; its in-use masks are written.
    enable_gates : str
        Gates to turn back on, as the one-string DSL (see
        :func:`parse_gate_dsl`): bare values apply to every channel, a
        ``channel:`` prefix to one. ``"0-5"`` turns on the first six gates of
        every channel; ``"ch1: 0-5, ch2: 3"`` names each. Indices are 0-based.
        A Python caller may still pass an ``int``, a ``list`` or a per-channel
        ``dict``.
    disable_gates : str
        Gates to turn off, in the same forms.

    Returns
    -------
    tuple
        ``(dataset, StepReport)``.

    Notes
    -----
    Two parameters rather than one plus a direction flag. R7's argument against
    booleans applies: ``enable: false`` reads as "do not enable" rather than
    "disable", and a reader should not have to work out which.
    """
    report = StepReport(step=STEP)
    frame = dataset.flightlines
    report.soundings_total = 0 if frame is None else len(frame)

    # "" is the empty string a cleared form field sends, identical to None here;
    # a bare 0 is the first gate, not "unset", so the test is against the
    # sentinels explicitly rather than falsiness.
    if enable_gates in (None, "") and disable_gates in (None, ""):
        raise ValueError(
            "set_inuse_gates needs enable_gates or disable_gates. With neither "
            "it would do nothing, which is better said by leaving the step out."
        )

    channels = dataset.channels
    if not channels:
        report.notes.append("No channels; nothing to nominate.")
        return dataset, report

    wanted = {
        "enabled": resolve_nominations(dataset, enable_gates),
        "disabled": resolve_nominations(dataset, disable_gates),
    }

    per_channel: dict = {}
    for channel in channels:
        width = dataset.layer_data[channel.data_key].shape[1]
        outcome: dict = {}

        for action, nominations in wanted.items():
            if channel.key not in nominations:
                continue
            gates = parse_gates(nominations[channel.key], width)
            if not gates:
                continue

            selected = np.zeros((len(frame), width), dtype=bool)
            selected[:, gates] = True
            # Whole columns: a gate is nominated for the channel, not for
            # particular soundings. Per-sounding judgement is filter_33's.
            if action == "enabled":
                result = enable(dataset, channel, selected, step_code=STEP_CODE)
            else:
                result = cull(dataset, channel, selected, step_code=STEP_CODE)
            outcome[action] = {"gates": gates, **result}

        if outcome:
            per_channel[str(channel)] = outcome

    if not per_channel:
        report.notes.append(
            "No nominated channel matched this dataset; nothing was changed."
        )
        return dataset, report

    mark_step(dataset, STEP_CODE, STEP)
    restored = sum(o.get("enabled", {}).get("restored", 0)
                   for o in per_channel.values())
    removed = sum(o.get("disabled", {}).get("removed", 0)
                  for o in per_channel.values())

    report.distributions = {
        "per_channel": per_channel,
        "restored": restored,
        "removed": removed,
        "provenance_code": STEP_CODE,
    }
    if restored:
        report.notes.append(
            f"{restored} gate-sample(s) were turned back on. This is one of "
            f"only two steps that may do that, and the provenance array records "
            f"it — a code against an in-use entry means restored, not culled."
        )
    log.info("%s: restored %d and removed %d gate-sample(s)",
             STEP, restored, removed)
    return dataset, report
