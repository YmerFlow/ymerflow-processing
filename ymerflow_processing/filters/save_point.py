"""A save point: write the state reached here, then replay its manual edit.

**What it does to the dataset:** nothing, unless it carries a diff; then exactly
what ``apply_manual_edits`` does — sets the in-use mask wherever the edit says
so, in either direction. No measurement, uncertainty or array shape changes.

Why one step does both
----------------------
A manual edit is a difference from a state, and the state it is a difference
from is this save point. Splitting them would mean inventing a reference to
stand in for the one the pairing already carries; ``apply_manual_edits`` keeps
its ``checkpoint`` name beside its ``diff`` for the same reason. This step makes
that checkpoint something a person can open in the plot editor rather than only
a name recorded on the run.

A chain usually wants edits at more than one stage — at full rate after the
automatic culls, and again on the averaged result — so a pipeline carries one
save point per stage, each under its own name.

The order is the point
----------------------
The snapshot goes out **first**, before the edit touches the mask. It is the
state the steps above produced, so the editor can draw this point's edit over
it as an override that can be toggled back off. And because the edit is stored
as a diff rather than baked into the snapshot, re-running the chain does not
silently undo it.

The library writes no files
---------------------------
Materializing intermediate state is the runner's job. The step stays pure: it
*returns* the snapshot as an ``outputs`` entry, and the runner persists it
through the driver's ``write_output`` — the platform writes a dataset per save
point beside the pipeline's usual output, and the command line writes
``<label>.<name>.xyz`` beside its final output. A library caller with no runner
(or a runner given no ``write_output``) loses only the file; the edit still
replays.

The runner persists each snapshot as its step returns, then drops the reference.
A full-rate snapshot of a large survey is gigabytes, so nothing is held until
the end of the run.

The save point's name is checked before any data is read (unique within the
pipeline, and not ``output`` or ``processed_data``, which name the final
output); see :meth:`ymerflow_processing.pipeline.Pipeline.validate`.
"""

import logging
import typing

import pydantic

from ..dataset import Dataset
from ..pipeline import Injected, SavePointName, StepReport, StepReturn
from .cull_manual_edits import apply_manual_edits

log = logging.getLogger(__name__)

CATEGORY = "cull gates"

STEP = "save_intermediate_and_apply_diff"

#: The distinct main mime type of an xyz-diff edit dataset (subplan 09, decision 5),
#: separate from model/data. Hardcoded here because the library cannot import
#: aem-processes; it is the same canonical string
#: ``aem_processes.dataset_utils.XYZ_DIFF_MIME`` declares.
XYZ_DIFF_MIME = "application/x-aarhusxyz-diff-msgpack"

#: A reference to the in-use edit the plot editor saved, now a **dataset** rather than a
#: single file: one diff part per edited flightline, so editing one line re-keys only that
#: line's fragment downstream. Typed ``x-format: dataset`` requiring the xyz-diff mime, so
#: the editor renders the parts-dataset edit flow and filters a selector to edit datasets,
#: and the backend discovers it as a dataset-valued parameter it fans out over. It stays a
#: ``pydantic.AnyUrl`` so the coordinator narrows it per fragment to that line's diff part
#: (or to nothing — an empty part — for a line with no edit) and the runner downloads the
#: narrowed part, exactly as it already fetches a URL-typed step input. See
#: docs/plans/parallelization/09-manual-edits-as-parts.md.
ManualEditUrl = typing.Annotated[
    pydantic.AnyUrl,
    {"json_schema": {"x-format": "dataset",
                     "x-target-mediatypes": [[XYZ_DIFF_MIME]]}},
]


# ``diff`` is optional through its default alone, not ``| None``: on Python 3.10
# a union hashes its members, and an Annotated carrying a dict cannot be hashed.
# swaggerspect drops None from a union anyway, so the field's schema is the same.
# For the same reason typing.get_type_hints fails on this function under 3.10;
# inspect.signature, which swaggerspect and the reference read, does not.
def save_intermediate_and_apply_diff(
    dataset: Injected[Dataset],
    name: SavePointName,
    diff: typing.Annotated[ManualEditUrl,
                           {"json_schema": {"title": "Manual edit"}}] = None,
):
    """Save the state reached here under a name, then replay its manual edit.

    Parameters
    ----------
    dataset : Dataset
        The data as the steps above left it. Returned as the save point's
        snapshot unchanged; a copy of it is then edited if ``diff`` is given.
    name : str
        A name for the intermediate state saved here. It appears in the plot
        editor under Dataset, and is the state this point's manual edits are a
        difference from.
    diff : ManualEditUrl, optional
        The in-use edit saved from a plot of this save point — a dataset with one
        diff part per edited flightline. The coordinator narrows it per fragment
        to this line's diff part before the run; replayed over a copy of the
        snapshot, so re-running keeps it. ``None`` here means this fragment's line
        has **no edit** (the part is empty / absent) — a no-op passthrough, the
        same as a pure save point. Because the diff's ``apply_idx`` is positional
        within the part it was built against and this fragment runs on that same
        part, it lines up by construction (decision 1); the diff format, column
        name and libaarhusxyz application function are unchanged.

    Returns
    -------
    StepReturn
        ``dataset_out`` is the edited dataset the next step receives;
        ``outputs`` carries ``{name: snapshot}``, the pre-edit state the runner
        persists as the save point. The report's ``distributions`` carry
        ``save_point`` (the name), and, with a diff, the replay's sounding and
        per-channel gate counts from ``apply_manual_edits``.
    """
    snapshot = dataset                    # the state the steps above produced
    # diff is None when this fragment's line has no edit (its diff part is empty / was
    # narrowed away) — the empty-part passthrough contract (reuse.md). Same as a pure
    # save point: the snapshot goes out unchanged and nothing is replayed.
    if diff is None:
        report = StepReport(step=STEP)
        frame = dataset.flightlines
        report.soundings_total = 0 if frame is None else len(frame)
        report.soundings_affected = 0
        edited = dataset
    else:
        # apply_manual_edits opens a path or an already-loaded XYZ; a URL the
        # form validated arrives as an AnyUrl, which is a path once it is a str.
        if isinstance(diff, pydantic.AnyUrl):
            diff = str(diff)
        # The edit mutates the mask in place, so it is replayed on a copy: the
        # copy is what the rest of the run uses, while the snapshot returned as
        # the save point keeps the pre-edit state the editor draws the edit over.
        edited, report = apply_manual_edits(dataset.copy(), diff, checkpoint=name)
        report.step = STEP

    report.distributions["save_point"] = name
    log.info("%s: save point %r%s", STEP, name,
             " (edit replayed)" if diff is not None else "")
    return StepReturn(edited, report, outputs={name: snapshot})
