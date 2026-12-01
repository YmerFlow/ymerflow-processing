# Pipeline step-form ergonomics — functional save points (the return-value change)

Status: **analysis / draft plan** (no code changed). Both open decisions are
resolved (see the verdict section); ready to design once the plan is committed.

This plan is one of two split out of the original `schema-ergonomics.md`. It
covers the single **structural** fix: making the save-point effect a *value a
step returns* (`StepReturn`) rather than a callback (`sink`) the runner injects
and the step invokes mid-run. This is the end-state solution for the
runner-supplied `sink` leaking into the form (issue 4). The lighter-weight
annotation fixes (Literal enums, narrowed union types, titled branches) live in
the sibling plan, `schema-ergonomics-annotations.md`.

This plan is built **after** that one. By the time it lands, `sink` is already
hidden from the form; here it is removed from the code entirely.

## Scope

This is about the step functions this library registers under the
`ymerflow.processing.filters` / `.qc` / `.compare` entry-point groups, how the
runner (`pipeline.py`) drives them, and how results are persisted by the CLI and
platform drivers.

## Hard constraints

- **No hardcoded schema.** Any form legibility must fall out of the step's own
  declaration, not a schema hand-edit in `steps_schema()` — this is why popping
  `sink` from the generated schema is **out** as a fix.
- **Don't touch swaggerspect** unless there is genuinely no other way.
- The change must be **backward-compatible across steps**: steps migrate
  incrementally, not all at once.

---

## Issue 4 — the runner-supplied `sink` leaks into the save-point form

`save_intermediate_and_apply_diff` exposes **`sink`** as a form field (live
schema: `properties = [sink, name, diff]`). But `sink` is supplied by the
runner, never by the document — `pipeline.py` says so (`SINK`, and the step's
own docstring: *"Supplied by the runner, never by the pipeline document"*) and
`Pipeline._validate_save_points` actively **raises** if a document sets it:

> `save_intermediate_and_apply_diff was given a 'sink' parameter. The runner
> supplies the sink; a pipeline document cannot.`

So the form offers a field that cannot be filled meaningfully and that fails
validation at submission if it is. `steps_schema()` deliberately pops the
first-parameter `dataset` from every step for exactly this reason, but does not
pop `sink`.

**How `sink` reaches the step today.** It is a normal keyword parameter,
`sink=None`, on `save_intermediate_and_apply_diff`. The runner injects it by
signature introspection — `pipeline.py:691`,
`given = {**params, SINK: self.sink} if takes_sink(step) else params`, where
`takes_sink` is `SINK in inspect.signature(step).parameters`. The document never
carries it (`Pipeline._validate_save_points` raises if it does), and the process
only wires a sink into the runner when the runner's own signature accepts one.
The whole channel is "a parameter the runner fills, detected from the
signature." It appears in the form only because swaggerspect reads that same
signature (and the `sink : callable or None` docstring) when it builds the form.

Hiding `sink` from the form leaves the imperative wart intact: a step reaches out
through an injected effect mid-run. This plan removes the cause.

---

## Solution — functional save points via `StepReturn`

Make the save-point effect a *value a step returns*, not a callback it invokes.
The step stays pure; the **runner** performs the one effect (persistence).

A step returns its result as a `StepReturn`. The constructor itself normalises
every return shape, so the runner coerces with no branching:

```python
class StepReturn:
    def __new__(cls, value, report=None, outputs=None):
        # Already a StepReturn → return it unchanged.
        if isinstance(value, StepReturn):
            return value
        return super().__new__(cls)

    def __init__(self, value, report=None, outputs=None):
        if value is self:                 # the pass-through above; don't re-init
            return
        if isinstance(value, tuple):      # legacy (dataset, report)
            value, report = value
        self.dataset_out = value          # what the next step receives (None if N→1)
        self.report = report              # this step's report
        self.outputs = outputs or {}      # {name: Dataset} side datasets to persist
```

Three constructor forms, one call site:

- `StepReturn(dataset_out, report, outputs={name: dataset})` — a new step.
- `StepReturn((dataset_out, report))` — a legacy 2-tuple, unpacked.
- `StepReturn(existing)` — already a `StepReturn`, returned as-is (`__new__`
  short-circuits; the `value is self` guard stops `__init__` re-running on it).

So the runner is literally `result = StepReturn(self.steps[name](dataset, **params))`
— every return coerced through the constructor, nothing else.

**One return type across all groups, no semantic change.** `StepReturn` holds all
three slots — `dataset_out`, `report`, `outputs` — and each is independently
optional, so every step group fills exactly the slots it already means and
nothing more: `filters` fill `dataset_out` (+ `report` where they report),
`qc` fill `dataset_out` + `report`, `compare` (N→1) fill `report` (+ any
`outputs`) and leave `dataset_out` as `None`. This unifies the three return
conventions under one type **without changing what any group returns** — the
coercing constructor wraps today's bare dataset / `(dataset, report)` returns, so
no existing step has to change to adopt it. It is a union of slots, not a new
contract.

**Steps don't all change at once.** A step that returns `(dataset, report)` today
keeps working; the constructor wraps it. Only the save point (and any new step
that emits a side dataset) returns the three-field form:

```python
def save_intermediate_and_apply_diff(dataset, name, diff=None):
    snapshot = dataset                           # state as the steps above left it
    edited   = _replay(dataset, diff) if diff else dataset
    return StepReturn(edited, report, outputs={name: snapshot})
```

No `sink`, no `SINK`, no `takes_sink`, nothing conditional — and the
"snapshot before the edit mutates the mask" subtlety becomes two distinct return
objects instead of a call-ordering rule around a callback.

**The runner coerces, persists each output through the driver, drops the reference:**

```python
for name, params in self.pipeline.steps:
    result = StepReturn(self.steps[name](dataset, **params))   # coerces any return shape
    if result.dataset_out is not None:
        dataset = result.dataset_out                       # None for an N→1 step
    result.report.params = params
    report.steps.append(result.report)
    for out_name, out in result.outputs.items():
        if self.write_output is not None:                  # a library caller supplies none
            report.outputs[out_name] = self.write_output(out_name, out)
    dataset.record_step(name, params)
```

Persisting per step (not accumulating to the end) keeps the memory behaviour the
sink has today — a gigabyte snapshot is written and released as its step
returns, never N held at once. `write_output` is the runner's one persistence
effect, supplied by the driver; the step itself stays pure and never writes.

**Datasets are written exactly as they are today — no library-owned bundle
layout.** The structural change is *how a step surfaces a dataset to be written*
(a returned `outputs` entry, not a callback it invokes mid-run), **not** *how
datasets are serialised*. There is no `Dataset.write(fs, prefix)` and nothing is
moved out of `write_dataset`. Each driver keeps its existing writer, now called
by the runner through `write_output(name, dataset) -> url` once per output, as
the step returns:

- CLI → `Dataset.survey.dump(...)`, writing `<identity>.<name>.xyz` with its
  `.gex`/`.msgpack` companions — exactly what `_save_point_sink` does today,
  minus being handed to the step.
- platform → `write_dataset` / `DatasetWriter`, the full multi-file bundle
  (msgpack, geojson, xyz, gex, stats, VTK/GLB, per-line parts, info.json) plus a
  generated `dataset_id` and the composed output URL — exactly what the
  platform `_save_point_sink` does today.

The platform bundle is a *storage convention* (dataset_id, info.json, parts,
stats, slugified part names) layered over libaarhusxyz's own formats, not the
dataset's own format, and it depends on `aem_processes` (`stats`, `slugify`,
geojson/VTK). It therefore stays in the platform wrapper — moving it into the
library would be a layering violation, and unifying the platform onto a
library-native writer would drop the geojson/stats/parts the frontend reads. The
only cross-driver contract is the `write_output(name, dataset) -> url` callable
the driver hands the runner.

**Two layers of report.** `StepReturn.report` is the *per-step* report, appended
to `report.steps` in the loop above. The *run-level* `RunReport` is the aggregate
of those — not complete until the last step (so no single step can emit it), and
read by the orchestration (rollup → exit code, `_summarize` → log, info.json).
The run-level report stays the runner's distinct named return —
`(final_dataset, report)` — and is written the way it already is (the CLI's
`_write_report`, the platform's `report.json` `extra_file`), not through any new
seam. `RunReport` gains one field, `outputs: dict[str, str]`, the `{name: url}`
the runner fills from `write_output` above, so the save-point URLs the driver
needs to assemble the process `outputs` are recorded on the report rather than
threaded back through a mutable dict the driver passes in (as the platform's
`_save_point_sink` does today).

**The `Injected` first-positional tag is already landed.** The sibling
annotations plan (now in `docs/plans/done/`) already added
`Injected = typing.Annotated[T, {"json_schema": {"hide": True}}]` to
`pipeline.py`, tagged every registered step's first positional with it, and
removed the `steps_schema` `dataset` pop. So there is no first-positional work
left in this plan — it inherits that already-generated form. `Injected` stays;
only `sink` / `SINK` / `takes_sink` / `RunnerSupplied` are removed here.

---

## Verdict and sequencing

- **Solution (structural):** `StepReturn` carrying `dataset_out` / `report` /
  `outputs`, removing `sink` / `SINK` / `takes_sink` / `RunnerSupplied` entirely
  and making the step pure. Datasets are still written by the existing driver
  writers (`DatasetWriter` / `write_dataset` on the platform, `survey.dump` in the
  CLI); the runner calls them per output through a driver-supplied
  `write_output(name, dataset) -> url`. No library-owned bundle layout and no
  `Dataset.write`. Backward-compatible via the coercing `StepReturn` constructor,
  so steps migrate incrementally; the save point and the drivers (CLI + platform)
  change first.

Both open decisions from the original analysis are resolved:

1. **Scope of `StepReturn` — unified.** One return type across `filters`, `qc`
   and `compare`, holding all three slots (`dataset_out`, `report`, `outputs`)
   with each optional. Unification changes no group's semantics — the coercing
   constructor wraps existing returns — so it costs nothing and gives the runner
   a single coercion path.
2. **Final `processed_data` — stays the named run-return.** `dataset_out` (the
   last step's, = `processed_data`) is the runner's distinct named return
   alongside the run-level report, not an anonymous `outputs` entry, keeping
   "what the next process consumes" textually apart from side artifacts.

### Implementation order

1. Introduce `StepReturn` (with the coercing constructor); add
   `RunReport.outputs: dict[str, str]`. No step changes yet — the runner wraps
   existing returns.
2. Switch the runner loop to coerce every return through `StepReturn` and persist
   each `outputs` entry per step through a driver-supplied
   `write_output(name, dataset) -> url`, recording the URL on `RunReport.outputs`.
   Replace the `ProcessingRunner`'s `sink` constructor argument with
   `write_output`; delete `SINK`, `takes_sink`, the step-sink injection at
   `pipeline.py:705`, and `_validate_save_points`'s sink raise (the save-point
   *name* checks stay). Drop `RunnerSupplied`, and the `SINK` filter in
   `reference.py::_listed` (the leading-arg `[1:]` slice already drops `dataset`).
3. Rewrite `save_intermediate_and_apply_diff` to return `StepReturn(edited,
   report, outputs={name: snapshot})` and drop its `sink` parameter.
4. Wire the drivers to supply `write_output` and read `RunReport.outputs`:
   - CLI (`cli.py`): turn `_save_point_sink` into a `write_output` that returns
     the written path/URL instead of being handed to the step; the runner calls
     it. The final output dataset and report are written as today.
   - platform (`aem-processes/.../yf_processing_process.py`): turn
     `_save_point_sink` into a `write_output` returning the composed dataset URL;
     pass it to the runner; build the process `outputs` from `RunReport.outputs`
     plus the final `processed_data` written as today. Remove the
     `"sink" in signature(runner_cls)` branch.

The `Injected` first-positional tag and the `steps_schema` `dataset`-pop removal
are **already landed** by the sibling annotations plan (now in `done/`), so there
is no first-positional step here.

## Acceptance criteria

- `sink`, `SINK`, `takes_sink`, `RunnerSupplied`, and the runner's
  sink-injection branch no longer exist in the codebase; the `reference.py`
  `SINK` filter is gone; `save_intermediate_and_apply_diff` has no `sink`
  parameter and does not appear in any form.
- Existing steps returning a bare dataset or `(dataset, report)` run unchanged
  through the coercing `StepReturn` constructor.
- The save point writes its snapshot per step (memory behaviour matches today —
  never N snapshots held at once), verified on a multi-save-point pipeline.
- Datasets are still written by the existing driver writers — `survey.dump` in
  the CLI, `write_dataset` / `DatasetWriter` on the platform (full bundle:
  msgpack, geojson, xyz, gex, stats, VTK/GLB, per-line parts, info.json). No
  `Dataset.write` is added and nothing is moved out of `write_dataset`.
- The runner persists each returned `outputs` entry through a driver-supplied
  `write_output(name, dataset) -> url` and records the URL on
  `RunReport.outputs`; both drivers build their process/run outputs from it. The
  run-level report is written the way it already is.
