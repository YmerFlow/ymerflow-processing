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
        self.outputs = outputs or {}      # {name: Writable} side artifacts to persist
```

Three constructor forms, one call site:

- `StepReturn(dataset_out, report, outputs={...})` — a new step.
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

**The runner coerces, writes per step, drops the reference:**

```python
for name, params in self.pipeline.steps:
    result = StepReturn(self.steps[name](dataset, **params))   # coerces any return shape
    if result.dataset_out is not None:
        dataset = result.dataset_out                       # None for an N→1 step
    result.report.params = params
    report.steps.append(result.report)
    for out_name, out in result.outputs.items():
        out.write(self.fs, f"{self.base}/{out_name}")      # the Writable serialises itself
        report.outputs[out_name] = f"{self.base}/{out_name}"
    dataset.record_step(name, params)
```

Persisting per step (not accumulating to the end) keeps the memory behaviour the
sink has today — a gigabyte snapshot is written and released as its step
returns, never N held at once.

**Persistence seam — the dataset writes itself to a destination.** Not a
`Writer` that knows dataset types (that leaks the dataset's serialisation into
the driver), and not a single-file `Dataset.write(f)` (a platform dataset is a
multi-file bundle). The runner holds only a destination `(fs, base)` and hands
each output a prefix:

```python
class Dataset:
    def write(self, fs: fsspec.AbstractFileSystem, prefix: str) -> None:
        """Write all my files (xyz, gex, msgpack, info.json, apply_idx line-split)
        under `prefix` on `fs`."""
```

`Dataset.write` owns the bundle layout — which is a cleanup, since that layout is
the dataset's own format and currently lives smeared across `write_dataset` in
the platform wrapper. Drivers differ only in `(fs, base)`: CLI →
`LocalFileSystem`, `./{identity}.{name}`; platform → project-bucket fs under the
process/version path, from which it composes the output URL.

**Two layers of report, one `Writable` seam.** `StepReturn.report` is the
*per-step* report, appended to `report.steps` in the loop above. The *run-level*
`RunReport` is the aggregate of those — not complete until the last step (so no
single step can emit it), and read by the orchestration (rollup → exit code,
`_summarize` → log, info.json). `RunReport` also implements `write(fs, prefix)`,
so define one `Writable` protocol (`Dataset` and `RunReport` both satisfy it;
`StepReturn.outputs` values are any `Writable`) and the driver persists
everything through one call. The run-level report stays the runner's distinct
named return — `(final_dataset, report)`, both `Writable` — not an anonymous
entry in any step's `outputs` bag.

**Also retires the `dataset` pop-by-name.** `steps_schema` dropping `"dataset"`
by string match is the same anti-pattern as the sink. The first positional is
always injected, never a form field, so tag its *type* once with the same `hide`
mechanism and let the declaration drive it:

```python
Injected = typing.Annotated[T, {"json_schema": {"hide": True}}]   # "wiring, not a form field"
def select_lines(dataset: Injected[Dataset], criterion: str, ...): ...
```

`remove_hidden` drops it; `steps_schema` stops popping by name. (The sibling
annotations plan already lands this `Injected` tag; if it is in place, skip step
5 below.)

---

## Verdict and sequencing

- **Solution (structural):** `StepReturn` + `Dataset.write(fs, prefix)`, removing
  `sink` / `SINK` / `takes_sink` entirely and making the step pure.
  Backward-compatible via the coercing `StepReturn` constructor, so steps migrate
  incrementally; the save point and the drivers (CLI + platform) change first.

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

1. Introduce `StepReturn` (with the coercing constructor) and the `Writable`
   protocol; no step changes yet — the runner wraps existing returns.
2. Add `Dataset.write(fs, prefix)` and `RunReport.write(fs, prefix)`, moving the
   bundle layout out of `write_dataset` in the platform wrapper.
3. Switch the runner loop to coerce + write-per-step via `(fs, base)`; wire the
   CLI and platform drivers to supply their respective `(fs, base)`.
4. Rewrite `save_intermediate_and_apply_diff` to return `StepReturn(edited,
   report, outputs={name: snapshot})`; delete `sink` / `SINK` / `takes_sink`,
   the `pipeline.py:691` injection, and `_validate_save_points`'s sink raise.
5. (If not already landed by the annotations plan) apply the `Injected` tag to
   first positionals and remove the `steps_schema` `dataset` pop.

## Acceptance criteria

- `sink`, `SINK`, `takes_sink`, and the runner's sink-injection branch no longer
  exist in the codebase; `save_intermediate_and_apply_diff` has no `sink`
  parameter and does not appear in any form.
- Existing steps returning a bare dataset or `(dataset, report)` run unchanged
  through the coercing `StepReturn` constructor.
- The save point writes its snapshot per step (memory behaviour matches today —
  never N snapshots held at once), verified on a multi-save-point pipeline.
- Both CLI and platform drivers persist datasets, the run-level report, and side
  `outputs` through the single `Writable.write(fs, prefix)` seam.
