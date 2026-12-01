# Manual-edit replay crashes under pandas 3 — int8 in-use mask

Status: **analysis / draft plan** (no code changed). Discuss and decide the fix
location before implementing.

Applying a hand-authored in-use diff fails with a pandas `TypeError` /
`LossySetitemError` whenever the in-use mask column is a narrow integer dtype
(`int8`). It surfaced as four failing tests in `aem-processes`, but it is a
**real bug on the replay path**, not a test artifact — see "Why this is
production, not just a test" below.

This plan is independent of `schema-ergonomics-annotations.md`; it predates that
work and is unrelated to it (confirmed by reproducing the identical failure on
`main` before those changes).

## Symptom

Four tests in `aem-processes/tests/test_yf_processing_process.py`:

- `test_apply_manual_edits_applies_every_round_in_order[single-moment]`
- `test_apply_manual_edits_applies_every_round_in_order[dual-moment]`
- `test_apply_manual_edits_runs_in_a_fresh_interpreter[single-moment]`
- `test_apply_manual_edits_runs_in_a_fresh_interpreter[dual-moment]`

all fail with the same chain:

```
aem_processes/apply_manual_edits.py:126  xyz = xyz.apply_diff(diff_xyz)
libaarhusxyz/xyz.py:642                   apply_diff  ->  df_apply(...)
libaarhusxyz/xyz.py:68                    df.loc[rows, dstcol] = values
pandas/core/internals/blocks.py           setitem -> np_can_hold_element
    pandas.errors.LossySetitemError  (int64 element into an int8 column)
    -> TypeError
```

The block is `NumpyBlock: 60 dtype: int8` (the in-use mask, one row per
sounding), and the value being written is `array([0])` — a plain int64 mask
state. pandas **3.0** refuses to place an `int64` element into an `int8` array
via `.loc[...] =`, *even though 0 and 1 fit int8 losslessly*: the refusal is on
dtype width, not on actual loss.

## Root cause

Two facts meet:

1. **pandas 3.0.0 is installed and is deliberate.** `ymerflow-processing`'s
   `setup.py` pins `pandas>=2.2  # R5: built against pandas 3.x semantics`.
   pandas 3 tightened `.loc`/`__setitem__` so a wider-dtype element is no longer
   silently down-cast into a narrower column; it raises `LossySetitemError`
   (bubbling up as `TypeError`). This is the documented pandas-3 behaviour, and
   the project *wants* pandas 3, so **downgrading pandas is not an option**.

2. **`libaarhusxyz.df_apply` writes a wider-dtype array into the mask column.**
   In the YmerFlow `libaarhusxyz` fork (`xyz.py`, `df_apply`):

   ```python
   def df_apply(df, diffdf, rows, dummy_value=None):
       for col in diffdf.columns:
           if col != "apply_idx":
               dstcol = type(df.columns[0])(col)
               values = diffdf[col].values                 # int64 (or float) ndarray
               if dummy_value is not None:
                   if pd.isna(dummy_value):
                       values = np.where(pd.isna(diffdf[col].values),
                                         df.loc[rows, dstcol].values, values)
                   else:
                       values = np.where(diffdf[col].values == dummy_value,
                                         df.loc[rows, dstcol].values, values)
               df.loc[rows, dstcol] = values               # <-- int64 into int8: raises
   ```

   `diffdf[col].values` is int64 (or the `np.where` promotes to int64), and the
   destination mask column is `int8` after a real round-trip, so the final
   assignment is exactly the narrowing pandas 3 now rejects.

The mask is `int8` only after a real msgpack **write + load** round-trip
(`write_dataset` → `libaarhusxyz` stores the mask narrow, `load` reads it back
`int8`). An in-memory `make_dataset` mask is `int64`, which is why the
`ymerflow-processing` unit test (`tests/test_manual_edits.py`) passes and only
the `aem-processes` end-to-end test, which round-trips through storage, fails.

## Why this is production, not just a test

The same `df_apply` is reached by **three** production paths, all of which
operate on a persisted (therefore `int8`) mask:

- `aem_processes/apply_manual_edits.py` — the standalone `ApplyManualEdits`
  process (`xyz.apply_diff`). This is what the four failing tests cover.
- `ymerflow_processing/filters/cull_manual_edits.py` — `apply_manual_edits`
  calls `df_apply(scratch, array, where, dummy_value=dummy)` on a scratch copy
  of the mask.
- `ymerflow_processing/filters/save_point.py` — `save_intermediate_and_apply_diff`
  replays its diff through the same step.

So a user replaying a saved plot edit against any dataset that has been written
to storage (every real dataset) would hit this. The `ymerflow-processing`
unit tests do not catch it because their fixtures never narrow the mask to
`int8`; this plan's acceptance criteria add a round-tripped-mask case so the
regression is caught at the library level in future.

## Where a fix may live (widening blast radius)

- **A — the YmerFlow `libaarhusxyz` fork (`df_apply`).** This is where the
  offending assignment is, it is a YmerFlow-controlled fork (installed from
  `git+https://github.com/YmerFlow/libaarhusxyz.git`), and a fix here repairs
  **all three** call paths at once with no per-caller coercion. The most
  contained and correct layer.
- **B — the callers** (`aem_processes/apply_manual_edits.py`,
  `ymerflow_processing` `cull_manual_edits`/`save_point`). Each would have to
  widen the mask dtype before `apply_diff`/`df_apply` and (optionally) narrow it
  back after — three copies of the same defensive dance, easy to get subtly
  different, and it leaves `df_apply` itself still broken for any other caller.
- **C — the environment** (pin `pandas<3`). Rejected up front: contradicts R5's
  deliberate pandas-3 target and would mask, not fix, the bug.

Net recommendation direction: **fix in A**, add a regression test in the fork
and a round-tripped-mask case in `ymerflow-processing`. B is only a fallback if
the fork cannot be released on the project's timeline.

---

## Options for the fork fix (A) — decide one

All three keep the mask narrow on disk (no change to stored dtype) and differ
only in how `df_apply` performs the assignment. The diff's mask states (0/1, and
the dummy sentinel) fit the destination dtype by construction, so the narrowing
is known-lossless — pandas 3 is refusing on width alone.

### A1 — cast the values to the destination column's dtype before assigning (recommended)

```python
dst_dtype = df[dstcol].dtype
values = np.asarray(values)
if np.can_cast(values.dtype, dst_dtype, casting="safe") or _lossless(values, dst_dtype):
    values = values.astype(dst_dtype)
df.loc[rows, dstcol] = values
```

- **Pro:** smallest change; preserves the on-disk mask dtype; the assignment
  becomes same-dtype, which pandas 3 accepts; works for every column type
  because it only narrows when the cast is lossless and otherwise leaves pandas
  to do (or refuse) the conversion as before.
- **Con:** needs a small lossless-check helper for the integer case (int64 0/1
  into int8 is lossless but `np.can_cast(..., "safe")` reports `False`, so a
  value-aware check is required), and must preserve the `float`/NaN-dummy path
  (data arrays) unchanged — there the values are already the column's float
  dtype, so the cast is a no-op.

### A2 — assign through the column's backing array with an explicit cast

Replace `df.loc[rows, dstcol] = values` with a positional write that bypasses
pandas-3 setitem dtype policing, e.g. build the full column, `astype` it, and
assign the whole Series, or use `df.isetitem` / `.to_numpy()` manipulation.

- **Pro:** avoids `.loc` elementwise dtype checks entirely.
- **Con:** more code; `rows` is a label/`apply_idx` selection, so a positional
  rewrite has to map `rows` to positions correctly — easy to get wrong, and the
  current `.loc[rows, ...]` label semantics are load-bearing (the diff addresses
  soundings by `apply_idx`).

### A3 — widen the destination column once, apply, then narrow back

```python
orig = df[dstcol].dtype
df[dstcol] = df[dstcol].astype(values.dtype)   # widen
df.loc[rows, dstcol] = values                  # now same dtype
df[dstcol] = df[dstcol].astype(orig)           # narrow back
```

- **Pro:** obviously correct for the assignment.
- **Con:** two extra full-column casts per diff column per call; churns dtypes
  around the hot path; if anything between the widen and narrow raises, the
  column is left widened. Least tidy.

**Settled direction (subject to confirmation):** **A1**. Narrow only when the
value set fits the destination dtype; leave the float/NaN-dummy path untouched.

### Check upstream first

The fork's `setup.py` comment in `ymerflow-processing` already references
`YmerFlow/libaarhusxyz#3` ("Fixed in our fork"), so there may be an existing
branch, issue, or in-flight PR touching `df_apply`. Before writing the fix,
check the fork for an existing pandas-3 `df_apply` fix and prefer completing /
pinning that over a parallel one.

## Release / pin step

`ymerflow-processing` and `aem-processes` both install the fork from
`git+https://github.com/YmerFlow/libaarhusxyz.git` (unpinned). After the fork
fix merges:

- Decide whether to **pin to the fixed commit/tag** (reproducible builds, the
  Docker-runner image rebuilds against a known-good `df_apply`) or leave it
  tracking the branch. Pinning is the safer default for the runner image; the
  user decides.
- Rebuild the process-runner image so the deployed environment picks up the new
  `libaarhusxyz` (a pure dependency change — not auto-reloaded; see the repo's
  dependency-update rule).

---

## Acceptance criteria

- The four `aem-processes` tests
  (`test_apply_manual_edits_applies_every_round_in_order[*]`,
  `test_apply_manual_edits_runs_in_a_fresh_interpreter[*]`) pass.
- A **new `ymerflow-processing` regression test** exercises `apply_manual_edits`
  (and/or `save_point`) against a mask that has been through a real
  `write_dataset` → `load` round-trip (i.e. an `int8` mask), so the library
  catches this without depending on `aem-processes`. It fails before the fork
  fix and passes after.
- A **fork regression test** in `libaarhusxyz` covers `df_apply` writing diff
  values into an `int8` column under pandas 3 (unit-level, no storage).
- No change to the on-disk mask dtype: a dataset written after the fix is
  byte-for-byte the same dtype as before (the mask stays narrow; only the
  assignment path changed).
- The float data-array + NaN-dummy path through `df_apply` is unchanged
  (regression-checked: a diff that overrides data values, not just the mask,
  still applies).
- `pandas` stays `>=2.2` (pandas-3 target preserved; no downgrade).

## Open decisions for the user

1. **Fix location:** A1 in the fork (recommended) vs. a caller-side coercion (B)
   if the fork cannot be released in time.
2. **Pin policy:** pin `libaarhusxyz` to the fixed commit/tag, or keep tracking
   the branch.
3. Whether to also add a defensive assertion in `ymerflow-processing`'s
   `cull_manual_edits` that the mask column dtype can hold the diff values, as a
   second line of defence, or rely on the fork fix alone.
