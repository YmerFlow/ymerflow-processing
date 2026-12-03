"""cull_by_coupling: the table, the switch, the basis and the criterion.

The detector writes one table of its own every run, and ``action`` decides only
whether the table reaches the mask. Most of what is tested here is that table
behaving like the library's other derived arrays, because a new gate-shaped
family that only some detectors know about is how discovery breaks.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from conftest import make_dataset
from ymerflow_processing.coupling import table
from ymerflow_processing.coupling.reconstruct import PCAReconstructor
from ymerflow_processing.coupling.reconstruction import along_line_mean, detect
from ymerflow_processing.filters.cull_coupling import STEP_CODE, cull_by_coupling
from ymerflow_processing.filters.select_moments import select_moments, unclaimed_arrays
from ymerflow_processing.inventory import take
from ymerflow_processing.mask import cull, in_use, provenance, provenance_key
from ymerflow_processing.methods.tem import TEM_NAMING

N, LINES, GATES = 120, 2, 12
COUPLED = slice(20, 26)   # six soundings on the first line


def survey(moments=("LM",), coupled=True, std=0.03, hump_gates=slice(5, 9),
           rows=COUPLED):
    """A 1D-looking survey: power-law decays whose amplitude and exponent drift
    smoothly along the line, which a two-component log basis reproduces
    exactly. ``coupled`` raises a smooth hump on a few soundings' mid gates,
    the elevated-but-plausible signature the shape tests cannot see."""
    dataset = make_dataset(moments=moments, n=N, n_lines=LINES, n_gates=GATES)
    times = np.asarray(dataset.channels[0].axis.values, dtype=float)
    position = np.linspace(0.0, 1.0, N)[:, None]
    for i, channel in enumerate(dataset.channels, start=1):
        amplitude = 1e-6 * i * (1.0 + 0.5 * np.sin(6.0 * position))
        exponent = 1.5 + 0.3 * position
        data = amplitude * (times / times[0]) ** -exponent
        if coupled:
            data[rows, hump_gates] *= 1.6
        dataset.layer_data[channel.data_key] = pd.DataFrame(data)
        values = np.full(data.shape, std) if np.isscalar(std) else std
        dataset.layer_data[channel.std_key] = pd.DataFrame(values)
    return dataset


def flag(dataset, **kw):
    kw.setdefault("n_components", 2)
    return cull_by_coupling(dataset, action="flag", **kw)


def coupling_table(dataset, channel=0):
    return dataset.layer_data[table.channel_key(dataset.channels[channel])].to_numpy()


# ── The table ────────────────────────────────────────────────────────────────

def test_a_suffixed_table_would_be_found_as_a_second_mask():
    """Channel naming patterns are anchored at the start of a key, so the trap
    is real for a suffix and absent for the prefix."""
    patterns = TEM_NAMING.inuse
    assert any(re.match(p, "dbdt_inuse_ch1gt_coupled", re.IGNORECASE) for p in patterns)
    assert not any(re.match(p, table.key_for("dbdt_inuse_ch1gt"), re.IGNORECASE)
                   for p in patterns)
    assert not any(re.match(p, table.key_for("LM_Z_G01_inuse"), re.IGNORECASE)
                   for p in patterns)


def test_writing_the_table_leaves_one_mask_per_channel():
    dataset = survey(moments=("LM", "HM"))
    flag(dataset)
    assert [c.inuse_key for c in dataset.channels] == ["dbdt_inuse_ch1gt", "dbdt_inuse_ch2gt"]
    assert table.key_for("dbdt_inuse_ch1gt") in dataset.layer_data


def test_the_table_is_not_reported_as_an_undeclared_array():
    """The inventory and select_moments are two detectors of the same thing;
    a new array family that only one of them knows breaks their agreement."""
    dataset = survey(moments=("LM", "HM"))
    flag(dataset)
    unresolved = set(take(dataset)["arrays"]["unresolved"])
    assert unresolved == set(unclaimed_arrays(dataset))
    assert not [key for key in unresolved if table.is_table(key)]


def test_dropping_a_channel_drops_its_table():
    dataset = survey(moments=("LM", "HM"))
    flag(dataset)
    key = table.channel_key(dataset.channels[1])
    select_moments(dataset, criterion="moment", keep=["LM"])
    assert key not in dataset.layer_data
    assert table.channel_key(dataset.channels[0]) in dataset.layer_data


def test_the_table_is_int8_in_the_provenance_language():
    dataset = survey()
    flag(dataset)
    values = coupling_table(dataset)
    assert values.dtype == np.int8
    assert set(np.unique(values)) <= {table.CLEAN, table.DIRECT, table.COLLATERAL}


def test_the_table_survives_export(tmp_path):
    from libaarhusxyz.export import msgpack as xyz_msgpack
    from ymerflow_processing.dataset import load

    dataset = survey()
    flag(dataset)
    expected = coupling_table(dataset)

    dataset.survey.dump(xyzfile=str(tmp_path / "a.xyz"), gexfile=str(tmp_path / "a.gex"))
    back = load(tmp_path / "a.xyz", tmp_path / "a.gex")
    np.testing.assert_array_equal(back.layer_data[table.channel_key(back.channels[0])], expected)

    with open(tmp_path / "a.msgpack", "wb") as f:
        dataset.survey.xyz.to_msgpack(f)
    packed = xyz_msgpack.load(str(tmp_path / "a.msgpack"))
    np.testing.assert_array_equal(packed.layer_data[table.key_for("dbdt_inuse_ch1gt")], expected)


# ── The switch ───────────────────────────────────────────────────────────────

def test_flag_writes_the_table_and_leaves_the_mask_alone():
    dataset = survey()
    channel = dataset.channels[0]
    before = dataset.layer_data[channel.inuse_key].to_numpy().copy()
    flag(dataset)
    np.testing.assert_array_equal(dataset.layer_data[channel.inuse_key], before)
    assert (coupling_table(dataset)[COUPLED] != 0).any()
    assert provenance_key(channel.inuse_key) not in dataset.layer_data


def test_flag_creates_no_mask_where_there_was_none():
    dataset = survey()
    del dataset.layer_data["dbdt_inuse_ch1gt"]
    flag(dataset)
    assert "dbdt_inuse_ch1gt" not in dataset.layer_data
    assert table.key_for("dbdt_inuse_ch1gt") in dataset.layer_data


def test_cull_gives_exactly_the_mask_that_applying_the_table_gives():
    flagged, culled = survey(), survey()
    flag(flagged)
    table.apply(flagged, flagged.channels[0], step_code=STEP_CODE)
    cull_by_coupling(culled, action="cull", n_components=2)

    key = culled.channels[0].inuse_key
    np.testing.assert_array_equal(flagged.layer_data[key], culled.layer_data[key])
    np.testing.assert_array_equal(coupling_table(flagged), coupling_table(culled))


def test_the_table_and_the_provenance_agree_on_direct_and_collateral():
    """What the step does with its decision: write it to the table, then apply
    the table. A hit, the gate before it (spread) and the tail after it."""
    dataset = survey()
    channel = dataset.channels[0]
    direct = np.zeros((N, GATES), dtype=bool)
    direct[30, 6] = True
    bad = direct.copy()
    bad[30, 5:] = True
    table.write(dataset, channel, bad, direct)
    table.apply(dataset, channel, step_code=STEP_CODE)

    marks = coupling_table(dataset)
    why = provenance(dataset, channel).to_numpy()
    np.testing.assert_array_equal(why[marks == table.DIRECT], STEP_CODE)
    np.testing.assert_array_equal(why[marks == table.COLLATERAL], -STEP_CODE)
    np.testing.assert_array_equal(why[marks == table.CLEAN], 0)
    assert (marks == table.COLLATERAL).sum() == GATES - 6


def test_the_step_records_its_hits_as_direct():
    dataset = survey()
    cull_by_coupling(dataset, action="cull", n_components=2)
    marks = coupling_table(dataset)
    why = provenance(dataset, dataset.channels[0]).to_numpy()
    assert (marks == table.DIRECT).any()
    np.testing.assert_array_equal(why[marks == table.DIRECT], STEP_CODE)
    np.testing.assert_array_equal(why[marks == table.COLLATERAL], -STEP_CODE)


def test_re_running_a_flag_pass_changes_nothing():
    dataset = survey()
    flag(dataset)
    first = coupling_table(dataset).copy()
    confidence = dataset.flightlines["qs_coupling_ch1"].to_numpy().copy()
    flag(dataset)
    np.testing.assert_array_equal(coupling_table(dataset), first)
    np.testing.assert_array_equal(dataset.flightlines["qs_coupling_ch1"], confidence)


@pytest.mark.parametrize("bad", [
    {"action": "remove"},
    {"min_confidence": 1.5},
    {"min_confidence": 0.9, "cull_below_confidence": 0.95},
    {"window": -1.0},
    {"max_reconstruction_error": 0.0},
    {"max_uncertainty": 0.0},
    {"relative_floor": -0.01},
])
def test_a_parameter_out_of_range_is_refused(bad):
    with pytest.raises(ValueError):
        cull_by_coupling(survey(), **bad)


def test_a_channel_without_uncertainty_is_not_judged_and_says_so():
    dataset = survey()
    del dataset.layer_data[dataset.channels[0].std_key]
    _, report = flag(dataset)
    assert any("assign_uncertainty" in note for note in report.notes)
    assert table.key_for("dbdt_inuse_ch1gt") not in dataset.layer_data


def cull_everything(dataset, which):
    channel = dataset.channels[which]
    shape = dataset.layer_data[channel.data_key].shape
    cull(dataset, channel, np.ones(shape, dtype=bool), step_code=1)


@pytest.mark.parametrize("action", ["flag", "cull"])
def test_a_channel_with_nothing_left_in_use_is_reported_not_fatal(action):
    """Every sounding of one moment culled upstream: there is nothing to fit a
    basis on, which is something to say, and the other moment is still judged."""
    dataset = survey(moments=("LM", "HM"))
    cull_everything(dataset, 1)
    _, report = cull_by_coupling(dataset, action=action, n_components=2)
    empty = report.distributions["per_channel"]["ch2 (HM/z)"]

    assert empty["basis"] is None
    assert empty["marked"] == 0 and empty["removed"] == 0
    assert empty["soundings_judged"] == 0
    assert dataset.flightlines["qs_coupling_ch2"].isna().all()
    assert not coupling_table(dataset, 1).any()
    assert any("ch2 (HM/z) had no gate to judge" in note for note in report.notes)
    assert (coupling_table(dataset, 0)[COUPLED] != 0).any(axis=1).all()


def test_a_survey_with_nothing_left_in_use_marks_nothing():
    dataset = survey()
    cull_everything(dataset, 0)
    _, report = cull_by_coupling(dataset, action="cull", n_components=2)

    assert report.distributions["marked"] == 0 and report.distributions["removed"] == 0
    assert report.distributions["per_channel"]["ch1 (LM/z)"]["basis"] is None


def test_a_channel_that_is_noise_from_the_first_gate_is_reported_not_fatal():
    dataset = survey(std=0.5)
    _, report = flag(dataset)

    assert report.distributions["per_channel"]["ch1 (LM/z)"]["basis"] is None
    assert not coupling_table(dataset).any()
    assert any("had no gate to judge" in note for note in report.notes)


# ── The criterion ────────────────────────────────────────────────────────────

def test_coupled_soundings_are_marked_and_distant_ones_are_not():
    dataset = survey()
    _, report = flag(dataset)
    marks = coupling_table(dataset) != 0
    assert marks[COUPLED].any(axis=1).all()
    far = np.r_[0:10, 40:N]
    assert not marks[far].any()
    confidence = dataset.flightlines["qs_coupling_ch1"].to_numpy()
    assert confidence[COUPLED].max() < confidence[far].min()
    assert report.distributions["per_channel"]["ch1 (LM/z)"]["marked"] == int(marks.sum())


def test_a_sounding_the_basis_reproduces_is_not_marked():
    dataset = survey(coupled=False)
    flag(dataset)
    assert not coupling_table(dataset).any()
    np.testing.assert_allclose(dataset.flightlines["qs_coupling_ch1"], 1.0)


def test_noise_dominated_gates_are_excluded_before_the_decision():
    """A hump that lies entirely past the noise cutoff is not judged at all,
    rather than judged and then excused."""
    std = np.full((N, GATES), 0.03)
    std[:, 5:] = 0.5
    dataset = survey(std=std)
    flag(dataset)
    assert not coupling_table(dataset).any()


# ── An uncertainty tighter than a basis reproduces ───────────────────────────

SCATTER = 0.0004    # relative: what stacking alone leaves on an early gate


def rippled(std=SCATTER, moments=("LM",), coupled=True):
    """The survey with a half-percent gate-to-gate ripple no two-component
    basis reproduces: small beside any modeled uncertainty, a dozen sigmas of
    stack scatter."""
    dataset = survey(moments=moments, coupled=coupled, std=std)
    rng = np.random.default_rng(3)
    for channel in dataset.channels:
        data = dataset.layer_data[channel.data_key]
        dataset.layer_data[channel.data_key] = data * (1 + 0.005 * rng.standard_normal(data.shape))
    return dataset


def test_stack_scatter_alone_marks_nearly_everything_and_a_floor_does_not():
    """The defaults assume an uncertainty with a few percent in it. Against
    stack scatter the test asks the basis for a few hundredths of a percent,
    and the whole survey fails it; with a floor only the coupled soundings do."""
    tight, floored = rippled(), rippled()
    flag(tight)
    flag(floored, relative_floor=0.02)
    far = np.r_[0:10, 40:N]

    assert (coupling_table(tight)[far] != 0).mean() > 0.5
    assert not (coupling_table(floored)[far] != 0).any()
    assert (coupling_table(floored)[COUPLED] != 0).any(axis=1).all()


def test_the_floor_is_for_the_test_only_and_the_uncertainty_is_left_alone():
    dataset = rippled()
    before = dataset.layer_data[dataset.channels[0].std_key].copy()
    flag(dataset, relative_floor=0.02)
    pd.testing.assert_frame_equal(dataset.layer_data[dataset.channels[0].std_key], before)


def test_no_floor_and_a_floor_of_zero_are_the_step_as_it_was():
    absent, zero, named = rippled(), rippled(), rippled()
    flag(absent)
    _, report = flag(zero, relative_floor=0.0)
    flag(named, relative_floor={"LM": 0.0})

    for other in (zero, named):
        np.testing.assert_array_equal(coupling_table(other), coupling_table(absent))
        pd.testing.assert_series_equal(other.flightlines["qs_coupling_ch1"],
                                       absent.flightlines["qs_coupling_ch1"])
    assert report.distributions["thresholds"]["relative_floor"] == 0.0


def test_the_floor_combines_with_the_assigned_uncertainty_in_quadrature():
    """A floor ``f`` over an uncertainty ``s`` judges exactly as an assigned
    uncertainty of ``sqrt(s² + f²)`` would."""
    settings = dict(max_reconstruction_error=2.5, min_confidence=0.99,
                    cull_below_confidence=0.79, window=15.0, max_uncertainty=0.2)
    floored, assigned = rippled(std=0.01), rippled(std=float(np.hypot(0.01, 0.02)))
    with_floor = detect(floored, floored.channels[0], PCAReconstructor(n_components=2),
                        relative_floor=0.02, **settings)
    without = detect(assigned, assigned.channels[0], PCAReconstructor(n_components=2),
                     **settings)

    np.testing.assert_array_equal(with_floor[0], without[0])
    np.testing.assert_allclose(with_floor[1], without[1])
    np.testing.assert_allclose(with_floor[2], without[2])


def test_the_floor_does_not_move_the_noise_cutoff():
    """Whether a gate is noise is the assigned uncertainty's to say. A floor
    past ``max_uncertainty`` stops no gate being judged, and a gate past the
    cutoff is not brought back by one."""
    dataset = survey()
    _, report = flag(dataset, relative_floor=0.5)
    assert report.distributions["per_channel"]["ch1 (LM/z)"]["soundings_judged"] == N

    std = np.full((N, GATES), 0.03)
    std[:, 5:] = 0.5
    noisy = survey(std=std)
    flag(noisy, relative_floor=0.02)
    assert not coupling_table(noisy).any()


def test_each_moment_may_have_its_own_floor():
    """One moment delivered with stack scatter, the other with a modeled
    uncertainty: the floor goes where it is needed and the other is judged as
    it was."""
    split = rippled(moments=("LM", "HM"))
    alone = rippled(moments=("LM", "HM"))
    everywhere = rippled(moments=("LM", "HM"))
    _, report = flag(split, relative_floor={"LM": 0.0, "HM": 0.02})
    flag(alone)
    flag(everywhere, relative_floor=0.02)

    np.testing.assert_array_equal(coupling_table(split, 0), coupling_table(alone, 0))
    np.testing.assert_array_equal(coupling_table(split, 1), coupling_table(everywhere, 1))
    per_channel = report.distributions["per_channel"]
    assert per_channel["ch1 (LM/z)"]["settings"]["relative_floor"] == 0.0
    assert per_channel["ch2 (HM/z)"]["settings"]["relative_floor"] == 0.02
    assert report.distributions["thresholds"]["relative_floor"] == {"ch1": 0.0, "ch2": 0.02}


def test_windows_are_distances_not_sounding_counts():
    """Two lines sampled at different rates average the same distance."""
    x = np.r_[np.arange(10) * 10.0, np.arange(20) * 5.0]
    y = np.r_[np.zeros(10), np.full(20, 1000.0)]
    lines = np.r_[np.zeros(10), np.ones(20)]
    spike = np.zeros(30)
    spike[[5, 20]] = 1.0
    smoothed = along_line_mean(spike, x, y, lines, length=20.0)
    assert smoothed[5] == pytest.approx(1 / 3)     # 10 m spacing: three soundings
    assert smoothed[20] == pytest.approx(1 / 5)    # 5 m spacing: five soundings


def test_a_window_never_crosses_from_one_line_to_the_next():
    x = np.r_[np.arange(5) * 10.0, np.arange(5) * 10.0]
    y = np.zeros(10)
    lines = np.r_[np.zeros(5), np.ones(5)]
    values = np.r_[np.zeros(5), np.ones(5)]
    np.testing.assert_array_equal(along_line_mean(values, x, y, lines, 1000.0), values)


# ── The basis ────────────────────────────────────────────────────────────────

def decays(n=50, gates=10, seed=1):
    rng = np.random.default_rng(seed)
    t = np.logspace(-5, -3, gates)
    return 1e-6 * rng.uniform(0.5, 2, (n, 1)) * (t / t[0]) ** -rng.uniform(1, 2, (n, 1))


def test_a_power_law_family_is_reproduced_from_two_components():
    data = decays()
    basis = PCAReconstructor(n_components=2)
    basis.fit(data)
    np.testing.assert_allclose(basis.reconstruct(data), data, rtol=1e-8)


def test_a_sounding_is_reconstructed_from_the_gates_it_has():
    data = decays()
    holed = data.copy()
    holed[::3, 7:] = np.nan
    basis = PCAReconstructor(n_components=2)
    basis.fit(holed)
    assert basis.converged_
    np.testing.assert_allclose(basis.reconstruct(holed)[::3], data[::3], rtol=1e-5)


def test_non_positive_values_are_missing_in_log_space():
    data = decays()
    data[0, 4] = -1e-9
    basis = PCAReconstructor(n_components=2)
    basis.fit(data)
    assert np.isfinite(basis.reconstruct(data)[0]).all()


def test_a_reconstruction_past_what_a_float_holds_is_missing_not_infinite():
    """Two gates fix two components exactly, however far apart, and the basis
    is then extrapolated to gates the sounding lacks. Out of range either way
    the basis has nothing to say, and says it quietly."""
    data = decays()
    basis = PCAReconstructor(n_components=2)
    basis.fit(data)
    wild = np.full((1, data.shape[1]), np.nan)
    wild[0, :2] = 1e-200, 1e200
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rebuilt = basis.reconstruct(wild)

    np.testing.assert_allclose(rebuilt[0, :2], wild[0, :2], rtol=1e-6)
    assert np.isnan(rebuilt[0, 2:]).all()
    assert not any("power" in str(warning.message) for warning in caught)


def test_too_few_soundings_for_the_basis_is_refused():
    with pytest.raises(ValueError, match="needs more"):
        PCAReconstructor(n_components=4).fit(decays(n=3))


def test_a_gate_the_fitted_sample_misses_is_left_out_not_fatal():
    """A large survey where the last gate is available in only a few soundings,
    none of which the evenly spaced fitting sample lands on: that gate is not
    judged, and every other gate still is."""
    data = decays(n=100)
    data[:, -1] = np.nan
    data[1:4, -1] = decays(n=100)[1:4, -1]
    basis = PCAReconstructor(n_components=2, max_soundings=20)
    basis.fit(data)
    assert basis.gates_.tolist() == [True] * 9 + [False]
    rebuilt = basis.reconstruct(data)
    assert np.isnan(rebuilt[:, -1]).all()
    np.testing.assert_allclose(rebuilt[:, :-1], data[:, :-1], rtol=1e-8)


def test_a_gate_the_fitted_sample_has_in_only_a_few_soundings_is_still_fitted():
    """The same large survey, with the rare gate landing on a few soundings the
    sample does include, more than the basis has components: the gate stays in
    the basis and reconstructs as the family says it should."""
    data = decays(n=100)
    data[:, 3] = np.nan
    data[0:20:5, 3] = decays(n=100)[0:20:5, 3]   # four of the sample's rows
    basis = PCAReconstructor(n_components=2, max_soundings=20)
    basis.fit(data)
    assert basis.gates_.all()
    rebuilt = basis.reconstruct(data)
    assert np.isfinite(rebuilt[:, 3]).all()
    np.testing.assert_allclose(rebuilt[0:20:5, 3], data[0:20:5, 3], rtol=1e-6)


def test_a_gate_known_in_no_more_soundings_than_components_is_left_out():
    """Its mean and loadings are one unknown more than the components, so it
    cannot be fitted even when the sample includes those soundings."""
    data = decays()
    data[2:, 3] = np.nan
    basis = PCAReconstructor(n_components=2)
    basis.fit(data)
    assert not basis.gates_[3] and basis.gates_.sum() == 9
    assert np.isnan(basis.reconstruct(data)[:, 3]).all()


def test_no_gate_with_enough_soundings_is_refused():
    data = np.full((6, 4), np.nan)
    data[np.arange(6), np.arange(6) % 4] = 1e-6   # one gate per sounding
    with pytest.raises(ValueError, match="No gate is available"):
        PCAReconstructor(n_components=2).fit(data)
