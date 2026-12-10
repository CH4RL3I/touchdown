import json
from dataclasses import replace
from unittest.mock import MagicMock, Mock, call

import cv2
import numpy as np
import pytest

from landsim import evaluate as evaluation
from landsim.closed_loop import TOUCHDOWN_SUCCESS_RADIUS, Episode
from landsim.evaluate import error_vs_altitude, summarise


@pytest.fixture
def episode():
    truth = np.zeros((4, 3))
    truth[:, 2] = [0.49, 0.50, 0.75, 1.00]
    raw = truth + np.array([[1, 0, 0], [np.nan, 0, 0], [3, 0, 0], [4, 0, 0]])
    rotations = np.tile(np.eye(3), (4, 1, 1))
    return Episode(
        seed=0,
        level=0.0,
        outcome="landed",
        abort_reason="",
        touchdown_error=TOUCHDOWN_SUCCESS_RADIUS,
        touchdown_xy=np.array([TOUCHDOWN_SUCCESS_RADIUS, 0.0]),
        duration=4.0,
        t=np.arange(4, dtype=float),
        p_true=truth,
        R_true=rotations,
        p_raw=raw,
        R_raw=rotations,
        marker=np.array([1, 0, 2, 1]),
        p_est=truth + [0.25, 0, 0],
        R_est=rotations,
        est_valid=np.ones(4, dtype=bool),
        phase=["descend"] * 4,
        timing_ms=np.tile([1.0, 2.0, 2.0], (4, 1)),
    )


def test_altitude_bins_include_lower_edge_and_exclude_missing_pose_from_errors(episode):
    low, middle, high, empty, *_ = error_vs_altitude([episode])["bins"]

    assert [row["frames"] for row in (low, middle, high, empty)] == [1, 2, 1, 0]
    assert middle["raw_pos_med"] == pytest.approx(3.0)
    assert middle["raw_pos_p90"] == pytest.approx(3.0)
    assert middle["filt_pos_med"] == pytest.approx(0.25)
    assert middle["detect_rate"] == pytest.approx(0.5)
    assert middle["small_rate"] == pytest.approx(0.5)
    assert np.isnan(empty["raw_pos_med"])
    assert np.isnan(empty["detect_rate"])


def test_summary_distinguishes_landing_success_and_aborts(episode):
    miss = replace(episode, touchdown_error=0.5, touchdown_xy=np.array([0.5, 0.0]), duration=6.0)
    abort = replace(
        episode,
        outcome="abort",
        abort_reason="marker lost",
        touchdown_error=np.nan,
        touchdown_xy=np.full(2, np.nan),
        marker=np.array([1, 0, 0, 0]),
    )

    result = summarise([episode, miss, abort])

    assert (result["runs"], result["landed"], result["success"]) == (3, 2, 1)
    assert result["success_rate"] == pytest.approx(1 / 3)
    assert result["success_radius_m"] == TOUCHDOWN_SUCCESS_RADIUS
    assert result["aborted_or_timeout"] == {"marker lost": 1}
    mean_error = (TOUCHDOWN_SUCCESS_RADIUS + 0.5) / 2
    assert result["touchdown_error_m"]["mean"] == pytest.approx(mean_error)
    assert result["mean_descent_time_s"] == pytest.approx(5.0)
    assert result["detection_rate_above_commit_altitude"] == pytest.approx(2 / 3)
    assert result["runtime_ms"]["fps_at_mean"] == pytest.approx(200)


def test_summary_uses_frame_totals_for_latency_and_fps_percentiles(episode):
    timings = np.array([[1, 2, 3], [2, 4, 6], [3, 6, 9], [4, 8, 12]], dtype=float)

    runtime = summarise([replace(episode, timing_ms=timings)])["runtime_ms"]

    assert runtime["frames"] == 4
    assert runtime["perception_mean"] == pytest.approx(2.5)
    assert runtime["filter_mean"] == pytest.approx(5.0)
    assert runtime["guidance_mean"] == pytest.approx(7.5)
    assert runtime["total_mean"] == pytest.approx(15.0)
    assert runtime["total_p95"] == pytest.approx(23.1)
    assert runtime["total_p99"] == pytest.approx(23.82)
    assert runtime["total_max"] == pytest.approx(24.0)
    assert runtime["fps_at_mean"] == pytest.approx(1000 / 15)
    assert runtime["fps_at_p95"] == pytest.approx(1000 / 23.1)


def test_summary_reports_landing_error_distribution_and_strict_pad_boundary(episode):
    landings = [
        replace(episode, touchdown_error=error, touchdown_xy=np.array([error, 0.0]))
        for error in (0.3, 0.9, 1.2)
    ]

    errors = summarise(landings)["touchdown_error_m"]

    assert errors["median"] == pytest.approx(0.9)
    assert errors["p90"] == pytest.approx(1.14)
    assert errors["p95"] == pytest.approx(1.17)
    assert errors["max"] == pytest.approx(1.2)
    assert errors["rms"] == pytest.approx(np.sqrt(0.78))
    assert errors["within_pad_half_size"] == pytest.approx(1 / 3)


def test_summary_uses_timeout_outcome_when_no_abort_reason_is_available(episode):
    timeout = replace(
        episode,
        outcome="timeout",
        abort_reason="",
        touchdown_error=np.nan,
        touchdown_xy=np.full(2, np.nan),
    )

    result = summarise([timeout, timeout])

    assert result["aborted_or_timeout"] == {"timeout": 2}
    assert result["landed"] == 0
    assert result["success_rate"] == 0
    assert result["mean_descent_time_s"] is None
    errors = result["touchdown_error_m"]
    assert errors["mean"] is None
    assert errors["median"] is None
    assert errors["rms"] is None
    assert errors["within_pad_half_size"] is None
    assert np.isnan(errors["p90"])


def test_altitude_bins_pool_episodes_and_separate_both_marker_types(episode):
    def yaw(degrees):
        angles = np.deg2rad(degrees)
        rotations = np.tile(np.eye(3), (len(angles), 1, 1))
        rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(angles)
        rotations[:, 1, 0] = np.sin(angles)
        rotations[:, 0, 1] = -np.sin(angles)
        return rotations

    def sample(altitudes, raw, filtered, raw_yaw, filtered_yaw, markers):
        truth = episode.p_true.copy()
        truth[:, 2] = altitudes
        x_axis = np.array([1.0, 0.0, 0.0])
        return replace(
            episode,
            p_true=truth,
            p_raw=truth + np.asarray(raw)[:, None] * x_axis,
            p_est=truth + np.asarray(filtered)[:, None] * x_axis,
            R_raw=yaw(raw_yaw),
            R_est=yaw(filtered_yaw),
            marker=np.asarray(markers),
        )

    first = sample(
        [0.149, 0.6, 0.65, 11.5],
        [99, 1, 3, 99],
        [9, 0.1, 0.2, 9],
        [90, 10, 30, 90],
        [90, 2, 4, 90],
        [1, 1, 1, 2],
    )
    second = sample(
        [0.5, 0.75, 0.9, 1.0],
        [np.nan, 5, 7, 99],
        [0.3, 0.4, 0.5, 9],
        [180, 50, 70, 90],
        [6, 8, 10, 90],
        [0, 2, 0, 2],
    )

    bins = error_vs_altitude([first, second])["bins"]

    assert [(row["alt_lo"], row["alt_hi"]) for row in bins] == [
        (0.15, 0.5),
        (0.5, 1.0),
        (1.0, 2.0),
        (2.0, 3.0),
        (3.0, 5.0),
        (5.0, 7.0),
        (7.0, 9.0),
        (9.0, 11.5),
    ]
    assert [row["frames"] for row in bins] == [0, 5, 1, 0, 0, 0, 0, 0]
    assert bins[1] == pytest.approx(
        {
            "alt_lo": 0.5,
            "alt_hi": 1.0,
            "frames": 5,
            "raw_pos_med": 4,
            "raw_pos_p90": 6.4,
            "raw_att_med": 40,
            "raw_att_p90": 64,
            "filt_pos_med": 0.3,
            "filt_pos_p90": 0.46,
            "filt_att_med": 6,
            "filt_att_p90": 9.2,
            "detect_rate": 3 / 5,
            "large_rate": 2 / 5,
            "small_rate": 1 / 5,
        }
    )
    assert all(np.isnan(bins[0][field]) for field in ("detect_rate", "large_rate", "small_rate"))


def test_detection_rate_includes_exact_commit_altitude(episode):
    truth = episode.p_true.copy()
    truth[:, 2] = [0.59, 0.60, 0.61, 1.0]
    at_commit = replace(episode, p_true=truth, marker=np.array([1, 1, 0, 0]))

    summary = summarise([at_commit])

    assert summary["detection_rate_above_commit_altitude"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_run_many_preserves_seed_order_and_returns_lean_episodes(monkeypatch, episode, workers):
    captured = replace(episode, frames=[np.zeros((2, 2))], overlays=[{"phase": "descend"}])
    simulate = Mock(side_effect=lambda seed, level: replace(captured, seed=seed, level=level))
    set_threads = Mock()
    pool = MagicMock()
    pool.__enter__.return_value = pool
    pool.map.side_effect = lambda function, jobs, chunksize: [function(job) for job in jobs]
    make_pool = Mock(return_value=pool)
    monkeypatch.setattr(evaluation, "run_episode", simulate)
    monkeypatch.setattr(evaluation, "Pool", make_pool)
    monkeypatch.setattr(cv2, "setNumThreads", set_threads)

    results = evaluation.run_many([31, 12, 19], level=0.25, workers=workers)

    assert [(ep.seed, ep.level) for ep in results] == [(31, 0.25), (12, 0.25), (19, 0.25)]
    assert simulate.call_args_list == [call(31, 0.25), call(12, 0.25), call(19, 0.25)]
    assert set_threads.call_args_list == [call(1), call(1), call(1)]
    assert all(not ep.frames and not ep.overlays for ep in results)
    for ep in results:
        np.testing.assert_array_equal(ep.p_true, captured.p_true)
    if workers == 1:
        make_pool.assert_not_called()
    else:
        make_pool.assert_called_once_with(2)
        pool.map.assert_called_once_with(
            evaluation._worker, [(31, 0.25), (12, 0.25), (19, 0.25)], chunksize=1
        )
        pool.__exit__.assert_called_once()


@pytest.mark.parametrize(
    ("sweep_runs", "sweep_levels", "expected_levels"),
    [(1, [0.2, 0.9], [0.2, 0.9]), (8, None, [0, 0.25, 0.5, 0.75, 1]), (0, [0.2, 0.9], [])],
)
def test_evaluate_records_nominal_runs_and_sweep_with_separate_seed_ranges(
    monkeypatch, tmp_path, episode, sweep_runs, sweep_levels, expected_levels
):
    failed = replace(
        episode,
        outcome="abort",
        abort_reason="marker lost",
        touchdown_error=np.nan,
        marker=np.zeros(4, dtype=int),
    )

    def run_batch(seeds, level, workers):
        template = episode if level <= 0.5 else failed
        return [replace(template, seed=seed, level=level) for seed in seeds]

    run_many = Mock(side_effect=run_batch)
    make_figures = Mock()
    monkeypatch.setattr(evaluation, "run_many", run_many)
    monkeypatch.setattr(evaluation, "make_figures", make_figures)
    out = tmp_path / "eval" / "report"
    if sweep_levels is None:
        # Exercise the default seed and nuisance sweep on an existing output directory.
        out.mkdir(parents=True)
        start, nominal_level, workers = 1000, 0.5, 2
        result = evaluation.evaluate(runs=3, out=out)
    else:
        start, nominal_level, workers = 17, 0.35, 1
        result = evaluation.evaluate(
            runs=3,
            out=out,
            seed0=start,
            level=nominal_level,
            sweep_runs=sweep_runs,
            sweep_levels=sweep_levels,
            workers=workers,
        )

    nominal_seeds = [start, start + 1, start + 2]
    sweep_seeds = list(range(start + 5000, start + 5000 + sweep_runs))
    assert run_many.call_args_list == [call(nominal_seeds, nominal_level, workers)] + [
        call(sweep_seeds, level, workers) for level in expected_levels
    ]
    assert result["seeds"] == [nominal_seeds[0], nominal_seeds[-1]]
    assert result["level"] == nominal_level
    assert result["nominal"]["runs"] == result["nominal"]["success"] == 3
    assert result["error_vs_altitude"]["bins"][1]["frames"] == 6
    assert result["nuisance_sweep"] == [
        {
            "level": level,
            "runs": sweep_runs,
            "detection_rate": 1.0 if level <= 0.5 else 0.0,
            "success_rate": 1.0 if level <= 0.5 else 0.0,
            "landed": sweep_runs if level <= 0.5 else 0,
            "touchdown_median": TOUCHDOWN_SUCCESS_RADIUS if level <= 0.5 else None,
            "aborts": {} if level <= 0.5 else {"marker lost": sweep_runs},
        }
        for level in expected_levels
    ]
    exported = json.loads((out / "results.json").read_text())
    for field in ("seeds", "level", "nominal", "nuisance_sweep"):
        assert exported[field] == result[field]
    assert exported["error_vs_altitude"]["bins"][1] == result["error_vs_altitude"]["bins"][1]
    make_figures.assert_called_once()
    plot_episodes, plot_altitude, plot_sweep, plot_dir = make_figures.call_args.args
    assert [ep.seed for ep in plot_episodes] == nominal_seeds
    assert (plot_altitude, plot_sweep, plot_dir) == (
        result["error_vs_altitude"],
        result["nuisance_sweep"],
        out,
    )


def test_figures_plot_pose_marker_landing_and_runtime_data(monkeypatch, tmp_path, episode):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    landed = [
        replace(
            episode,
            touchdown_xy=np.array(xy),
            touchdown_error=error,
            timing_ms=np.tile(times, (4, 1)),
        )
        for xy, error, times in (
            ((0.15, 0.2), 0.25, [1.0, 2.0, 3.0]),
            ((-0.45, 0.6), 0.75, [2.0, 4.0, 6.0]),
        )
    ]
    aborted = replace(
        episode,
        outcome="abort",
        touchdown_xy=np.full(2, np.nan),
        touchdown_error=np.nan,
        timing_ms=np.tile([8.0, 16.0, 24.0], (4, 1)),
    )
    # Geometric bin centres are 1 m and 4 m. Each series has a distinct range.
    alt = {
        "bins": [
            {
                "alt_lo": lo,
                "alt_hi": hi,
                "raw_pos_med": rp,
                "raw_pos_p90": rp * 1.5,
                "filt_pos_med": fp,
                "filt_pos_p90": fp * 1.5,
                "raw_att_med": ra,
                "raw_att_p90": ra * 1.5,
                "filt_att_med": fa,
                "filt_att_p90": fa * 1.5,
                "detect_rate": large + small,
                "large_rate": large,
                "small_rate": small,
            }
            for lo, hi, rp, fp, ra, fa, large, small in (
                (0.5, 2.0, 0.08, 0.02, 0.8, 0.3, 0.2, 0.6),
                (2.0, 8.0, 0.2, 0.05, 2.0, 0.5, 0.5, 0.1),
            )
        ]
    }
    sweep = [
        {"level": 0.2, "runs": 4, "detection_rate": 0.9, "success_rate": 0.75},
        {"level": 0.8, "runs": 4, "detection_rate": 0.55, "success_rate": 0.25},
    ]
    saved = {}
    monkeypatch.setattr(Figure, "savefig", lambda self, path: saved.update({path: self}))

    open_figures = plt.get_fignums()
    with matplotlib.rc_context():
        evaluation.make_figures([*landed, aborted], alt, sweep, tmp_path)

    assert plt.get_fignums() == open_figures
    assert set(saved) == {
        tmp_path / "pose_error_vs_altitude.png",
        tmp_path / "detection_and_robustness.png",
        tmp_path / "touchdown_error.png",
        tmp_path / "runtime.png",
    }
    position, attitude = saved[tmp_path / "pose_error_vs_altitude.png"].axes
    for axis, expected in (
        (position, [[0.08, 0.2], [0.12, 0.3], [0.02, 0.05], [0.03, 0.075]]),
        (attitude, [[0.8, 2], [1.2, 3], [0.3, 0.5], [0.45, 0.75]]),
    ):
        assert axis.get_xscale() == axis.get_yscale() == "log"
        assert axis.xaxis_inverted()
        for line, values in zip(axis.lines, expected, strict=True):
            np.testing.assert_allclose(line.get_xdata(), [1.0, 4.0])
            np.testing.assert_allclose(line.get_ydata(), values)

    detection, robustness = saved[tmp_path / "detection_and_robustness.png"].axes
    assert detection.xaxis_inverted()
    for line, values in zip(detection.lines, [[0.8, 0.6], [0.2, 0.5], [0.6, 0.1]], strict=True):
        np.testing.assert_allclose(line.get_xdata(), [1.0, 4.0])
        np.testing.assert_allclose(line.get_ydata(), values)
    for line, rates in zip(robustness.lines, [[0.9, 0.55], [0.75, 0.25]], strict=True):
        np.testing.assert_allclose(line.get_xdata(), [0.2, 0.8])
        np.testing.assert_allclose(line.get_ydata(), rates)

    positions, error = saved[tmp_path / "touchdown_error.png"].axes
    np.testing.assert_allclose(positions.collections[0].get_offsets(), [[0.15, 0.2], [-0.45, 0.6]])
    (circle,) = [patch for patch in positions.patches if isinstance(patch, Circle)]
    assert circle.center == (0, 0)
    assert circle.radius == TOUCHDOWN_SUCCESS_RADIUS
    assert sum(bar.get_height() for bar in error.patches) == 2
    assert [line.get_xdata()[0] for line in error.lines] == pytest.approx([0.5, 0.7])

    latency, stages = saved[tmp_path / "runtime.png"].axes
    assert sum(bar.get_height() for bar in latency.patches) == 12
    assert [line.get_xdata()[0] for line in latency.lines] == pytest.approx([1000 / 30, 48])
    assert [bar.get_width() for bar in stages.patches] == pytest.approx([11 / 3, 22 / 3, 11])
