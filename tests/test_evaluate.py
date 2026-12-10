from dataclasses import replace

import numpy as np
import pytest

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
    assert errors["rms"] is None
    assert errors["within_pad_half_size"] is None
    assert np.isnan(errors["p90"])
