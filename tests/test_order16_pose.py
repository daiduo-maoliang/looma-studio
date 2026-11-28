"""Independent camera-model and numerical tests for the Order 16 pose solver."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from xiyuan_mvp.errors import RegistrationError
from xiyuan_mvp.spherical_features import _auto_focal
from xiyuan_mvp.spherical_pose import (
    MatchEdge, _Bundle, _observations, estimate_pose_graph, global_rotation_bundle_adjustment,
    level_horizon_rotations, pose_metrics, relative_rotation, so3_exp, so3_left_jacobian, unit_rays,
)


def _ring():
    """Independent analytic camera rig: randomly sample overlap longitudes."""
    rng = np.random.default_rng(16001)
    n, f = 8, 560.
    shape = (640, 960)
    center = np.array([479.5, 319.5])
    truth = Rotation.from_euler('y', np.arange(n)[:, None]*45., degrees=True).as_matrix()
    edges = []
    chain = np.tile(np.eye(3), (n, 1, 1))
    for i in range(n):
        j = (i+1) % n
        lng = np.deg2rad(45.*i + 22.5 + rng.uniform(-12, 12, 90))
        lat = np.deg2rad(rng.uniform(-14, 14, 90))
        world = np.column_stack((np.cos(lat)*np.sin(lng), np.sin(lat), np.cos(lat)*np.cos(lng)))
        points = []
        for k in (i, j):
            v = world @ truth[k]
            p = center + f*v[:, :2]/v[:, 2:]
            points.append(p+rng.normal(0., .20, p.shape))
        if j:
            # A small systematic subpixel registration error around the sweep.
            points[1][:, 0] += .80
            a, b = (unit_rays(p-center, f) for p in points)
            chain[j] = chain[i] @ relative_rotation(a, b)
        edges.append(MatchEdge(i, j, *points))
    return edges, chain, [shape]*n, np.full(n, f), truth


@pytest.mark.parametrize("w", [np.zeros(3), np.array([.45, -.21, .17]), np.array([3.1, 0., -.01])])
def test_so3_left_jacobian_matches_independent_central_difference(w):
    R = so3_exp(w)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1.e-13)
    assert np.linalg.det(R) == pytest.approx(1.)
    vector = np.array([.3, 1., -.6])
    for direction in np.eye(3):
        eps = 1.e-6
        finite = (so3_exp(w+direction*eps)-so3_exp(w-direction*eps)) @ vector / (2*eps)
        analytic = np.cross(so3_left_jacobian(w) @ direction, R @ vector)
        np.testing.assert_allclose(analytic, finite, atol=4.e-10)


def test_bundle_jacobian_including_log_focal_and_nonzero_pose_matches_finite_differences():
    edges, chain, shapes, focals, _ = _ring()
    centers = np.tile([479.5, 319.5], (8, 1))
    algorithm = _Bundle(_observations(edges, centers), chain, focals, True)
    x = np.random.default_rng(24).uniform(-.035, .035, algorithm.nvar)
    for k in range(algorithm.nvar):
        e = np.zeros_like(x)
        e[k] = 2.e-6
        central = (algorithm.fun(x+e) - algorithm.fun(x-e)) / (2.*e[k])
        np.testing.assert_allclose(algorithm.jac(x).toarray()[:, k], central, atol=2.e-7)


def test_ba_corrects_measured_sequential_drift_on_noisy_eight_frame_ring():
    edges, chain, shapes, focals, _ = _ring()
    r, f, stats = global_rotation_bundle_adjustment(chain, edges, shapes, focals)
    assert stats['success']
    assert stats['after']['reprojection_rmse_px'] < .7*stats['before']['reprojection_rmse_px']
    assert stats['after']['loop_error_deg'] < .25*stats['before']['loop_error_deg']
    np.testing.assert_array_equal(r[0], chain[0])  # gauge fixed, not a soft anchor
    np.testing.assert_array_equal(f, focals)


def test_focal_profile_and_joint_ba_recover_true_horizontal_fov():
    edges, chain, shapes, focals, truth = _ring()
    estimated = _auto_focal(edges, np.tile([479.5, 319.5], (8, 1)), np.full(8, 960.))
    np.testing.assert_allclose(estimated, focals, rtol=.03)
    r, f, stats = global_rotation_bundle_adjustment(chain, edges, shapes, focals*.85, True)
    assert stats['success']
    np.testing.assert_allclose(f, focals, rtol=.02)
    angles = Rotation.from_matrix(truth.transpose(0, 2, 1) @ r).magnitude()
    assert np.rad2deg(angles).max() < 1.


def test_leveling_removes_global_tilt_preserving_all_relative_orientations():
    edges, _, shapes, focals, truth = _ring()
    tilted = Rotation.from_euler('z', 14., degrees=True).as_matrix() @ truth
    fixed = level_horizon_rotations(tilted)
    assert pose_metrics(tilted, edges, shapes, focals)['horizon_roll_deg'] == pytest.approx(14.)
    assert pose_metrics(fixed, edges, shapes, focals)['horizon_roll_deg'] < 1.e-8
    np.testing.assert_allclose(fixed[3].T @ fixed, tilted[3].T @ tilted, atol=1.e-12)


def test_absent_loop_is_null_and_disconnected_observations_raise():
    edges, chain, shapes, focals, _ = _ring()
    assert pose_metrics(chain, edges[:-1], shapes, focals)['loop_error_deg'] is None
    with pytest.raises(ValueError, match="disconnected"):
        global_rotation_bundle_adjustment(chain, edges[:2], shapes, focals)


def test_blank_frames_and_impossible_fov_fail_explicitly():
    black = np.zeros((96, 96, 3), np.uint8)
    with pytest.raises(RegistrationError):
        estimate_pose_graph([black, black])
    with pytest.raises(ValueError, match="FoV"):
        estimate_pose_graph([black, black], fov_deg=180.)

def test_leveling_multirow_upright_cameras_uses_horizontal_right_axes():
    # Broad variation in camera pitch as well as yaw: best plane through the
    # viewing directions is not horizontal; camera-right vectors still are.
    yaw = np.array([-36., -36., 0., 0., 36., 36.])
    pitch = np.array([-22., 33., -18., 35., -24., 30.])
    rig = Rotation.from_euler('YX', np.c_[yaw, pitch], degrees=True).as_matrix()
    tilted = Rotation.from_euler('z', -23., degrees=True).as_matrix() @ rig
    fixed = level_horizon_rotations(tilted)
    np.testing.assert_allclose(fixed[:, 1, 0], 0., atol=1.e-12)
    np.testing.assert_allclose(fixed[:, 1, 2], rig[:, 1, 2], atol=1.e-12)


def test_near_single_direction_falls_back_to_camera_uprights_without_changing_pitch_spread():
    rig = Rotation.from_euler('x', [[-.1], [0.], [.1]], degrees=True).as_matrix()
    tilted = Rotation.from_euler('z', 34., degrees=True).as_matrix() @ rig
    fixed = level_horizon_rotations(tilted)
    np.testing.assert_allclose(fixed, rig, atol=1.e-12)
