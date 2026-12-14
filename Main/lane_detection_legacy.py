"""Task 3 camera geometry, lane detection and tracking."""

import time
from collections import deque
from functools import lru_cache

import cv2
import numpy as np


# Lane geometry and fitting tuning.
PATH_SAMPLE_COUNT = 64  # Number of points sampled along a fitted lane boundary or centreline.
PATH_MAX_FORWARD_M = 1.2  # Farthest forward ground support retained, relative to the rear axle (m).
BOUNDARY_FIT_ARC_M = 0.35  # Observed paint arc retained for local metric fitting (m).
BOUNDARY_NEAR_WEIGHT_M = 0.08  # Distance-decay scale giving nearby paint greater fitting weight (m).
LANE_CENTER_ROW = 373.0  # Reference sampling row for the visible lane-centre marker (px).
LANE_IDENTITY_ROW = 373.0  # Reference row used to identify the occupied lane (px).

# Temporal tracking tuning.
LANE_HISTORY_SIZE = 3  # Recent lane observations retained for temporal median filtering.
LANE_WIDTH_HISTORY_SIZE = 15  # Measured widths retained for lane reconstruction.
LANE_SOURCE_CONFIRM_FRAMES = 3  # Consecutive observations required to change boundary source.
LANE_HISTORY_MAX_GAP_S = 0.25  # Maximum simulation-time gap before tracking history becomes stale (s).

# Drawing configuration.
DEBUG_HEADING_LENGTH_M = 0.25  # Ground-projected length of the yellow lane-heading arrow (m).

# Known robot geometry; change only if the vehicle model changes.
WHEELBASE = 0.120  # Distance between the rear and front axle centres (m).
TRACK_WIDTH = 0.110  # Distance between left and right wheel centres (m).
WHEEL_OFFSET = 0.0275  # Wheel-centre offset from its steering kingpin (m).
WHEEL_RADIUS_M = 0.0225  # Tyre radius, also used for the wheel-rate speed estimate (m).

# Known camera calibration for the current scene.
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480  # Reference camera resolution: width and height (px).
CAMERA_HORIZONTAL_FOV_RAD = np.deg2rad(95.0)  # Horizontal field of view (rad).
CAMERA_PITCH_RAD = np.deg2rad(30.386)  # Camera downward pitch relative to the ground (rad).
CAMERA_HEIGHT_M = 0.12340  # Camera height above the ground plane (m).
CAMERA_AHEAD_M = 0.04813  # Camera forward offset from the vehicle centre (m).

# Fixed lane-state labels.
LANE_LEFT, LANE_RIGHT, LANE_UNKNOWN = 'left', 'right', 'unknown'  # Public lane identity values.

# Shared filtering, extrapolation and standstill settings from controller.py.
if __package__:
    from .controller import ERROR_FILTER_TIME_S, MAX_ERROR_EXTRAPOLATION_M, STOP_STILL_SPEED_M_S
else:
    from controller import ERROR_FILTER_TIME_S, MAX_ERROR_EXTRAPOLATION_M, STOP_STILL_SPEED_M_S


class CameraStandstillDetector:
    """Check ground optical flow after a stop command, without reading poses."""

    def __init__(self):
        self.previous_gray = None
        self.previous_time = None

    def update(self, frame, simulation_time, check_motion=True):
        if (frame is None or not isinstance(frame, np.ndarray) or frame.size == 0
                or frame.ndim != 3 or frame.shape[2] != 3):
            self.previous_gray = self.previous_time = None
            return None
        gray = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
        previous, previous_time = self.previous_gray, self.previous_time
        self.previous_gray, self.previous_time = gray, float(simulation_time)
        if not check_motion or previous is None:
            return None
        dt = float(simulation_time) - previous_time
        if not 0 < dt <= .5:
            return None
        mask = np.zeros_like(gray)
        mask[101:183, 10:310] = 255  # road only; exclude sky, signs and vehicle body
        points = cv2.goodFeaturesToTrack(previous, 100, .01, 5, mask=mask)
        if points is None or len(points) < 6:
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, points, None)
        if tracked is None:
            return None
        returned, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, previous, tracked, None)
        if returned is None:
            return None
        valid = (status.ravel().astype(bool) & back_status.ravel().astype(bool)
                 & (np.linalg.norm(returned - points, axis=2).ravel() < .75))
        before = image_to_ground(points[valid, 0] * 2)
        after = image_to_ground(tracked[valid, 0] * 2)
        keep = (np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
                & (before[:, 0] > .1) & (before[:, 0] < 1.5)
                & (after[:, 0] > .1) & (after[:, 0] < 1.5))
        if np.count_nonzero(keep) < 6:
            return None
        speeds = np.linalg.norm(after[keep] - before[keep], axis=1) / dt
        return bool(np.median(speeds) <= STOP_STILL_SPEED_M_S)

def detect_lane(frame, center_y=None, tracker=None, simulation_time=None):
    """Return the occupied lane, a visible centre dot, and front-axle metric errors."""
    invalid = {'valid': False, 'center_x': -1, 'center_y': -1, 'lane': LANE_UNKNOWN,
               'lateral_error_m': None, 'heading_error_rad': None,
               'lane_path_m': np.empty((0, 2))}
    if (frame is None or not isinstance(frame, np.ndarray) or frame.size == 0
            or frame.ndim != 3 or frame.shape[2] != 3):
        return tracker.update(invalid, simulation_time) if tracker is not None else invalid
    if center_y is None:
        center_y = LANE_CENTER_ROW
    if not np.isfinite(center_y) or not 0 <= center_y < IMAGE_HEIGHT:
        return invalid
    if frame.shape[:2] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    tracked_lane = tracker.lane if tracker is not None and tracker.widths else None
    result = _detect_lane_geometry(frame, float(center_y), tracked_lane)
    if tracker is not None:
        return tracker.update(result, simulation_time, float(center_y))
    return result

def metric_boundary(model, windows, transform, observation_quality=None):
    """Robustly fit observed paint in metres, independently of the pixel model.

    Retain a broad arc span but weight nearby observations more strongly. A
    distant bend must not dominate the tangent extrapolated back to the axle.
    """
    if observation_quality is not None:
        observation_quality.clear()
    points = [point for window in windows for point in window['centers']]
    if model is None or len(points) < 4:
        return np.empty((0, 2))
    bird = np.array([[p['x'], p['y']] for p in points], dtype=float)
    pixels = cv2.perspectiveTransform(bird[:, None, :], get_inverse_perspective_matrix())[:, 0]
    ground = image_to_ground(pixels)
    keep = (np.isfinite(ground).all(axis=1) & (ground[:, 0] > 0)
            & (ground[:, 0] < PATH_MAX_FORWARD_M))
    ground = ground[keep]
    ground = ground[np.argsort(ground[:, 0])]
    if len(ground):
        ground = ground[np.r_[True, np.diff(ground[:, 0]) > 1e-5]]
    if len(ground) < 4:
        return np.empty((0, 2))
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ground, axis=0), axis=1))]
    count = max(4, int(np.searchsorted(arc, BOUNDARY_FIT_ARC_M, side='right')))
    ground, arc = ground[:count], arc[:count]
    span = float(arc[-1])
    if span < 0.04:
        return np.empty((0, 2))
    model, ground, quality = fit_observed_boundary(ground)
    if model is None:
        return np.empty((0, 2))
    forward = np.linspace(ground[0, 0], ground[-1, 0], PATH_SAMPLE_COUNT)
    # A local turn model may reach its forward-facing limit before the furthest
    # paint sample. Retain usable nearby support instead of losing the lane.
    origin, scale, coefficients = model
    a, b, c = coefficients
    u = (forward - origin[0]) / scale
    forward = forward[1 - 4*a*(a*u*u + b*u + c) > 1e-6]
    if len(forward) < 4:
        return np.empty((0, 2))
    fitted = evaluate_metric_curve(model, forward)
    if fitted is None:
        return np.empty((0, 2))
    if observation_quality is not None:
        observation_quality.update(quality)
    return np.column_stack((forward, fitted[0]))


def fit_observed_boundary(points):
    """Keep the longest reliable near prefix when distant curvature changes.

    Measure ORIGINAL paint centroids, before replacing them with samples of
    the fitted curve. Refitting those samples would hide paint noise. A shorter
    circular fit must still have six observations and 12 cm support; residual limits
    are unchanged. If none qualifies, retain the original fit and its poor
    quality so normal candidate rejection still applies.

    A straight approach may use six observations over 10 cm when its residuals
    are below 1 mm and its near RMSE is less than half the wider circle's.
    This prevents a distant bend from inventing opposite curvature behind
    nearby straight paint. Constant arcs retain their circular model.
    """
    original_count = len(points)
    original = None
    for count in range(original_count, 5, -1):
        observed = points[:count]
        span = float(np.linalg.norm(observed[-1] - observed[0]))
        if count != original_count and span < 0.12:
            break
        model = fit_metric_curve(observed, prioritize_near=True)
        if model is None:
            continue
        origin, scale, (a, b, c) = model
        u, v = ((observed - origin) / scale).T
        residual = (a * (u*u + v*v) + b*u + c - v) * scale
        quality = dict(observations=count,
                       arc_m=float(np.linalg.norm(np.diff(observed, axis=0), axis=1).sum()),
                       span_m=span, rmse_m=float(np.sqrt(np.mean(residual**2))),
                       max_residual_m=float(np.max(np.abs(residual))),
                       trimmed_far_observations=original_count-count)
        result = (model, observed, quality)
        if original is None:
            original = result
        if (count >= 6 and span >= 0.12 and quality['rmse_m'] <= 0.0025
                and quality['max_residual_m'] <= 0.005):
            for near_count in range(count - 1, 5, -1):
                near = observed[:near_count]
                near_span = float(np.linalg.norm(near[-1] - near[0]))
                if near_span < 0.10:
                    break
                near_u, near_v = u[:near_count], v[:near_count]
                design = np.column_stack((near_u, np.ones(near_count)))
                success, line = cv2.solve(design, near_v[:, None], flags=cv2.DECOMP_SVD)
                if not success:
                    continue
                slope, intercept = line.ravel()
                line_residual = (slope * near_u + intercept - near_v) * scale
                line_mse = float(np.mean(line_residual**2))
                circle_mse = float(np.mean(residual[:near_count]**2))
                maximum = float(np.max(np.abs(line_residual)))
                if maximum <= 0.001 and line_mse + 1e-12 < 0.25 * circle_mse:
                    # Compare both models against the SAME original near paint.
                    # Quality describes only retained observations, never the
                    # distant bend excluded from this straight approach.
                    near_quality = dict(
                        observations=near_count,
                        arc_m=float(np.linalg.norm(np.diff(near, axis=0), axis=1).sum()),
                        span_m=near_span, rmse_m=float(np.sqrt(line_mse)),
                        max_residual_m=maximum,
                        trimmed_far_observations=original_count-near_count,
                        straight_approach=True)
                    return (origin, scale, np.array([0., slope, intercept])), near, near_quality
            return result
    if original is not None:
        return original
    # Preserve the existing ability to fit short, nearby bootstrap tracks.
    model = fit_metric_curve(points, prioritize_near=True)
    if model is None:
        return None, points, {}
    origin, scale, (a, b, c) = model
    u, v = ((points - origin) / scale).T
    residual = (a * (u*u + v*v) + b*u + c - v) * scale
    return model, points, dict(observations=len(points),
                              arc_m=float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                              span_m=float(np.linalg.norm(points[-1]-points[0])),
                              rmse_m=float(np.sqrt(np.mean(residual**2))),
                              max_residual_m=float(np.max(np.abs(residual))),
                              trimmed_far_observations=0)


def fit_metric_curve(points, prioritize_near=False):
    """Fit v = a*(u*u + v*v) + b*u + c in local, scaled metric coordinates.

    This implicit curve represents circles and straight lines continuously.
    Three robust reweighting passes reduce isolated paint-centroid errors.
    Near weighting is for observed boundaries only; refitting an already
    sampled lane curve keeps uniform weights to preserve its geometry.
    """
    origin = points[0]
    scale = float(np.linalg.norm(points[-1] - origin))
    if scale < 0.04:
        return None
    local = (points - origin) / scale
    u, v = local.T
    design = np.column_stack((u*u + v*v, u, np.ones(len(points))))
    base_weights = np.ones(len(points))
    if prioritize_near:
        base_weights = np.exp(-(points[:, 0] - points[0, 0]) / BOUNDARY_NEAR_WEIGHT_M)
    weights = base_weights.copy()
    for _ in range(3):
        root_weights = np.sqrt(weights)
        success, coefficients = cv2.solve(design * root_weights[:, None],
                                         (v * root_weights)[:, None], flags=cv2.DECOMP_SVD)
        if not success or not np.isfinite(coefficients).all():
            return None
        coefficients = coefficients.ravel()
        residual = np.abs(design @ coefficients - v) * scale
        if float(np.max(residual)) < 1e-6:
            break  # an already fitted metric curve needs no robust reweighting
        noise = max(0.001, 1.4826 * float(np.median(residual)))
        weights = base_weights * np.minimum(1.0, 1.5 * noise / np.maximum(residual, 1e-9))
    return origin, scale, coefficients

def evaluate_metric_curve(model, forward):
    """Return left coordinates and lane tangents on the forward-facing branch."""
    origin, scale, coefficients = model
    a, b, c = coefficients
    u = (np.asarray(forward) - origin[0]) / scale
    constant = a*u*u + b*u + c
    discriminant = 1 - 4*a*constant
    if np.any(discriminant <= 1e-6):
        return None
    root = np.sqrt(discriminant)
    # Rationalized root remains well behaved as curvature a approaches zero.
    v = 2 * constant / (1 + root)
    left = origin[1] + scale*v
    heading = np.arctan2(2*a*u + b, root)
    if not np.isfinite(left).all() or not np.isfinite(heading).all():
        return None
    return left, heading

def lane_curvature(path):
    """Return signed observed centreline curvature (left positive), in 1/metres."""
    if len(path) < 4:
        return None
    model = fit_metric_curve(path)
    if model is None:
        return None
    _, scale, coefficients = model
    a, b, c = coefficients
    discriminant = 1 + b*b - 4*a*c
    if discriminant <= 1e-6:
        return None
    return float(2*a / (scale * np.sqrt(discriminant)))

class LaneTracker:
    """Select supported live lane estimates with symmetric continuity checks.

    Lane membership is latched for this lane-following stage. No raw camera
    frames are retained. Width is learned only from two observed boundaries.
    """

    def __init__(self):
        self.lane = LANE_UNKNOWN
        self.widths = deque(maxlen=LANE_WIDTH_HISTORY_SIZE)
        self.measurements = deque(maxlen=LANE_HISTORY_SIZE)
        self.previous_time = None
        self.filtered_center = None
        self.active_source = None
        self.pending_source = None
        self.pending_count = 0
        self.pending_time = None
        self.pending_errors = None
        self.last_error = None
        self.last_heading = None

    def _learn_width(self, divider, yellow, side):
        if len(divider) < 4 or len(yellow) < 4:
            return
        tangent = np.gradient(divider, axis=0, edge_order=2)
        lengths = np.linalg.norm(tangent, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 1e-9):
            return
        tangent /= lengths[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        # Nearest distance approximates perpendicular width. Exclude
        # endpoint matches, where limited visibility biases distance.
        differences = divider[:, None] - yellow[None, :]
        distances = np.sum(differences * differences, axis=2)
        indices = np.argmin(distances, axis=1)
        offsets = yellow[indices] - divider
        widths = np.sum(offsets * normal, axis=1) * side
        supported = ((indices > 0) & (indices < len(yellow) - 1)
                     & (widths > 0.05) & (widths < 0.5))
        if np.count_nonzero(supported) >= 8:
            samples = widths[supported]
            measured = float(np.median(samples))
            consistent = np.median(np.abs(samples - measured)) < 0.15 * measured
            previous = float(np.median(self.widths)) if self.widths else measured
            if consistent and abs(measured - previous) < 0.25 * previous:
                self.widths.append(measured)

    def _candidate(self, boundary, quality, source, side, width, center_row):
        """Offset real paint normally, then evaluate the SAME axle reference."""
        boundary = np.asarray(boundary, dtype=float)
        if (boundary.ndim != 2 or boundary.shape[1] != 2 or len(boundary) < 4
                or not np.isfinite(boundary).all() or np.any(np.diff(boundary[:, 0]) <= 0)):
            return None
        values = [quality.get(key, np.inf) for key in
                  ('observations', 'span_m', 'rmse_m', 'max_residual_m')]
        if not np.isfinite(values).all():
            return None
        # Check ORIGINAL paint, not the residual of an already smoothed refit.
        strict = source == 'yellow'
        minimum_span = 0.10 if quality.get('straight_approach', False) else 0.12
        if (values[0] < (6 if strict else 4) or values[1] < (minimum_span if strict else 0.04)
                or values[2] > (0.0025 if strict else 0.008)
                or values[3] > (0.005 if strict else 0.025)):
            return None
        tangent = np.gradient(boundary, axis=0, edge_order=2)
        lengths = np.linalg.norm(tangent, axis=1)
        if np.any(lengths <= 1e-9):
            return None
        tangent /= lengths[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        # Normal offsets preserve lane width through turns; averaging
        # boundary x at equal image rows does not do this on curves.
        offset = side if source == 'divider' else -side
        path = boundary + offset * width / 2 * normal
        # Reject a folded offset instead of sorting it into a fictitious path.
        if np.any(np.diff(path[:, 0]) <= 1e-5):
            return None
        errors = estimate_front_axle_errors(path, quality)
        if errors is None:
            return None
        point = sample_lane_at_row(path, center_row)
        if point is None:
            return None
        pixel = ground_to_image([point])[0]
        if not (np.isfinite(pixel).all() and 0 <= pixel[0] < IMAGE_WIDTH
                and 0 <= pixel[1] < IMAGE_HEIGHT):
            return None
        return dict(lateral_error_m=errors[0], heading_error_rad=errors[1],
                    extrapolation_m=max(0., float(path[0, 0] - WHEELBASE)),
                    fit_rmse_m=float(values[2]), observations=int(values[0]),
                    lane_path_m=path, center_x=float(pixel[0]), center_y=float(pixel[1]),
                    curvature_m_inv=lane_curvature(path))

    @staticmethod
    def _agrees(first, second):
        return (abs(first['lateral_error_m'] - second['lateral_error_m']) <= 0.012
                and abs(first['heading_error_rad'] - second['heading_error_rad']) <= 0.10)

    def _continuous(self, candidate, now):
        if self.last_error is None or self.previous_time is None:
            return True
        # Allow real vehicle motion and small image noise, not centimetre jumps
        # in a 50 ms update. Cap growth so a long outage cannot admit any edge.
        dt = min(max(now - self.previous_time, 0.), 0.5)
        return (abs(candidate['lateral_error_m'] - self.last_error) <= 0.004 + 0.08 * dt
                and abs(candidate['heading_error_rad'] - self.last_heading) <= 0.04 + dt)

    def _clear_pending(self):
        self.pending_source = None
        self.pending_count = 0
        self.pending_time = None
        self.pending_errors = None

    def _select(self, candidates, now):
        # Compare observational support BEFORE history gating. Otherwise an
        # already-biased far estimate could lock out the correct nearby source.
        preferred = None
        if len(candidates) == 2:
            names = list(candidates)
            near = min(names, key=lambda name: candidates[name]['extrapolation_m'])
            far = 'yellow' if near == 'divider' else 'divider'
            distance_gap = candidates[far]['extrapolation_m'] - candidates[near]['extrapolation_m']
            if not self._agrees(candidates['divider'], candidates['yellow']) and distance_gap >= 0.025:
                preferred = near
        eligible = {name: candidate for name, candidate in candidates.items()
                    if self._continuous(candidate, now)}
        force_confirmation = False
        if preferred is not None:
            # Three stable nearby observations may correct a biased historical
            # reference. In the meantime reject the contradicted distant source.
            force_confirmation = preferred not in eligible
            eligible = {preferred: candidates[preferred]}
        if not eligible and candidates:
            near = min(candidates, key=lambda name: candidates[name]['extrapolation_m'])
            if candidates[near]['extrapolation_m'] <= 0.08:
                # A persistent nearby observation can also correct history after
                # the old source vanishes. Confirm it before resetting filters.
                preferred = near
                eligible = {near: candidates[near]}
                force_confirmation = True
        if not eligible:
            self._clear_pending()
            return None, 'no_continuous_candidate' if candidates else 'no_supported_paint'
        names = list(eligible)
        winner = names[0]
        reason = 'disagreement_nearer_support' if preferred else 'only_supported_source'
        if len(names) == 2:
            divider, yellow = eligible['divider'], eligible['yellow']
            near = min(names, key=lambda name: eligible[name]['extrapolation_m'])
            far = 'yellow' if near == 'divider' else 'divider'
            distance_gap = eligible[far]['extrapolation_m'] - eligible[near]['extrapolation_m']
            if not self._agrees(divider, yellow):
                if self.last_error is not None:
                    winner = min(names, key=lambda name:
                                 abs(eligible[name]['lateral_error_m'] - self.last_error) / 0.012
                                 + abs(eligible[name]['heading_error_rad'] - self.last_heading) / 0.10)
                    reason = 'disagreement_temporal_support'
                    eligible = {winner: eligible[winner]}
                else:
                    self._clear_pending()
                    return None, 'ambiguous_boundaries'
            elif distance_gap >= 0.04:
                winner, reason = near, 'nearer_support'
            else:
                winner = self.active_source if self.active_source in eligible else near
                reason = 'boundaries_agree'
        if not force_confirmation and (self.active_source is None or winner == self.active_source):
            self._clear_pending()
            return winner, reason
        challenger = eligible[winner]
        errors = (challenger['lateral_error_m'], challenger['heading_error_rad'])
        # Count consecutive observations, not a hard-coded camera interval.
        # Absent/rejected candidates clear pending state; repeated timestamps
        # cannot advance it. This also works with 100/200 ms simulation steps.
        consecutive = (self.pending_source == winner and self.pending_time is not None
                       and now > self.pending_time
                       and abs(errors[0] - self.pending_errors[0]) <= 0.012
                       and abs(errors[1] - self.pending_errors[1]) <= 0.12)
        self.pending_count = self.pending_count + 1 if consecutive else 1
        self.pending_source, self.pending_time, self.pending_errors = winner, now, errors
        if self.pending_count >= LANE_SOURCE_CONFIRM_FRAMES:
            self._clear_pending()
            return winner, 'confirmed_nearer_support' if force_confirmation else reason
        # Keep the old source only if it is still credible and agrees. Otherwise
        # report a short gap while confirming the better source; never blend bias.
        if (not force_confirmation and self.active_source != winner and self.active_source in eligible
                and self._agrees(eligible[self.active_source], challenger)):
            return self.active_source, 'confirming_' + winner
        return None, 'source_switch_pending_' + winner

    def update(self, detection, simulation_time, center_row=LANE_CENTER_ROW):
        result = dict(detection)
        now = time.monotonic() if simulation_time is None else float(simulation_time)
        if not np.isfinite(now):
            result.update(valid=False, selection_reason='invalid_time')
            return result
        if self.previous_time is not None:
            gap = now - self.previous_time
            if gap <= 0 or gap > LANE_HISTORY_MAX_GAP_S:
                self.measurements.clear()
                self.filtered_center = None
            if gap <= 0:
                self.last_error = self.last_heading = self.previous_time = None
                self.active_source = None
                self._clear_pending()
        # Accept legacy seed history too; normal operation records raw accepted
        # errors separately so median lag cannot loosen the continuity gate.
        if self.last_error is None and self.measurements:
            self.last_error, self.last_heading = self.measurements[-1][:2]
        if self.lane == LANE_UNKNOWN and detection.get('valid', False):
            self.lane = detection['lane']
        divider = detection.get('divider_path_m', np.empty((0, 2)))
        boundaries = detection.get('yellow_paths_m', {})
        yellow = boundaries.get(self.lane, np.empty((0, 2)))
        side = 1.0 if self.lane == LANE_LEFT else -1.0
        if self.lane != LANE_UNKNOWN:
            self._learn_width(divider, yellow, side)
        candidates = {}
        width = float(np.median(self.widths)) if self.widths else None
        if self.lane != LANE_UNKNOWN and width is not None:
            candidate = self._candidate(divider, detection.get('divider_observation_quality', {}),
                                        'divider', side, width, center_row)
            if candidate is not None:
                candidates['divider'] = candidate
            reference = ((self.last_error, self.last_heading) if self.last_error is not None
                         else (candidate['lateral_error_m'], candidate['heading_error_rad'])
                         if candidate is not None else None)
            yellow_options = []
            for observed in detection.get('yellow_candidates', []):
                option = self._candidate(observed['path'], observed['quality'],
                                         'yellow', side, width, center_row)
                if option is None or reference is None:
                    continue  # A single yellow edge never establishes lane identity.
                position_jump = abs(option['lateral_error_m'] - reference[0])
                heading_jump = abs(option['heading_error_rad'] - reference[1])
                historical_match = position_jump <= min(0.05, width / 4) and heading_jump <= 0.35
                # History is an association aid, not an absolute veto. A solid
                # edge on the occupied lane's outside, seen close to the axle,
                # may establish a correction after three consistent frames.
                # The lane identity and width were learned from paired paint.
                nearby_own_edge = (option['extrapolation_m'] <= 0.08
                                   and side * float(observed['path'][0, 1]) > 0.02 * width
                                   and abs(option['lateral_error_m']) <= width / 2)
                if historical_match or nearby_own_edge:
                    yellow_options.append((position_jump / width + heading_jump, option))
            if yellow_options:
                candidates['yellow'] = min(yellow_options, key=lambda item: item[0])[1]
        # Keep both candidates even when rejected, so logs explain the selection.
        result['lane_candidates'] = {
            name: {key: value for key, value in candidate.items()
                   if key not in ('lane_path_m', 'center_x', 'center_y')}
            for name, candidate in candidates.items()}
        source, reason = self._select(candidates, now)
        result['selection_reason'] = reason
        if source is not None:
            switched = (self.active_source is not None and self.active_source != source
                        or reason == 'confirmed_nearer_support')
            result['measurement_reset'] = switched
            if switched:
                self.measurements.clear()
                self.filtered_center = None
            self.active_source = source
            selected = candidates[source]
            result.update(selected, valid=True, lane=self.lane, lane_width_m=width,
                          measurement_source=source + ' + learned width')
        elif self.active_source is None and detection.get('valid', False) and not candidates:
            result['measurement_source'] = 'two borders'
            result['selection_reason'] = 'initial_two_borders'
        else:
            result.update(valid=False, center_x=-1, center_y=-1,
                          lateral_error_m=None, heading_error_rad=None,
                          measurement_source='unavailable')
        if result.get('valid', False) and result['lane'] == self.lane:
            self.last_error = float(result['lateral_error_m'])
            self.last_heading = float(result['heading_error_rad'])
            result['raw_heading_error_rad'] = result['heading_error_rad']
            self.measurements.append([result['lateral_error_m'], result['heading_error_rad'],
                                      result['center_x'], result['center_y']])
            values = np.median(self.measurements, axis=0)
            # Match the controller's time-based smoothing for the displayed dot.
            # Control errors retain their median value: the PID filters them once.
            if self.filtered_center is None:
                self.filtered_center = values[2:].copy()
            else:
                dt = now - self.previous_time
                alpha = dt / (ERROR_FILTER_TIME_S + dt)
                self.filtered_center += alpha * (values[2:] - self.filtered_center)
            result.update(lateral_error_m=float(values[0]), heading_error_rad=float(values[1]),
                          center_x=int(round(self.filtered_center[0])),
                          center_y=int(round(self.filtered_center[1])))
            self.previous_time = now
        else:
            result['valid'] = False
        return result


def image_to_ground(points):
    """Project 640 x 480 image points onto flat ground: [forward, left] from rear axle.

    Assumes the camera has no roll/yaw offset. Rays above the horizon return NaN.
    Camera dimensions are declared at the top of this file; no simulator pose is read.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    focal = (IMAGE_WIDTH / 2) / np.tan(CAMERA_HORIZONTAL_FOV_RAD / 2)
    right_ray = (points[:, 0] - IMAGE_WIDTH / 2) / focal
    down_ray = (points[:, 1] - IMAGE_HEIGHT / 2) / focal
    sine = np.sin(CAMERA_PITCH_RAD)
    cosine = np.cos(CAMERA_PITCH_RAD)
    ground_down = sine + down_ray * cosine
    valid = np.isfinite(points).all(axis=1) & (ground_down > 1e-6)
    ground = np.full_like(points, np.nan)
    scale = CAMERA_HEIGHT_M / ground_down[valid]
    ground[valid, 0] = scale * (cosine - down_ray[valid] * sine)
    ground[valid, 0] += CAMERA_AHEAD_M + WHEELBASE / 2
    ground[valid, 1] = -scale * right_ray[valid]
    return ground

def ground_to_image(points):
    """Project [forward, left] ground points from the rear axle into the camera image."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    focal = (IMAGE_WIDTH / 2) / np.tan(CAMERA_HORIZONTAL_FOV_RAD / 2)
    camera_forward = points[:, 0] - CAMERA_AHEAD_M - WHEELBASE / 2
    sine = np.sin(CAMERA_PITCH_RAD)
    cosine = np.cos(CAMERA_PITCH_RAD)
    depth = camera_forward * cosine + CAMERA_HEIGHT_M * sine
    valid = np.isfinite(points).all(axis=1) & (depth > 1e-6)
    pixels = np.full_like(points, np.nan)
    pixels[valid, 0] = IMAGE_WIDTH / 2 - focal * points[valid, 1] / depth[valid]
    pixels[valid, 1] = IMAGE_HEIGHT / 2 + focal * (
        CAMERA_HEIGHT_M * cosine - camera_forward[valid] * sine) / depth[valid]
    return pixels

def build_metric_lane_path(white_model, yellow_model, white_windows, yellow_windows,
                           transform):
    """Sample the centreline only over the shared observed paint span, in metres."""
    white_points = [point for window in white_windows for point in window['centers']]
    if yellow_model.get('inferred', False):
        yellow_points = yellow_model['anchor_points']
    else:
        yellow_points = [point for window in yellow_windows for point in window['centers']]
    if len(white_points) < 3 or len(yellow_points) < 3:
        return np.empty((0, 2))

    first_row = max(min(point['y'] for point in white_points),
                    min(point['y'] for point in yellow_points))
    last_row = min(max(point['y'] for point in white_points),
                   max(point['y'] for point in yellow_points))
    if last_row <= first_row:
        return np.empty((0, 2))
    rows = np.linspace(first_row, last_row, PATH_SAMPLE_COUNT)
    white_x = curve_x(white_model, rows)
    yellow_x = curve_x(yellow_model, rows)
    centers = np.column_stack(((white_x + yellow_x) / 2, rows))
    pixels = cv2.perspectiveTransform(
        centers[:, None, :], np.linalg.inv(transform))[:, 0, :]
    ground = image_to_ground(pixels)

    # Keep only visible, supported centreline points ahead of the rear axle.
    valid = (np.isfinite(ground).all(axis=1)
             & (pixels[:, 0] >= 0) & (pixels[:, 0] < IMAGE_WIDTH)
             & (pixels[:, 1] >= 0) & (pixels[:, 1] < IMAGE_HEIGHT)
             & (ground[:, 0] > 0) & (ground[:, 0] <= PATH_MAX_FORWARD_M))
    ground = ground[valid]
    if len(ground) < 4:
        return np.empty((0, 2))
    return ground[np.argsort(ground[:, 0])]

def sample_lane_at_row(path, image_row):
    """Sample the metric centreline at an image row, clamped to observed support."""
    ray = image_to_ground(np.array([[IMAGE_WIDTH / 2, image_row]]))[0]
    if not np.isfinite(ray).all():
        return None
    forward = float(np.clip(ray[0], path[0, 0], path[-1, 0]))
    left = float(np.interp(forward, path[:, 0], path[:, 1]))
    return np.array([forward, left])

def estimate_front_axle_errors(path, observation_quality=None):
    """Estimate front-axle cross-track error (left positive) and centreline heading.

    Use a continuous line/circle fit in ground coordinates. Evaluate its analytic
    tangent at the front axle, allowing only bounded backward extrapolation.
    """
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 4
            or not np.isfinite(path).all() or np.any(np.diff(path[:, 0]) <= 0)):
        return None
    nearest = float(path[0, 0])
    extrapolation = nearest - WHEELBASE
    if extrapolation > MAX_ERROR_EXTRAPOLATION_M:
        # A dashed divider may omit nearby paint although a broad, clean arc
        # remains observed. Extend only with confidence from those real paint
        # points; a smooth sampled path alone cannot justify extrapolation.
        if not isinstance(observation_quality, dict):
            return None
        count = observation_quality.get('observations', 0)
        span = observation_quality.get('span_m', 0.0)
        observed_arc = observation_quality.get('arc_m', 0.0)
        rmse = observation_quality.get('rmse_m', np.inf)
        maximum = observation_quality.get('max_residual_m', np.inf)
        if (not np.isfinite([count, span, observed_arc, rmse, maximum]).all()
                or count < 6 or span < 0.15 or observed_arc < span
                or not 0 <= rmse <= 0.0025 or not 0 <= maximum <= 0.005
                or extrapolation > min(0.24, observed_arc)):
            return None
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    nearby = path[arc <= BOUNDARY_FIT_ARC_M]
    if len(nearby) < 4:
        return None
    model = fit_metric_curve(nearby)
    if model is None:
        return None
    evaluated = evaluate_metric_curve(model, WHEELBASE)
    if evaluated is None:
        return None
    return float(evaluated[0]), float(evaluated[1])

def _detect_lane_geometry(frame, center_row, tracked_lane=None):
    """Reuse Task 1C paint tracking, then project its centreline onto the ground."""

    lane = tracked_lane if tracked_lane is not None else LANE_UNKNOWN

    # Default: reconstruct only after the existing center/row search fails.
    # True also permits replacing a yellow fit unsupported near row 373.
    reconstruct_unsupported_yellow = True

    # Local routines keep the performance changes inside detect_lane().
    radius = 5
    offsets = np.arange(-radius, radius + 1)
    disk = (offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius ** 2)
    disk = disk.astype(np.uint8)

    def find_chunks(mask, y_offset=0):
        """Find the same 5-pixel-connected chunks without Python pixel loops."""
        crop_x, crop_y, crop_width, crop_height = cv2.boundingRect(mask)
        if crop_width == 0:
            return []
        mask = mask[crop_y:crop_y + crop_height, crop_x:crop_x + crop_width]
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # Keep centroids in the original slice while testing joins in the crop.
        centroids += [crop_x, crop_y]
        if count <= 1:
            return []
        if count == 2:
            # A single component needs no neighbour search or union bookkeeping.
            area = int(stats[1, cv2.CC_STAT_AREA])
            if area < 2:
                return []
            x = np.rint(centroids[1, 0] * area) / area
            y = y_offset + np.rint(centroids[1, 1] * area) / area
            return [{"x": float(x), "y": float(y), "pixel_count": area}]

        # Most slices contain widely separated road edges. Their bounding boxes
        # prove they cannot join, avoiding a dilation and label scan per edge.
        # Bound the pairwise table for noisy masks with many tiny components.
        neighbours_possible = None
        if count <= 129:
            left, top, widths, heights = stats[1:, :4].T
            right, bottom = left + widths - 1, top + heights - 1
            dx = np.maximum(0, np.maximum(left[:, None] - right,
                                          left - right[:, None]))
            dy = np.maximum(0, np.maximum(top[:, None] - bottom,
                                          top - bottom[:, None]))
            near = dx * dx + dy * dy <= radius * radius
            np.fill_diagonal(near, False)
            neighbours_possible = np.any(near, axis=1)
            if not np.any(neighbours_possible):
                chunks = []
                for label in range(1, count):
                    area = int(stats[label, cv2.CC_STAT_AREA])
                    if area >= 2:
                        chunks.append({
                            "x": float(np.rint(centroids[label, 0] * area) / area),
                            "y": float(y_offset + np.rint(centroids[label, 1] * area) / area),
                            "pixel_count": area})
                return sorted(chunks, key=lambda chunk: (chunk["x"], chunk["y"]))

        # OpenCV first groups touching pixels. Join groups separated by at most
        # five pixels using the exact circular neighbourhood from the notebook.
        parents = np.arange(count)

        def root(label):
            while parents[label] != label:
                parents[label] = parents[parents[label]]
                label = parents[label]
            return label

        labels_to_check = (range(1, count) if neighbours_possible is None
                           else np.flatnonzero(neighbours_possible) + 1)
        for label in labels_to_check:
            x, y, w, h, _ = stats[label]
            x0, x1 = max(0, x - radius), min(mask.shape[1], x + w + radius)
            y0, y1 = max(0, y - radius), min(mask.shape[0], y + h + radius)
            nearby_labels = labels[y0:y1, x0:x1]
            component = (nearby_labels == label).astype(np.uint8)
            reachable = cv2.dilate(component, disk)
            neighbours = np.unique(nearby_labels[reachable != 0])
            for neighbour in neighbours:
                if neighbour != 0:
                    parents[root(neighbour)] = root(label)

        # Combine ORIGINAL pixel sums, not the dilated areas or bounding boxes.
        roots = np.array([root(label) for label in range(1, count)])
        areas = stats[1:, cv2.CC_STAT_AREA]
        totals = np.bincount(roots, weights=areas, minlength=count)
        sum_x = np.bincount(roots, weights=np.rint(centroids[1:, 0] * areas),
                            minlength=count)
        sum_y = np.bincount(roots, weights=np.rint(centroids[1:, 1] * areas),
                            minlength=count)
        chunks = [
            {"x": float(sum_x[label] / totals[label]),
             "y": float(y_offset + sum_y[label] / totals[label]),
             "pixel_count": int(totals[label])}
            for label in np.flatnonzero(totals >= 2)
        ]
        return sorted(chunks, key=lambda chunk: (chunk["x"], chunk["y"]))

    def find_windows(mask):
        """Collect chunks from 24 bottom-to-top horizontal slices."""
        cuts = np.linspace(0, mask.shape[0], 25, dtype=int)
        windows = []
        for number, index in enumerate(range(23, -1, -1), start=1):
            start, stop = int(cuts[index]), int(cuts[index + 1])
            windows.append({
                "window": number, "y_start": start, "y_stop": stop,
                "centers": find_chunks(mask[start:stop], start),
            })
        return windows

    def track_candidates(windows, limit=4, min_windows=6):
        """Follow continuous chunks, allowing three empty windows for dashes."""
        # Each beam contains observed (window index, chunk) pairs, a continuity
        # penalty, and the number of consecutive skipped windows. No frame history.
        beams = []
        finished = []
        endpoint_keys = {}
        for index, window in enumerate(windows):
            next_beams = []
            for points, penalty, missed in beams:
                last = points[-1][1]
                options = []
                for point in window["centers"]:
                    dy = last["y"] - point["y"]
                    if dy <= 0:
                        continue
                    slope = 0.0
                    if len(points) >= 2:
                        previous = points[-2][1]
                        slope = (last["x"] - previous["x"]) / (last["y"] - previous["y"])
                    prediction = last["x"] - slope * dy
                    error = abs(point["x"] - prediction)
                    allowance = 12 + 1.5 * dy
                    if error <= allowance:
                        options.append((error / allowance, point))
                for error, point in sorted(options, key=lambda item: item[0])[:2]:
                    next_beams.append((points + [(index, point)], penalty + error, 0))
                if missed < 3:
                    next_beams.append((points, penalty + 1, missed + 1))
                else:
                    finished.append((points, penalty))
            # Seed more than one track: a yellow edge may enter from offscreen.
            if index < 8:
                next_beams.extend(([ (index, point) ], 0.0, 0)
                                  for point in window["centers"])
            next_beams.sort(key=lambda beam: len(beam[0]) - 0.2 * beam[1], reverse=True)
            beams = []
            endpoints = set()
            for beam in next_beams:
                last_index, point = beam[0][-1]
                # Each observed point belongs to one window. Reuse its exact
                # rounded key when several beams finish at the same point.
                point_id = id(point)
                key = endpoint_keys.get(point_id)
                if key is None:
                    key = (last_index, round(point["x"], 3), round(point["y"], 3))
                    endpoint_keys[point_id] = key
                if key not in endpoints:
                    beams.append(beam)
                    endpoints.add(key)
                if len(beams) == 8:
                    break
        finished.extend((points, penalty) for points, penalty, _ in beams)
        finished.sort(key=lambda track: len(track[0]) - 0.2 * track[1], reverse=True)

        # Reserve alternatives from distinct starting positions. Otherwise many
        # long versions of one edge can crowd out a shorter, partly visible edge.
        representatives = []
        seed_bins = set()
        for points, penalty in finished:
            if len(points) < min_windows:
                continue
            first, second = points[0][1], points[1][1]
            slope = (second["x"] - first["x"]) / (second["y"] - first["y"])
            seed_x = first["x"] + slope * (y_ref - first["y"])
            seed_bin = int(np.floor(seed_x / (width / 16)))
            if seed_bin not in seed_bins:
                representatives.append((points, penalty))
                seed_bins.add(seed_bin)

        candidates = []
        scale = max(height - 1, 1)
        for points, penalty in representatives[:12]:
            x_all = np.array([point["x"] for _, point in points])
            y_all = np.array([point["y"] for _, point in points])
            # All prefix fits use these same samples and near-row weights.
            root_all = np.sqrt(1 + 5 * np.exp(-0.5 * ((y_all - y_ref) / 100) ** 2))
            designs = {degree: np.vander(y_all / scale, degree + 1)
                       for degree in (1, 2)}
            weighted = {degree: design * root_all[:, None]
                        for degree, design in designs.items()}
            targets = (x_all * root_all)[:, None]
            best = None
            # A near-straight section followed by a sharp distant bend cannot
            # always share one polynomial. Fit the longest supported prefix.
            for length in range(len(points), min_windows - 1, -1):
                observed = points[:length]
                x, y = x_all[:length], y_all[:length]
                nearby = np.abs(y - y_ref) <= 100
                if not np.any(nearby):
                    nearby[np.argsort(np.abs(y - y_ref))[:4]] = True
                fits = []
                for degree in [1, 2]:
                    if degree == 2 and length < 5:
                        continue
                    design = designs[degree][:length]
                    success, coefficients = cv2.solve(
                        weighted[degree][:length], targets[:length],
                        flags=cv2.DECOMP_SVD)
                    if not success:
                        continue
                    coefficients = coefficients.ravel()
                    errors = np.abs(design @ coefficients - x)
                    rmse = float(np.sqrt(np.mean(errors ** 2)))
                    near_rmse = float(np.sqrt(np.mean(errors[nearby] ** 2)))
                    # Four/five-point tracks need a tighter fit; a four-point
                    # track may establish a line, but not a reliable quadratic.
                    max_error, max_rmse = (6, 3) if length < 6 else (12, 7)
                    if np.max(errors) > max_error or rmse > max_rmse:
                        continue
                    coefficients = np.pad(coefficients, (3 - len(coefficients), 0))
                    coefficients /= np.array([scale ** 2, scale, 1])
                    fits.append({"coefficients": coefficients.tolist(),
                                 "support_windows": length, "rmse_px": rmse,
                                 "near_rmse_px": near_rmse})
                if not fits:
                    continue
                model = fits[0]
                if len(fits) == 2:
                    curve = fits[1]
                    better_overall = model["rmse_px"] > 2 and curve["rmse_px"] < 0.65 * model["rmse_px"]
                    better_nearby = model["near_rmse_px"] > 1.5 and curve["near_rmse_px"] < 0.8 * model["near_rmse_px"]
                    if better_overall or better_nearby:
                        model = curve
                selected = {index: point for index, point in observed}
                track_windows = [dict(window, centers=[selected[index]] if index in selected else [])
                                 for index, window in enumerate(windows)]
                best = {"model": model, "windows": track_windows,
                        "score": length - 0.2 * penalty - 0.1 * model["rmse_px"]}
                break
            if best is not None:
                candidates.append(best)
        candidates.sort(key=lambda track: track["score"], reverse=True)
        unique = []
        for candidate in candidates:
            x_ref = curve_x(candidate["model"], y_ref)
            region = int(np.floor(x_ref / (width / 4)))
            if sum(int(np.floor(curve_x(other["model"], y_ref) / (width / 4))) == region
                   for other in unique) >= 2:
                continue
            if all(abs(x_ref - curve_x(other["model"], y_ref)) >= 8 for other in unique):
                unique.append(candidate)
            if len(unique) == limit:
                break
        return unique

    def pair_score(white_track, yellow_track, side):
        """Require overlap and correct ordering; rank width changes softly."""
        shared_y = []
        for white_window, yellow_window in zip(white_track["windows"], yellow_track["windows"]):
            if white_window["centers"] and yellow_window["centers"]:
                shared_y.append((white_window["centers"][0]["y"]
                                 + yellow_window["centers"][0]["y"]) / 2)
        if len(shared_y) < 4:
            return None
        y = np.array(shared_y)
        gaps = curve_x(yellow_track["model"], y) - curve_x(white_track["model"], y)
        if side == "left":
            gaps = -gaps
        # Crossing is invalid. Plausible near-field width matters more than
        # distant width changes caused by a turn and the fixed perspective warp.
        if np.any(gaps <= 0):
            return None
        median_width = float(np.median(gaps))
        near_indices = np.argsort(y)[-3:]
        near_width = float(np.median(gaps[near_indices]))
        if not 0.08 * width <= near_width <= 0.65 * width:
            return None
        # Prefer steadier widths without discarding an otherwise supported bend.
        return len(shared_y) - float(np.std(gaps)) / median_width

    def lane_side(vehicle_x, divider_x):
        """A separation below four pixels is unknown; otherwise use its side."""
        if abs(vehicle_x - divider_x) < 4:
            return LANE_UNKNOWN
        return LANE_LEFT if vehicle_x < divider_x else LANE_RIGHT

    def supported_at(model, windows, y):
        """Require nearby observed paint, not just a distant polynomial fit."""
        if model is None or not np.isfinite(y):
            return False
        points = [point for window in windows for point in window["centers"]]
        if not points:
            return False
        observed_y = np.array([point["y"] for point in points])
        distances = np.abs(observed_y - y)
        nearby = [point for point, distance in zip(points, distances) if distance <= 120]
        # Long consistent tracks can bridge a larger dash gap than short ones.
        # Base extrapolation on observed span and spacing, with a broad ceiling
        # to prevent projecting a remote-only fit arbitrarily far down the road.
        spacing = np.diff(np.unique(np.sort(observed_y)))
        typical_spacing = float(np.median(spacing)) if len(spacing) else 0
        allowance = min(height * 0.25, np.ptp(observed_y) * 0.25 + 3 * typical_spacing)
        if np.min(distances) > allowance or len(nearby) < 3:
            return False
        errors = [abs(point["x"] - curve_x(model, point["y"])) for point in nearby]
        # Boundary residuals use the fitter's 12-pixel limit; the separate
        # midpoint validator retains its tighter 10-pixel tolerance.
        return np.count_nonzero(np.array(errors) <= 12) / len(errors) >= 0.70

    def find_lane_target(side, original_y, marking_models, divider_windows,
                         left_windows, right_windows):
        """Try the original image row, then at most ten pixels above it."""
        attempts = []
        for offset in range(11):
            row = original_y - offset
            if row < 0:
                break
            point = np.array([[[width / 2, float(row)]]], dtype=np.float64)
            bird_y = float(cv2.perspectiveTransform(point, transform)[0, 0, 1])
            centers = get_bird_eye_lane_centers(
                marking_models, divider_windows, left_windows, right_windows,
                width, bird_y, min_shared_windows=4)
            left, right, white = get_lane_centers(
                centers, marking_models["white"], transform, bird_y)
            target = left if side == "left" else right
            valid = target != -1 and 0 <= target[0] < width
            attempts.append({"original_y": row, "bird_y": bird_y,
                             "center_x": target[0] if valid else None})
            if valid:
                return {"target": target, "reference_y": row, "y_ref": bird_y,
                        "centers": centers, "left": left, "right": right,
                        "white": white, "attempts": attempts}
        return {"target": -1, "attempts": attempts}

    def reconstruction_observations(mask):
        """Project real yellow pixels into slices without clipping bird's-eye x.

        The ordinary warp crops to the frame's width. On a curve, visible
        camera pixels may land beyond that crop and still anchor a boundary.
        Group ORIGINAL paint components within each bird's-eye slice; centroids
        below remain measurements, never samples from an inferred curve.
        """
        windows = [dict(window, centers=[]) for window in yellow_windows]
        pixel_y, pixel_x = np.nonzero(mask)
        if not len(pixel_y):
            return windows
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        pixels = np.column_stack((pixel_x, pixel_y)).astype(np.float64)
        projected = cv2.perspectiveTransform(pixels[:, None, :], transform)[:, 0, :]
        valid = (np.isfinite(projected).all(axis=1)
                 & (projected[:, 1] >= 0) & (projected[:, 1] < height))
        points = projected[valid]
        component_ids = labels[pixel_y[valid], pixel_x[valid]]
        slice_ids = np.floor(points[:, 1] * len(windows) / height).astype(int)
        keys, inverse = np.unique(slice_ids * count + component_ids, return_inverse=True)
        areas = np.bincount(inverse)
        sum_x = np.bincount(inverse, weights=points[:, 0])
        sum_y = np.bincount(inverse, weights=points[:, 1])
        for index in np.flatnonzero(areas >= 2):
            window_index = len(windows) - 1 - int(keys[index] // count)
            windows[window_index]["centers"].append({
                "x": float(sum_x[index] / areas[index]),
                "y": float(sum_y[index] / areas[index]),
                "pixel_count": int(areas[index])})
        return windows

    def reconstruct_yellow_boundary(side, divider_track, opposite_track,
                                    observed_windows, row):
        """Fit an opposite-edge shape to real fragments of the missing edge.

        In bird's-eye coordinates, equal lane widths provide the soft prior
        x_missing(y) = 2*x_white(y) - x_opposite(y). Transfer the opposite
        quadratic's bend, fitting its scale, tilt and position to the fragments.
        Inferred points never enter the observed-window midpoint validator.
        """
        if divider_track is None or opposite_track is None:
            return None
        divider = divider_track["model"]
        opposite = opposite_track["model"]
        other_side = "left" if side == "right" else "right"
        if (opposite.get("support_windows", 0) < 6
                or pair_score(divider_track, opposite_track, other_side) is None
                or not supported_at(divider, divider_track["windows"], row)
                or not supported_at(opposite, opposite_track["windows"], row)):
            return None

        sign = 1 if side == "right" else -1
        anchors = []
        for window in observed_windows:
            choices = []
            for point in window["centers"]:
                y = point["y"]
                white_x = float(curve_x(divider, y))
                other_x = float(curve_x(opposite, y))
                gap = sign * (white_x - other_x)
                expected = 2 * white_x - other_x
                error = abs(point["x"] - expected)
                if (0.08 * width <= gap <= 0.65 * width
                        and sign * (point["x"] - white_x) > 0
                        and error <= max(12, 0.35 * gap)
                        and supported_at(divider, divider_track["windows"], y)
                        and supported_at(opposite, opposite_track["windows"], y)):
                    choices.append((error, point))
            if choices:
                _, point = min(choices, key=lambda item: item[0])
                anchors.append(dict(point, window=window["window"]))
        # At least three independently observed slices with meaningful y span.
        # Zero visible paint must never produce a reconstructed boundary.
        if len(anchors) < 3:
            return None
        y = np.array([point["y"] for point in anchors], dtype=float)
        x = np.array([point["x"] for point in anchors], dtype=float)
        if len(np.unique(y)) < 3 or np.ptp(y) < height / 16:
            return None

        bend = float(opposite["coefficients"][0])

        def design(rows):
            dy = np.asarray(rows, dtype=float) - row
            return np.column_stack((bend * dy ** 2, dy / height,
                                    np.ones_like(dy)))

        # Keep curvature tied to the well-observed opposite boundary. The
        # width prior stabilizes extrapolation beyond the short anchor span.
        # Its TOTAL weight is one quarter of the real observations, independent
        # of how densely the prior is sampled or how many anchors are visible.
        probes = np.linspace(min(float(np.min(y)), row),
                             max(float(np.max(y)), row), 9)
        prior = 2 * curve_x(divider, probes) - curve_x(opposite, probes)
        prior_weight = np.sqrt(len(anchors) / (4 * len(probes)))
        matrix = np.vstack((design(y), prior_weight * design(probes), [5., 0., 0.]))
        values = np.concatenate((x, prior_weight * prior, [5.]))
        parameters, _, rank, _ = np.linalg.lstsq(matrix, values, rcond=None)
        if rank < 3 or not np.isfinite(parameters).all():
            return None
        # The donor's bend keeps its direction; allow its magnitude to adapt.
        parameters[0] = np.clip(parameters[0], 0.5, 2.0)
        parameters[1:], _, rank, _ = np.linalg.lstsq(
            matrix[:, 1:], values - matrix[:, 0] * parameters[0], rcond=None)
        if rank < 2:
            return None
        errors = np.abs(design(y) @ parameters - x)
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        if np.max(errors) > 12 or rmse > 7:
            return None

        a = bend * parameters[0]
        b = parameters[1] / height - 2 * a * row
        c = parameters[2] - parameters[1] * row / height + a * row ** 2
        model = {"coefficients": [float(a), float(b), float(c)],
                 "inferred": True, "anchor_windows": len(anchors),
                 "anchor_points": anchors, "rmse_px": rmse,
                 "curve_scale": float(parameters[0])}
        white_x = curve_x(divider, probes)
        other_gap = sign * (white_x - curve_x(opposite, probes))
        own_gap = sign * (curve_x(model, probes) - white_x)
        # Reject crossing curves, implausible width and strongly unequal lanes.
        if (not np.isfinite(own_gap).all()
                or np.any(other_gap < 0.08 * width)
                or np.any(other_gap > 0.65 * width)
                or np.any(own_gap < 0.65 * other_gap)
                or np.any(own_gap > 1.35 * other_gap)):
            return None
        return model

    # 1. Separate white and yellow pixels, then warp using the same calibration.
    height, width = frame.shape[:2]
    transform = get_perspective_matrix()
    # Keep measurement depth explicit while identifying the lane near the car.
    reference_y = center_row
    nominal_reference_y = reference_y
    reference_point = np.array([[[width / 2, reference_y]]], dtype=np.float64)
    y_ref = float(cv2.perspectiveTransform(reference_point, transform)[0, 0, 1])
    nominal_y_ref = y_ref
    identity_point = np.array([[[width / 2, LANE_IDENTITY_ROW]]], dtype=np.float64)
    identity_y_ref = float(cv2.perspectiveTransform(identity_point, transform)[0, 0, 1])
    # White needs high brightness as well as low saturation. The old V >= 180
    # also admitted light-grey scenery; retain bright markings and vehicle paint.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 220), (179, 40, 255))
    # Bright, saturated yellow rejects the dark brown/orange cafe furniture
    # admitted by the previous S >= 60, V >= 60 range.
    yellow_mask = cv2.inRange(hsv, (20, 120, 160), (40, 255, 255))

    # Find a broad road region independently of the marking fits. Keep the full
    # image width so a bend can take the divider to either edge of the frame.
    road_top = int(height * 0.28)
    road_bottom = max(road_top + 1, height - 100)
    road_mask = cv2.inRange(hsv, (0, 0, 0), (179, 100, 100))
    road_mask[:road_top] = 0
    road_mask[road_bottom:] = 0
    count, road_labels, road_stats, _ = cv2.connectedComponentsWithStats(
        road_mask[road_top:road_bottom], connectivity=8)
    # Select the asphalt component most represented in the lower central road.
    seed = road_labels[int(height * 0.55) - road_top:,
                       int(width * 0.30):int(width * 0.70)]
    seed_counts = np.bincount(seed.ravel(), minlength=count)
    seed_counts[0] = 0
    road_label = int(np.argmax(seed_counts))
    if (road_label != 0 and seed_counts[road_label] >= 0.05 * seed.size
            and road_stats[road_label, cv2.CC_STAT_AREA] >= 0.02 * height * width):
        road_region = cv2.copyMakeBorder(
            (road_labels == road_label).astype(np.uint8), road_top,
            height - road_bottom, 0, 0, cv2.BORDER_CONSTANT)
        # A small expansion lets edge paint touch the asphalt. Select whole
        # paint components rather than cutting their widths with the road mask.
        # Four pixels bridge small compression gaps at the asphalt/paint edge.
        road_region = cv2.dilate(road_region, np.ones((9, 9), dtype=np.uint8))
    else:
        # With no reliable asphalt evidence, use a broad region; do not invent
        # a road corridor from an uncertain polynomial fit.
        road_region = np.zeros((height, width), dtype=np.uint8)
        road_region[road_top:road_bottom] = 1

    def keep_road_paint(mask):
        """Retain complete paint components with meaningful road contact."""
        # Only areas/contact counts are needed; omit bounding boxes/centroids.
        # Float32 represents every possible label/count exactly at 640 x 480.
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        hist_labels = labels.astype(np.uint8 if count <= 256 else np.float32)
        areas = cv2.calcHist([hist_labels], [0], None,
                             [count], [0, count]).ravel().astype(np.int32)
        contact_top = max(0, road_top - 4)
        contact_bottom = min(height, road_bottom + 4)
        contacts = cv2.calcHist(
            [hist_labels[contact_top:contact_bottom]], [0],
            road_region[contact_top:contact_bottom], [count], [0, count]).ravel()
        # Scale the small component lookup table, not the full-size image.
        keep = (contacts >= np.maximum(2, 0.01 * areas)).astype(np.uint8)
        keep[0] = 0
        keep *= 255
        if count <= 256:
            lookup = np.zeros(256, dtype=np.uint8)
            lookup[:count] = keep
            return cv2.LUT(hist_labels, lookup)
        return keep[labels]

    # Keep the vehicle's original white mask separate from the road-only mask.
    vehicle_white_mask = white_mask
    white_mask = keep_road_paint(white_mask)
    yellow_mask = keep_road_paint(yellow_mask)
    white_windows = find_windows(to_birds_eye(white_mask, transform))
    yellow_windows = find_windows(to_birds_eye(yellow_mask, transform))

    # 2. Follow continuous markings first, then select a compatible road layout.
    white_tracks = track_candidates(white_windows)
    yellow_tracks = track_candidates(yellow_windows, limit=6, min_windows=4)
    selected_white = None
    selected_sides = {"left": None, "right": None}
    best_layout_score = -np.inf
    for white_track in white_tracks:
        sides = {}
        layout_score = 0.1 * white_track["score"]
        for side in ["left", "right"]:
            choices = []
            for yellow_track in yellow_tracks:
                score = pair_score(white_track, yellow_track, side)
                if score is not None:
                    choices.append((score, yellow_track))
            if choices:
                score, track = max(choices, key=lambda choice: choice[0])
                sides[side] = track
                layout_score += score
            else:
                sides[side] = None
        if layout_score > best_layout_score:
            selected_white, selected_sides = white_track, sides
            best_layout_score = layout_score

    # Pass the observed selected tracks to the existing midpoint validator.
    # Missing sections stay empty. Reconstruction uses a separate validation
    # path later; synthetic chunks must never count as observed paint.
    empty_windows = [dict(window, centers=[]) for window in white_windows]
    white_windows = selected_white["windows"] if selected_white else empty_windows
    white_model = selected_white["model"] if selected_white else None
    left_track, right_track = selected_sides["left"], selected_sides["right"]
    left_yellow = left_track["windows"] if left_track else empty_windows
    right_yellow = right_track["windows"] if right_track else empty_windows
    models = {"white": white_model,
              "yellow_left": left_track["model"] if left_track else None,
              "yellow_right": right_track["model"] if right_track else None}

    # 3. Average each yellow boundary with the divider to find lane centers.
    #    Accept a center only when at least four shared windows support it,
    #    with 70% of their observed midpoints agreeing within 10 pixels.
    bird_eye_centers = {}
    left_center = right_center = white_point = -1
    if tracked_lane is None:
        bird_eye_centers = get_bird_eye_lane_centers(
            models, white_windows, left_yellow, right_yellow, width, y_ref,
            min_shared_windows=4)
        left_center, right_center, white_point = get_lane_centers(
            bird_eye_centers, models["white"], transform, y_ref)

    # 5. Locate a plausible vehicle body near the bottom center. Position,
    #    dimensions and area distinguish it from larger white scenery patches.
    bottom_start = max(0, height - 100)
    search_left, search_right = int(0.15 * width), int(0.85 * width)
    vehicle_roi = vehicle_white_mask[bottom_start:, search_left:search_right]
    _, _, vehicle_stats, vehicle_centroids = cv2.connectedComponentsWithStats(
        vehicle_roi, connectivity=8)
    vehicle_center = None
    best_vehicle_score = np.inf
    for stats, centroid in zip(vehicle_stats[1:], vehicle_centroids[1:]):
        x, y, body_width, body_height, area = stats
        cx, cy = centroid + np.array([search_left, bottom_start])
        if not (0.25 * width <= cx <= 0.75 * width
                and 0.05 * width <= body_width <= 0.50 * width
                and body_height >= 0.025 * height
                and 0.5 <= body_width / body_height <= 6
                and area >= 0.0015 * height * width
                and bottom_start + y + body_height >= height - 10):
            continue
        score = abs(cx - width / 2) / (0.15 * width)
        score += abs(cy - (height - 25)) / (0.10 * height)
        score += 0.25 * abs(np.log(area / (0.018 * height * width)))
        if score < best_vehicle_score:
            best_vehicle_score = score
            vehicle_center = (float(cx), float(cy))

    # 6. Compare the vehicle X centroid with the divider X at original row 373.
    #    This lane-decision row stays fixed even if the center search moves up.
    vehicle_divider_point = None
    target = -1
    if tracked_lane is None and vehicle_center is not None and white_model is not None:
        if supported_at(white_model, white_windows, identity_y_ref):
            divider_x = float(curve_x(white_model, identity_y_ref))
            point = np.array([[[divider_x, identity_y_ref]]], dtype=np.float64)
            projected = cv2.perspectiveTransform(point, np.linalg.inv(transform))[0, 0]
            if np.isfinite(projected).all():
                vehicle_divider_point = (float(projected[0]), float(projected[1]))
                # Four pixels or more is enough to decide left versus right.
                # Only separations strictly below four pixels remain unknown.
                if lane_side(vehicle_center[0], vehicle_divider_point[0]) != LANE_UNKNOWN:
                    lane, target = identify_vehicle_lane(
                        vehicle_center, vehicle_divider_point, left_center, right_center)

    # 7. Probe the configured centre row to decide whether boundary reconstruction
    #    is needed. The final metric errors are evaluated at the front axle.
    center_attempts = []
    fallback_offset = 0
    if tracked_lane is None and lane != LANE_UNKNOWN and (target == -1 or not 0 <= target[0] < width):
        found = find_lane_target(lane, nominal_reference_y, models,
                                 white_windows, left_yellow, right_yellow)
        center_attempts = found["attempts"]
        target = found["target"]
        if target != -1:
            reference_y, y_ref = found["reference_y"], found["y_ref"]
            fallback_offset = int(nominal_reference_y - reference_y)
            bird_eye_centers = found["centers"]
            left_center, right_center, white_point = found["left"], found["right"], found["white"]

    # 8. Recover a missing occupied-lane target using the other yellow curve.
    #    The toggle can also replace unsupported extrapolations. Failed
    #    reconstruction always preserves the result from the observed path.
    yellow_reconstruction = None
    missing_target = target == -1 or not 0 <= target[0] < width
    if tracked_lane is None and lane != LANE_UNKNOWN:
        own_windows = left_yellow if lane == "left" else right_yellow
        unsupported_yellow = not supported_at(
            models["yellow_" + lane], own_windows, nominal_y_ref)
        if missing_target or (reconstruct_unsupported_yellow and unsupported_yellow):
            opposite_track = right_track if lane == "left" else left_track
            reconstruction_windows = reconstruction_observations(yellow_mask)
            inferred = reconstruct_yellow_boundary(
                lane, selected_white, opposite_track, reconstruction_windows, nominal_y_ref)
            if inferred is not None:
                inverse = np.linalg.inv(transform)
                for offset in range(11):
                    row = nominal_reference_y - offset
                    point = np.array([[[width / 2, row]]], dtype=np.float64)
                    bird_y = float(cv2.perspectiveTransform(point, transform)[0, 0, 1])
                    midpoint = (curve_x(white_model, bird_y)
                                + curve_x(inferred, bird_y)) / 2
                    bird_point = np.array([[[midpoint, bird_y]]], dtype=np.float64)
                    projected = cv2.perspectiveTransform(bird_point, inverse)[0, 0]
                    if not np.isfinite(projected).all():
                        continue
                    projected_x = int(round(float(projected[0])))
                    if not 0 <= projected_x < width:
                        continue
                    target = (projected_x, int(round(float(projected[1]))))
                    yellow_reconstruction = inferred
                    reference_y, y_ref = row, bird_y
                    fallback_offset = offset
                    bird_eye_centers[lane] = float(midpoint)
                    if lane == "left":
                        left_center = target
                    else:
                        right_center = target
                    break

    # Keep independent yellow observations for the tracker. Pair selection
    # requires a white track and therefore cannot supply these during divider loss.
    yellow_candidates = []
    if tracked_lane is not None:
        for track in yellow_tracks:
            quality = {}
            path = metric_boundary(track['model'], track['windows'], transform, quality)
            if len(path) >= 4:
                yellow_candidates.append(dict(path=path, quality=quality))
    yellow_paths = {}
    for side, windows in ((LANE_LEFT, left_yellow), (LANE_RIGHT, right_yellow)):
        if tracked_lane is None or side == tracked_lane:
            yellow_paths[side] = metric_boundary(models['yellow_' + side], windows, transform)
    divider_quality = {}
    divider_path = metric_boundary(white_model, white_windows, transform, divider_quality)
    result = {"valid": False, "center_x": -1, "center_y": -1, "lane": lane,
              "lateral_error_m": None, "heading_error_rad": None,
              "lane_path_m": np.empty((0, 2)), "vehicle_center_px": vehicle_center,
              "divider_path_m": divider_path,
              "divider_observation_quality": divider_quality,
              "yellow_paths_m": yellow_paths, "yellow_candidates": yellow_candidates}
    if tracked_lane is not None:
        # The tracker builds the metric centre from live paint and learned width;
        # skip the obsolete image-midpoint recovery and second centreline fit.
        return result
    if lane == LANE_UNKNOWN or vehicle_center is None:
        return result
    yellow_model = (yellow_reconstruction if yellow_reconstruction is not None
                    else models["yellow_" + lane])
    if yellow_model is None or white_model is None:
        return result

    yellow_windows = left_yellow if lane == LANE_LEFT else right_yellow
    path = build_metric_lane_path(white_model, yellow_model, white_windows,
                                  yellow_windows, transform)
    if len(path) < 4:
        return result
    reference_ground = sample_lane_at_row(path, center_row)
    if reference_ground is None:
        return result
    pixel = ground_to_image(np.array([reference_ground]))[0]
    if (not np.isfinite(pixel).all() or not 0 <= pixel[0] < width
            or not 0 <= pixel[1] < height):
        return result
    result.update(center_x=int(np.clip(np.rint(pixel[0]), 0, width - 1)),
                  center_y=int(np.clip(np.rint(pixel[1]), 0, height - 1)),
                  lane_path_m=path, reference_y=float(pixel[1]),
                  reconstructed_yellow=yellow_reconstruction is not None)
    errors = estimate_front_axle_errors(path)
    if errors is None:
        return result
    error, heading = errors
    result.update(valid=True, lateral_error_m=error, heading_error_rad=heading,
                  measurement_forward_m=WHEELBASE)
    return result

@lru_cache(maxsize=1)
def get_perspective_matrix():
    """Return camera-to-ground H, for our 640 x 480 clips."""
    # Order: top-left, top-right, bottom-right, bottom-left.
    # The destination makes the calibrated lane 200 pixels wide.
    src = np.float32([[277, 140], [377, 140], [540, 420], [54, 420]])
    dst = np.float32([[210, 0], [410, 0], [410, 479], [210, 479]])
    H = cv2.getPerspectiveTransform(src, dst)
    return H

@lru_cache(maxsize=1)
def get_inverse_perspective_matrix():
    """Cache the inverse of the fixed paint-tracking transform."""
    return np.linalg.inv(get_perspective_matrix())

def to_birds_eye(image, H=None):
    """Warp a normal BGR frame OR a binary mask into bird's-eye view.

    If H is omitted, use our fixed calibration. Binary masks automatically
    use nearest-neighbor interpolation so they remain exactly 0 or 255.
    """
    if H is None:
        H = get_perspective_matrix()
    h, w = image.shape[:2]
    interpolation = cv2.INTER_NEAREST if image.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpPerspective(image, H, (w, h), flags=interpolation)

def curve_x(model, y):
    """Evaluate x(y). Coefficients always use [a, b, c], even for a line (a=0)."""
    a, b, c = model["coefficients"]
    if isinstance(y, (list, tuple)):
        y = np.asarray(y)
    return (a * y + b) * y + c

def format_equation(coefficients):
    """A readable equation in bird's-eye pixel coordinates."""
    a, b, c = coefficients
    if abs(a) < 1e-12:
        return f"x(y) = {b:.6g}*y {c:+.6g}"
    return f"x(y) = {a:.6g}*y^2 {b:+.6g}*y {c:+.6g}"

def lane_center_equation(yellow_model, white_model):
    """Average the two marking equations, or return None if either is missing."""
    if yellow_model is None or white_model is None:
        return None
    coefficients = (np.array(yellow_model["coefficients"]) +
                    np.array(white_model["coefficients"])) / 2
    return {"coefficients": coefficients.tolist(), "equation": format_equation(coefficients)}

def validate_lane_center(center_model, yellow_model, white_model,
                         white_windows, yellow_windows, side,
                         required_fraction=0.70, tolerance_px=10, min_shared_windows=6):
    """Return whether enough shared windows agree with the fitted lane center.

    Only windows containing both markings count. Select the nearest chunk to
    each marking model, but keep inconsistent observations in the denominator.
    This measures agreement with observed midpoints, not ground-truth accuracy.
    """
    if center_model is None:
        return False

    shared = matching = 0
    for white_window, yellow_window in zip(white_windows, yellow_windows):
        if not white_window["centers"] or not yellow_window["centers"]:
            continue
        white = min(white_window["centers"],
                    key=lambda p: abs(p["x"] - curve_x(white_model, p["y"])))
        yellow = min(yellow_window["centers"],
                     key=lambda p: abs(p["x"] - curve_x(yellow_model, p["y"])))
        observed_y = (white["y"] + yellow["y"]) / 2
        observed_x = (white["x"] + yellow["x"]) / 2
        error = abs(float(curve_x(center_model, observed_y)) - observed_x)

        # Boundary ordering must also be valid at this common y.
        yellow_x = float(curve_x(yellow_model, observed_y))
        white_x = float(curve_x(white_model, observed_y))
        ordered = yellow_x < white_x if side == "left" else white_x < yellow_x
        shared += 1
        matching += bool(error <= tolerance_px and ordered)

    return shared >= min_shared_windows and matching / shared >= required_fraction

def get_bird_eye_lane_centers(marking_models, white_windows, left_yellow_windows,
                             right_yellow_windows, image_width=640, y_ref=460,
                             required_fraction=0.70, tolerance_px=10, min_shared_windows=6):
    """Return accepted left/right bird's-eye X values; missing values are None.

    Keep full precision here. Rounding happens only after inverse projection.
    """
    centers = {}
    white_model = marking_models["white"]
    for side, yellow_windows in [("left", left_yellow_windows), ("right", right_yellow_windows)]:
        yellow_model = marking_models["yellow_" + side]
        center_model = lane_center_equation(yellow_model, white_model)
        accepted = validate_lane_center(
            center_model, yellow_model, white_model, white_windows, yellow_windows,
            side, required_fraction, tolerance_px, min_shared_windows)
        x = float(curve_x(center_model, y_ref)) if center_model is not None else None
        visible = x is not None and np.isfinite(x) and 0 <= x <= image_width - 1
        centers[side] = x if accepted and visible else None
    return centers

def get_lane_centers(bird_eye_centers, white_model, H, y_ref=460):
    """Return original-frame (left, right, white) points; unavailable points are -1.

    Points use the same reference row. Our fixed homography preserves horizontal
    rows, so the projected points share an original-image y. Finite offscreen
    coordinates are retained instead of being clamped to the image boundary.
    """
    H_inverse = np.linalg.inv(H)

    def project(x):
        if x is None or not np.isfinite(x):
            return -1
        point = np.array([[[float(x), float(y_ref)]]], dtype=np.float64)
        x_orig, y_orig = cv2.perspectiveTransform(point, H_inverse)[0, 0]
        if not np.isfinite([x_orig, y_orig]).all():
            return -1
        return int(round(x_orig)), int(round(y_orig))

    white_x = float(curve_x(white_model, y_ref)) if white_model is not None else None
    return project(bird_eye_centers["left"]), project(bird_eye_centers["right"]), project(white_x)

def identify_vehicle_lane(vehicle_center, white_point, left_center, right_center):
    """Return (lane, target) by comparing original-frame vehicle and divider Xs."""
    if vehicle_center is None or white_point == -1:
        return "unknown", -1
    if vehicle_center[0] < white_point[0]:
        return "left", left_center
    if vehicle_center[0] > white_point[0]:
        return "right", right_center
    return "unknown", -1

def draw_heading_direction(frame, heading):
    """Draw the detected lane tangent from the front axle, clipped above the bonnet."""
    height, width = frame.shape[:2]
    ground_points = np.array([
        [WHEELBASE, 0.0],
        [WHEELBASE + DEBUG_HEADING_LENGTH_M * np.cos(heading),
         DEBUG_HEADING_LENGTH_M * np.sin(heading)],
    ])
    pixels = ground_to_image(ground_points)
    if not np.isfinite(pixels).all():
        return
    pixels *= (width / IMAGE_WIDTH, height / IMAGE_HEIGHT)
    start, end = np.rint(pixels).astype(int)
    # The axle projects below the camera image. Clip its line to visible road;
    # this display crop does not change the controller's geometric reference.
    road_bottom = int(round(height * 0.8))
    visible, start, end = cv2.clipLine(
        (0, 0, width, road_bottom), tuple(start), tuple(end))
    if visible:
        cv2.arrowedLine(frame, start, end, (0, 255, 255), 2,
                        cv2.LINE_AA, tipLength=0.12)
