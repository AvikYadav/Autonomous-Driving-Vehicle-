"""Shared lane geometry with command-based motion and explicit prediction age."""

import numpy as np

if __package__:
    from .lane_geometry import MetricLaneCurve, fit_lane_curve
else:
    from lane_geometry import MetricLaneCurve, fit_lane_curve


HISTORY_MAX_AGE_S = 4.0  # Covers the camera-to-axle travel delay at reduced speed.
MAX_POSITION_STD_M = .015  # Discard geometry once its motion uncertainty grows too large.
PREDICTION_HOLD_S = .15  # Maximum camera outage accepted as usable predicted geometry.
OBSERVATION_STOP_S = .40  # Motor scale reaches zero at this live-observation age.
NODE_SPACING_M = .008  # Merge nearby measurements; fitted samples are not new evidence.


def _near_distances(points, path):
    """Distance to line segments, not distance to a different forward/image row."""
    segments = np.diff(path, axis=0)
    norm = np.sum(segments**2, axis=1)
    differences = points[:, None, :] - path[None, :-1, :]
    progress = np.clip(np.sum(differences * segments[None], axis=2)
                       / np.maximum(norm, 1e-12), 0., 1.)
    projected = path[None, :-1, :] + progress[:, :, None] * segments[None]
    distances = np.linalg.norm(points[:, None, :] - projected, axis=2)
    indices = np.argmin(distances, axis=1)
    return distances[np.arange(len(points)), indices], indices


class SharedCentreline:
    """Fuse paint and propagated geometry into one uncertainty-weighted curve.

    Nodes keep their original observation times. A spline fit never refreshes
    those times, and missing paint never becomes a fresh camera detection.
    Covariances are a diagonal approximation, with a floor for correlations.
    """

    def __init__(self, wheelbase, wheel_radius):
        self.wheelbase, self.wheel_radius = wheelbase, wheel_radius
        self.nodes = np.empty((0, 2))
        self.variances = np.empty(0)
        self.observed_at = np.empty(0)
        self.curve = None
        self.previous_time = None
        self.last_live_time = None
        self.recovery_reference = None
        self.recovery_count = 0
        self.recovery_time = None

    def _clear_geometry(self):
        self.nodes = np.empty((0, 2))
        self.variances = self.observed_at = np.empty(0)
        self.curve = None

    def shift_lateral(self, distance):
        """Select a parallel lane without turning old observations into new paint.

        Validate the complete replacement before changing any retained state.
        Normal offsets follow bends; an image-x shift or fixed lateral-y shift
        would change the lane width on a corner.
        """
        if self.curve is None or len(self.nodes) < 4 or not np.isfinite(distance):
            return False
        state = self.curve.at_forward(self.nodes[:, 0])
        if state is None:
            return False
        _, heading, curvature = state
        if np.any(1 - distance * curvature <= .15):
            return False
        normals = np.column_stack((-np.sin(heading), np.cos(heading)))
        shifted = self.nodes + distance * normals
        if not np.isfinite(shifted).all() or np.any(np.diff(shifted[:, 0]) <= 1e-6):
            return False
        curve, _ = fit_lane_curve(shifted, variances=self.variances)
        if (curve is None or curve.lookup[-1, 0] < self.wheelbase
                or curve.lookup[0, 0] - self.wheelbase > .12
                or curve.at_forward(self.wheelbase) is None):
            return False
        self.nodes, self.curve = shifted, curve
        self.recovery_reference = None
        self.recovery_count = 0
        self.recovery_time = None
        return True

    def _advance(self, now, wheel_rate, steering):
        dt = 0. if self.previous_time is None else now - self.previous_time
        reset = self.previous_time is None or dt <= 0 or dt > .5
        motion_known = (wheel_rate is not None and steering is not None
                        and np.isfinite([wheel_rate, steering]).all())
        if reset or (dt > 0 and not motion_known):
            self._clear_geometry()
            if reset:
                self.last_live_time = None
                self.recovery_reference = None
                self.recovery_count = 0
                self.recovery_time = None
        elif len(self.nodes):
            speed = float(wheel_rate) * self.wheel_radius
            rear_speed = speed * np.cos(steering)
            yaw = speed * np.sin(steering) / self.wheelbase * dt
            sine, cosine = np.sin(yaw), np.cos(yaw)
            if abs(yaw) < 1e-8:
                translation = np.array([rear_speed * dt, 0.])
            else:
                radius = rear_speed * dt / yaw
                translation = np.array([radius * sine, radius * (1 - cosine)])
            # Lane coordinates originate at the rear axle, unlike sign ranges.
            rotation = np.array([[cosine, sine], [-sine, cosine]])
            lever = np.linalg.norm(self.nodes, axis=1)
            self.nodes = (self.nodes - translation) @ rotation.T
            drift = .02 * abs(speed * dt) + .0005 * dt + .08 * abs(yaw) * lever
            self.variances = (np.sqrt(self.variances) + drift)**2
            keep = ((self.nodes[:, 0] > .015) & (self.nodes[:, 0] < 1.2)
                    & (now - self.observed_at <= HISTORY_MAX_AGE_S)
                    & (self.variances <= MAX_POSITION_STD_M**2))
            self.nodes, self.variances, self.observed_at = (
                self.nodes[keep], self.variances[keep], self.observed_at[keep])
            if len(self.nodes) < 4:
                self._clear_geometry()
        self.previous_time = now
        return reset

    def _prediction(self):
        if len(self.nodes) < 4:
            return None
        # A distant turn can cease to be forward facing after an ego rotation.
        # Keep the original path order and trim there; never sort a folded path.
        folds = np.flatnonzero(np.diff(self.nodes[:, 0]) <= 1e-6)
        if len(folds):
            end = int(folds[0]) + 1
            self.nodes = self.nodes[:end]
            self.variances, self.observed_at = self.variances[:end], self.observed_at[:end]
        if len(self.nodes) < 4:
            self._clear_geometry()
            return None
        self.curve, _ = fit_lane_curve(self.nodes, variances=self.variances)
        return None if self.curve is None else self.curve.sample(96)

    def _parallel_points(self, points, offset, quality, prediction):
        """Use a fresh shared-lane normal only where real paint verifies width.

        Endpoint curvature can make an independent boundary offset singular.
        The tracked centreline supplies orientation; original paint still
        supplies every position observation. No missing stripe is fabricated.
        """
        if (prediction is None or self.curve is None or self.last_live_time is None
                or self.previous_time - self.last_live_time > PREDICTION_HOLD_S + 1e-9):
            return None
        parameter = np.linspace(0., self.curve.lookup_s[-1], len(prediction))
        state = self.curve.differential(parameter)
        if state is None:
            return None
        heading = state[0]
        normals = np.column_stack((-np.sin(heading), np.cos(heading)))
        expected_paint = prediction - offset * normals
        distances, indices = _near_distances(points, expected_paint)
        local_variance = np.interp(prediction[indices, 0], self.nodes[:, 0], self.variances)
        paint_variance = (.0015**2 + quality['rmse_m']**2
                          + (.003 * points[:, 0]**2)**2)
        gate = .008 + 3 * np.sqrt(paint_variance + local_variance)
        overlap = ((points[:, 0] >= np.min(expected_paint[:, 0]))
                   & (points[:, 0] <= np.max(expected_paint[:, 0])))
        credible = distances <= gate
        # Keep the usual majority association requirement; a few accidental
        # crossings of an otherwise wrong boundary cannot refresh the track.
        if np.count_nonzero(overlap) >= 3 and np.mean(credible[overlap]) < .5:
            return None
        supported = overlap & credible
        if np.count_nonzero(supported) < 4:
            return None
        normal = normals[indices[supported]] + normals[indices[supported] + 1]
        lengths = np.linalg.norm(normal, axis=1)
        if np.any(lengths <= 1e-9):
            return None
        normal /= lengths[:, None]
        paint = points[supported]
        return paint + offset * normal, paint

    def _measurement(self, boundary, prediction):
        points = np.asarray(boundary['path'], dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 4
                or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)):
            return None
        quality = boundary.get('quality', {})
        curve = quality.get('_metric_curve')
        if not isinstance(curve, MetricLaneCurve):
            curve, quality = fit_lane_curve(points, endpoint_prior=True)
        if curve is None:
            return None
        strict = boundary['source'] == 'yellow'
        if (quality['observations'] < (6 if strict else 4)
                or quality['span_m'] < (.10 if strict else .04)
                or quality['rmse_m'] > (.003 if strict else .008)
                or quality['max_residual_m'] > (.008 if strict else .025)):
            return None
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        differential = curve.differential(arc)
        if differential is None:
            return None
        heading = differential[0]
        normal = np.column_stack((-np.sin(heading), np.cos(heading)))
        centre = points + boundary['offset'] * normal
        normal_source = 'paint_spline'
        folds = np.flatnonzero(np.diff(centre[:, 0]) <= 1e-6)
        near_fold = len(folds) and folds[0] < 3
        # For a normal offset d, ds_offset/ds = 1 - d*kappa. A near-zero
        # factor is a cusp, even if sparse sampled points happen to stay ordered.
        near_cusp = np.any(1 - boundary['offset'] * differential[1][:3] <= .15)
        if near_fold or near_cusp:
            repaired = self._parallel_points(points, boundary['offset'], quality, prediction)
            if repaired is not None:
                centre, points = repaired
                normal_source = 'tracked_parallel_prior'
            elif near_cusp:
                return None
        # A tight far offset may fold; it does not erase the near observations.
        folds = np.flatnonzero(np.diff(centre[:, 0]) <= 1e-6)
        if len(folds):
            centre, points = centre[:int(folds[0]) + 1], points[:int(folds[0]) + 1]
        if len(centre) < 4:
            return None
        variance = (.0015**2 + quality['rmse_m']**2
                    + (.003 * points[:, 0]**2)**2)
        if normal_source == 'tracked_parallel_prior':
            # Prior orientation is correlated with the existing track. Carry
            # extra angular uncertainty instead of counting it as fresh truth.
            variance += (.025 * abs(boundary['offset']))**2
        score = 0.
        if prediction is not None and len(prediction) >= 4:
            overlap = ((centre[:, 0] >= prediction[0, 0])
                       & (centre[:, 0] <= prediction[-1, 0]))
            distance, indices = _near_distances(centre, prediction)
            predicted_variance = np.interp(centre[:, 0], self.nodes[:, 0], self.variances)
            gate = .008 + 3 * np.sqrt(variance + predicted_variance)
            credible = distance <= gate
            if np.count_nonzero(overlap) >= 3 and np.mean(credible[overlap]) < .5:
                return None
            score = float(np.median(distance[overlap])) if np.any(overlap) else .02
            keep = credible | ~overlap
            centre, variance = centre[keep], variance[keep]
        if len(centre) < 4:
            return None
        # Diagnostics are independent boundary estimates, never selection gates
        # on an extrapolated axle tangent. The shared curve controls the car.
        offset_curve = curve.offset(boundary['offset'])
        values = offset_curve.at_forward(self.wheelbase)
        diagnostic = dict(lateral_error_m=None if values is None else values[0],
                          heading_error_rad=None if values is None else values[1],
                          extrapolation_m=max(0., centre[0, 0] - self.wheelbase),
                          fit_rmse_m=quality['rmse_m'], fit_model=quality['fit_model'],
                          normal_source=normal_source)
        return dict(source=boundary['source'], points=centre, variances=variance,
                    score=score, diagnostic=diagnostic)

    def _fuse(self, measurements, now):
        points = [self.nodes] + [item['points'] for item in measurements]
        variances = [self.variances] + [item['variances'] for item in measurements]
        times = [self.observed_at] + [np.full(len(item['points']), now) for item in measurements]
        points, variances, times = np.vstack(points), np.concatenate(variances), np.concatenate(times)
        order = np.argsort(points[:, 0])
        points, variances, times = points[order], variances[order], times[order]
        bins = np.floor(points[:, 0] / NODE_SPACING_M).astype(int)
        nodes, covariance, seen = [], [], []
        for key in np.unique(bins):
            take = bins == key
            weights = 1 / variances[take]
            nodes.append(np.average(points[take], axis=0, weights=weights))
            covariance.append(max(.00075**2, 1 / np.sum(weights)))
            seen.append(float(np.max(times[take])))
        self.nodes, self.variances, self.observed_at = (
            np.asarray(nodes), np.asarray(covariance), np.asarray(seen))
        self.curve, _ = fit_lane_curve(self.nodes, variances=self.variances)

    def _reacquire(self, boundaries, now):
        """Consistent paired paint may replace an expired, biased prediction."""
        candidates = [self._measurement(boundary, None) for boundary in boundaries]
        dividers = [item for item in candidates if item is not None and item['source'] == 'divider']
        yellow = [item for item in candidates if item is not None and item['source'] == 'yellow']
        paired = []
        if dividers and yellow:
            divider = dividers[0]
            for edge in yellow:
                first = max(divider['points'][0, 0], edge['points'][0, 0])
                last = min(divider['points'][-1, 0], edge['points'][-1, 0])
                if last - first < .08:
                    continue
                forward = np.linspace(first, last, 8)
                left_divider = np.interp(forward, divider['points'][:, 0], divider['points'][:, 1])
                left_yellow = np.interp(forward, edge['points'][:, 0], edge['points'][:, 1])
                disagreement = float(np.max(np.abs(left_divider - left_yellow)))
                if disagreement <= .012:
                    reference = np.column_stack((forward, (left_divider + left_yellow) / 2))
                    paired.append((disagreement, edge, reference))
        if not paired:
            self.recovery_reference = None
            self.recovery_count = 0
            self.recovery_time = None
            return []
        _, edge, reference = min(paired, key=lambda item: item[0])
        previous = self.recovery_reference
        consecutive = (previous is not None and self.recovery_time is not None
                       and 0 < now - self.recovery_time <= .25
                       and np.max(np.abs(reference[:, 1] - np.interp(
                           reference[:, 0], previous[:, 0], previous[:, 1]))) <= .012)
        self.recovery_count = self.recovery_count + 1 if consecutive else 1
        self.recovery_reference, self.recovery_time = reference, now
        if self.recovery_count < 3:
            return []
        self._clear_geometry()
        return [dividers[0], edge]

    def update(self, boundaries, now, previous_wheel_rate=None, steering_rad=None):
        if not np.isfinite(now):
            return dict(valid=False, selection_reason='invalid_time', lane_prediction_only=False)
        reset = self._advance(now, previous_wheel_rate, steering_rad)
        prediction = self._prediction()
        measurements = []
        for boundary in boundaries:
            item = self._measurement(boundary, prediction)
            if item is not None:
                measurements.append(item)
        # Different yellow traces are competing identities, not independent
        # observations. Only the closest credible trace contributes evidence.
        yellow = [item for item in measurements if item['source'] == 'yellow']
        measurements = [item for item in measurements if item['source'] != 'yellow']
        if yellow:
            measurements.append(min(yellow, key=lambda item: item['score']))
        reacquired = False
        old_age = np.inf if self.last_live_time is None else now - self.last_live_time
        if not measurements and prediction is not None and old_age > PREDICTION_HOLD_S:
            measurements = self._reacquire(boundaries, now)
            reacquired = bool(measurements)
            reset = reset or reacquired
        diagnostics = {item['source']: item['diagnostic'] for item in measurements}
        if measurements:
            self.recovery_reference = None
            self.recovery_count = 0
            self.recovery_time = None
            self._fuse(measurements, now)
            self.last_live_time = now
        age = np.inf if self.last_live_time is None else max(0., now - self.last_live_time)
        result = dict(valid=False, lane_candidates=diagnostics, measurement_reset=reset,
                      parallel_constraint_used=any(item['diagnostic']['normal_source'] == 'tracked_parallel_prior'
                                                   for item in measurements),
                      lane_prediction_only=not bool(measurements), lane_observation_age_s=age,
                      lane_fit_model='shared_parametric_spline',
                      selection_reason='no_supported_paint' if not measurements else 'shared_boundary_update')
        if age > PREDICTION_HOLD_S + 1e-9 or self.curve is None:
            result['selection_reason'] = ('geometry_reacquisition_pending' if self.recovery_count
                                          else 'prediction_expired' if self.curve is not None
                                          else 'no_supported_paint')
            return result
        path = self.curve.sample(64)
        folds = np.flatnonzero(np.diff(path[:, 0]) <= 1e-6)
        if len(folds):
            path = path[:int(folds[0]) + 1]
        if len(path) < 4 or path[-1, 0] < self.wheelbase:
            result['selection_reason'] = 'no_forward_axle_support'
            return result
        gap = max(0., path[0, 0] - self.wheelbase)
        if gap > .12:
            result['selection_reason'] = 'startup_support_too_far'
            return result
        values = self.curve.at_forward(self.wheelbase)
        if values is None:
            result['selection_reason'] = 'invalid_axle_geometry'
            return result
        variance = float(np.interp(self.wheelbase, self.nodes[:, 0], self.variances)) + (.05 * gap)**2
        if variance > MAX_POSITION_STD_M**2:
            result['selection_reason'] = 'geometry_uncertain'
            return result
        geometry_age = now - float(np.interp(self.wheelbase, self.nodes[:, 0], self.observed_at))
        reference = 'startup_extrapolation' if gap > 1e-6 else 'motion_history' if geometry_age > .025 else 'live_paint'
        result.update(valid=True, lateral_error_m=values[0], heading_error_rad=values[1],
                      curvature_m_inv=values[2], lane_path_m=path,
                      measurement_source='tracked centreline', axle_reference=reference,
                      geometry_age_s=max(0., geometry_age), position_std_m=float(np.sqrt(variance)),
                      perception_speed_scale=(.65 if gap > 1e-6 else 1.)
                      * max(0., 1 - age / OBSERVATION_STOP_S))
        if not measurements:
            result['selection_reason'] = 'motion_prediction'
        elif reacquired:
            result['selection_reason'] = 'confirmed_geometry_reacquisition'
        return result
