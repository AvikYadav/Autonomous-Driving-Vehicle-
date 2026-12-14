"""Local parametric lane geometry, in metres; no simulator or camera state."""

import cv2
import numpy as np


SPLINE_SEGMENT_M = 0.08  # Local support scale, measured along observed paint.
SPLINE_SMOOTHING = 0.01  # Dimensionless penalty on local third derivatives.


def _basis(knots, values, degree=3, derivative=0):
    """Cox-de Boor basis and analytic derivatives for a clamped B-spline."""
    values = np.atleast_1d(values).astype(float)
    if derivative:
        lower = _basis(knots, values, degree - 1, derivative - 1)
        result = np.zeros((len(values), len(knots) - degree - 1))
        for i in range(result.shape[1]):
            left = knots[i + degree] - knots[i]
            right = knots[i + degree + 1] - knots[i + 1]
            if left > 0:
                result[:, i] += degree / left * lower[:, i]
            if right > 0:
                result[:, i] -= degree / right * lower[:, i + 1]
        return result
    if degree == 0:
        # Evaluate the upper endpoint from its left-hand limit, including for
        # derivatives; repeated end knots otherwise leave every interval empty.
        values = np.minimum(values, np.nextafter(knots[-1], -np.inf))
        return ((values[:, None] >= knots[:-1])
                & (values[:, None] < knots[1:])).astype(float)
    lower = _basis(knots, values, degree - 1)
    result = np.zeros((len(values), len(knots) - degree - 1))
    for i in range(result.shape[1]):
        left = knots[i + degree] - knots[i]
        right = knots[i + degree + 1] - knots[i + 1]
        if left > 0:
            result[:, i] += (values - knots[i]) / left * lower[:, i]
        if right > 0:
            result[:, i] += (knots[i + degree + 1] - values) / right * lower[:, i + 1]
    return result


class MetricLaneCurve:
    """One smooth x(s), y(s) model through straight roads and inflections.

    s is cumulative observed chord length, not forward x. No polynomial spline
    is extrapolated outside its data: backward extension uses only the nearest
    position, tangent and curvature. Callers enforce distance/quality limits.
    """

    def __init__(self, knots, controls, origin):
        self.knots = knots
        self.controls = controls
        self.origin = origin
        self.length = float(knots[-1])
        self.lookup_s = np.linspace(0., self.length, 128)
        self.lookup = self.points(self.lookup_s)
        # Preserve useful nearby road if a far fitted/offset segment folds.
        folded = np.flatnonzero(np.diff(self.lookup[:, 0]) <= 1e-7)
        if len(folded):
            end = max(1, int(folded[0]))
            self.lookup_s, self.lookup = self.lookup_s[:end + 1], self.lookup[:end + 1]

    def points(self, parameter, derivative=0):
        values = _basis(self.knots, parameter, derivative=derivative) @ self.controls
        return values if derivative else values + self.origin

    def differential(self, parameter):
        first = self.points(parameter, 1)
        second = self.points(parameter, 2)
        speed = np.linalg.norm(first, axis=1)
        if np.any(speed <= 1e-8):
            return None
        heading = np.arctan2(first[:, 1], first[:, 0])
        curvature = (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / speed**3
        return heading, curvature

    def sample(self, count):
        return self.points(np.linspace(0., self.lookup_s[-1], count))

    def offset(self, distance):
        return OffsetLaneCurve(self, distance)

    def at_forward(self, forward):
        """Return lateral position, heading and curvature at a forward row."""
        query = np.atleast_1d(forward).astype(float)
        if (not np.isfinite(query).all() or len(self.lookup) < 4
                or np.any(np.diff(self.lookup[:, 0]) <= 0)):
            return None
        parameter = np.interp(query, self.lookup[:, 0], self.lookup_s)
        for _ in range(5):
            points = self.points(parameter)
            tangent = self.points(parameter, 1)[:, 0]
            if np.any(tangent <= 1e-6):
                return None
            parameter = np.clip(parameter - (points[:, 0] - query) / tangent,
                                0., self.lookup_s[-1])
        position = self.points(parameter)[:, 1]
        differential = self.differential(parameter)
        if differential is None:
            return None
        heading, curvature = differential
        for outside, endpoint in ((query < self.lookup[0, 0], 0),
                                  (query > self.lookup[-1, 0], -1)):
            if not np.any(outside):
                continue
            theta, kappa = float(heading[outside][0]), float(curvature[outside][0])
            if abs(theta) >= np.pi / 2 - .05:
                return None
            dx = query[outside] - self.lookup[endpoint, 0]
            if abs(kappa) < 1e-6:
                position[outside] = self.lookup[endpoint, 1] + np.tan(theta) * dx
            else:
                sine = np.sin(theta) + kappa * dx
                if np.any(np.abs(sine) >= 1 - 1e-6):
                    return None
                extended_heading = np.arcsin(sine)
                position[outside] = (self.lookup[endpoint, 1]
                                    + (np.cos(theta) - np.cos(extended_heading)) / kappa)
                heading[outside] = extended_heading
        if not np.isfinite([position, heading, curvature]).all():
            return None
        if np.ndim(forward) == 0:
            return float(position[0]), float(heading[0]), float(curvature[0])
        return position, heading, curvature


class OffsetLaneCurve(MetricLaneCurve):
    """Exact normal offset of a fitted boundary; no second curve fit."""

    def __init__(self, boundary, distance):
        self.boundary = boundary
        self.distance = float(distance)
        super().__init__(boundary.knots, boundary.controls, boundary.origin)

    def points(self, parameter, derivative=0):
        state = self.boundary.differential(parameter)
        if state is None:
            return np.full((len(np.atleast_1d(parameter)), 2), np.nan)
        heading, curvature = state
        if derivative == 1:
            # d(C + d*N)/ds = (1 - d*kappa) * dC/ds.
            return self.boundary.points(parameter, 1) * (1 - self.distance * curvature)[:, None]
        normal = np.column_stack((-np.sin(heading), np.cos(heading)))
        return self.boundary.points(parameter) + self.distance * normal

    def differential(self, parameter):
        state = self.boundary.differential(parameter)
        if state is None:
            return None
        heading, curvature = state
        stretch = 1 - self.distance * curvature
        if np.any(stretch <= 1e-6):
            return None
        return heading, curvature / stretch


def fit_lane_curve(points, robust=True, variances=None, endpoint_prior=False):
    """Fit original ordered paint; report residuals against those observations."""
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 4
            or not np.isfinite(points).all()):
        return None, {}
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if arc[-1] < .04 or np.any(np.diff(arc) <= 1e-7):
        return None, {}
    segments = min(max(1, int(np.ceil(arc[-1] / SPLINE_SEGMENT_M))), len(points) - 3)
    breaks = np.linspace(0., arc[-1], segments + 1)
    knots = np.r_[np.repeat(0., 4), breaks[1:-1], np.repeat(arc[-1], 4)]
    design = _basis(knots, arc)
    # Penalize physical derivatives, not differences of clamped control points:
    # repeated endpoint knots make those differences bias endpoint curvature.
    # This scale makes the penalty comparable across segment lengths.
    midpoints = (breaks[:-1] + breaks[1:]) / 2
    penalty = _basis(knots, midpoints, derivative=3) * (arc[-1] / segments)**3 / 6
    # Endpoint derivatives of an unconstrained spline are poorly conditioned.
    # Supply a soft osculating-arc boundary condition from ONLY the nearest
    # observed 6 cm (at least four paint points). This is one continuous
    # line/circle equation, not a straight/turn classifier or a global fit.
    near_count = max(4, int(np.searchsorted(arc, .06, side='right')))
    near = points[:near_count] - points[0]
    scale = float(np.linalg.norm(near[-1]))
    u, v = (near / scale).T
    local_design = np.column_stack((u*u + v*v, u, np.ones(len(near))))
    success, coefficients = cv2.solve(local_design, v[:, None], flags=cv2.DECOMP_SVD)
    endpoint_matrix = np.empty((0, design.shape[1]))
    endpoint_target = np.empty((0, 2))
    if success and endpoint_prior:
        a, b, c = coefficients.ravel()
        discriminant = 1 - 4*a*c
        normalizer = 1 + b*b - 4*a*c
        if discriminant > 1e-6 and normalizer > 1e-6:
            heading = np.arctan2(b, np.sqrt(discriminant))
            curvature = 2*a / (scale * np.sqrt(normalizer))
            tangent = np.array([np.cos(heading), np.sin(heading)])
            normal = np.array([-tangent[1], tangent[0]])
            length = float(arc[near_count - 1])
            endpoint_matrix = np.vstack((_basis(knots, [0.], derivative=1) * length,
                                         _basis(knots, [0.], derivative=2) * length**2))
            endpoint_target = np.vstack((tangent * length, curvature * normal * length**2))
    if variances is None:
        base_weights = np.ones(len(points))
    else:
        variances = np.asarray(variances, dtype=float)
        if (variances.shape != (len(points),) or not np.isfinite(variances).all()
                or np.any(variances <= 0)):
            return None, {}
        base_weights = np.clip(.0015**2 / variances, .01, 36.)
    weights = base_weights.copy()
    local = points - points[0]
    for _ in range(3 if robust else 1):
        root = np.sqrt(weights)
        matrix = np.vstack((design * root[:, None], np.sqrt(SPLINE_SMOOTHING) * penalty,
                            endpoint_matrix))
        target = np.vstack((local * root[:, None], np.zeros((len(penalty), 2)), endpoint_target))
        success, controls = cv2.solve(matrix, target, flags=cv2.DECOMP_SVD)
        if not success or not np.isfinite(controls).all():
            return None, {}
        residual = np.linalg.norm(design @ controls - local, axis=1)
        noise = max(.0005, 1.4826 * float(np.median(residual)))
        weights = base_weights * np.minimum(1., 1.5 * noise / np.maximum(residual, 1e-9))
    curve = MetricLaneCurve(knots, controls, points[0].copy())
    quality = dict(observations=len(points), arc_m=float(arc[-1]),
                   span_m=float(np.linalg.norm(points[-1] - points[0])),
                   rmse_m=float(np.sqrt(np.mean(residual**2))),
                   max_residual_m=float(np.max(residual)),
                   trimmed_far_observations=0, fit_model='parametric_cubic_spline')
    return curve, quality
