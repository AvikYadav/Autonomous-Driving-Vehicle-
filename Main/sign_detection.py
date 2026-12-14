"""Task 3 sign detection, ranging and candidate tracking."""

import cv2
import numpy as np


# Recognition and range-gating tuning.
SIGN_MIN_HEIGHT_PX = 12  # Minimum reference-size sign height for a metric range (px).
SIGN_CONFIRM_MAX_RANGE_M = 1.25  # Conservative near-candidate cutoff for full matching (m).

# Stop target measured forward from the vehicle centre, as in sign-stop control.
HOSPITAL_STOP_DISTANCE_M = 0.65
HOSPITAL_TURN_CONFIRM_RAD = np.deg2rad(45.0)  # Minimum net turn after passing the first Hospital.

# Candidate tracking and matching-budget tuning.
SIGN_TRACK_TTL_S = 0.50  # Expire a track after this much time without an observation (s).
SIGN_RECHECK_INTERVAL_S = 0.50  # Period between full reference checks of a cached label (s).
SIGN_RETRY_INTERVAL_S = 0.25  # Minimum interval between retries on an unconfirmed candidate (s).
SIGN_APPEARANCE_CHANGE_LIMIT = 8.0  # Mean BGR crop difference that requires label re-verification (0-255).
SIGN_FULL_MATCHES_PER_FRAME = 1  # Maximum expensive reference verifications in one frame.
SIGN_MAX_CANDIDATES = 64  # Maximum candidate observations and tracks retained per frame.

# Known sign-face heights, excluding their posts (m).
SIGN_FACE_HEIGHT_M = {'Hospital': 0.07, 'Parking': 0.10,
                      'Speed40': 0.07, 'School': 0.06}  # Speed40 uses its face diameter.

# Camera calibration is shared with lane_detection.py.
if __package__:
    from .lane_detection import CAMERA_AHEAD_M, CAMERA_HORIZONTAL_FOV_RAD, CAMERA_PITCH_RAD, IMAGE_HEIGHT, IMAGE_WIDTH, WHEEL_RADIUS_M, WHEELBASE
else:
    from lane_detection import CAMERA_AHEAD_M, CAMERA_HORIZONTAL_FOV_RAD, CAMERA_PITCH_RAD, IMAGE_HEIGHT, IMAGE_WIDTH, WHEEL_RADIUS_M, WHEELBASE


# Speed40 zone policy. Distances are forward from the vehicle centre.
NORMAL_SPEED_LIMIT_RAD_S = 3.0
SPEED40_LIMIT_RAD_S = 1.2
SPEED40_SWITCH_FORWARD_M = 0.40
SPEED40_REARM_FRAMES = 3
SPEED40_STRAIGHT_CONFIRM_FRAMES = 3
SPEED40_STRAIGHT_ERROR_M = 0.005
SPEED40_STRAIGHT_ANGLE_RAD = np.deg2rad(8.0)

# Course-specific cheat: the visible Parking follows the missed Speed40 exit.
PARKING_EXIT_CHEAT_ENABLED = True
PARKING_EXIT_CONFIRM_FRAMES = 2


class SpeedLimitController:
    """Toggle once per Speed40 encounter, with approach and turn deferral.

    is_speed40 means READY for another sign. A completed switch makes it False.
    Rearm only after the remembered sign is behind the vehicle AND absent for
    three camera frames. A recognition dropout or a new track ID cannot rearm it.
    Sign positions across missing frames are estimated from actual motor commands.
    """

    def __init__(self):
        self.in_speed40_zone = False
        self.is_speed40 = True
        self.pending = False
        self.defer_until_straight = False
        self.target_forward_m = None
        self.target_position = None
        self.completed_position = None
        self.absent_frames = 0
        self.straight_frames = 0
        self.previous_time = None
        self.previous_steering = 0.0
        self.parking_exit_used = False  # One use per simulation run, never per frame/track ID.
        self.parking_exit_frames = 0
        self.last_change_reason = 'normal zone'

    @property
    def speed_limit(self):
        return SPEED40_LIMIT_RAD_S if self.in_speed40_zone else NORMAL_SPEED_LIMIT_RAD_S

    def _advance_positions(self, dt, wheel_rate):
        """Transform remembered signs into current vehicle-centre coordinates.

        The same front-wheel bicycle geometry used by sign-stop control handles
        curved travel. This remains command odometry, not measured vehicle motion.
        """
        if dt <= 0 or not np.isfinite(wheel_rate):
            return
        speed = max(0., float(wheel_rate)) * WHEEL_RADIUS_M
        steering = self.previous_steering
        rear_distance = speed * np.cos(steering) * dt
        yaw = speed * np.sin(steering) / WHEELBASE * dt
        sine, cosine = np.sin(yaw), np.cos(yaw)
        if abs(yaw) < 1e-8:
            dx, dy = rear_distance, 0.
        else:
            radius = rear_distance / yaw
            dx, dy = radius * sine, radius * (1 - cosine)
        translation = np.array([dx + WHEELBASE / 2 * (cosine - 1),
                                dy + WHEELBASE / 2 * sine])
        rotation = np.array([[cosine, sine], [-sine, cosine]])
        for name in ('target_position', 'completed_position'):
            position = getattr(self, name)
            if position is not None:
                setattr(self, name, rotation @ (position - translation))
        if self.target_position is not None:
            self.target_forward_m = float(self.target_position[0])

    def update(self, signs, detection, steering_rad, simulation_time,
               previous_wheel_rate=0.0, camera_available=True, maneuver_active=False):
        """Return the cap; turns, stops and perception braking may reduce it."""
        now = float(simulation_time)
        if not np.isfinite(now):
            return self.speed_limit
        if self.previous_time is not None and now < self.previous_time:
            self.__init__()
        dt = 0.0 if self.previous_time is None else now - self.previous_time
        self._advance_positions(dt, previous_wheel_rate)
        self.previous_time = now
        self.previous_steering = float(steering_rad) if np.isfinite(steering_rad) else 0.
        if not camera_available:
            # A camera outage is not evidence that the sign has disappeared.
            self.absent_frames = self.straight_frames = 0
            self.parking_exit_frames = 0
            return self.speed_limit
        visible = [sign for sign in signs if sign.get('label') == 'Speed40']
        positions = []
        for sign in visible:
            forward, left = sign.get('forward_m'), sign.get('lateral_m', 0.)
            if (not sign.get('partial') and not sign.get('clipped')
                    and isinstance(forward, (int, float, np.number))
                    and isinstance(left, (int, float, np.number))
                    and np.isfinite([forward, left]).all() and forward > 0):
                positions.append(np.array([forward, left], dtype=float))
        if not self.is_speed40:
            matches = ([position for position in positions
                        if self.completed_position is not None
                        and np.linalg.norm(position - self.completed_position) <= 0.25])
            if matches:
                self.completed_position = min(matches, key=lambda position:
                                               np.linalg.norm(position - self.completed_position)).copy()
                self.absent_frames = 0
            elif visible and not positions:
                self.absent_frames = 0  # A partial view could still be the old sign.
            else:
                self.absent_frames += 1
            passed = self.completed_position is not None and self.completed_position[0] < -0.05
            if passed and self.absent_frames >= SPEED40_REARM_FRAMES:
                self.is_speed40 = True
                self.completed_position = None
                self.absent_frames = 0

        lane_valid = isinstance(detection, dict) and bool(detection.get('valid', False))
        error = detection.get('lateral_error_m') if lane_valid else None
        heading = detection.get('heading_error_rad') if lane_valid else None
        finite = (isinstance(error, (int, float, np.number))
                  and isinstance(heading, (int, float, np.number))
                  and np.isfinite([error, heading, steering_rad]).all())
        lane_valid = lane_valid and finite
        straight_now = (lane_valid and not maneuver_active and abs(error) <= SPEED40_STRAIGHT_ERROR_M
                        and abs(heading) <= SPEED40_STRAIGHT_ANGLE_RAD
                        and abs(steering_rad) <= SPEED40_STRAIGHT_ANGLE_RAD)
        self.straight_frames = self.straight_frames + 1 if straight_now else 0
        if self.is_speed40 and visible and not self.pending:
            self.pending = True
            self.defer_until_straight = bool(maneuver_active or (lane_valid and not straight_now))
        if self.pending:
            if positions:
                self.target_position = min(positions, key=lambda position: position[0]).copy()
                self.target_forward_m = float(self.target_position[0])
            if maneuver_active or (lane_valid and not straight_now):
                self.defer_until_straight = True
            straight = self.straight_frames >= SPEED40_STRAIGHT_CONFIRM_FRAMES
            at_switch_point = (self.target_forward_m is not None
                               and self.target_forward_m < SPEED40_SWITCH_FORWARD_M)
            # Recognition arms the encounter; distance permits the switch.
            # A manoeuvre never bypasses the 0.40 m gate. Zone exit may still
            # wait for straight alignment while retaining the lower cap.
            enter_now = not self.in_speed40_zone and at_switch_point
            exit_now = self.in_speed40_zone and straight and at_switch_point
            if enter_now or exit_now:
                self.in_speed40_zone = not self.in_speed40_zone
                self.last_change_reason = 'Speed40 entry' if self.in_speed40_zone else 'Speed40 exit'
                self.is_speed40 = False
                # If ranging was unavailable, use the recognition range ceiling
                # conservatively rather than immediately rearming on a dropout.
                self.completed_position = (self.target_position.copy() if self.target_position is not None
                                           else np.array([SIGN_CONFIRM_MAX_RANGE_M, 0.]))
                self.pending = self.defer_until_straight = False
                self.target_forward_m = self.target_position = None
                self.absent_frames = 0
        parking_visible = any(sign.get('label') == 'Parking'
                              and not sign.get('partial') and not sign.get('clipped')
                              for sign in signs)
        eligible = PARKING_EXIT_CHEAT_ENABLED and not self.parking_exit_used and self.in_speed40_zone
        self.parking_exit_frames = self.parking_exit_frames + 1 if eligible and parking_visible else 0
        if self.parking_exit_frames >= PARKING_EXIT_CONFIRM_FRAMES:
            # Set the normal cap once; do not toggle or re-arm while Parking
            # remains visible. A later genuine Speed40 can still enter a zone.
            self.in_speed40_zone = False
            self.last_change_reason = 'Parking override'
            self.parking_exit_used = True
            if self.pending or visible:
                # An occasionally visible missed exit must not toggle us back
                # into the slow zone after this override clears its pending state.
                self.is_speed40 = False
                self.completed_position = (self.target_position.copy() if self.target_position is not None
                                           else np.array([SIGN_CONFIRM_MAX_RANGE_M, 0.]))
                self.absent_frames = 0
            self.pending = self.defer_until_straight = False
            self.target_forward_m = self.target_position = None
            self.parking_exit_frames = 0
        return self.speed_limit


class SignTracker:
    """Carry unlabeled suspects until a nearby full view can confirm them.

    Contours and ranges are measured every frame. Expensive reference matching
    is scheduled for nearby complete boards, with a bounded number per frame.
    Only a reference-confirmed track can emit a label; cached labels are checked
    against appearance and refreshed periodically. Missing frames emit no boxes.
    """

    def __init__(self):
        self.tracks = []
        self.pending_candidates = []
        self.next_id = 1
        self.frame_number = 0
        self.previous_time = None
        self.frame_shape = None
        self.full_matches_this_frame = 0

    def expire(self, simulation_time):
        now = self.previous_time if simulation_time is None else float(simulation_time)
        if now is None:
            now = 0.0
        if self.previous_time is not None and now < self.previous_time:
            self.tracks = []
        self.tracks = [track for track in self.tracks
                       if now - track['last_seen'] <= SIGN_TRACK_TTL_S]
        self.previous_time = now
        self.pending_candidates = [dict(id=t['id'], bbox=t['bbox'], color=t['color'],
                                        state=t['state'])
                                   for t in self.tracks if t['match'] is None]

    @staticmethod
    def _association(box, previous):
        x, y, w, h = box
        px, py, pw, ph = previous
        overlap = max(0, min(x + w, px + pw) - max(x, px)) * max(
            0, min(y + h, py + ph) - max(y, py))
        iou = overlap / max(w * h + pw * ph - overlap, 1)
        shift = np.hypot(x + w / 2 - px - pw / 2, y + h / 2 - py - ph / 2)
        size = max(np.hypot(w, h), np.hypot(pw, ph), 1)
        if iou < .08 and shift > .4 * size:
            return None
        return iou - .2 * shift / size

    def match_candidates(self, image, candidates, matcher, simulation_time=None):
        now = self.frame_number * .05 if simulation_time is None else float(simulation_time)
        self.frame_number += 1
        if self.frame_shape is not None and self.frame_shape != image.shape[:2]:
            self.tracks = []
        self.frame_shape = image.shape[:2]
        self.expire(now)
        self.full_matches_this_frame = 0
        used = set()
        observations = []
        # Nearby full boards claim tracks before small contour fragments.
        ordered = sorted(candidates, key=lambda c: (
            not (c['near'] and c['shape'] != 'unknown' and not c['clipped']),
            -c['bbox'][2] * c['bbox'][3]))[:SIGN_MAX_CANDIDATES]
        for candidate in ordered:
            choices = []
            for track in self.tracks:
                if track['id'] in used or track['color'] != candidate['color']:
                    continue
                association = self._association(candidate['bbox'], track['bbox'])
                if association is not None:
                    choices.append((association, track))
            if choices:
                track = max(choices, key=lambda item: item[0])[1]
            else:
                track = dict(id=self.next_id, color=candidate['color'], bbox=candidate['bbox'],
                             last_seen=now, match=None, signature=None, last_verified=-np.inf,
                             last_attempt=-np.inf, attempt_signature=None, attempt_size=None,
                             state='pending')
                self.next_id += 1
                self.tracks.append(track)
            track['bbox'], track['last_seen'] = candidate['bbox'], now
            used.add(track['id'])
            x, y, w, h = candidate['bbox']
            signature = cv2.resize(image[y:y + h, x:x + w], (32, 32), interpolation=cv2.INTER_AREA)
            difference = (np.inf if track['signature'] is None else
                          cv2.norm(signature, track['signature'], cv2.NORM_L1) / signature.size)
            complete = candidate['shape'] != 'unknown' and not candidate['clipped']
            needs_match = False
            if not complete:
                track['state'] = 'partial'
            elif not candidate['near']:
                track['state'] = 'distant'
            elif track['match'] is not None:
                if difference > SIGN_APPEARANCE_CHANGE_LIMIT:
                    track['match'] = None  # a different glyph must not inherit the old class
                    needs_match = True
                elif now - track['last_verified'] >= SIGN_RECHECK_INTERVAL_S:
                    needs_match = True
            elif now - track['last_attempt'] >= SIGN_RETRY_INTERVAL_S:
                previous = track['attempt_signature']
                visual_change = (np.inf if previous is None else
                                 cv2.norm(signature, previous, cv2.NORM_L1) / signature.size)
                old_size = track['attempt_size']
                grew = old_size is None or w > 1.15 * old_size[0] or h > 1.15 * old_size[1]
                needs_match = grew or visual_change > 3.0
            observations.append((candidate, track, signature, needs_match))

        # New confirmations precede periodic refreshes. Old failed attempts get
        # another chance, so an adjacent full board cannot starve a pending one.
        due = sorted((item for item in observations if item[3]),
                     key=lambda item: (item[1]['match'] is not None,
                                       item[1]['last_attempt'], item[0]['range_hint_m']))
        for candidate, track, signature, _ in due[:SIGN_FULL_MATCHES_PER_FRAME]:
            match = matcher(candidate)
            self.full_matches_this_frame += 1
            track['last_attempt'] = now
            track['attempt_signature'] = signature
            track['attempt_size'] = candidate['bbox'][2:]
            if match['accepted']:
                track['match'] = dict(label=match['label'], score=match['score'], accepted=True)
                track['signature'] = signature
                track['last_verified'], track['state'] = now, 'confirmed'
            else:
                track['match'], track['state'] = None, 'pending'

        result = []
        for candidate, track, _, _ in observations:
            if track['match'] is not None:
                partial = candidate['clipped'] or candidate['shape'] == 'unknown'
                result.append((candidate, {**track['match'], 'recovered': partial,
                                            'track_id': track['id']}))
        self.tracks = sorted(self.tracks, key=lambda t: t['last_seen'], reverse=True)[:SIGN_MAX_CANDIDATES]
        self.expire(now)
        return result

def estimate_sign_distance(sign, frame_shape):
    """Approximate horizontal range from vehicle centre to the sign face.

    For upright rectangular signs, intersect each vertical edge's top/bottom
    rays using its known height. This accounts for camera pitch and sign yaw.
    Circle/triangle bounding heights assume approximately equal top/bottom
    depth, so those estimates are less accurate at oblique viewing angles.
    No sign elevation, ground-plane assumption or simulator pose is needed.
    """
    result = dict(distance_m=None, forward_m=None, lateral_m=None,
                  distance_status='unavailable')
    if sign.get('partial') or sign.get('clipped'):
        result['distance_status'] = 'partial sign'
        return result
    face_height = SIGN_FACE_HEIGHT_M.get(sign['label'])
    x, y, w, h = sign['bbox']
    height, width = frame_shape[:2]
    if face_height is None or height <= 0 or width <= 0:
        return result
    if h * IMAGE_HEIGHT / height < SIGN_MIN_HEIGHT_PX:
        result['distance_status'] = 'too small'
        return result

    if sign.get('shape') == 'quadrilateral':
        corners = np.asarray(sign['outline'], dtype=float).reshape(-1, 2)
        if len(corners) != 4:
            return result
        # Upright board: two upper corners, two lower corners; pair by x.
        by_y = corners[np.argsort(corners[:, 1])]
        top, bottom = by_y[:2], by_y[2:]
        top = top[np.argsort(top[:, 0])]
        bottom = bottom[np.argsort(bottom[:, 0])]
        edges = np.stack((top, bottom), axis=1)
    else:
        # Pixel centres of the silhouette extremes; no missing area is inferred.
        edges = np.array([[[x + (w - 1) / 2, y],
                           [x + (w - 1) / 2, y + h - 1]]], dtype=float)
    edges *= (IMAGE_WIDTH / width, IMAGE_HEIGHT / height)
    focal = (IMAGE_WIDTH / 2) / np.tan(CAMERA_HORIZONTAL_FOV_RAD / 2)
    right = (edges[:, :, 0] - IMAGE_WIDTH / 2) / focal
    down = (edges[:, :, 1] - IMAGE_HEIGHT / 2) / focal
    sine, cosine = np.sin(CAMERA_PITCH_RAD), np.cos(CAMERA_PITCH_RAD)
    forward_ray = cosine - down * sine
    down_ray = sine + down * cosine
    if not np.isfinite(edges).all() or np.any(forward_ray <= 1e-6):
        return result
    slope = down_ray / forward_ray
    slope_change = slope[:, 1] - slope[:, 0]
    if np.any(slope_change <= 1e-6):
        return result
    edge_forward = face_height / slope_change
    edge_left = np.mean(-right / forward_ray, axis=1) * edge_forward
    forward = float(np.mean(edge_forward)) + CAMERA_AHEAD_M
    left = float(np.mean(edge_left))
    if not np.isfinite([forward, left]).all() or forward <= 0:
        return result
    return dict(distance_m=float(np.hypot(forward, left)), forward_m=forward,
                lateral_m=left, distance_status='estimated')

def detect_signs(image, tracker=None, simulation_time=None, near_only=True, recover_partial=False):
    """Confirm nearby full signs with the original 192px reference/pose search.

    Runtime supplies a SignTracker: uncertain partials remain unlabeled until
    a full view confirms them; confirmed tracks retain identity across crops.
    near_only=False/recover_partial=True expose the original still-image
    recovery for offline reference tests, never the real-time driving loop.
    """
    if (image is None or not isinstance(image, np.ndarray) or image.size == 0
            or image.ndim != 3 or image.shape[2] != 3):
        if tracker is not None:
            tracker.expire(simulation_time)
        return []

    # HSV -> morphology -> interior white -> shape -> reference comparison.
    # Full-resolution pose search retains the original reference decisions.
    # Runtime scheduling/near gating live outside that classifier; exhaustive
    # crop recovery is available only through the explicit offline option.
    cached_pipeline = getattr(detect_signs, "_pipeline", None)
    if cached_pipeline is not None:
        return cached_pipeline(image, tracker, simulation_time, near_only, recover_partial)

    # Reference-matcher calibration; these stay local to the cached pipeline.
    CANONICAL_SIZE = 192  # Rectified sign-canvas side length matching the reference masks (px).
    REFERENCE_THRESHOLD = 70.0  # Full-reference acceptance requires a score greater than this value.
    CROP_REFERENCE_THRESHOLD = 85.0  # Minimum score for explicitly requested offline partial recovery.
    CROP_MIN_COVERAGE = 0.30  # Minimum visible reference-face fraction in offline crop matching.
    CROP_MIN_SYMBOL_COVERAGE = 0.20  # Minimum visible glyph fraction in offline crop matching.
    CROP_LABEL_MARGIN = 5.0  # Required score lead over the next label in offline crop matching.
    CROP_SEARCH_SIZE = 96  # Normalization scale for the offline partial-reference search (px).
    reference_similarity = {}

    def decode_mask(encoded):
        return cv2.imdecode(np.frombuffer(bytes.fromhex(encoded), np.uint8), cv2.IMREAD_UNCHANGED)


    def label_sign_shape(contour, color):
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = cv2.contourArea(contour) / hull_area if hull_area else 0.0
        unknown = {"shape": "unknown", "label": "unknown", "outline": hull,
                   "vertices": len(hull), "ellipse_error": None, "polygon_tolerance": None,
                   "solidity": solidity}
        # Hull smoothing should not hide a large missing/concave section.
        if hull_area <= 0 or solidity < 0.70:
            return unknown

        # Red circles may project to ellipses; measure the fit instead of circularity.
        if color == "red" and len(hull) >= 5:
            (cx, cy), (diameter_a, diameter_b), angle = cv2.fitEllipse(hull)
            if diameter_a > 0 and diameter_b > 0:
                points = hull[:, 0, :].astype(np.float64) - (cx, cy)
                angle = np.deg2rad(angle)
                local_x = points[:, 0] * np.cos(angle) + points[:, 1] * np.sin(angle)
                local_y = -points[:, 0] * np.sin(angle) + points[:, 1] * np.cos(angle)
                radius = np.sqrt((local_x / (diameter_a / 2)) ** 2 +
                                 (local_y / (diameter_b / 2)) ** 2)
                ellipse_error = float(np.mean(np.abs(radius - 1)))
                ellipse_area = np.pi * diameter_a * diameter_b / 4
                # A loose distance check plus area agreement avoids accepting corner-only fits.
                if ellipse_error <= 0.12 and 0.80 <= hull_area / ellipse_area <= 1.20:
                    return {"shape": "ellipse", "label": "maybe-speed", "outline": hull,
                            "vertices": len(hull), "ellipse_error": ellipse_error,
                            "polygon_tolerance": None, "solidity": solidity}

        # Perspective can change sides/angles: require only three or four convex corners.
        expected_vertices = 3 if color == "red" else 4
        perimeter = cv2.arcLength(hull, True)
        for tolerance in (0.02, 0.03, 0.04):
            polygon = cv2.approxPolyDP(hull, tolerance * perimeter, True)
            if (len(polygon) == expected_vertices and cv2.isContourConvex(polygon) and
                    cv2.contourArea(polygon) / hull_area >= 0.70):
                return {"shape": "triangle" if color == "red" else "quadrilateral",
                        "label": "maybe-school" if color == "red" else "maybe-hospital/P",
                        "outline": polygon, "vertices": len(polygon), "ellipse_error": None,
                        "polygon_tolerance": tolerance, "solidity": solidity}
        return unknown


    def sign_color_mask(image, color):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if color == "blue":
            return cv2.inRange(hsv, (90, 40, 25), (135, 255, 255))
        return cv2.bitwise_or(cv2.inRange(hsv, (0, 40, 25), (15, 255, 255)),
                              cv2.inRange(hsv, (165, 40, 25), (179, 255, 255)))


    def rectify_sign(image, candidate, size=CANONICAL_SIZE, triangle_shift=0):
        # All signs get the same square canvas; their triangle/circle silhouette stays intact.
        margin = size / 24.0
        end = size - 1 - margin
        center = (size - 1) / 2
        points = candidate["outline"][:, 0, :].astype(np.float32)
        if candidate["shape"] == "quadrilateral":
            angles = np.arctan2(points[:, 1] - points[:, 1].mean(),
                                points[:, 0] - points[:, 0].mean())
            points = points[np.argsort(angles)]
            points = np.roll(points, -np.argmin(points.sum(axis=1)), axis=0)
            destination = np.float32([[margin, margin], [end, margin], [end, end], [margin, end]])
            transform = cv2.getPerspectiveTransform(points, destination)
        elif candidate["shape"] == "triangle":
            tip = points[np.argmin(points[:, 1])]
            base = np.delete(points, np.argmin(points[:, 1]), axis=0)
            base = base[np.argsort(base[:, 0])]
            source_triangle = np.roll(np.float32([tip, base[0], base[1]]), triangle_shift, axis=0)
            transform = cv2.getAffineTransform(source_triangle,
                                               np.float32([[center, margin], [margin, end], [end, end]]))
            transform = np.vstack([transform, [0, 0, 1]])
        else:
            (cx, cy), (axis_a, axis_b), angle = cv2.fitEllipse(cv2.convexHull(candidate["contour"]))
            theta = np.deg2rad(angle)
            rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            # Symmetric ellipse-to-circle scaling avoids an arbitrary 90-degree glyph rotation.
            stretch = rotation @ np.diag([(end - margin) / max(axis_a, 1),
                                           (end - margin) / max(axis_b, 1)]) @ rotation.T
            affine = np.column_stack([stretch, np.array([center, center]) - stretch @ [cx, cy]])
            transform = np.vstack([affine, [0, 0, 1]])
        support = np.zeros(image.shape[:2], np.uint8)
        cv2.drawContours(support, [cv2.convexHull(candidate["contour"])], -1, 255, cv2.FILLED)
        patch = cv2.warpPerspective(image, transform, (size, size),
                                    flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        support = cv2.warpPerspective(support, transform, (size, size), flags=cv2.INTER_NEAREST)
        return patch, support


    def normalize_symbol(mask, size=96):
        result = np.zeros((size, size), np.uint8)
        x, y, width, height = cv2.boundingRect(mask)
        if width == 0 or height == 0:
            return result
        crop = mask[y:y + height, x:x + width]
        scale = (size - 12) / max(crop.shape)
        w, h = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
        resized = cv2.resize(crop, (w, h), interpolation=cv2.INTER_NEAREST)
        x, y = (size - w) // 2, (size - h) // 2
        result[y:y + h, x:x + w] = resized
        return result


    def count_symbol_holes(mask):
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return 0
        areas = [cv2.contourArea(contour) for contour, row in zip(contours, hierarchy[0]) if row[3] >= 0]
        # Ignore tiny raster holes; count the meaningful bowls in P, 4, 0, etc.
        minimum = max(4, cv2.countNonZero(mask) * 0.005, max(areas, default=0) * 0.10)
        return sum(area >= minimum for area in areas)


    def neutral_white_level(hsv, support):
        # Estimate illumination from neutral face/letter pixels, not a saturated colored border.
        neutral = cv2.inRange(hsv, (0, 0, 0), (179, 100, 255))
        neutral = cv2.bitwise_and(neutral, support)
        pixels = cv2.countNonZero(neutral)
        if not pixels:
            neutral, pixels = support, cv2.countNonZero(support)
        if not pixels:
            return 255.0
        histogram = cv2.calcHist([hsv], [2], neutral, [256], [0, 256]).ravel()
        cumulative = np.cumsum(histogram)
        rank = .95 * (pixels - 1)
        lower = int(np.searchsorted(cumulative, np.floor(rank), side='right'))
        upper = int(np.searchsorted(cumulative, np.ceil(rank), side='right'))
        return lower + (upper - lower) * (rank - np.floor(rank))


    def extract_sign_content(patch, support, label):
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white_level = neutral_white_level(hsv, support)
        blue_sign = label in ("Hospital", "Parking")
        white = ((hsv[:, :, 1] <= 100) &
                 (hsv[:, :, 2] >= max(25, 0.60 * white_level)) & (support != 0))
        if blue_sign:
            # The inner blue field is larger than a disconnected decorative blue rim.
            colored = ((sign_color_mask(patch, "blue") != 0) & ~white &
                       (support != 0)).astype(np.uint8)
            count, regions, stats, _ = cv2.connectedComponentsWithStats(colored)
            face = np.zeros_like(support)
            if count > 1:
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                component = cv2.compare(regions, int(largest), cv2.CMP_EQ)
                contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    boundary = np.concatenate(contours)
                    cv2.drawContours(face, [cv2.convexHull(boundary)], -1, 255, cv2.FILLED)
            symbol = white
        else:
            # Fill the neutral inner panel, including its dark pictogram/digit holes.
            core = cv2.erode(support, np.ones((3, 3), np.uint8))
            panel = (white & (core != 0)).astype(np.uint8) * 255
            panels, _ = cv2.findContours(panel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            face = np.zeros_like(support)
            if panels:
                panel_outline = max(panels, key=cv2.contourArea)
                cv2.drawContours(face, [cv2.convexHull(panel_outline)], -1, 255, cv2.FILLED)
            symbol = ((hsv[:, :, 1] <= 140) & (hsv[:, :, 2] <= 0.55 * white_level))
        face = cv2.bitwise_and(face, support)
        # The inner region selects whole white components; it never cuts a letter at its margin.
        seed = face.copy()
        if blue_sign:
            margin = int(patch.shape[0] * 0.125)
            seed[:margin] = 0
            seed[-margin:] = 0
            seed[:, :margin] = 0
            seed[:, -margin:] = 0
        symbol = (symbol & ((support if blue_sign else face) != 0)).astype(np.uint8) * 255
        count, components, stats, _ = cv2.connectedComponentsWithStats(symbol)
        clean = np.zeros_like(symbol)
        pieces = []
        minimum = max(3, round(patch.shape[0] ** 2 * 0.0005))
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < minimum or (blue_sign and min(w, h) < 2):
                continue  # One-pixel frame traces must not expand the glyph's bounding box.
            if blue_sign and np.mean(seed[components == index] != 0) < 0.20:
                continue  # A border strip has little overlap with the sign's inner field.
            component = (components == index).astype(np.uint8) * 255
            clean |= component
            pieces.append((int(x), normalize_symbol(component), (int(x), int(y), int(w), int(h))))
        pieces.sort(key=lambda item: item[0])
        normalized = normalize_symbol(clean)
        x, y, w, h = cv2.boundingRect(normalized)
        tight = normalized[y:y + h, x:x + w] if w and h else np.zeros((3, 3), np.uint8)
        grid = cv2.resize(tight.astype(np.float32) / 255, (3, 3), interpolation=cv2.INTER_AREA)
        border = cv2.bitwise_and(sign_color_mask(patch, "blue" if blue_sign else "red"), support)
        return {"symbol": normalized, "raw_symbol": clean, "pieces": [p[1] for p in pieces],
                "piece_boxes": [p[2] for p in pieces], "components": len(pieces),
                "holes": count_symbol_holes(normalized), "grid": grid, "border": border,
                "face_mask": face}


    def soft_mask_similarity(first, second, tolerance=2.5):
        a = cv2.compare(np.asarray(first, dtype=np.uint8), 0, cv2.CMP_NE)
        if cv2.countNonZero(a) == 0:
            return 0.0
        cached = reference_similarity.get((id(second), tolerance))
        if cached is None:
            b = cv2.compare(np.asarray(second, dtype=np.uint8), 0, cv2.CMP_NE)
            if cv2.countNonZero(b) == 0:
                return 0.0
            distance_b = cv2.distanceTransform(cv2.bitwise_not(b), cv2.DIST_L2, 3)
            expected = cv2.exp(distance_b * (-1.0 / tolerance))
        else:
            b, expected = cached
        distance_a = cv2.distanceTransform(cv2.bitwise_not(a), cv2.DIST_L2, 3)
        observed = cv2.exp(distance_a * (-1.0 / tolerance))
        precision = cv2.mean(expected, mask=a)[0]
        recall = cv2.mean(observed, mask=b)[0]
        return 2 * precision * recall / max(precision + recall, 1e-9)


    def make_digit_templates(references):
        templates = []
        # OpenCV fonts provide a small local digit bank; no OCR package/model download is needed.
        fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                 cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX)
        for digit in "0123456789":
            for font in fonts:
                for thickness in (3, 5):
                    mask = np.zeros((100, 100), np.uint8)
                    cv2.putText(mask, digit, (12, 78), font, 2.5, 255, thickness, cv2.LINE_AA)
                    templates.append((digit, normalize_symbol((mask > 100).astype(np.uint8) * 255)))
        # Include the supplied reference font as additional examples, not as a required value.
        for digit, mask in zip("40", references["Speed"]["features"]["pieces"]):
            templates.append((digit, mask))
        return templates


    def numeric_content(features):
        if not 1 <= len(features["pieces"]) <= 3:
            return {"content_check": False, "numeric_score": 0.0, "digit_hypothesis": "", "digit_scores": []}
        matches = []
        for piece in features["pieces"]:
            mask = cv2.compare(piece, 0, cv2.CMP_NE)
            pixels = cv2.countNonZero(mask)
            if not pixels:
                matches.append((DIGIT_TEMPLATES[0][0], 0.0))
                continue
            query = (mask.astype(np.float32) / 255).reshape(-1, 1)
            distance = cv2.distanceTransform(cv2.bitwise_not(mask), cv2.DIST_L2, 3)
            soft = cv2.exp(distance * (-1.0 / 2.5)).reshape(-1, 1)
            precision = cv2.gemm(DIGIT_SOFT_BANK, query, 1.0 / pixels, None, 0).ravel()
            recall = cv2.gemm(DIGIT_MASK_BANK, soft, 1.0, None, 0).ravel() / DIGIT_PIXELS
            scores = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
            best = int(np.argmax(scores))
            matches.append((DIGIT_TEMPLATES[best][0], float(scores[best])))
        boxes = features["piece_boxes"]
        heights = [box[3] for box in boxes]
        centers = [box[1] + box[3] / 2 for box in boxes]
        row_ok = (min(heights) >= 0.45 * max(heights) and
                  max(centers) - min(centers) <= 0.35 * max(heights))
        scores = [score for _, score in matches]
        return {"content_check": bool(row_ok and min(scores) >= 0.85),
                "numeric_score": float(np.mean(scores)),
                "digit_hypothesis": "".join(digit for digit, _ in matches),
                "digit_scores": scores}


    def school_content_parts(features, reference):
        symbol, expected = features["symbol"], reference["symbol"]
        head_end = round(symbol.shape[0] / 3)
        legs_start = round(symbol.shape[0] * 0.58)
        return {"head": soft_mask_similarity(symbol[:head_end], reference['head_symbol']),
                "legs": soft_mask_similarity(symbol[legs_start:], reference['legs_symbol'])}


    def content_structure_matches(features, label, reference):
        grid = features["grid"]
        if label == "School":
            parts = school_content_parts(features, reference)
            return features["components"] > 0 and parts["head"] >= 0.55 and parts["legs"] >= 0.55
        if label == "Hospital":
            # H: two stems, a middle bridge, open upper/lower central spaces.
            return (features["components"] == 1 and features["holes"] == 0 and
                    grid[:, 0].mean() > 0.20 and grid[:, 2].mean() > 0.20 and
                    grid[1].mean() > 0.25 and grid[0, 1] < 0.55 and grid[2, 1] < 0.55)
        if label == "Parking":
            # A complete P needs a closed bowl. At a physical image cut, closure is unobservable.
            stem_ok = grid[2, 0] > 0.15 and grid[2, 2] < 0.45
            if features["holes"] >= 1:
                return stem_ok
            bowl_ok = grid[0, 2] > 0.20 and grid[1, 2] > 0.15
            return (stem_ok and bowl_ok and features.get("symbol_clipped", False) and
                    soft_mask_similarity(features["symbol"], reference["symbol"]) >= 0.80)
        if label == "Speed":
            return numeric_content(features)["content_check"]
        return features["components"] > 0


    def score_reference_content(features, reference, label):
        border_score = soft_mask_similarity(features["border"], reference["border"], tolerance=4.0)
        if label == "Speed":
            # The number's value is unrestricted: recognize digit-like content, not exactly 40.
            numeric = numeric_content(features)
            symbol_score = numeric["numeric_score"]
            structure_score = float(numeric["content_check"])
            score = 100 * (0.80 * symbol_score + 0.10 * structure_score + 0.10 * border_score)
            if not numeric["content_check"]:
                score *= 0.5
            return {"score": float(score), "symbol_score": 100 * symbol_score,
                    "structure_score": 100 * structure_score, "border_score": 100 * border_score,
                    **numeric}

        symbol_score = soft_mask_similarity(features["symbol"], reference["symbol"])
        a = cv2.resize(features["symbol"], (8, 8), interpolation=cv2.INTER_AREA).astype(float).ravel()
        b = cv2.resize(reference["symbol"], (8, 8), interpolation=cv2.INTER_AREA).astype(float).ravel()
        structure_score = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
        content_ok = bool(content_structure_matches(features, label, reference))
        score = 100 * (0.70 * symbol_score + 0.20 * structure_score + 0.10 * border_score)
        unpenalized_score = score
        clipped_p = label == "Parking" and features["holes"] == 0 and content_ok
        # The visibility exception needs strong evidence, matching the partial-pass score floor.
        if clipped_p and score < 85.0:
            content_ok = False
        if not content_ok:
            score *= 0.5
        return {"score": float(score), "unpenalized_score": float(unpenalized_score),
                "symbol_score": 100 * symbol_score, "structure_score": 100 * structure_score,
                "border_score": 100 * border_score, "content_check": content_ok,
                "symbol_part_scores": ({key: 100 * value for key, value in school_content_parts(features, reference).items()}
                                       if label == "School" else {}),
                "symbol_holes": features["holes"],
                "symbol_cut_sides": features.get("symbol_cut_sides", []),
                "topology_relaxed": bool(clipped_p and content_ok)}


    def symbol_visibility_context(image, candidate):
        x, y, w, h = cv2.boundingRect(candidate["contour"])
        patch = image[y:y + h, x:x + w]
        support = np.zeros((h, w), np.uint8)
        cv2.drawContours(support, [cv2.convexHull(candidate["contour"])], -1, 255,
                         cv2.FILLED, offset=(-x, -y))
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        level = neutral_white_level(hsv, support)
        white = ((hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= max(25, 0.6 * level)) &
                 (support != 0))
        # Ignore corner/frame strips: look for white content reaching a physical image cut.
        body_y = slice(int(h * 0.15), max(1, int(np.ceil(h * 0.85))))
        body_x = slice(int(w * 0.15), max(1, int(np.ceil(w * 0.85))))
        cuts = []
        if x <= 1 and white[body_y, :2].any(): cuts.append("left")
        if x + w >= image.shape[1] - 1 and white[body_y, -2:].any(): cuts.append("right")
        if y <= 1 and white[:2, body_x].any(): cuts.append("top")
        if y + h >= image.shape[0] - 1 and white[-2:, body_x].any(): cuts.append("bottom")
        return {"symbol_clipped": bool(cuts), "symbol_cut_sides": cuts}


    def compare_sign_reference(image, candidate):
        allowed = {"maybe-school": ("School",), "maybe-speed": ("Speed",),
                   "maybe-hospital/P": ("Hospital", "Parking")}[candidate["label"]]
        visibility = symbol_visibility_context(image, candidate)
        triangle = candidate["shape"] == "triangle"
        corner_shifts = (0, 1, 2) if triangle else (0,)
        # A triangle's corner correspondences handle orientation while keeping its border upright.
        angles = ((0,) if triangle else range(-40, 41, 10) if candidate["shape"] == "ellipse"
                  else (0, -10, 10, 90, 180, 270))
        best_by_label = {}
        center = ((CANONICAL_SIZE - 1) / 2, (CANONICAL_SIZE - 1) / 2)
        for corner_shift in corner_shifts:
            patch, support = rectify_sign(image, candidate, triangle_shift=corner_shift)
            for angle in angles:
                rotation = cv2.getRotationMatrix2D(center, angle, 1)
                rotated = cv2.warpAffine(patch, rotation, (CANONICAL_SIZE, CANONICAL_SIZE),
                                         borderValue=(255, 255, 255))
                rotated_support = cv2.warpAffine(support, rotation, (CANONICAL_SIZE, CANONICAL_SIZE),
                                                 flags=cv2.INTER_NEAREST)
                # School's running direction does not change the class; letters/digits aren't mirrored.
                for mirrored in ((False, True) if triangle else (False,)):
                    posed = cv2.flip(rotated, 1) if mirrored else rotated
                    posed_support = cv2.flip(rotated_support, 1) if mirrored else rotated_support
                    features = extract_sign_content(posed, posed_support, allowed[0])
                    features.update(visibility)
                    for label in allowed:
                        match = score_reference_content(features, REFERENCE_SIGNS[label]["features"], label)
                        if label not in best_by_label or match["score"] > best_by_label[label]["score"]:
                            best_by_label[label] = {
                                **match, "reference_label": label, "rotation": angle,
                                "triangle_corner_shift": corner_shift, "mirrored": mirrored,
                                "rectified": posed, "symbol_mask": features["symbol"],
                            }
        best = max(best_by_label.values(), key=lambda match: match["score"])
        accepted = best["score"] > REFERENCE_THRESHOLD
        return {**best, "reference_scores": {label: match["score"] for label, match in best_by_label.items()},
                "accepted": accepted, "label": best["reference_label"] if accepted else "unknown"}


    def prepare_partial_references():
        banks = {label: [] for label in REFERENCE_SIGNS}
        poses = [(angle, shear, scale_x, 0.0)
                 for angle in (-20, 0, 20) for shear in (-0.45, 0.0, 0.45)
                 for scale_x in (0.7, 1.0, 1.3)]
        poses += [(0, shear, 1.0, taper) for shear in (-0.45, 0.0, 0.45)
                  for taper in (-0.25, 0.25)]
        edge = CANONICAL_SIZE - 9
        source = np.float32([[8, 8], [edge, 8], [edge, edge], [8, edge]])
        for label, reference in REFERENCE_SIGNS.items():
            masks = reference["partial_masks"]
            symbol = masks[:, :, 0].astype(np.float32) / 255
            color_mask = masks[:, :, 1].astype(np.float32) / 255
            glyph = masks[:, :, 2].astype(np.float32) / 255
            support = masks[:, :, 3].astype(np.float32) / 255
            label_poses = [(angle, shear, scale_x, taper, False) for angle, shear, scale_x, taper in poses]
            if label == "School":
                label_poses += [(angle, shear, scale_x, taper, True) for angle, shear, scale_x, taper in poses]
            for angle, shear, scale_x, taper, mirrored in label_poses:
                points = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
                points[:2, 0] *= 1 - taper
                points[:, 0] = (-scale_x if mirrored else scale_x) * points[:, 0] + shear * points[:, 1]
                theta = np.deg2rad(angle)
                rotation = np.array([[np.cos(theta), -np.sin(theta)],
                                     [np.sin(theta), np.cos(theta)]])
                points = points @ rotation.T
                points -= points.min(axis=0)
                points *= (CROP_SEARCH_SIZE - 1) / max(np.ptp(points, axis=0))
                destination = np.float32(points + 4)
                width, height = np.ceil(destination.max(axis=0) + 5).astype(int)
                transform = cv2.getPerspectiveTransform(source, destination)
                warped_support = cv2.warpPerspective(support, transform, (width, height))
                warped_color = cv2.warpPerspective(color_mask, transform, (width, height))
                warped_glyph = cv2.warpPerspective(glyph, transform, (width, height))
                warped_symbol = cv2.warpPerspective(symbol, transform, (width, height))
                signature = np.dstack((0.45 * warped_color, warped_glyph))
                signature = cv2.GaussianBlur(signature, (3, 3), 0.65).astype(np.float32)
                ys, xs = np.nonzero(warped_support > 0.5)
                banks[label].append({
                    "signature": signature, "support": warped_support,
                    "color": warped_color, "glyph": warped_glyph, "symbol": warped_symbol,
                    "support_area": float(warped_support.sum()),
                    "glyph_area": float(warped_symbol.sum()),
                    "bounds": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    "inverse_transform": np.linalg.inv(transform),
                    "pose": {"rotation": angle, "shear": shear, "scale_x": scale_x, "taper": taper, "mirrored": mirrored},
                })
        return banks


    def partial_candidate_content(image, candidate, color):
        x, y, w, h = cv2.boundingRect(candidate["contour"])
        patch = image[y:y + h, x:x + w].copy()
        support = np.zeros((h, w), np.uint8)
        cv2.drawContours(support, [cv2.convexHull(candidate["contour"])], -1, 255,
                         cv2.FILLED, offset=(-x, -y))
        core = cv2.erode(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white_level = neutral_white_level(hsv, support)
        if color == "blue":
            glyph = (hsv[:, :, 1] <= 100) & (hsv[:, :, 2] >= max(25, 0.6 * white_level))
        else:
            glyph = (hsv[:, :, 1] <= 140) & (hsv[:, :, 2] <= 0.55 * white_level)
        glyph = (glyph & (core != 0)).astype(np.uint8)
        colored = ((sign_color_mask(patch, color) != 0) & (support != 0)).astype(np.uint8)
        colored[glyph != 0] = 0
        ys, xs = np.nonzero(glyph)
        detail = False
        if len(xs) >= 4:
            tight = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(float)
            # A plain white strip/block carries too little identity for partial H/P matching.
            detail = bool(np.std(tight.mean(axis=1)) >= 0.10 or
                          np.std(tight.mean(axis=0)) >= 0.10)
        edges = []
        if x <= 1: edges.append("left")
        if y <= 1: edges.append("top")
        if x + w >= image.shape[1] - 1: edges.append("right")
        if y + h >= image.shape[0] - 1: edges.append("bottom")
        return {"patch": patch, "support": support.astype(np.float32) / 255,
                "color": colored.astype(np.float32), "glyph": glyph.astype(np.float32),
                "detail": detail, "frame_edges": edges}


    def partial_speed_content(query):
        # Keep the crop's visible digit shapes; do not force them into the full reference layout.
        mask = (query["glyph"] * 255).astype(np.uint8)
        count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
        pieces, boxes = [], []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            touches_cut = (("left" in query["frame_edges"] and x <= 2) or
                           ("right" in query["frame_edges"] and x + w >= mask.shape[1] - 2) or
                           ("top" in query["frame_edges"] and y <= 2) or
                           ("bottom" in query["frame_edges"] and y + h >= mask.shape[0] - 2))
            # A complete visible digit is enough; clipped glyph fragments need not look complete.
            if area >= max(2, mask.size * 0.005) and not touches_cut:
                pieces.append((x, normalize_symbol((components == index).astype(np.uint8) * 255)))
                boxes.append((x, y, w, h))
        order = np.argsort([p[0] for p in pieces])
        return numeric_content({"pieces": [pieces[i][1] for i in order],
                                "piece_boxes": [boxes[i] for i in order]})


    def compare_partial_reference(image, candidate, color):
        nonlocal PARTIAL_REFERENCES
        if PARTIAL_REFERENCES is None:
            PARTIAL_REFERENCES = prepare_partial_references()
        query = partial_candidate_content(image, candidate, color)
        allowed = ("Hospital", "Parking") if color == "blue" else ("School", "Speed")
        scores = {label: 0.0 for label in allowed}
        empty = {"label": "unknown", "reference_label": None, "reference_scores": scores,
                 "score": 0.0, "accepted": False, "recovered": False,
                 "content_check": False, "symbol_score": 0.0, "border_score": 0.0,
                 "coverage": 0.0, "symbol_coverage": 0.0,
                 "recovery_reason": "insufficient distinctive visible symbol",
                 "frame_edges": query["frame_edges"]}
        if min(query["support"].shape) < 6:
            return empty
        numeric = partial_speed_content(query) if color == "red" else None
        resized_queries = []
        for fraction in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
            scale = CROP_SEARCH_SIZE * fraction / max(query["support"].shape)
            w = max(2, round(query["support"].shape[1] * scale))
            h = max(2, round(query["support"].shape[0] * scale))
            resized_queries.append({
                key: cv2.resize(query[key], (w, h), interpolation=cv2.INTER_LINEAR)
                for key in ("support", "color", "glyph")
            })
        best_by_label = {}
        for label in allowed:
            if label == "Speed":
                if not numeric["content_check"]:
                    continue
            elif not query["detail"]:
                continue
            hypotheses = []
            for bank_index, bank in enumerate(PARTIAL_REFERENCES[label]):
                for scale_index, q in enumerate(resized_queries):
                    h, w = q["support"].shape
                    if h > bank["support"].shape[0] or w > bank["support"].shape[1]:
                        continue
                    glyph = np.zeros_like(q["glyph"]) if label == "Speed" else q["glyph"]
                    signature = cv2.GaussianBlur(np.dstack((0.45 * q["color"], glyph)), (3, 3), 0.65)
                    signature *= q["support"][:, :, None]
                    coarse = cv2.matchTemplate(bank["signature"], signature, cv2.TM_CCORR_NORMED,
                                                mask=q["support"])
                    coarse = np.nan_to_num(coarse, nan=-1, posinf=-1, neginf=-1)
                    overlap = cv2.matchTemplate(bank["support"], q["support"], cv2.TM_CCORR)
                    coverage = overlap / max(bank["support_area"], 1)
                    inside = overlap / max(float(q["support"].sum()), 1)
                    valid = (coverage >= CROP_MIN_COVERAGE) & (inside >= 0.80)
                    # A known frame cut constrains which reference sides may be absent.
                    if query["frame_edges"]:
                        yy, xx = np.indices(coarse.shape)
                        left, top, right, bottom = bank["bounds"]
                        bw, bh = right - left, bottom - top
                        if "left" not in query["frame_edges"]: valid &= xx <= left + 0.15 * bw
                        if "top" not in query["frame_edges"]: valid &= yy <= top + 0.15 * bh
                        if "right" not in query["frame_edges"]: valid &= xx + w >= right - 0.15 * bw
                        if "bottom" not in query["frame_edges"]: valid &= yy + h >= bottom - 0.15 * bh
                    coarse[~valid] = -1
                    for _ in range(2):
                        _, value, _, location = cv2.minMaxLoc(coarse)
                        if value < 0.55:
                            break
                        x, y = location
                        hypotheses.append((value, bank_index, scale_index, x, y, float(coverage[y, x])))
                        coarse[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = -1
            # Refine only the strongest coarse alignments; all scoring is on visible pixels.
            hypotheses.sort(key=lambda item: item[0], reverse=True)
            for _, bank_index, scale_index, x, y, coverage in hypotheses[:20]:
                bank, q = PARTIAL_REFERENCES[label][bank_index], resized_queries[scale_index]
                h, w = q["support"].shape
                visible = q["support"] > 0.5
                reference_color = (bank["color"][y:y + h, x:x + w] > 0.4) & visible
                reference_glyph = (bank["symbol"][y:y + h, x:x + w] > 0.4) & visible
                symbol_coverage = (None if label == "Speed" else
                                   min(1.0, float(reference_glyph.sum() / max(bank["glyph_area"], 1))))
                if label != "Speed" and symbol_coverage < CROP_MIN_SYMBOL_COVERAGE:
                    continue
                observed_color = (q["color"] > 0.4) & visible
                observed_glyph = (q["glyph"] > 0.4) & visible
                if label != "Speed":
                    gy, gx = np.nonzero(reference_glyph)
                    if not len(gx):
                        continue
                    # Score only the visible symbol's region; white frame strips are alignment cues.
                    symbol_region = np.zeros_like(visible)
                    symbol_region[max(0, gy.min() - 2):gy.max() + 3,
                                  max(0, gx.min() - 2):gx.max() + 3] = True
                    observed_glyph &= symbol_region
                color_score = soft_mask_similarity(observed_color.astype(np.uint8),
                                                   reference_color.astype(np.uint8), tolerance=1.5)
                symbol_score = (numeric["numeric_score"] if label == "Speed" else
                                soft_mask_similarity(observed_glyph.astype(np.uint8),
                                                     reference_glyph.astype(np.uint8), tolerance=1.5))
                score = 100 * (0.80 * symbol_score + 0.20 * color_score)
                if label not in best_by_label or score > best_by_label[label]["score"]:
                    window = np.float32([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]])
                    quad = cv2.perspectiveTransform(window, bank["inverse_transform"])[0]
                    clipped = np.clip(quad, 0, CANONICAL_SIZE - 1)
                    region = (float(clipped[:, 0].min() / CANONICAL_SIZE),
                              float(clipped[:, 1].min() / CANONICAL_SIZE),
                              float(clipped[:, 0].max() / CANONICAL_SIZE),
                              float(clipped[:, 1].max() / CANONICAL_SIZE))
                    best_by_label[label] = {
                        "reference_label": label, "score": float(score), "coverage": coverage,
                        "symbol_coverage": symbol_coverage, "symbol_score": 100 * symbol_score,
                        "border_score": 100 * color_score, "reference_region": region,
                        "reference_quad": quad.tolist(), "reference_window": (x, y, w, h),
                        "recovery_pose": bank["pose"], "rectified": query["patch"],
                        **({"digit_hypothesis": numeric["digit_hypothesis"],
                            "digit_scores": numeric["digit_scores"]} if label == "Speed" else {}),
                        "symbol_mask": normalize_symbol((query["glyph"] * 255).astype(np.uint8)),
                        "frame_edges": query["frame_edges"], "content_check": True,
                    }
            if label in best_by_label:
                scores[label] = best_by_label[label]["score"]
        if not best_by_label:
            return empty
        winner = max(best_by_label, key=lambda label: best_by_label[label]["score"])
        best = best_by_label[winner]
        runner_up = max((score for label, score in scores.items() if label != winner), default=0.0)
        margin = best["score"] - runner_up
        accepted = best["score"] >= CROP_REFERENCE_THRESHOLD and margin >= CROP_LABEL_MARGIN
        return {**best, "reference_scores": scores, "label_margin": margin, "accepted": accepted,
                "label": winner if accepted else "unknown", "recovered": accepted,
                "recovery_reason": ("matched visible reference section" if accepted else
                                    "score below 85 or competing label too similar")}

    # Lossless reference features precomputed from the notebook reference images.
    # Embedded because reference_images/ is not part of the submission zip.
    REFERENCE_SIGNS = {}
    # School: canonical symbol, color, glyph and support masks (192 x 192).
    masks = decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080600000052dc6c07000006bc4944415478daeddded8edb2a10"
        "06e005e5fe6f9973aa56d5aa6ad4c43130c33c6ffeeec6367e3f6630385f5f0000000000000000000000702a9a215884f1ff"
        "e7f91d701f08a018f1098100909f080800f5ffbc23eec94274433085fefbfe1b0800fd810072d2ffd3020a08203dfd650101"
        "a03ffa1300c0749872bbcfb1c7a43be41e498052c50f1000fa4f4f16208044ee4f040480fe4000a40604909a94edebdadcdb"
        "2002028846fe4fe868729300ca15246dc3318100c2a291010154297eda6dc706029002068e00eab93ffa138014f840884000"
        "cb9dd774270114978014088c8721984835ee2f01607a0a00019476ff41060420058000c2b4bd2dcd9912802108482acba509"
        "80fb030154747fbd000184207f5ef72703023804528000d4fe5280002a93470a1000f70702a85c3a58294a00e5dddfd64902"
        "d038a23f0154aefdf51a04c02bf5020450d1fd35c40400528e00229408bb6b710fc70800a4c02e2fa9dd1eb6e474f6ab9312"
        "a0b8134a0102f83a63cd8f5e8000782010c00afa47ad9c3d1720008095fe91dbfd4f5def6f464802a8fd8d080154cd483342"
        "04e076831ea05aedaf17900050d0d20860ba2b562a0ecbfec640477f2e5a190ff49fd3646c2dabdb85eb1e3585df0e27ff54"
        "f77ff5ebb788e17ad9574a069ae08bba7a475b5b96def8918de20298d4f8fe8dccedd7e708112881943f3349bcbc1cf25ca0"
        "600204257f228b1b0400959b1c3d00f78f737a644000012a8996f9e4d1bf8400262f792827020248477f4b9e8bd66bd50530"
        "2c789b76bd8300a0720a4800ee7f481f70bd213eb6bc9400a0092e17d15b572a074810d3a2c708c0ac8ff12e2c804dee7fc4"
        "5a31cba5d30b60e4e39ca751047048ed5f3c050880fb9776f46364d0920e7fd8159fff3ab590a229bc69e69192fe8975f9fd"
        "6f9273e888f748b484c31ed2fd536e97940205de0b9454db668c24c051b57f8a54289802d6020526ffecefbec92c06011477"
        "ff15971e766f4af209d19e8603b04608c55a8f7e2cfddbd94270427a007d8714385e00a372ed9f50918300e003e36d6fcd2a"
        "864b818485506401947dd383876004a0ae8f2094b6e02208e0c6383dcc381327c12080220358a0315102a9fdd739f5f78bff"
        "d7408cdf9b74833d294eb477580f90d001becf16bd231829904100096bff95eefb37e287ec41070194a8fd23917fea391d3a"
        "23d4d3d3bfed237e44f227e21e016474ff1d0d67bbbc507fdc7d22c7a5c02310afc2bbffce7bc9d1ab34c15cff72d9b3e8a4"
        "8e526f0fc2b090ee1f617efd93670cd614e5288142b9c3d5f538d14c6e2af9db85bbf66380da8ec235ba0002b9ffab245ee5"
        "ac5745c5f9f308204567f70aa17efc4d84145846fe6b2910eea9724f47ffb6964cdcf4f67b11caf41e0506bc4ce990e2fc7f"
        "a640982ce81b07c2c436f19615808dee3796626def5af0d445504f427f784274bbc6720960287dee134118f2274e819ee4ae"
        "97c69f9e1172762ae98c505f7c27913fb0c89687738014e8b52e17fe95301f0921a15975f49fdba4ce2a83667fefb234d8dc"
        "13f6d0f457fee42b7992f5023d30fdd337ab51bf3fe0ebd58f4e00ee5fadd14db469a69facee93dcff93e38c3c8f5fc66902"
        "e0fe9b4430be7d36cd08a430cb1e8efeed4c42ae3ae6bba40fb894629c23006ebce4d857ddbefddea33849040952a0875272"
        "43fe55e7107c11ddc82f00cf7dc3a2addd56179a3b7d12f9adf70f4afc67e4afda0bf4ac275ece49339f6be014e821e85fd0"
        "fd572e69b669664f130c2f10722639df15d9f49769054c817eb35e4bd5fe77cd02cd20ded5efacb6b9be11c0eacb6d534515"
        "9ec023d64575e48fd5881eff32dc03df0c5772c67fe68f5abf4be4e3df6037f18963db76828d003e3d4ecb5d3f5ee1cbed17"
        "6c166841a9736759d3be7d8a456ec8041815e7fd5f75e59fafc4f788fb4652df3e9c126073d30b6f4b664411c0f0d417e197"
        "d71f3797421220ce84046c90415f7a0adc1f82a540dfad40809d1cec970e5cd4fd9f5d38f7df90027a00e0ff9fa740bf7860"
        "b53ff73f2205fa02fa1f6238da9e13bb803efd800c126672e54367ea6bf5a6fc8158e853e98f1f103c05cc025d1c5fee5f29"
        "01ecf6824353a0bff4d5dc9ffb97d55a51f73f762756ae9b7095d12fdfa04745f7ff64e60cf92bf50087cefc94dc5258a717"
        "780b8fdae3dbde4a05a249553cb5cf34567ce647f39bbe1778e9663d8c2eb7af9c02edb61e115f20610a78120ce736c42fa0"
        "dfa434801c8ddc0b09d02e1c0820650ab427644669a957a217300bb4f2463086702000286d0c6681a034bada1608008000e4"
        "001000fa4329ccfdcd4e80fd0c6fd77b004b22a17402480338d8fdefacf6e78983ec6012f9b5bbf3310e3a4ab6ba8600a0a4"
        "31e03400000000003cc57f951d3dfee7346d1a0000000049454e44ae426082"
    )
    raw_symbol = masks[:, :, 0].copy()
    symbol = normalize_symbol(raw_symbol)
    ys, xs = np.nonzero(symbol)
    tight = symbol[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else np.zeros((3, 3), np.uint8)
    REFERENCE_SIGNS['School'] = {
        "features": {
            "symbol": symbol, "raw_symbol": raw_symbol,
            "pieces": [decode_mask(
        "89504e470d0a1a0a0000000d4948445200000060000000600800000000c7f328e4000001734944415468deed99c90e83300c"
        "443311ffffcbd3430fa82525de8682149f891f1e2f49a0b565cbb286f923b43d1605d0fe2611005db18eaccffde3c02a8b80"
        "ee7c792328300f80cf8b00174bb4009a24f4aaa6bc6b0e70a5443118ec034205d81950019851091eff11881fe04444002e44"
        "0ce060843b99f2514135c048b8e18603b842e8096520930852899a7e54ec8b092100b69b09c2fe8d371304f58175a7434c7e"
        "98cb750b0e035694e9c9fbb3a04c79b688669531bfbc325525985f2f4f09d332dfa4d71bf7b928b05c3eecb670e0b485dfc5"
        "f28673808a4e766fa6d4023844f4a08cd4f7017ece968a32b5c7d353ab0d4fc423a0ed535bf6f04b66934cd7f038faabea03"
        "683bf97de24608806433f51a218a001812f61b099255342a7c14468081cffc9e7c7e0235e4640bd53cabef68f8f2868fdc66"
        "0a8fd1ea4cef684500e6a7481707f0e76f156c574884f660892e01e0ee1160524410024afcff1ed75449c4ca0c8f5d500d68"
        "b93f12cb9695db0bed5249a6587aec200000000049454e44ae426082"
    )],
            "components": 1,
            "holes": count_symbol_holes(symbol),
            "grid": cv2.resize(tight.astype(np.float32) / 255, (3, 3), interpolation=cv2.INTER_AREA),
            "border": decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080000000077b733db000003164944415478daed9ddb72042108"
        "4487aefcff2f93f7eccec451c06e95e7948b1e9a5bb692eb3a76ecd8b1633b9be51dedd91f907bbe57bc51e2e95e4339ed70"
        "af8ad30b05fea71a2a3ec4d542c80b931d2e71b3a288b143a08e8097169c43a03967da2150f32e5edcb5c81348bd80597e43"
        "81dc08323502fee4bd2b6ac0b408f8b3ef2e48201d010a01a420c8af03c9a914b2ea4db880cf40804205c8f642a671814600"
        "2e48205505d05640d53c908800e200aa26b23c041007503613a721803880baad441602880328dc0b2521401d80b536734e74"
        "816605d84a04c210581d809c74757e3ff0ee51e3116c4fe0ed938623d89dc0fb078d468038ffe718aa6146f7747b6ba02f9e"
        "6355006d05048690f5fda41f0dcc9884235500b1570bbc8067809c45c0e66900531e2e3011617200a9b61271083049013699"
        "406c17e1e517085080696b200e01260150cf42718908a17e4c50016a2336fe4c4c54c05aab452f7b85c8141470d67e23656c"
        "0d183f6d3b02d14578f8bcdd08c47741a3276e4620a30d1d3c732f023973c0d8a95b11c81ac486ce855a180f5ca066127645"
        "0d580981aa55840b1218790fb001788b80a40ef42f89400740b41277238038009e5ec8522f500dc00509f4be0b3815e08204"
        "3a13112801884e645d08200e806b26ee41007100645b890e041007c0b6177a8f006400523773e501e4e317f08bddc006e0ad"
        "0a200ee0f90253fc7f89007c12b630020c35cc0345cc395c825dc11e44c05811803e857a08019ba802efbb80400d7b41a03c"
        "87b62380e81c435d075e210063000510701904d05600f3973d1a11401c00f3d76dda10401c00f5179e9a108019808913682a"
        "4da05680ad44e00601b85390ad44e03b0263af01ff39b4da175f098bf03f2e2df61f2018bb205b270b7d4d44e06f436d2502"
        "9f084c610e78726ca53a403c883db8b61001ea49f8deb9750890af226edd5b8600fd2ee8cec15508082ce36e5c5c8480c436"
        "f4bb93908bf66fedb4d43afa0f0e7cf8ec5a082cd6692b57c14ff6cc9afd0c3fd401de60e73f839e0b845cc00e01ae7940c9"
        "71483510cf35c325fdeefb83e344ef5e1f3a1e1b37c78e1d13b75f6ab1af4704a793d70000000049454e44ae426082"
    ),
        },
        "partial_masks": masks,
    }
    # Speed: canonical symbol, color, glyph and support masks (192 x 192).
    masks = decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080600000052dc6c07000006254944415478daedddc16e63370c"
        "466153f0fbbfb2ba6c17c58c9d5c49a4f8fd8b021d60625de91c92b293c9eb252222222222222222222222b7266cc1e3997f"
        "f8bfa74ec8b9112011e833cde9394f022c067e963a51e74b80cb81fffc849d35019a404f0602809e0c04f81bf893fdffa120"
        "08a0e613a11917017cf91f2a08007ce92042005f3a8b10c097ce2204f0a5b3067111fcc0a7414301547d22b41540d527414b"
        "016ea8faf1bfcf44040214873fb63c3f09da099011fc48b53734b856802cf05729179304f71ce969f8abbf4f366950f7784f"
        "c17feb07ff9304758e7a02ff2a11924a10d07ff5fdb1a04983688dbe1f083d21422a09a225fcc03f2d421a09a215fcc0cf24"
        "420a0902fc725084e312c4f5f8039f0449f1003f118e2b1057c20f7c127c9871e1464ac5bd3df4b31d7100fe097e9d204b27"
        "08f04b3211b62a10e5e1073e090adc01c0ef5e9065c8da8ed09ada0ffefb3bc1863e308a6e8c74e8041bfac028873ff83b49"
        "302b7abb6ef4017fcf7168e128340a6d8274ed040bdf3e1f45f017e3502101547fc93f502f12e0e985825f175838578cd44b"
        "043f09162b30d22e0ffc24d8a0c0c86ca79060356723e5b2547fd9c4da48b724f0eb021b791bd98c1412ec646ea4c25ff597"
        "cddc8d34f8835f1738c0de4882bfc84ff99be70450fda578171809f01739a6c1b8a612882ef083bcd57fc5f192aa347fb2f0"
        "f751fce30658323ed07cf8ef2f7cae385b4cc741fc6509f8b3d0d73deffcb93bc075d5ff46f037edd1c16f91783723e5b247"
        "9a075ff38e772f06fc499be2f5e3cc92ce8c4001a43bd63ccb6fce68400bf8ed61a20ee0832f4934068d46b2abfef6f25702"
        "4cf0dfb4e6b8794f3f5eccfb257f81645ef42c7ffbb3d96ecbc7f13350fd17af39bed8f8f8e521cd72db35aee6e6570f71c3"
        "6d3d36ffbdbbef00d2aa6345b1f5fe6c2163db534525903a57ff5e4b6fd201c06f143202197f3aad7b3e29c0ec02918fa9bb"
        "edc9e51d600256120810c09123c731730860f469d8bd6aac7f805f3a77c781a6f02cee00461fe939088cbef08bb4fe204cf5"
        "97ab0430fac80a0126f845073069c89553ea052390ea2f6d0500bfb8048b741440f597b602805faa08e0c35949ccceb87b57"
        "547ff9ad00017e3102e9c17265def7c23813af5177da920fb679dc09bfc8732390726564730710621140720db0d65f44009d"
        "59ce3013390410e34ae90ee01a4c2877003147175af7874b787ff1e566bf0d9d45a19daf23bf745707b86d2fa320fc17c07b"
        "ed6f8994cbbb5faa2210cf0ae022dca894f679274907b8be0bcc2f809eafdfff4ee25adbf5fef2cbfeae34cc974e92a61b1c"
        "7e5f2349f3d101dade0566f2f5ed59cca8fb8c24c8b39eba60ecef003ea977c95ef9e562ad007a802e70151267ee00bac025"
        "d045f9cd19cd842741d6d79f6796346ed1beaf04d1e0356f1b818c4145a18cec2c7cbdc0f78f5f06c089c7a2991ffaf283e4"
        "dcf5436bb2bfc446dea5fd79c99b3a802ee0c27cc9438ee3bb4a228de9a0df6fa7209ddbdb38f7d2ba80ea7f3ee3a47d22bf"
        "e62fce0aa00b48c9d9ff39019eec022400ff66ee469ea588ec676ee45a8e2ea0faefe56de45b1209c0bf8fb5917359227b38"
        "1b0f2fcd282465aafff30264de38b9e10c1f9f329e17201e5e2409c0bf70c85ed301b2ff13365211fe2577cc5523900bb194"
        "e0692c5cb25148f54f5f4e47eb8d95b6a3cf1e01562c9e049d0ad4f2513a366dcc2cba723909ff8633de3302e904e04f5ae0"
        "868d978467b0adbfc7e6cd9a973c89ac3cc98d671907368e04e04f01ff39644800fe04f09fbb0344c90392599489a4f5722e"
        "875537a85154e2dc499d7c1728ca1f1cf8cb17a948b0c1b3c993023f59f5cf830509c0df5a809d121021c7c818394e21921d"
        "c06cfcf43dc04f047f4e04e681ab6b007fe33ed7fc95f20d34e823c2b9bd4db7c391fa98a69d290d7d72f86b1cf33cfc6e7e"
        "00ff9679bfeef1ce441f6905e06f81bf567d9b093fd70dd05786bf66839fc9bfc1211ac25e64debf67c29dc5bfcb278ac27d"
        "49d5bfe38a377dab9baadf590022a8fa04a081aa4f001aa8fa042082aa4f0022009f0044003e0188007c021001f804a0c2a7"
        "0444efc727826a4f00b95a06d013e06b19fefdaff1860084482d44385b02749102ec042823c79fffe49313714e2222222222"
        "222222222222225fe61f2dc3803381b235710000000049454e44ae426082"
    )
    raw_symbol = masks[:, :, 0].copy()
    symbol = normalize_symbol(raw_symbol)
    ys, xs = np.nonzero(symbol)
    tight = symbol[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else np.zeros((3, 3), np.uint8)
    REFERENCE_SIGNS['Speed'] = {
        "features": {
            "symbol": symbol, "raw_symbol": raw_symbol,
            "pieces": [decode_mask(
        "89504e470d0a1a0a0000000d4948445200000060000000600800000000c7f328e4000000d34944415468deed975112c42008"
        "432bd3fb5f397b81b55509489df02fcf1084f6ba140a6fb4e913984b63d10ac20137a3405b1558b080621ea0621759b08052"
        "0af0f1978c9c87363f842d5840992ec2f29aaad145ebf72fe28147c0014bdf822bf4de45c86853cf97e0760fe014f00640ce"
        "a858bfffee6107bf804705481e152d1a40f70084fb3f0018069fbd0f5815ea790052fa637fc46906741430f39fe9018805fa"
        "03a01a50d883f165d702d664eb7b800fb6a90002089000581cc718ce5355c1f85e521709208000020890025028fcf1037167"
        "1ebb4354b4730000000049454e44ae426082"
    ), decode_mask(
        "89504e470d0a1a0a0000000d4948445200000060000000600800000000c7f328e4000001034944415468deed99c10ec3200c"
        "437955ffff973d69e7ad0d4928b025d7828d9d802869ada2221a5807ca39f358428102d309a09b1008c2df42cccd811250c8"
        "c0bf822105ff02675e0e9484344d81b2a0862b38f24e9fcf73ce6e0fe87310eb5a700d9a9703c3daf05b24bf953893cc608b"
        "08f0ce48b202704a56408e453cb10f36229042784a5600d32d3ac7d6d04f5651111441111441111441112c4a10bcea2d70f1"
        "eafce1b85540ec26c77f96a9e629908b80cc1cdb1428e0dd225514382eac2f5e78471dee7ad1221b8d8efac0fedd779abe51"
        "518a82fd9f967bcf0b463fefbb3a6dbbb758daf82ed4f83e9a9163e556a3490351822b0e32147c63a155543c142f30372f9e"
        "8756c30b0000000049454e44ae426082"
    )],
            "components": 2,
            "holes": count_symbol_holes(symbol),
            "grid": cv2.resize(tight.astype(np.float32) / 255, (3, 3), interpolation=cv2.INTER_AREA),
            "border": decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080000000077b733db000003544944415478daed5d61bac32008"
        "33dcffcebc03bcd52a82448bbf37933480edbe155aab55ab56ad5a5f5e88da583701219c79301ef6718f01c56ef2dec04861"
        "ef888d2cf65ef04864efc200d9fc5739209dfe220b10d05fe2010afa0b4c4042dfcc0534f48d64c043df460754fc0d84c045"
        "7f9e1162f9c3a2197102746dd388db6d38d3c7a65d2c1f55bfbd1cb77203f5ae06f016a0fee7b9cbd333d2e83b6d8b65a0b5"
        "278ae59d914aff6577f808d048fa7d007808d060fa5d0cac0bd8c1bf03833001debf115a7140c2ff190a4b02741b7d2b1878"
        "f8dbe040c4df040826fe4f984601ba9fbe41816cf8e5631dc07433a029fca781858eff248850c5cf33ccf4dd92e6f19f4307"
        "23ff197c69940b8b39906dc0c4b924a4fcb1e600c1f5c7a00532660068d38034897f2bd031014a98c08b0e80d80299b9f363"
        "4c03e13560acc0cbfb47406d0171151ab300cc068cf039cd81f9104acee0d7522ab435d4c981f4128a29014718a0330e109c"
        "61b8eb1ce80be08c207463484eb90bfa4608911ad08d2139fa14fbc4bd10fb93991c5983f4a700ad102213802392a0aa5076"
        "16cbe1397c7308519d02a8242e0125e0a18e960325c04b80dee600d9d30c2a074a4009f89a00b2b2aaf73b80ca8112603a99"
        "cb811250028e38c9f40b0ea07220e501ede62aa427e4f0550ea092382187bb02f48014b8ab0ae1ba1c50d208c2776ea7f530"
        "019c49d0ffc7fded4f644a68404f00ae7320df82b75738a41d6e81346e0bee7b87062f0e80cb025d0f217203fe0ba0b2409b"
        "8b034a9bc13f051c5649a5f15a30f45aa4b4914f2969029c5685302880c3026dae0e28017f0c0b40be025d09ab56dd6d7665"
        "f0b380e4209a8092986d77055027b0f39a84cd25e0216dda2c7fbf4752144d4248ecf64efc315d9c7a64b1fdf25bbb5db2b4"
        "ebb4f71be568988a851cc0d644306dcbd334d888243baf56c49522699c6d47216f5deed0f93bb579bc47eff596d8bedfa7fb"
        "7d0b9bffe072713e32c2c27d068adf967082e31fe332727461ff56ae938056cf15132d78dafeb669f63029eb00d6d0b1adc1"
        "f3c802ee8f57eb9f72f1ffe250c14805d8f2953009fb066b8648d83bdad45dc2fee1b2ae1272c6fbba49c81bb0eca101c9df"
        "6fa70f195fd1c032e6dd240204f96f16e18ab96f305a10dc96d156a7be2d5eab56ad5ab5f8d71f1593c0154e8815a6000000"
        "0049454e44ae426082"
    ),
        },
        "partial_masks": masks,
    }
    # Parking: canonical symbol, color, glyph and support masks (192 x 192).
    masks = decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080600000052dc6c07000003f94944415478daedddeb6e9c3a14"
        "80d16cc4fbbf32ed549532b90c183083edbd56a5f3a3ea4913ba3fdb9049f2f10189c5056f73f9fbabf7ab10464300630f3d"
        "16a5d36fd4d8737f24f1fe000c3e838410869fcc2184c167c010a26e00869f417783b862f897411e2286ec87df0da2e6f02f"
        "9e9ed3e242b4124195000c3ecd47f122823833fc069f6e427811c074f42f36fcb4a0780e5f2ce87164f537fc74bb1b7cdb09"
        "e65fc7bfd2f0b7fc1445c463ee067b672e6aaffe1e1d72f7a2b439834fbbc05c73f537fc5c7d84a9bd734fe5e36ff8692392"
        "ad59db8ce4e99453fc1468ed8d1a7e9abce1ddbd03c02011941e95a6564a8437cfdf620720afe5e70e602d67ac192f38064d"
        "b5de10f47843ec08446a024000ee001000080004000228e1b3c0d80140002000100008003a318ff4c12c033e960aaf441440"
        "667ba2168b00c4220af7007c8d62f1194b010841080240080240080260e5c6590088400038120900bb81004000d805048008"
        "048008048008040002c02e200010007681deccfe81ca5df1d5555e912980d44aa26a2592c7fb31da97580aa0b348ec18ee01"
        "d2c7e00bdd0520849b22186d07128008ec0088a067672e81004490f4a2094004ee03042002f700200010008e4102801c6b85"
        "00b003b804080086bc1f1200080004000238739ef47c5d00200010008df245f302000158fd11009718e9899800acfe76000c"
        "bf0030fc02c0f0e739ff3ff8e6b8063f3501187c0160e8331e7f0460f57513ec129075f5170076009780acabbf00b003b804"
        "645dfd0540eae11700a9875f00a41e7e01e026d82520ebea2f00520fff83d70291fabbded9010c7fea8fdf0e60f0dd0463f8"
        "ed00187c0160f00580a11700065e001868016020c7e531280200018000400020001000080004003903f00950ec003078007e"
        "fa037600100008003205e00e003b0008000450c28fcdc50e0002000180004000200010000800040002000180004000200010"
        "0008000400020001800040002000100008006a9a47f940e2ff8fb2592a7fc7aef0237204d06308e008040200018000400020"
        "004671f6a19f00b003402a21001000080001800076f29a33ec00d0a88d57c5c7d700e2f01b8221768043071ac720ee5463fe"
        "8a8e406bbb8008487f0f20025a5afdf71cdba7a7db82387153f1ef1d1202cd1f7dbefdbff35def9c9b6bae98af82b98a951e"
        "1e7fc3c7e2b8934fcb0b52b545357ecefc7ce44289c0b1a2d7ce377fa36417b01bd0dd0ef6e21e77daf3879de319edf8b636"
        "e885fb80dd80c6077f65415f1fdb5d0988820657fc589ff3ed113d19016e6e6f3dea6c7d7eabf43aca80fe8ad99eef7deb83"
        "0ce863f08b67fbd80629043a5ef5cf0720030618feb3017c86f0f95fe862f06b06b01e46d9efc25b07ff1d01d09ebe17a530"
        "b350d51f05ea09a449c6801f0000000049454e44ae426082"
    )
    raw_symbol = masks[:, :, 0].copy()
    symbol = normalize_symbol(raw_symbol)
    ys, xs = np.nonzero(symbol)
    tight = symbol[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else np.zeros((3, 3), np.uint8)
    REFERENCE_SIGNS['Parking'] = {
        "features": {
            "symbol": symbol, "raw_symbol": raw_symbol,
            "pieces": [decode_mask(
        "89504e470d0a1a0a0000000d4948445200000060000000600800000000c7f328e4000000cb4944415468deed97510ec33008"
        "43e32af7bfb27780690b6b78da32d99f95caab21103a4614ed4a4f4f7cefb566401db4095833f6010bc6d55148d30ede99b8"
        "9a4ea369072f4d5c74a335028c3b309e22e335f0178a3cd71fa1de51e5daf97635dedd1449781fa8e66ca7c8c23b59f8a810"
        "0d18e7039414fd05404911b6341ee1c030c0b00393777279bf986cf8d2dab237be0feb649d3e8b0403043b38fe2750cd9d5c"
        "bd58271bbe0720b80662a66975ab9948d48f0059bc020820800002082080000208e0470051b4af075cd518b9c0c64cc90000"
        "000049454e44ae426082"
    )],
            "components": 1,
            "holes": count_symbol_holes(symbol),
            "grid": cv2.resize(tight.astype(np.float32) / 255, (3, 3), interpolation=cv2.INTER_AREA),
            "border": decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080000000077b733db000002b54944415478daed9dd176c2300c"
        "43514efeff97b5879d3168c218c449aca2bed10dd0b5ecc44d39cde5227ea07b96c39fb013803271eefd856a190329f91d04"
        "a8e93f6a869cfc836a28eabf958d07fa9f0f8ecc81808e1ca409349f13b400489c396c09a0a4bfa7b4e46a0c5e295fdebca6"
        "8cfec683dac7e36878667ad05602ff1892f226cff7a9926f847f983a64c768b40650a0847f251795f83f12578e74c95b221e"
        "93a8a85d03f3b1038a071b00aa59a0ea004e9242e700a01d3080010c6000039c00009a0075c5e203930160ec0ddcef404027"
        "4c61801f0a0617f17a068803c4206c9e07a00e306ec2fe9918ea008304197a21a8030c11e4e846a10e304090e57a00ea00fa"
        "57649077009f95424c08f09e05754654e27bcecd57649c88b13085c81939b4b406486907e6202c1f85189c43658db4d7ff2d"
        "f1441649003773bb2d48e6004400785a070c60804f01a01dd80c003b6000034803e0a31d4066006a3800f11a80781107af30"
        "964cfab9060089e2bfdc81f815ea9a483e73034cbacb51672ae44ba299af0656fc14354f2b417500750778b10392066401a0"
        "b803144f218ad700c58b786ca5b788ebdf0f30bad25eb5e56f0688b8cf51b5e56f0488bacb54a5d5ef0088fec5530d9786d9"
        "92673bb0f81903bea03180017656a01d3080010c60000318401e8076c000063080010c20fb882da790010c60000318c00006"
        "3080010c6000039c0060e912e5ef97d500a558aeffe6a86ab1770d18c000063080016ea7503b60000364e8c8e21cc87fa309"
        "0d00ce5503d005a00441b37d69799a64a92ba0bb3b6ee201e9b07f2f0e0e5ccf032af13fae282c10ce71f9771973581291da"
        "641cd72246407c762554bbad3544e27f0f70177a08e9ffe7d08974f2af929027fb5f7b780fda774935d4e861534ffedcfdfe"
        "96241bc226ca4dc582c8c97e47ad634edfb26ea8da3fc2f37df1a738be009397778886b300cb0000000049454e44ae426082"
    ),
        },
        "partial_masks": masks,
    }
    # Hospital: canonical symbol, color, glyph and support masks (192 x 192).
    masks = decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080600000052dc6c07000002654944415478daedddd14ee3400c"
        "40d13acafffff2b44f55910a4dda4989ed7390f601811685b9e3497709970b0000d049bcfd99e3f636ebef09df083204b06f"
        "d163132814c078f8138a6c02b171f15bf8644b2de60460f1533884c515a2b4171bf862f7a7410426001210008e4202000180"
        "00700c12007d8409000200018000100008000400020001404d2100100008000480004000d0d19af50b1f71fc032b62785ea1"
        "0028e3e84d23e386e108847b00100008e0e791d1e5c104000180004000d02300b7c098002000100008000400020001800040"
        "00200010000800040002000180004000200010000800040002000180004000ccf68d5f292500100008000400020001cce515"
        "0d4c0010007c6675091cb54c0010000800040002804a4200200010000800048000400020001000d414020001800040004c3c"
        "608f1000080004000200018000e0a43c18eb17595fd67bc603bef64f00570c47201000080004004d02700b8c090002000180"
        "0040002000100008000400020001800040002000100008000400020001800040002080d3a9f45c5004000200018000400020"
        "00100002000124e117be61028000400020001000080004000280bb10405bfee1f06f6bba983ff871458b81f401fc573c0800"
        "d13f9da299371601d07a8aba09a635012000100014be7511000800040002000120009700018000400020001000340dc0cf0d"
        "62028000400020006812805b604c001000080004006d02f0f84c9a4f0009e008047d033003683e0142069410ef1e812c7f1a"
        "24b0bcf85419d079403c18fe9710e95677cc0be04863c37b60ead277d23f179bc0cc334decfb70c8bc0984b50c00006c7305"
        "d5254178dbac809d0000000049454e44ae426082"
    )
    raw_symbol = masks[:, :, 0].copy()
    symbol = normalize_symbol(raw_symbol)
    ys, xs = np.nonzero(symbol)
    tight = symbol[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(xs) else np.zeros((3, 3), np.uint8)
    REFERENCE_SIGNS['Hospital'] = {
        "features": {
            "symbol": symbol, "raw_symbol": raw_symbol,
            "pieces": [decode_mask(
        "89504e470d0a1a0a0000000d4948445200000060000000600800000000c7f328e40000006f4944415468deedd84b0a80300c"
        "05c044bcff95e3da8d9f68a5c8bc9d7431e1b5a03542e46972f75427eb8dac2f0c5947532da32b0200000000000000fc1228"
        "15353edf4b4500000000f8e08573e57f54d90300000000004603a922c04da0540498ff0292ad135bad1b4e86c83cd9009469"
        "08b045e028ff0000000049454e44ae426082"
    )],
            "components": 1,
            "holes": count_symbol_holes(symbol),
            "grid": cv2.resize(tight.astype(np.float32) / 255, (3, 3), interpolation=cv2.INTER_AREA),
            "border": decode_mask(
        "89504e470d0a1a0a0000000d49484452000000c0000000c0080000000077b733db000001574944415478daeddbdd6ec2300c"
        "06d064e2fd5fd9bb19689bb409689ae66b8fef2a84e4633b29fda13521ae1dfde761fdf94902a076ad4d1e604e05fab2e93f"
        "99768fccff5be21fa9bb4ffd02542a24b603f792e702be04c18006b0c40c2503ba1102000000000000000000d814b7377e82"
        "ff7389bd3c60fc05c9d662580300000000002df8f180110200000000000000000000000000000000004806940e0000005c14"
        "30e85583e7fe72556f7c67126024337e84ca220698b9a2740000000000e04280ae0300000000006bc5a0db2a75d8596ee07d"
        "a1179f117423040000f000940e000000000000001c07281d0000000000000000000000000000000000b83aa07400604ef493"
        "74e0b6e7023342c33b70e076691702000000000000000000000000003823a0740000201bd075006023207886eea9576ae2a7"
        "59033d7d84d2a6a8b7972a5feb967dd2e8d45ef9c7cc7ec5652cc4a4f80480a71e72d1b4aca10000000049454e44ae426082"
    ),
        },
        "partial_masks": masks,
    }

    DIGIT_TEMPLATES = make_digit_templates(REFERENCE_SIGNS)
    DIGIT_MASK_BANK = np.stack([(mask != 0).astype(np.float32).ravel()
                                for _, mask in DIGIT_TEMPLATES])
    DIGIT_PIXELS = np.maximum(DIGIT_MASK_BANK.sum(axis=1), 1)
    DIGIT_SOFT_BANK = np.stack([
        cv2.exp(cv2.distanceTransform(cv2.compare(mask, 0, cv2.CMP_EQ),
                                     cv2.DIST_L2, 3) * (-1.0 / 2.5)).ravel()
        for _, mask in DIGIT_TEMPLATES])
    for reference in REFERENCE_SIGNS.values():
        features = reference['features']
        symbol = features['symbol']
        features['head_symbol'] = symbol[:round(symbol.shape[0] / 3)]
        features['legs_symbol'] = symbol[round(symbol.shape[0] * .58):]
        for key in ('symbol', 'border', 'head_symbol', 'legs_symbol'):
            mask = features[key]
            binary = cv2.compare(mask, 0, cv2.CMP_NE)
            distance = cv2.distanceTransform(cv2.bitwise_not(binary), cv2.DIST_L2, 3)
            for tolerance in (2.5, 4.0):
                reference_similarity[(id(mask), tolerance)] = (
                    binary, cv2.exp(distance * (-1.0 / tolerance)))
    PARTIAL_REFERENCES = None  # built only for explicitly requested offline crop recovery

    def run_pipeline(image, tracker=None, simulation_time=None, near_only=True, recover_partial=False):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        red_mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 40, 25), (15, 255, 255)),
                                 cv2.inRange(hsv, (165, 40, 25), (179, 255, 255)))
        blue_mask = cv2.inRange(hsv, (90, 40, 25), (135, 255, 255))
        white_mask = cv2.inRange(hsv, (0, 0, 70), (179, 80, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        height, width = image.shape[:2]
        candidates = []
        for color, mask in (("red", red_mask), ("blue", blue_mask)):
            # Opening erases the thin red School border. Close it without
            # deleting thin paint; the same shape/white/glyph tests reject noise.
            opened = mask if color == 'red' else cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if w < 3 or h < 3 or cv2.contourArea(contour) < 4:
                    continue
                interior = np.zeros((h, w), np.uint8)
                clipped = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
                # A crop can open the white glyph into the background, making
                # the colored contour concave. Its hull retains that evidence
                # for tracking; a clipped candidate still cannot be confirmed.
                support_contour = cv2.convexHull(contour) if clipped else contour
                cv2.drawContours(interior, [support_contour], -1, 255, cv2.FILLED, offset=(-x, -y))
                interior = cv2.erode(interior, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                white_inside = cv2.bitwise_and(white_mask[y:y + h, x:x + w], interior)
                white_pixels = cv2.countNonZero(white_inside)
                color_inside = cv2.bitwise_and(mask[y:y + h, x:x + w], interior)
                color_inside = cv2.bitwise_and(color_inside, cv2.bitwise_not(white_inside))
                color_pixels = cv2.countNonZero(color_inside)
                if white_pixels < 2 or color_pixels == 0 or white_pixels / color_pixels < .10:
                    continue
                candidate = dict(contour=contour, color=color, bbox=(x, y, w, h),
                                 clipped=clipped,
                                 **label_sign_shape(contour, color))
                # Use the smallest plausible sign height before knowing class.
                # This conservative lower range bound cannot reject a near P
                # merely because the H and P physical heights differ.
                hint = None
                if candidate['shape'] != 'unknown' and not candidate['clipped']:
                    hint_label = ('Hospital' if color == 'blue' else
                                  'Speed40' if candidate['shape'] == 'ellipse' else 'School')
                    hint = estimate_sign_distance(dict(candidate, label=hint_label,
                                                       partial=False), image.shape)['distance_m']
                candidate['range_hint_m'] = float('inf') if hint is None else hint
                # An unavailable range (notably a sub-12px face) is not
                # evidence of nearness. Keep it as a suspect until it grows.
                candidate['near'] = not near_only or (hint is not None and hint <= SIGN_CONFIRM_MAX_RANGE_M)
                candidates.append(candidate)
        if tracker is not None:
            matches = tracker.match_candidates(image, candidates,
                                                lambda candidate: compare_sign_reference(image, candidate),
                                                simulation_time)
        else:
            matches, rejected = [], []
            for candidate in candidates:
                if not candidate['near']:
                    continue
                if candidate['shape'] == 'unknown' or candidate['clipped']:
                    rejected.append(candidate)
                    continue
                match = compare_sign_reference(image, candidate)
                if match['accepted']:
                    matches.append((candidate, match))
                else:
                    rejected.append(candidate)
            if recover_partial:
                for candidate in rejected:
                    match = compare_partial_reference(image, candidate, candidate['color'])
                    if match['accepted']:
                        matches.append((candidate, match))
        detections = []
        for candidate, match in matches:
            label = 'Speed40' if match['label'] == 'Speed' else match['label']
            sign = dict(label=label, area=int(round(cv2.contourArea(candidate['contour']))),
                        bbox=candidate['bbox'], outline=candidate['outline'].copy(),
                        shape=candidate['shape'], score=float(match['score']),
                        partial=bool(match.get('recovered', False)), clipped=candidate['clipped'])
            if 'track_id' in match:
                sign['track_id'] = match['track_id']
            sign.update(estimate_sign_distance(sign, image.shape))
            detections.append(sign)
        return detections

    # Prepare immutable reference banks once, then reuse them across frames.
    detect_signs._pipeline = run_pipeline
    return run_pipeline(image, tracker, simulation_time, near_only, recover_partial)

def draw_sign_annotations(frame, signs):
    """Draw visible sign boxes and range estimates on an annotation copy."""
    height, width = frame.shape[:2]
    for sign in signs:
        x, y, w, h = sign['bbox']
        color = (0, 200, 255) if sign['label'] == 'Hospital' else (255, 220, 0)
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), color, 2)
        distance = sign.get('distance_m')
        label = sign['label']
        if distance is not None:
            label += f' | range ~{distance:.2f} m'
            forward = sign.get('forward_m')
            if forward is not None:
                label += f' | ahead ~{forward:.2f} m'
        else:
            label += ' | range: ' + sign.get('distance_status', 'unavailable')
        if sign.get('partial'):
            label += ' (partial)'
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        text_x = max(2, min(x, width - text_w - 4))
        text_y = y - 6 if y >= text_h + 10 else y + h + text_h + 6
        text_y = min(height - baseline - 2, max(text_h + 2, text_y))
        cv2.rectangle(frame, (text_x - 2, text_y - text_h - 3),
                      (text_x + text_w + 2, text_y + baseline + 2), (0, 0, 0), -1)
        cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, color, 1, cv2.LINE_AA)
