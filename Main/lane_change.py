"""Obstacle-triggered lane changes with forward lookahead before PID handoff."""

import numpy as np

if __package__:
    from .lane_detection import IMAGE_HEIGHT, IMAGE_WIDTH, LANE_LEFT, LANE_RIGHT, WHEELBASE, ground_to_image
else:
    from lane_detection import IMAGE_HEIGHT, IMAGE_WIDTH, LANE_LEFT, LANE_RIGHT, WHEELBASE, ground_to_image


LANE_CHANGE_TRIGGER_FORWARD_M = 0.50  # Obstacle-base distance forward from vehicle centre.
LANE_CHANGE_CURVE_TRIGGER_FORWARD_M = 0.75  # Earlier entry only for a confirmed obstacle on a visible bend.
LANE_CHANGE_CURVE_ANGLE_RAD = np.deg2rad(12.0)
LANE_CHANGE_CONFIRM_FRAMES = 2  # Reject a single-frame lane classification flicker.
LANE_CHANGE_WHEEL_RATE_RAD_S = 1.2  # Motor cap while steering into the destination lane.
LANE_CHANGE_CLEARANCE_M = 0.15  # Also check known destination obstacles this much farther ahead.
LANE_CHANGE_LOOKAHEAD_FORWARD_M = 0.35  # Goal forward of the rear axle, not at the vehicle's image row.
LANE_CHANGE_MIN_LOOKAHEAD_FORWARD_M = WHEELBASE + 0.12
LANE_CHANGE_STEERING_LIMIT_RAD = np.deg2rad(28.0)
LANE_CHANGE_STEERING_RATE_RAD_S = 0.35  # Gradual steering entry and unwinding (rad/s).
LANE_CHANGE_ENTRY_STEERING_RAD = np.deg2rad(18.0)  # Enter the destination while its centre is outside usable view.
LANE_CHANGE_SETTLE_ERROR_M = 0.005
LANE_CHANGE_SETTLE_HEADING_RAD = np.deg2rad(5.0)
LANE_CHANGE_SETTLE_FRAMES = 3
LANE_CHANGE_MAX_OBSERVATION_GAP_S = 0.25
LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD = np.deg2rad(15.0)
LANE_CHANGE_DESTINATION_MARGIN_M = 0.04  # Minimum depth into the destination beyond the divider.
LANE_CHANGE_DESTINATION_WIDTH_FRACTION = 0.35  # Centre is at half a lane width; require most of that crossing.
LANE_CHANGE_HANDOFF_HEADING_RAD = np.deg2rad(15.0)  # Allow the near-camera tangent's lead on a curved lane.
LANE_CHANGE_HANDOFF_HOLD_S = 0.40  # Alignment must persist in simulation time before PID takes over.
LANE_CHANGE_PID_SETTLE_ERROR_M = 0.006  # Release the P cap only when the uncapped term is already small.
LANE_CHANGE_PID_P_TERM_LIMIT_RAD = np.deg2rad(12.0)  # Gentle correction while old axle history catches up.


class ObstacleLaneChangeController:
    """Confirm, select the opposite lane, align, and stay in that lane.

    A selected lane remains latched through obstacle dropouts and after passing.
    No elapsed-time lane changes or simulator poses are used. Alignment is
    measured against the destination centreline, not the obstacle's image box.
    """

    def __init__(self):
        self.state = 'following'
        self.reason = 'following lane'
        self.source_lane = None
        self.target_lane = None
        self.active = False
        self.seeking_destination = False
        self.recovering = False
        self.destination_frames = 0
        self.handoff_ready_since = None
        self.stop_requested = False
        self.trigger_forward_m = None
        self.trigger_threshold_m = LANE_CHANGE_TRIGGER_FORWARD_M
        self.pending_position = None
        self.pending_frames = 0
        self.aligned_frames = 0
        self.previous_time = None
        self.steering_rad = None
        self.lookahead_point_m = None

    @property
    def speed_limit(self):
        return LANE_CHANGE_WHEEL_RATE_RAD_S if self.active or self.recovering else 3.0

    @property
    def pid_p_term_limit_rad(self):
        return LANE_CHANGE_PID_P_TERM_LIMIT_RAD if self.recovering else None

    @property
    def steering_rate_limit_rad_s(self):
        return LANE_CHANGE_STEERING_RATE_RAD_S if self.active or self.recovering else None

    def can_recover_speed(self, steering_rad):
        return ((self.active or self.recovering)
                and self.destination_frames >= LANE_CHANGE_SETTLE_FRAMES
                and abs(steering_rad) < LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD
                and not self.stop_requested)

    @staticmethod
    def _trigger_distance(obstacle):
        angle = obstacle.get('lane_curve_angle_rad', 0.)
        return (LANE_CHANGE_CURVE_TRIGGER_FORWARD_M
                if np.isfinite(angle) and abs(angle) >= LANE_CHANGE_CURVE_ANGLE_RAD
                else LANE_CHANGE_TRIGGER_FORWARD_M)

    def _approaching(self, obstacles):
        eligible = [item for item in obstacles
                    if self._nearby([item], 'same_lane', self._trigger_distance(item)) is not None]
        return min(eligible, key=lambda item: item['forward_m']) if eligible else None

    def _observe_destination(self, detection):
        offset = detection.get('observed_lane_offset_m')
        side = 1. if self.target_lane == LANE_LEFT else -1.
        width = detection.get('lane_width_m')
        minimum_depth = LANE_CHANGE_DESTINATION_MARGIN_M
        if isinstance(width, (int, float, np.number)) and np.isfinite(width):
            minimum_depth = max(minimum_depth, LANE_CHANGE_DESTINATION_WIDTH_FRACTION * width)
        observed = (detection.get('observed_lane') == self.target_lane
                    and isinstance(offset, (int, float, np.number)) and np.isfinite(offset)
                    and side * offset >= minimum_depth)
        self.destination_frames = self.destination_frames + 1 if observed else 0

    @staticmethod
    def _nearby(obstacles, lane, distance):
        candidates = []
        for obstacle in obstacles:
            forward = obstacle.get('forward_m')
            if (obstacle.get('lane') == lane
                    and isinstance(forward, (int, float, np.number))
                    and np.isfinite(forward) and 0 < forward <= distance):
                candidates.append(obstacle)
        return min(candidates, key=lambda item: item['forward_m']) if candidates else None

    def _clear_pending(self):
        self.pending_position = None
        self.pending_frames = 0

    def _aim_ahead(self, detection):
        """Aim at supported destination paint ahead, using front-axle geometry.

        For a rear turn radius R, a front-axle goal (x, y) lies on a circle
        satisfying x*x + y*y - 2*y*R = WHEELBASE**2. This adapts pursuit to
        the existing front-axle lane reference instead of tracking a rear-axle
        path and leaving an offset on corners.
        """
        self.steering_rad = self.lookahead_point_m = None
        path = np.asarray(detection.get('lane_path_m', []), dtype=float)
        if (path.ndim != 2 or path.shape[1] != 2 or len(path) < 4
                or not np.isfinite(path).all() or np.any(np.diff(path[:, 0]) <= 0)):
            return False
        forward = float(np.clip(LANE_CHANGE_LOOKAHEAD_FORWARD_M, path[0, 0], path[-1, 0]))
        if forward < LANE_CHANGE_MIN_LOOKAHEAD_FORWARD_M:
            return False  # Never fall back to a side-on target or extrapolate missing paint.
        left = float(np.interp(forward, path[:, 0], path[:, 1]))
        pixel = ground_to_image([[forward, left]])[0]
        if (not np.isfinite(pixel).all() or not 0 <= pixel[0] < IMAGE_WIDTH
                or not 0 <= pixel[1] < IMAGE_HEIGHT):
            return False  # Keep the entry phase until the destination aim is in view.
        denominator = forward**2 + left**2 - WHEELBASE**2
        self.steering_rad = float(np.clip(
            np.arctan2(2 * WHEELBASE * left, denominator),
            -LANE_CHANGE_STEERING_LIMIT_RAD, LANE_CHANGE_STEERING_LIMIT_RAD))
        self.lookahead_point_m = np.array([forward, left])
        return True

    @staticmethod
    def _road_visible(detection):
        if detection.get('valid', False) and not detection.get('lane_prediction_only', False):
            return True
        paths = [detection.get('divider_path_m', []), detection.get('divider_lookahead_path_m', [])]
        paths.extend(item.get('path', []) for item in detection.get('yellow_candidates', []))
        return any(np.asarray(path).ndim == 2 and len(path) >= 4 for path in paths)

    def _begin_entry(self, detection, camera_available):
        """Enter at a modest fixed angle; do not fabricate a destination centre."""
        self.active, self.seeking_destination = True, True
        self.recovering = False
        self.destination_frames = self.aligned_frames = 0
        self.handoff_ready_since = None
        self.lookahead_point_m = None
        if not camera_available or not self._road_visible(detection):
            self.state, self.reason = 'blocked', 'waiting for visible road during entry'
            self.steering_rad = None
            self.stop_requested = True
        else:
            self.state, self.reason = 'entering', '18-degree entry while acquiring destination centre'
            self.steering_rad = (LANE_CHANGE_ENTRY_STEERING_RAD if self.target_lane == LANE_LEFT
                                 else -LANE_CHANGE_ENTRY_STEERING_RAD)
            self.stop_requested = False
        return detection

    def _seek_destination(self, obstacles, detection, tracker, now, camera_available):
        if not camera_available or not self._road_visible(detection):
            return self._begin_entry(detection, camera_available)
        destination_label = 'same_lane' if detection.get('lane') == self.target_lane else 'opposite_lane'
        if self._nearby(obstacles, destination_label,
                        self.trigger_threshold_m + LANE_CHANGE_CLEARANCE_M) is not None:
            self.state, self.reason = 'blocked', 'destination obstacle during entry'
            self.stop_requested = True
            self.steering_rad = None
            return detection
        selected = tracker.select_lane(self.target_lane, detection) if detection.get('valid', False) else None
        if selected is not None and self._aim_ahead(selected):
            self.seeking_destination = False
            self.state, self.reason = 'changing', 'destination centre acquired; following lookahead'
            return selected
        # A tight historical offset may fail while a fresh target can already
        # be recovered from the visible divider and outside paint.
        fresh = tracker.reacquire_lane(self.target_lane, selected if selected is not None else detection, now)
        if fresh is not None and self._aim_ahead(fresh):
            self.seeking_destination = False
            self.state, self.reason = 'changing', 'destination centre reacquired from live paint'
            return fresh
        return self._begin_entry(fresh if fresh is not None else
                                 selected if selected is not None else detection, camera_available)

    def update(self, obstacles, detection, tracker, simulation_time, hold=False, steering_rad=None,
               camera_available=True):
        """Return PID input, and expose an additional motor cap/stop request.

        hold gives sign and external stops priority without cancelling an active
        lane change. A missing centre permits modest entry while road paint
        remains visible; known destination blockers still request a stop.
        """
        now = float(simulation_time)
        if not np.isfinite(now):
            self.stop_requested = True
            return detection
        if self.previous_time is not None:
            if now < self.previous_time:
                self.__init__()
            elif now == self.previous_time:
                return detection
            elif now - self.previous_time > LANE_CHANGE_MAX_OBSERVATION_GAP_S:
                self._clear_pending()
                self.aligned_frames = 0
                self.destination_frames = 0
                self.handoff_ready_since = None
        self.previous_time = now
        self.stop_requested = False
        if hold:
            self.steering_rad = self.lookahead_point_m = None
            self._clear_pending()
            self.aligned_frames = 0
            self.destination_frames = 0
            self.handoff_ready_since = None
            return detection
        if self.seeking_destination:
            return self._seek_destination(obstacles, detection, tracker, now, camera_available)
        if not detection.get('valid', False):
            if self.active and camera_available and self._road_visible(detection):
                return self._begin_entry(detection, camera_available)
            self.steering_rad = self.lookahead_point_m = None
            self._clear_pending()
            self.aligned_frames = 0
            self.destination_frames = 0
            self.handoff_ready_since = None
            self.stop_requested = self.active or self.recovering or self.state == 'blocked'
            return detection

        if self.recovering:
            self._observe_destination(detection)
            if self._approaching(obstacles) is not None:
                self.state, self.reason = 'blocked', 'destination obstacle during PID settling'
                self.stop_requested = True
                self.aligned_frames = 0
                return detection
            self.state, self.reason = 'settling', 'PID centring in destination lane'
            error = detection.get('lateral_error_m')
            centred = (isinstance(error, (int, float, np.number)) and np.isfinite(error)
                       and abs(error) <= LANE_CHANGE_PID_SETTLE_ERROR_M)
            self.aligned_frames = self.aligned_frames + 1 if centred else 0
            if self.aligned_frames >= LANE_CHANGE_SETTLE_FRAMES:
                self.recovering = False
                self.state, self.reason = 'following', 'destination lane retained'
            return detection

        if self.active:
            blocker = self._nearby(obstacles, 'same_lane', LANE_CHANGE_TRIGGER_FORWARD_M)
            if blocker is not None:
                self.state, self.reason = 'blocked', 'destination obstacle'
                self.stop_requested = True
                self.aligned_frames = 0
                self.handoff_ready_since = None
                return detection
            if not self._aim_ahead(detection):
                return self._begin_entry(detection, camera_available)
            self.state, self.reason = 'changing', 'aligning with destination'
            self._observe_destination(detection)
            error, heading = detection.get('lateral_error_m'), detection.get('heading_error_rad')
            aligned = (detection.get('lane') == self.target_lane
                       and isinstance(error, (int, float, np.number))
                       and isinstance(heading, (int, float, np.number))
                       and np.isfinite([error, heading]).all()
                       and abs(error) <= LANE_CHANGE_SETTLE_ERROR_M
                       # On a bend, the front-axle tangent matches steady steering,
                       # rather than requiring zero heading relative to the body.
                       and abs(heading - self.steering_rad) <= LANE_CHANGE_SETTLE_HEADING_RAD)
            self.aligned_frames = self.aligned_frames + 1 if aligned else 0
            actual_steering = self.steering_rad if steering_rad is None else steering_rad
            road_heading = detection.get('observed_lane_heading_rad')
            heading_aligned = (isinstance(road_heading, (int, float, np.number))
                               and np.isfinite(road_heading)
                               and abs(road_heading - actual_steering) <= LANE_CHANGE_HANDOFF_HEADING_RAD)
            crossed = (self.destination_frames >= LANE_CHANGE_SETTLE_FRAMES
                       and np.isfinite(actual_steering)
                       and abs(actual_steering) < LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD
                       and heading_aligned)
            ready = ((self.aligned_frames >= LANE_CHANGE_SETTLE_FRAMES or crossed)
                     and np.isfinite(actual_steering)
                     and abs(actual_steering) < LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD)
            if ready:
                if self.handoff_ready_since is None:
                    self.handoff_ready_since = now
            else:
                self.handoff_ready_since = None
            if (self.handoff_ready_since is not None
                    and now - self.handoff_ready_since >= LANE_CHANGE_HANDOFF_HOLD_S - 1e-9):
                self.active = False
                self.seeking_destination = False
                self.recovering = True
                self.steering_rad = self.lookahead_point_m = None
                self.aligned_frames = 0
                self.state, self.reason = 'settling', 'PID centring in destination lane'
            return detection

        obstacle = self._approaching(obstacles)
        if obstacle is None:
            self._clear_pending()
            if self.state == 'blocked':
                self.stop_requested = True
                self.reason = 'waiting for obstacle observation'
            return detection
        if detection.get('lane_prediction_only', False):
            self._clear_pending()
            self.state, self.reason = 'blocked', 'waiting for live lane geometry'
            self.stop_requested = True
            return detection
        left = obstacle.get('lateral_m', 0.)
        if not isinstance(left, (int, float, np.number)) or not np.isfinite(left):
            left = 0.
        position = np.array([obstacle['forward_m'], left])
        if self.pending_position is not None and np.linalg.norm(position - self.pending_position) <= .15:
            self.pending_frames += 1
        else:
            self.pending_frames = 1
        self.pending_position = position
        if self.pending_frames < LANE_CHANGE_CONFIRM_FRAMES:
            self.reason = 'confirming our-lane obstacle'
            self.stop_requested = self.state == 'blocked'
            return detection
        self.source_lane = detection.get('lane')
        if self.source_lane not in (LANE_LEFT, LANE_RIGHT):
            self.state, self.reason = 'blocked', 'lane identity unavailable'
            self.stop_requested = True
            return detection
        self.target_lane = LANE_RIGHT if self.source_lane == LANE_LEFT else LANE_LEFT
        self.trigger_forward_m = float(obstacle['forward_m'])
        self.trigger_threshold_m = self._trigger_distance(obstacle)
        blocker = self._nearby(obstacles, 'opposite_lane',
                               self.trigger_threshold_m + LANE_CHANGE_CLEARANCE_M)
        if blocker is not None:
            self.state, self.reason = 'blocked', 'opposite lane blocked'
            self.stop_requested = True
            return detection
        # Check forward support before changing the latched lane. The switch
        # changes perception's target; pursuit, not lateral PID, handles entry.
        if not self._aim_ahead(detection):
            self._clear_pending()
            return self._begin_entry(detection, camera_available)
        selected = tracker.select_lane(self.target_lane, detection)
        if selected is None:
            self._clear_pending()
            return self._begin_entry(detection, camera_available)
        self.active = True
        self.destination_frames = 0
        self.handoff_ready_since = None
        if not self._aim_ahead(selected):
            self._clear_pending()
            return self._begin_entry(selected, camera_available)
        self.state, self.reason = 'changing', 'aligning with destination'
        self.trigger_forward_m = float(obstacle['forward_m'])
        self.aligned_frames = 0
        self._clear_pending()
        return selected
