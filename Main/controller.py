"""Task 3 steering and sign-stop controllers."""

import csv
import time
from pathlib import Path

import numpy as np


# Driving and steering tuning.
CRUISE_WHEEL_RATE = 3  # Nominal motor command before turn-speed scaling (rad/s).
PID_KP = 30  # Lateral-error gain: steering radians per metre.
PID_KI = 0  # Integral gain: steering radians per metre-second; zero disables it.
PID_KD = 0.5  # Derivative gain: steering radians per metre/second.
HEADING_GAIN = 1  # Lane-heading feedback gain (rad/rad).
CURVATURE_FEEDFORWARD_GAIN = 0.0  # Additional curvature weight; tune with HEADING_GAIN.
PID_INTEGRAL_TERM_LIMIT_RAD = 0.08  # Maximum integral contribution to steering (rad).
STEERING_RATE_LIMIT_RAD_S = 1.5  # Maximum virtual steering-angle change per second (rad/s).

# Filtering and lane-measurement tuning.
ERROR_FILTER_TIME_S = 0.06  # Time constant for lateral-error and heading smoothing (s).
DERIVATIVE_FILTER_TIME_S = 0.10  # Time constant for derivative smoothing (s).
MAX_ERROR_EXTRAPOLATION_M = 0.12  # Default backward-extrapolation limit beyond observed paint (m).

# Missing-lane handling uses simulation time. The main loop applies the scale.
LANE_LOSS_HOLD_S = 0.15  # Briefly retain steering through isolated camera gaps.
LANE_LOSS_STOP_S = 0.40  # Ramp motor commands to zero by this age of the last valid lane.

# Stop policy tuning.
STOP_DURATION_S = 5.0  # Stationary waiting time, measured in simulation seconds.
STOP_DISTANCE_M = 0.20  # Target sign distance ahead of the vehicle centre (m).
STOP_SIGN_LABELS = ('Hospital', 'Parking')  # Sign classes that request a timed halt.
SIGN_STOP_ARM_RANGE_M = 1.0  # Maximum ground-plane range for committing to an approach (m).
SIGN_STOP_CONFIRM_FRAMES = 2  # Consecutive observations required to commit to a sign.
SIGN_STOP_MATCH_DISTANCE_M = 0.35  # Camera/odometry target-association tolerance (m).
SIGN_STOP_REARM_CLEAR_S = 0.5  # Required post-stop absence before re-arming (s).
STOP_BRAKE_LEAD_S = 0.15  # Allowance for coasting after the zero-speed command (s).

# Standstill confirmation tuning.
STOP_STILL_SPEED_M_S = 0.004  # Maximum observed ground-motion speed considered stationary (m/s).
STOP_STILL_CONFIRM_S = 0.20  # Continuous camera-confirmed stillness before starting the wait (s).
STOP_SETTLE_FALLBACK_S = 0.50  # Settling delay when camera motion cannot be measured (s).

# Fixed simulator signal name.
STOP_SIGNAL = 'NV_stop'  # External stop-request signal supplied by the simulator.

# Shared lane state and robot geometry; values are owned by lane_detection.py.
if __package__:
    from .lane_detection import LANE_HISTORY_MAX_GAP_S, LANE_UNKNOWN, TRACK_WIDTH, WHEELBASE, WHEEL_OFFSET, WHEEL_RADIUS_M
else:
    from lane_detection import LANE_HISTORY_MAX_GAP_S, LANE_UNKNOWN, TRACK_WIDTH, WHEELBASE, WHEEL_OFFSET, WHEEL_RADIUS_M

if __package__:
    from .sign_detection import HOSPITAL_STOP_DISTANCE_M, HOSPITAL_TURN_CONFIRM_RAD
else:
    from sign_detection import HOSPITAL_STOP_DISTANCE_M, HOSPITAL_TURN_CONFIRM_RAD


class SignStopController:
    """Approach -> brake -> wait -> depart, with per-label clearance latches.

    is_stopping is True for the whole committed approach and halt, then False
    on release. A completed label stays disarmed while visible. Brief misses,
    invalid camera frames, and losing a sign before the halt cannot re-arm it.
    All elapsed times come from the simulation. No simulator poses are read.
    """

    def __init__(self):
        if (not np.isfinite([STOP_DURATION_S, STOP_DISTANCE_M, HOSPITAL_STOP_DISTANCE_M]).all()
                or min(STOP_DURATION_S, STOP_DISTANCE_M, HOSPITAL_STOP_DISTANCE_M) <= 0):
            raise ValueError('Stop duration and sign-stop distances must be positive.')
        self.state = 'idle'
        self.is_stopping = False
        self.armed = dict.fromkeys(STOP_SIGN_LABELS, True)
        self.absent_since = dict.fromkeys(STOP_SIGN_LABELS)
        self.completed_positions = {}  # retain identity across post-stop detector gaps
        self.hospital_signs_seen = 0
        self.hospital_turn_rad = 0.0
        self.hospital_first_passed = False
        self.previous_time = None
        self.target_label = None
        self.target_forward_m = None
        self.target_lateral_m = None
        self.distance_source = 'unavailable'
        self.pending_label = None
        self.pending_position = None
        self.pending_frames = 0
        self.brake_started_at = None
        self.last_moving_at = None
        self.still_since = None
        self.hold_started_at = None
        self.standstill_source = 'unavailable'

    @property
    def stop_distance_m(self):
        """Forward stop target for the committed sign, from the vehicle centre."""
        return HOSPITAL_STOP_DISTANCE_M if self.target_label == 'Hospital' else STOP_DISTANCE_M

    @staticmethod
    def _position(sign):
        if sign.get('partial') or sign.get('clipped'):
            return None
        forward, left = sign.get('forward_m'), sign.get('lateral_m')
        if forward is None or left is None or not np.isfinite([forward, left]).all():
            return None
        return np.array([forward, left], dtype=float)

    def _advance_target(self, dt, wheel_rate, steering):
        """Move a remembered sign into the current vehicle-centre coordinates.

        Front wheel speed is radius * rad/s. A bicycle model also accounts for
        turning and the centre's half-wheelbase offset from the rear axle.
        This estimates motion from our commands; wheel slip/coasting are not
        measured, so an unseen sign's position remains approximate.
        """
        if (self.target_forward_m is None and not self.completed_positions) or dt <= 0:
            return
        wheel_speed = float(wheel_rate) * WHEEL_RADIUS_M
        rear_speed = wheel_speed * np.cos(steering)
        yaw = wheel_speed * np.sin(steering) / WHEELBASE * dt
        if self.hospital_signs_seen == 1:
            self.hospital_turn_rad += yaw
        sine, cosine = np.sin(yaw), np.cos(yaw)
        if abs(yaw) < 1e-8:
            dx, dy = rear_speed * dt, 0.0
        else:
            radius = rear_speed * dt / yaw
            dx, dy = radius * sine, radius * (1 - cosine)
        dx += WHEELBASE / 2 * (cosine - 1)
        dy += WHEELBASE / 2 * sine
        rotation = np.array([[cosine, sine], [-sine, cosine]])
        translation = np.array([dx, dy])
        if self.target_forward_m is not None:
            position = rotation @ (np.array([self.target_forward_m,
                                             self.target_lateral_m]) - translation)
            self.target_forward_m, self.target_lateral_m = map(float, position)
        for label, position in list(self.completed_positions.items()):
            position = rotation @ (position - translation)
            if label == 'Hospital' and self.hospital_signs_seen == 1 and position[0] < -0.05:
                self.hospital_first_passed = True
            if position[0] <= 0 and self.armed[label]:
                # Once cleared and passed, this identity no longer blocks a
                # later sign (or meeting the sign again on another lap).
                del self.completed_positions[label]
            else:
                self.completed_positions[label] = position

    def _rearm(self, signs, now, camera_available):
        for label in self.armed:
            if self.armed[label]:
                continue
            if label == 'Hospital':
                if self.hospital_signs_seen >= 2:
                    continue  # The one requested Hospital pickup is complete or committed.
                if (not self.hospital_first_passed
                        or abs(self.hospital_turn_rad) < HOSPITAL_TURN_CONFIRM_RAD):
                    self.absent_since[label] = None
                    continue
            completed = self.completed_positions.get(label)
            old_visible = False
            for sign in signs:
                if sign['label'] != label:
                    continue
                position = self._position(sign)
                if completed is None or position is None:
                    old_visible = True
                elif np.linalg.norm(position - completed) <= SIGN_STOP_MATCH_DISTANCE_M:
                    old_visible = True
                    self.completed_positions[label] = position
            if not camera_available or old_visible:
                self.absent_since[label] = None
            elif self.absent_since[label] is None:
                self.absent_since[label] = now
            elif now - self.absent_since[label] >= SIGN_STOP_REARM_CLEAR_S - 1e-9:
                self.armed[label] = True
        if self.state == 'departing' and self.armed[self.target_label]:
            self.state = 'idle'
            self.target_label = None
            self.target_forward_m = self.target_lateral_m = None

    def _acquire(self, signs):
        candidates = []
        for sign in signs:
            if not self.armed.get(sign['label'], False):
                continue
            position = self._position(sign)
            completed = self.completed_positions.get(sign['label'])
            if (position is not None and completed is not None
                    and np.linalg.norm(position - completed) <= SIGN_STOP_MATCH_DISTANCE_M):
                # Re-armed means a NEW sign may stop us, not that the old sign
                # becomes eligible again if detection flickers on departure.
                self.completed_positions[sign['label']] = position
                continue
            if (position is not None and position[0] > 0
                    and np.linalg.norm(position) <= SIGN_STOP_ARM_RANGE_M):
                candidates.append((sign['label'], position))
        if not candidates:
            self.pending_label, self.pending_position, self.pending_frames = None, None, 0
            return
        label, position = min(candidates, key=lambda candidate: candidate[1][0])
        if (label == self.pending_label and self.pending_position is not None
                and np.linalg.norm(position - self.pending_position)
                <= SIGN_STOP_MATCH_DISTANCE_M):
            self.pending_frames += 1
        else:
            self.pending_frames = 1
        self.pending_label, self.pending_position = label, position
        if self.pending_frames < SIGN_STOP_CONFIRM_FRAMES:
            return
        if label == 'Hospital':
            self.hospital_signs_seen += 1
            if self.hospital_signs_seen == 1:
                # Remember the first physical sign, then wait until it has been
                # passed and the vehicle has turned before admitting the next.
                self.completed_positions[label] = position.copy()
                self.armed[label] = False
                self.absent_since[label] = None
                self.state = 'waiting_second_hospital'
                self.pending_label, self.pending_position, self.pending_frames = None, None, 0
                return
        self.target_label = label
        self.target_forward_m, self.target_lateral_m = map(float, position)
        self.distance_source = 'camera'
        self.armed[label] = False
        self.absent_since[label] = None
        self.state, self.is_stopping = 'approaching', True
        self.hold_started_at = self.still_since = None
        self.standstill_source = 'unavailable'
        self.pending_label, self.pending_position, self.pending_frames = None, None, 0

    def update(self, signs, simulation_time, previous_wheel_rate, steering_rad=0.0,
               stationary=None, camera_available=True):
        """Return whether motors must halt now; never halt merely on detection.

        previous_wheel_rate must be the command actually sent for the elapsed
        interval, including zero during an external NV_stop. stationary is a
        camera-derived True/False, or None when there is insufficient evidence.
        """
        now = float(simulation_time)
        if self.previous_time is not None and now < self.previous_time:
            self.__init__()  # simulation restarted; old episode/timers are invalid
        dt = 0.0 if self.previous_time is None else now - self.previous_time
        self.previous_time = now
        self._advance_target(dt, previous_wheel_rate, steering_rad)
        if not self.is_stopping:
            self._rearm(signs, now, camera_available)
            self._acquire(signs if camera_available else [])
        if self.is_stopping:
            predicted = np.array([self.target_forward_m, self.target_lateral_m])
            matches = [self._position(sign) for sign in signs
                       if sign['label'] == self.target_label]
            matches = [position for position in matches if position is not None
                       and np.linalg.norm(position - predicted) <= SIGN_STOP_MATCH_DISTANCE_M]
            if matches:
                position = min(matches, key=lambda p: np.linalg.norm(p - predicted))
                self.target_forward_m, self.target_lateral_m = map(float, position)
                self.distance_source = 'camera'
            else:
                self.distance_source = 'wheel estimate'

        if self.state == 'approaching':
            speed = max(0.0, previous_wheel_rate) * WHEEL_RADIUS_M
            if self.target_forward_m <= self.stop_distance_m + speed * STOP_BRAKE_LEAD_S:
                self.state = 'braking'
                self.brake_started_at = self.last_moving_at = now
                self.still_since = self.hold_started_at = None
                return True
        if self.state in ('braking', 'holding'):
            if stationary is False:
                self.state = 'braking'
                self.last_moving_at = now
                self.still_since = self.hold_started_at = None
            elif self.state == 'braking':
                if stationary is True:
                    if self.still_since is None:
                        self.still_since = now
                    settled = now - self.still_since >= STOP_STILL_CONFIRM_S - 1e-9
                    source = 'camera'
                else:
                    self.still_since = None
                    settled = now - self.last_moving_at >= STOP_SETTLE_FALLBACK_S - 1e-9
                    source = 'settling estimate'
                if settled:
                    self.state = 'holding'
                    self.hold_started_at = now
                    self.standstill_source = source
            if (self.state == 'holding'
                    and now - self.hold_started_at >= STOP_DURATION_S - 1e-9):
                self.state, self.is_stopping = 'departing', False
                self.completed_positions[self.target_label] = np.array([
                    self.target_forward_m, self.target_lateral_m])
                # Absence during approach/hold must not count as post-stop clearance.
                self.absent_since[self.target_label] = None
                return False
            return True
        return False

def ackermann_wheel_angles(steering):
    """Split a virtual bicycle steering angle into left/right wheel angles, radians."""
    half_track = TRACK_WIDTH / 2 - WHEEL_OFFSET
    tangent = np.tan(steering)
    left = np.arctan2(WHEELBASE * tangent, WHEELBASE - half_track * tangent)
    right = np.arctan2(WHEELBASE * tangent, WHEELBASE + half_track * tangent)
    return float(left), float(right)

class PIDHeadingController:
    """Compute steering targets; main applies the perception speed multiplier.

    Inputs are front-axle cross-track error in metres and centreline heading in
    radians. Positive values request left steering. During brief gaps, hold
    steering without integrating missing data; prolonged gaps brake and centre.
    """

    DEBUG_COLUMNS = (
        'time_s', 'position_error_m', 'heading_error_rad', 'lane_center_missing', 'stop_requested',
        'measurement_source', 'selection_reason',
        'observed_lane', 'observed_lane_offset_m', 'observed_lane_heading_rad',
        'lane_change_state', 'lane_change_reason', 'lane_change_trigger_forward_m',
        'lane_fit_model', 'lane_prediction_only', 'axle_reference',
        'parallel_constraint_used', 'divider_normal_source', 'yellow_normal_source',
        'lane_observation_age_s', 'geometry_age_s', 'position_std_m',
        'divider_position_error_m', 'divider_heading_error_rad', 'divider_extrapolation_m',
        'yellow_position_error_m', 'yellow_heading_error_rad', 'yellow_extrapolation_m',
        'divider_fit_model', 'divider_fit_rmse_m', 'yellow_fit_model', 'yellow_fit_rmse_m',
        'filtered_position_error_m', 'filtered_heading_error_rad',
        'p_term_rad', 'i_term_rad', 'd_term_rad', 'heading_term_rad', 'curvature_term_rad',
        'requested_steering_rad', 'steering_rad', 'left_target_rad', 'right_target_rad',
        'perception_speed_scale', 'lane_gap_s', 'control_mode',
        'kp', 'ki', 'kd', 'heading_gain', 'cruise_wheel_rate_rad_s')

    def __init__(self, debug_log_path=Path(__file__).with_name('controller_errors.csv'),
                 nominal_wheel_rate=CRUISE_WHEEL_RATE):
        # A new controller starts a fresh run; reset() must not truncate the log.
        # Pass None to disable logging, or a custom path for independent runs.
        self.debug_log_path = Path(debug_log_path) if debug_log_path is not None else None
        if self.debug_log_path is not None:
            with self.debug_log_path.open('w', newline='', encoding='utf-8') as stream:
                csv.DictWriter(stream, fieldnames=self.DEBUG_COLUMNS).writeheader()
        self.nominal_wheel_rate = float(nominal_wheel_rate)
        self.reset()

    def _log_errors(self, detection, stop_requested, simulation_time, angles):
        """Record raw input provenance AND the output computed for this update.

        Position uses vehicle-minus-centre at the front axle; heading stays
        left positive. Missing input errors are blank, never fabricated zeros.
        Candidate position errors use the same sign as the main position column.
        Joint targets are commands, not measured joint positions.
        """
        if self.debug_log_path is None:
            return
        detection = detection if isinstance(detection, dict) else {}
        valid = bool(detection.get('valid', False))
        def finite(value):
            return (float(value) if isinstance(value, (int, float, np.number))
                    and np.isfinite(value) else None)
        lateral = finite(detection.get('lateral_error_m')) if valid else None
        heading = finite(detection.get('heading_error_rad')) if valid else None
        missing = not valid or lateral is None or heading is None
        row = dict(time_s=simulation_time,
                   position_error_m=None if missing else -lateral,
                   heading_error_rad=None if missing else heading,
                   lane_center_missing=int(missing), stop_requested=int(stop_requested),
                   measurement_source=detection.get('measurement_source', 'unavailable'),
                   selection_reason=detection.get('selection_reason', ''),
                   observed_lane=detection.get('observed_lane', 'unknown'),
                   observed_lane_offset_m=finite(detection.get('observed_lane_offset_m')),
                   observed_lane_heading_rad=finite(detection.get('observed_lane_heading_rad')),
                   lane_change_state=detection.get('lane_change_state', ''),
                   lane_change_reason=detection.get('lane_change_reason', ''),
                   lane_change_trigger_forward_m=finite(detection.get('lane_change_trigger_forward_m')),
                   lane_fit_model=detection.get('lane_fit_model', ''),
                   lane_prediction_only=int(bool(detection.get('lane_prediction_only', False))),
                   axle_reference=detection.get('axle_reference', ''),
                   parallel_constraint_used=int(bool(detection.get('parallel_constraint_used', False))),
                   lane_observation_age_s=finite(detection.get('lane_observation_age_s')),
                   geometry_age_s=finite(detection.get('geometry_age_s')),
                   position_std_m=finite(detection.get('position_std_m')),
                   filtered_position_error_m=None if self.filtered_error is None else -self.filtered_error,
                   filtered_heading_error_rad=self.filtered_heading,
                   p_term_rad=self.p_term, i_term_rad=self.i_term, d_term_rad=self.d_term,
                   heading_term_rad=self.heading_term, curvature_term_rad=self.curvature_term,
                   requested_steering_rad=self.requested_steering_rad, steering_rad=self.steering_rad,
                   left_target_rad=angles[0], right_target_rad=angles[1],
                   perception_speed_scale=self.perception_speed_scale,
                   lane_gap_s=self.lane_gap_s, control_mode=self.mode,
                   kp=PID_KP, ki=PID_KI, kd=PID_KD, heading_gain=HEADING_GAIN,
                   cruise_wheel_rate_rad_s=self.nominal_wheel_rate)
        for name in ('divider', 'yellow'):
            candidate = detection.get('lane_candidates', {}).get(name, {})
            error = finite(candidate.get('lateral_error_m'))
            row[name + '_position_error_m'] = None if error is None else -error
            row[name + '_heading_error_rad'] = finite(candidate.get('heading_error_rad'))
            row[name + '_extrapolation_m'] = finite(candidate.get('extrapolation_m'))
            row[name + '_fit_model'] = candidate.get('fit_model', '')
            row[name + '_fit_rmse_m'] = finite(candidate.get('fit_rmse_m'))
            row[name + '_normal_source'] = candidate.get('normal_source', '')
        # Close after every row so logs survive interruptions and are readable live.
        with self.debug_log_path.open('a', newline='', encoding='utf-8') as stream:
            csv.DictWriter(stream, fieldnames=self.DEBUG_COLUMNS).writerow(row)

    def reset(self):
        """Reset PID history for a new run or an explicit stop request."""
        self.previous_time = None
        self.last_measurement_time = None
        self.previous_lane = None
        self.previous_error = None
        self.filtered_error = None
        self.filtered_heading = None
        self.derivative = 0.0
        self.integral = 0.0
        self.steering_rad = 0.0
        self.p_term = 0.0
        self.i_term = 0.0
        self.d_term = 0.0
        self.heading_term = 0.0
        self.curvature_term = 0.0
        self.filtered_curvature = None
        self.mode = 'initializing'
        self.previous_source = None
        self.perception_speed_scale = 0.0
        self.requested_steering_rad = 0.0
        self.lane_gap_s = 0.0

    def compute(self, detection, stop_requested, simulation_time=None,
                steering_override_rad=None, steering_rate_limit_rad_s=None, p_term_limit_rad=None,
                lane_entry=False):
        """Return wheel-angle targets; expose a perception speed scale for main."""
        now = time.monotonic() if simulation_time is None else float(simulation_time)
        angles = self._compute(detection, stop_requested, now, steering_override_rad,
                               steering_rate_limit_rad_s, p_term_limit_rad, lane_entry)
        self._log_errors(detection, stop_requested, now, angles)
        return angles

    def _compute_lane_entry(self, detection, requested, now, rate_limit):
        """Apply explicit low-speed entry steering without inventing lane errors.

        The lane-change state machine authorizes this only with visible road
        paint and no known destination blocker. Raw missing-centre errors stay
        missing in the log; normal missing-lane braking remains unchanged.
        """
        half_track = TRACK_WIDTH / 2 - WHEEL_OFFSET
        limit = float(np.arctan(WHEELBASE / (WHEELBASE / np.tan(np.pi / 4) + half_track)))
        desired = float(np.clip(requested, -limit, limit))
        dt = 0. if self.previous_time is None else now - self.previous_time
        rate = STEERING_RATE_LIMIT_RAD_S
        if rate_limit is not None and np.isfinite(rate_limit) and rate_limit > 0:
            rate = min(rate, rate_limit)
        if 0 < dt <= .5:
            change = rate * dt
            desired = float(np.clip(desired, self.steering_rad - change, self.steering_rad + change))
        self.requested_steering_rad, self.steering_rad = float(requested), desired
        self.integral = self.derivative = 0.
        self.p_term = self.i_term = self.d_term = self.heading_term = self.curvature_term = 0.
        self.filtered_error = self.filtered_heading = self.filtered_curvature = None
        if detection.get('valid', False):
            error, heading = detection.get('lateral_error_m'), detection.get('heading_error_rad')
            if (isinstance(error, (int, float, np.number))
                    and isinstance(heading, (int, float, np.number))
                    and np.isfinite([error, heading]).all()):
                self.filtered_error, self.filtered_heading = float(error), float(heading)
                self.last_measurement_time = now
        self.lane_gap_s = (0. if self.last_measurement_time is None else
                           max(0., now - self.last_measurement_time))
        self.previous_error = None
        self.previous_lane = detection.get('lane', LANE_UNKNOWN)
        self.previous_source = detection.get('measurement_source')
        self.previous_time = now
        self.perception_speed_scale = 1.0  # Entry motor cap remains enforced by main.
        self.mode = 'lane_change_entry'
        return ackermann_wheel_angles(desired)

    def _compute(self, detection, stop_requested, simulation_time,
                 steering_override_rad=None, steering_rate_limit_rad_s=None, p_term_limit_rad=None,
                 lane_entry=False):
        if stop_requested:
            self.reset()
            self.mode = 'stopped'
            return 0.0, 0.0
        if simulation_time is None:
            now = time.monotonic()
        else:
            now = float(simulation_time)
        if (lane_entry and isinstance(detection, dict)
                and isinstance(steering_override_rad, (int, float, np.number))
                and np.isfinite([now, steering_override_rad]).all()):
            return self._compute_lane_entry(detection, steering_override_rad, now,
                                            steering_rate_limit_rad_s)
        usable = isinstance(detection, dict) and detection.get('valid', False)
        if usable:
            error = detection.get('lateral_error_m')
            heading = detection.get('heading_error_rad')
            usable = (isinstance(error, (int, float, np.number))
                      and isinstance(heading, (int, float, np.number))
                      and np.isfinite([error, heading]).all())
        if steering_override_rad is not None:
            usable = (usable and isinstance(steering_override_rad, (int, float, np.number))
                      and np.isfinite(steering_override_rad))
        if not usable or not np.isfinite(now):
            # A zero-speed command here used to trap the car in the same image.
            # Allow a brief moving gap, then brake instead of holding lock forever.
            self.p_term = self.i_term = self.d_term = self.heading_term = 0.0
            self.curvature_term = self.derivative = 0.0
            if not np.isfinite(now) or self.last_measurement_time is None:
                self.perception_speed_scale = 0.0
                self.mode = 'awaiting_lane'
                self.requested_steering_rad = self.steering_rad
                if np.isfinite(now):
                    self.previous_time = now
                return ackermann_wheel_angles(self.steering_rad)
            self.lane_gap_s = max(0.0, now - self.last_measurement_time)
            observation_age = detection.get('lane_observation_age_s') if isinstance(detection, dict) else None
            if isinstance(observation_age, (int, float, np.number)) and np.isfinite(observation_age):
                self.lane_gap_s = max(self.lane_gap_s, float(observation_age))
            self.perception_speed_scale = (0.0 if self.lane_gap_s >= LANE_LOSS_STOP_S - 1e-9
                                           else max(0.0, 1.0 - self.lane_gap_s / LANE_LOSS_STOP_S))
            if self.lane_gap_s > LANE_LOSS_HOLD_S + 1e-9:
                dt = max(0.0, min(now - self.previous_time, 0.1))
                change = STEERING_RATE_LIMIT_RAD_S * dt
                self.steering_rad = float(np.sign(self.steering_rad)
                                          * max(0.0, abs(self.steering_rad) - change))
            self.mode = ('holding_last_steering' if self.lane_gap_s <= LANE_LOSS_HOLD_S + 1e-9
                         else 'lane_lost_braking' if self.perception_speed_scale > 0
                         else 'lane_lost_stopped')
            self.requested_steering_rad = self.steering_rad
            self.previous_time = now
            return ackermann_wheel_angles(self.steering_rad)

        error, heading = float(error), float(heading)
        curvature = detection.get('curvature_m_inv')
        has_curvature = curvature is not None and np.isfinite(curvature)
        lane = detection.get('lane', LANE_UNKNOWN)
        source = detection.get('measurement_source')
        dt = 0.0 if self.previous_time is None else now - self.previous_time
        fresh = (self.previous_error is None or lane != self.previous_lane
                 or (self.mode == 'lane_change' and steering_override_rad is None)
                 or source != self.previous_source or detection.get('measurement_reset', False)
                 or dt <= 0 or dt > 0.5 or self.last_measurement_time is None
                 or now - self.last_measurement_time > LANE_HISTORY_MAX_GAP_S)
        reacquired = self.mode != 'tracking'
        if fresh:
            self.filtered_error = error
            self.filtered_heading = heading
            self.derivative = 0.0
            self.integral = 0.0
            self.filtered_curvature = float(curvature) if has_curvature else None
        else:
            alpha = dt / (ERROR_FILTER_TIME_S + dt)
            self.filtered_error += alpha * (error - self.filtered_error)
            self.filtered_heading += alpha * (heading - self.filtered_heading)
            if has_curvature:
                if self.filtered_curvature is None:
                    self.filtered_curvature = float(curvature)
                else:
                    self.filtered_curvature += alpha * (curvature - self.filtered_curvature)
            else:
                self.filtered_curvature = None
            raw_derivative = 0.0 if reacquired else (self.filtered_error - self.previous_error) / dt
            derivative_alpha = dt / (DERIVATIVE_FILTER_TIME_S + dt)
            self.derivative += derivative_alpha * (raw_derivative - self.derivative)

        half_track = TRACK_WIDTH / 2 - WHEEL_OFFSET
        steering_limit = float(np.arctan(
            WHEELBASE / (WHEELBASE / np.tan(np.pi / 4) + half_track)))
        if steering_override_rad is not None:
            # Lane changes follow a forward goal. Feeding the full adjacent-lane
            # offset into normal lateral PID saturates the P term during entry.
            self.integral = self.derivative = 0.0
            self.p_term = self.i_term = self.d_term = self.heading_term = self.curvature_term = 0.0
            self.requested_steering_rad = float(steering_override_rad)
            desired = float(np.clip(steering_override_rad, -steering_limit, steering_limit))
        else:
            candidate_integral = self.integral
            if PID_KI > 0 and dt > 0 and not fresh:
                integral_limit = PID_INTEGRAL_TERM_LIMIT_RAD / PID_KI
                candidate_integral = float(np.clip(
                    self.integral + self.filtered_error * dt,
                    -integral_limit, integral_limit))
            self.p_term = PID_KP * self.filtered_error
            if p_term_limit_rad is not None and np.isfinite(p_term_limit_rad) and p_term_limit_rad > 0:
                self.p_term = float(np.clip(self.p_term, -p_term_limit_rad, p_term_limit_rad))
            self.d_term = PID_KD * self.derivative
            self.curvature_term = 0.0
            heading_gain = HEADING_GAIN
            if self.filtered_curvature is not None:
                # For a front axle following a circle, sin(delta) = wheelbase / R.
                sine = float(np.clip(WHEELBASE * self.filtered_curvature,
                                      -np.sin(steering_limit), np.sin(steering_limit)))
                self.curvature_term = CURVATURE_FEEDFORWARD_GAIN * float(np.arcsin(sine))
            else:
                heading_gain += CURVATURE_FEEDFORWARD_GAIN
            self.heading_term = heading_gain * self.filtered_heading
            base = self.p_term + self.d_term + self.heading_term + self.curvature_term
            requested = base + PID_KI * candidate_integral
            self.requested_steering_rad = float(requested)
            if (abs(requested) <= steering_limit
                    or (requested > steering_limit and self.filtered_error < 0)
                    or (requested < -steering_limit and self.filtered_error > 0)):
                self.integral = candidate_integral
            self.i_term = PID_KI * self.integral
            desired = float(np.clip(base + self.i_term, -steering_limit, steering_limit))
        if dt > 0 and dt <= 0.5:
            rate_limit = STEERING_RATE_LIMIT_RAD_S
            if (steering_rate_limit_rad_s is not None
                    and np.isfinite(steering_rate_limit_rad_s) and steering_rate_limit_rad_s > 0):
                rate_limit = min(rate_limit, steering_rate_limit_rad_s)
            maximum_change = rate_limit * dt
            desired = float(np.clip(desired, self.steering_rad - maximum_change,
                                     self.steering_rad + maximum_change))
        self.steering_rad = desired
        self.previous_error = self.filtered_error
        self.previous_lane = lane
        self.previous_source = source
        speed_scale = detection.get('perception_speed_scale', 1.0)
        self.perception_speed_scale = (float(np.clip(speed_scale, 0., 1.))
                                       if isinstance(speed_scale, (int, float, np.number))
                                       and np.isfinite(speed_scale) else 0.)
        self.lane_gap_s = 0.0
        self.previous_time = now
        self.last_measurement_time = now
        self.mode = 'lane_change' if steering_override_rad is not None else 'tracking'
        return ackermann_wheel_angles(desired)
