"""Task 3 simulation loop and annotated recording."""

import argparse
import sys
import time
from pathlib import Path
from queue import Queue
from threading import Thread

import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


# Run and performance tuning.
PARKING_FINISH_DISTANCE_M = 0.80  # Finish at this estimated vehicle-centre range to a Parking sign (m).
OPENCV_THREADS = 4  # OpenCV worker-thread limit for camera processing.

# Recording configuration.
DEBUG_SHOW_VIDEO_STREAM = True  # Enable saving annotated camera frames to video.
VIDEO_QUEUE_FRAMES = 4  # Maximum queued frames before the encoder applies backpressure.
VIDEO_OUTPUT_PATH = Path(__file__).resolve().parent.parent / 'task3_annotated.mp4'  # Recorded video destination.

# Fixed scene object paths; these must match the simulator hierarchy.
VISION_SENSOR = '/Niti_Vahan/Camera_joint/Cuboid/visionSensor'  # Front camera sensor.
STEER_LEFT = '/steeringLeft'  # Left front steering joint.
STEER_RIGHT = '/steeringRight'  # Right front steering joint.
MOTOR_LEFT = '/motorLeft'  # Left drive motor joint.
MOTOR_RIGHT = '/motorRight'  # Right drive motor joint.

# Shared controller, perception and geometry imports.
if __package__:
    from .controller import CRUISE_WHEEL_RATE, PIDHeadingController, STOP_DISTANCE_M, STOP_DURATION_S, STOP_SIGNAL, STOP_SIGN_LABELS, SignStopController
else:
    from controller import CRUISE_WHEEL_RATE, PIDHeadingController, STOP_DISTANCE_M, STOP_DURATION_S, STOP_SIGNAL, STOP_SIGN_LABELS, SignStopController

if __package__:
    from .lane_detection import CameraStandstillDetector, IMAGE_HEIGHT, IMAGE_WIDTH, LaneTracker, TRACK_WIDTH, WHEELBASE, WHEEL_OFFSET, WHEEL_RADIUS_M, detect_lane, draw_heading_direction, ground_to_image
else:
    from lane_detection import CameraStandstillDetector, IMAGE_HEIGHT, IMAGE_WIDTH, LaneTracker, TRACK_WIDTH, WHEELBASE, WHEEL_OFFSET, WHEEL_RADIUS_M, detect_lane, draw_heading_direction, ground_to_image

if __package__:
    from .sign_detection import HOSPITAL_STOP_DISTANCE_M, SignTracker, SpeedLimitController, detect_signs, draw_sign_annotations
else:
    from sign_detection import HOSPITAL_STOP_DISTANCE_M, SignTracker, SpeedLimitController, detect_signs, draw_sign_annotations

if __package__:
    from .obstacle_detection import detect_obstacles, draw_obstacle_annotations
    from .lane_change import LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD, ObstacleLaneChangeController
else:
    from obstacle_detection import detect_obstacles, draw_obstacle_annotations
    from lane_change import LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD, ObstacleLaneChangeController


def connect_and_locate():
    """Connect to CoppeliaSim and resolve the camera and joint handles once."""
    try:
        client = RemoteAPIClient()
        sim = client.require('sim')
        sim.getSimulationTime()
    except Exception as error:
        raise ConnectionError(
            'Could not connect to CoppeliaSim. Open a Task 3 scene and '
            'check that the ZMQ Remote API is available.'
        ) from error

    object_paths = {
        'vision_sensor': VISION_SENSOR,
        'steer_left': STEER_LEFT,
        'steer_right': STEER_RIGHT,
        'motor_left': MOTOR_LEFT,
        'motor_right': MOTOR_RIGHT,
    }
    handles = {}
    for name, path in object_paths.items():
        try:
            handles[name] = sim.getObject(path)
        except Exception as error:
            raise RuntimeError(
                f'Could not find scene object "{path}". '
                'Check that a Task 3 scene is open.'
            ) from error

    return sim, handles

def wait_for_simulation(sim):
    """Wait for the user or evaluator to start the simulation."""
    print('Waiting for simulation. Press Play in CoppeliaSim.')
    advancing_states = (sim.simulation_advancing_firstafterstop,
                        sim.simulation_advancing_running)
    while sim.getSimulationState() not in advancing_states:
        time.sleep(0.05)

def read_frame(sim, handles, timings=None):
    """Return an upright BGR camera frame, or None if no image is ready."""
    sensor = handles['vision_sensor']
    started = time.perf_counter()
    sim.handleVisionSensor(sensor)
    if timings is not None:
        timings['render'] = time.perf_counter() - started
    started = time.perf_counter()
    image, resolution = sim.getVisionSensorImg(sensor, 0)
    if timings is not None:
        timings['transfer'] = time.perf_counter() - started
        timings['decode'] = 0.0
    if len(image) == 0:
        return None

    # The sensor supplies bottom-up RGB pixels; OpenCV expects upright BGR.
    started = time.perf_counter()
    width, height = resolution
    frame = np.frombuffer(image, dtype=np.uint8).reshape((height, width, 3))
    frame = cv2.flip(frame, 0)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if timings is not None:
        timings['decode'] = time.perf_counter() - started
    return frame

def drive(sim, handles, left_angle, right_angle, speed):
    """Set front steering angles (rad) and both drive motor speeds (rad/s)."""
    sim.setJointTargetPosition(handles['steer_left'], float(left_angle))
    sim.setJointTargetPosition(handles['steer_right'], float(right_angle))
    sim.setJointTargetVelocity(handles['motor_left'], float(speed))
    sim.setJointTargetVelocity(handles['motor_right'], float(speed))

def stop_motors(sim, handles):
    """Command zero speed without changing the steering angles."""
    sim.setJointTargetVelocity(handles['motor_left'], 0.0)
    sim.setJointTargetVelocity(handles['motor_right'], 0.0)

def parking_finish_requested(signs):
    """Finish only for a confirmed, fully visible Parking sign with a usable range."""
    return any(sign.get('label') == 'Parking'
               and not sign.get('partial') and not sign.get('clipped')
               and isinstance(sign.get('distance_m'), (int, float, np.number))
               and np.isfinite(sign['distance_m'])
               and 0 < sign['distance_m'] <= PARKING_FINISH_DISTANCE_M
               for sign in signs)

def commanded_motor_rate(controller, stop_requested, cruise_wheel_rate=CRUISE_WHEEL_RATE,
                         speed_limit=3.0, recover_lane_change_speed=False):
    """Combine turn-speed scaling, stop policy and bounded perception braking."""
    if stop_requested:
        return 0.0
    half_track = TRACK_WIDTH / 2 - WHEEL_OFFSET
    steering_limit = float(np.arctan(
        WHEELBASE / (WHEELBASE / np.tan(np.pi / 4) + half_track)))
    turn_fraction = float(np.clip(abs(controller.steering_rad) / steering_limit, 0.0, 1.0))
    gentle_recovery = (recover_lane_change_speed
                       and abs(controller.steering_rad) < LANE_CHANGE_SPEED_RECOVERY_ANGLE_RAD)
    turn_scale = 1.0 if gentle_recovery else 1.0 - 0.5 * turn_fraction
    speed = min(cruise_wheel_rate, speed_limit) * turn_scale
    return float(speed * np.clip(controller.perception_speed_scale, 0.0, 1.0))


def log_frame(frame_number, simulation_time, detection, control, stop_requested,
              controller=None):
    """Log centre coordinates, front-axle errors and separate PID/heading terms."""
    left_angle, right_angle, speed = control
    error = detection.get('lateral_error_m')
    heading = detection.get('heading_error_rad')
    error_text = '' if error is None else f'{error:.6f}'
    heading_text = '' if heading is None else f'{heading:.6f}'
    raw_heading = detection.get('raw_heading_error_rad')
    raw_text = '' if raw_heading is None else f'{raw_heading:.6f}'
    filtered_text = ''
    curvature_text = ''
    if controller is not None and controller.filtered_heading is not None:
        filtered_text = f'{controller.filtered_heading:.6f}'
        curvature_text = f'{controller.curvature_term:.6f}'
    terms = ',,,,,'
    if controller is not None:
        terms = (f'{controller.p_term:.6f},{controller.i_term:.6f},'
                 f'{controller.d_term:.6f},{controller.heading_term:.6f},'
                 f'{controller.steering_rad:.6f},{controller.mode}')
    print(
        f"{frame_number},{simulation_time:.3f},{detection['lane']},"
        f"{detection['center_x']},{detection['center_y']},{int(detection['valid'])},"
        f'{error_text},{heading_text},{left_angle:.6f},{right_angle:.6f},{speed:.6f},'
        f'{terms},{int(stop_requested)},{raw_text},{filtered_text},{curvature_text}')

def annotate_frame(frame, detection, simulation_time, controller=None, motor_rate=None,
                   signs=None, sign_stop=None, speed_limit=None, obstacles=None, lane_change=None,
                   area_speed_limit=None, speed_limit_reason=None):
    """Keep lane/sign drawings, the green lane caption and estimated speed."""
    annotated = frame.copy()
    height, width = frame.shape[:2]
    heading = detection.get('heading_error_rad')
    has_heading = (detection.get('valid', False) and heading is not None
                   and np.isfinite(heading))
    if has_heading:
        display_heading = heading
        if controller is not None and controller.filtered_heading is not None:
            display_heading = controller.filtered_heading
        draw_heading_direction(annotated, display_heading)
    center_x = detection.get('center_x', -1)
    center_y = detection.get('center_y', -1)
    if center_x >= 0 and center_y >= 0:
        point = (int(round(center_x * width / IMAGE_WIDTH)),
                 int(round(center_y * height / IMAGE_HEIGHT)))
        if 0 <= point[0] < width and 0 <= point[1] < height:
            cv2.circle(annotated, point, 6, (0, 0, 255), -1, cv2.LINE_AA)
    vehicle_center = detection.get('vehicle_center_px')
    if vehicle_center is not None:
        vehicle_point = (int(round(vehicle_center[0] * width / IMAGE_WIDTH)),
                         int(round(vehicle_center[1] * height / IMAGE_HEIGHT)))
        cv2.circle(annotated, vehicle_point, 6, (0, 255, 0), -1, cv2.LINE_AA)
    source = detection.get('measurement_source', 'two borders' if has_heading else 'unavailable')
    if motor_rate is None:
        speed_text = 'Speed: unavailable'
    else:
        # Command-derived estimate, not a measured simulator vehicle velocity.
        speed_m_s = abs(float(motor_rate)) * WHEEL_RADIUS_M
        speed_text = f'Speed (est.): {speed_m_s:.3f} m/s | Cmd: {motor_rate:.2f} rad/s'
    if speed_limit is not None:
        speed_text += f' | Limit: {speed_limit:.1f} rad/s'
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(annotated, speed_text, (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .4, color, thickness, cv2.LINE_AA)
    cv2.putText(annotated, f'Lane: {source} | Green: visible body centre',
                (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, .4,
                (0, 255, 0), 1, cv2.LINE_AA)
    if controller is not None:
        # The ground arrow is the measured lane tangent. This separate HUD
        # shows the command actually sent to the steering joints this frame.
        degrees = float(np.rad2deg(controller.steering_rad))
        direction = 'LEFT' if degrees > 0.1 else 'RIGHT' if degrees < -0.1 else 'CENTRE'
        lines = [f'Steer cmd: {abs(degrees):.1f} deg {direction}',
                 f'P {np.rad2deg(controller.p_term):+.1f} | D {np.rad2deg(controller.d_term):+.1f}'
                 f' | H {np.rad2deg(controller.heading_term):+.1f} deg',
                 f'{controller.mode} | lane speed scale {controller.perception_speed_scale:.2f}']
        if lane_change is not None:
            route = (f'{lane_change.source_lane} -> {lane_change.target_lane}' if lane_change.active
                     else str(detection.get('lane', 'unknown')))
            lines.append(f'Lane: {route} | {lane_change.state}')
        if area_speed_limit is not None:
            lines.append(f'Zone cap: {area_speed_limit:.1f} rad/s | {speed_limit_reason or "sign policy"}')
        cv2.rectangle(annotated, (4, 4), (min(width - 1, 390), 11 + 18 * len(lines)), (0, 0, 0), -1)
        for index, text in enumerate(lines):
            cv2.putText(annotated, text, (10, 20 + index * 18), cv2.FONT_HERSHEY_SIMPLEX,
                        .43, (255, 255, 0), 1, cv2.LINE_AA)
    if signs:
        draw_sign_annotations(annotated, signs)
    if obstacles:
        draw_obstacle_annotations(annotated, obstacles)
    if lane_change is not None and lane_change.active and lane_change.lookahead_point_m is not None:
        pixel = ground_to_image([lane_change.lookahead_point_m])[0]
        if np.isfinite(pixel).all():
            goal = (int(round(pixel[0] * width / IMAGE_WIDTH)),
                    int(round(pixel[1] * height / IMAGE_HEIGHT)))
            if 0 <= goal[0] < width and 0 <= goal[1] < height:
                cv2.circle(annotated, goal, 7, (255, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(annotated, 'Lane-change aim', (max(2, goal[0] - 70), max(100, goal[1] - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1, cv2.LINE_AA)
    return annotated

class BufferedVideoWriter:
    """Encode on one worker, with bounded memory and no dropped video frames."""

    def __init__(self, writer):
        self.writer = writer
        self.frames = Queue(maxsize=VIDEO_QUEUE_FRAMES)
        self.error = None
        self.closed = False
        self.worker = Thread(target=self._encode, name='task3-video', daemon=True)
        self.worker.start()

    def _encode(self):
        try:
            while True:
                frame = self.frames.get()
                if frame is None:
                    break
                if self.error is None:
                    try:
                        self.writer.write(frame)
                    except Exception as error:
                        # Keep draining so a full queue cannot deadlock shutdown.
                        self.error = error
        finally:
            try:
                self.writer.release()
            except Exception as error:
                self.error = error

    def write(self, frame):
        """Copy one frame; apply backpressure if encoding falls behind."""
        if self.closed:
            raise RuntimeError('Video writer is closed.')
        if self.error is not None:
            raise RuntimeError('Video encoding failed.') from self.error
        self.frames.put(frame.copy())

    def release(self):
        """Drain pending frames and report worker failures before returning."""
        if not self.closed:
            self.closed = True
            self.frames.put(None)
            self.worker.join()
        if self.error is not None:
            raise RuntimeError('Video encoding failed.') from self.error

def open_video_writer(frame, time_step):
    """Create an MP4 with one recorded frame per simulation step."""
    height, width = frame.shape[:2]
    codec = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(VIDEO_OUTPUT_PATH), codec,
                             1.0 / time_step, (width, height))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f'Could not create video: {VIDEO_OUTPUT_PATH}')
    return BufferedVideoWriter(writer)

def main(argv=None):
    """Drive until a Parking sign is within finishing range, recording camera video."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-video', action='store_true',
                        help='Disable annotated recording for throughput measurements.')
    parser.add_argument('--log-every', type=int, default=0, metavar='N',
                        help='Print every Nth frame; 0 disables frame logs (default: 0).')
    parser.add_argument('--wheel-rate', type=float, default=CRUISE_WHEEL_RATE,
                        help='Nominal wheel rate in rad/s (0 to 3); use 2 for the first pipeline test.')
    args = parser.parse_args(argv)
    if args.log_every < 0:
        parser.error('--log-every must be zero or positive')
    record_video = DEBUG_SHOW_VIDEO_STREAM and not args.no_video
    if not np.isfinite(args.wheel_rate) or not 0 <= args.wheel_rate <= 3.0:
        parser.error('--wheel-rate must be between 0 and 3.0 rad/s')
    cv2.setNumThreads(OPENCV_THREADS)
    sim, handles = connect_and_locate()
    controller = PIDHeadingController(nominal_wheel_rate=args.wheel_rate)
    lane_tracker = LaneTracker()
    lane_change = ObstacleLaneChangeController()
    sign_tracker = SignTracker()
    speed_limits = SpeedLimitController()
    sign_stop = SignStopController()
    standstill_detector = CameraStandstillDetector()
    previous_motor_rate = 0.0
    frames = 0
    writer = None
    stepping_enabled = False
    wall_start_time = None
    stage_seconds = dict.fromkeys(('status', 'camera', 'stop_signal', 'vision',
                                  'control_and_log', 'video', 'step'), 0.0)
    stage_peaks = dict.fromkeys(stage_seconds, 0.0)
    stage_samples = {name: [] for name in stage_seconds}
    camera_seconds = dict.fromkeys(('render', 'transfer', 'decode'), 0.0)
    camera_peaks = dict.fromkeys(camera_seconds, 0.0)
    camera_samples = {name: [] for name in camera_seconds}
    vision_samples = {name: [] for name in ('lane', 'signs', 'obstacles', 'standstill')}

    def record_stage(name, started):
        duration = time.perf_counter() - started
        stage_seconds[name] += duration
        stage_peaks[name] = max(stage_peaks[name], duration)
        stage_samples[name].append(duration)

    try:
        # Stepping prevents camera processing or video encoding from advancing
        # simulation time beyond the current parking/stop decision.
        sim.setStepping(True)
        stepping_enabled = True
        wait_for_simulation(sim)
        time_step = sim.getSimulationTimeStep()
        wall_start_time = time.perf_counter()
        drive(sim, handles, 0.0, 0.0, 0.0)
        if record_video:
            print(f'Recording to {VIDEO_OUTPUT_PATH} until Parking finish. '
                  'Yellow arrow: detected lane heading.')
        else:
            print('Running until Parking finish; debug video disabled.')
        print(f'Controller: PID + heading; nominal motor rate {args.wheel_rate:.2f} rad/s.')
        stop_targets = ', '.join(
            f'{label} {HOSPITAL_STOP_DISTANCE_M if label == "Hospital" else STOP_DISTANCE_M:.2f} m'
            for label in STOP_SIGN_LABELS if label != 'Parking')
        print(f'Sign stops: {stop_targets} ahead, then wait {STOP_DURATION_S:.1f} simulation s. '
              'Unseen nearby signs use wheel-speed/steering estimates.')
        print('Hospital pickup: pass the first sign and turn; stop relative to the second distinct sign.')
        print(f'Finish: halt and stop simulation at Parking range <= {PARKING_FINISH_DISTANCE_M:.2f} m.')
        print('frame,simulation_time,lane,center_x_px,center_y_px,valid,lateral_error_m,'
              'heading_error_rad,left_steer_rad,right_steer_rad,wheel_rate_rad_s,'
              'p_term_rad,i_term_rad,d_term_rad,heading_term_rad,steering_rad,control_mode,'
              'stop_requested,raw_heading_error_rad,filtered_heading_error_rad,curvature_ff_rad')

        advancing_states = (sim.simulation_advancing_firstafterstop,
                            sim.simulation_advancing_running)
        while True:
            stage_start = time.perf_counter()
            state = sim.getSimulationState()
            if state == sim.simulation_stopped:
                break
            if state not in advancing_states:
                time.sleep(0.05)
                continue

            simulation_time = sim.getSimulationTime()
            status_start = stage_start
            record_stage('status', status_start)
            stage_start = time.perf_counter()
            camera_timings = {}
            frame = read_frame(sim, handles, timings=camera_timings)
            record_stage('camera', stage_start)
            for name, seconds in camera_timings.items():
                camera_seconds[name] += seconds
                camera_peaks[name] = max(camera_peaks[name], seconds)
                camera_samples[name].append(seconds)
            frames += 1

            # Both detectors see the same unmodified BGR camera frame.
            stage_start = time.perf_counter()
            external_stop_requested = bool(sim.getInt32Signal(STOP_SIGNAL))
            record_stage('stop_signal', stage_start)
            stage_start = time.perf_counter()
            detection = detect_lane(
                frame, tracker=lane_tracker, simulation_time=simulation_time,
                previous_wheel_rate=previous_motor_rate, steering_rad=controller.steering_rad)
            detail_end = time.perf_counter()
            vision_samples['lane'].append(detail_end - stage_start)
            signs = detect_signs(frame, tracker=sign_tracker, simulation_time=simulation_time)
            parking_finish = parking_finish_requested(signs)
            detail_start, detail_end = detail_end, time.perf_counter()
            vision_samples['signs'].append(detail_end - detail_start)
            obstacles = detect_obstacles(frame, lane_detection=detection)
            detail_start, detail_end = detail_end, time.perf_counter()
            vision_samples['obstacles'].append(detail_end - detail_start)
            stationary = standstill_detector.update(
                frame, simulation_time, check_motion=sign_stop.state in ('braking', 'holding'))
            vision_samples['standstill'].append(time.perf_counter() - detail_end)
            record_stage('vision', stage_start)
            stage_start = time.perf_counter()
            previous_stop_state = sign_stop.state
            sign_stop_requested = sign_stop.update(
                signs, simulation_time, previous_motor_rate,
                steering_rad=controller.steering_rad, stationary=stationary,
                camera_available=frame is not None)
            if sign_stop.state != previous_stop_state:
                ahead = sign_stop.target_forward_m
                ahead_text = 'unavailable' if ahead is None else f'{ahead:.3f} m'
                print(f'Sign stop t={simulation_time:.3f}: '
                      f'{sign_stop.target_label or "-"} {previous_stop_state} -> {sign_stop.state}; '
                      f'ahead={ahead_text}; source={sign_stop.distance_source}; '
                      f'standstill={sign_stop.standstill_source}; '
                      f'hospital signs={sign_stop.hospital_signs_seen}')
            stop_requested = external_stop_requested or sign_stop_requested or parking_finish
            previous_lane_change_state = (lane_change.state, lane_change.target_lane, lane_change.reason)
            detection = lane_change.update(obstacles, detection, lane_tracker, simulation_time,
                                           hold=stop_requested, steering_rad=controller.steering_rad,
                                           camera_available=frame is not None)
            detection = dict(detection, lane_change_state=lane_change.state,
                             lane_change_reason=lane_change.reason,
                             lane_change_trigger_forward_m=lane_change.trigger_threshold_m)
            stop_requested = stop_requested or lane_change.stop_requested
            if previous_lane_change_state != (lane_change.state, lane_change.target_lane, lane_change.reason):
                print(f'Lane change t={simulation_time:.3f}: {lane_change.state}; '
                      f'{lane_change.source_lane or "-"} -> {lane_change.target_lane or "-"}; '
                      f'{lane_change.reason}')
            left_angle, right_angle = controller.compute(
                detection, stop_requested, simulation_time=simulation_time,
                steering_override_rad=lane_change.steering_rad if lane_change.active else None,
                steering_rate_limit_rad_s=lane_change.steering_rate_limit_rad_s,
                p_term_limit_rad=lane_change.pid_p_term_limit_rad,
                lane_entry=lane_change.seeking_destination)
            # Reduce speed on turns and brake through extended perception loss.
            previous_limit = speed_limits.speed_limit
            area_speed_limit = speed_limits.update(
                signs, detection, controller.steering_rad, simulation_time,
                previous_wheel_rate=previous_motor_rate, camera_available=frame is not None,
                maneuver_active=lane_change.active or lane_change.recovering)
            if area_speed_limit != previous_limit:
                print(f'Speed limit t={simulation_time:.3f}: {speed_limits.last_change_reason}; '
                      f'cap {area_speed_limit:.1f} rad/s.')
            recover_speed = lane_change.can_recover_speed(controller.steering_rad)
            motor_speed_limit = (area_speed_limit if recover_speed
                                 else min(area_speed_limit, lane_change.speed_limit))
            speed = commanded_motor_rate(controller, stop_requested, args.wheel_rate, motor_speed_limit,
                                         recover_lane_change_speed=recover_speed)
            control = (left_angle, right_angle, speed)
            drive(sim, handles, left_angle, right_angle, speed)
            previous_motor_rate = speed
            if args.log_every and frames % args.log_every == 0:
                log_frame(frames, simulation_time, detection, control,
                          stop_requested, controller)
            record_stage('control_and_log', stage_start)

            stage_start = time.perf_counter()
            if record_video:
                if frame is None:
                    # Preserve this step without inventing a lane centre.
                    frame = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(frame, 'Camera frame unavailable', (10, 120),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 255, 255), 1, cv2.LINE_AA)
                annotated = annotate_frame(frame, detection, simulation_time, controller,
                                            motor_rate=speed, signs=signs, sign_stop=sign_stop,
                                            speed_limit=motor_speed_limit, obstacles=obstacles,
                                            lane_change=lane_change, area_speed_limit=area_speed_limit,
                                            speed_limit_reason=speed_limits.last_change_reason)
                if writer is None:
                    writer = open_video_writer(annotated, time_step)
                writer.write(annotated)
            record_stage('video', stage_start)
            if parking_finish:
                stop_motors(sim, handles)
                sim.stopSimulation()
                print(f'Parking finish at t={simulation_time:.3f} s; motors halted, simulation stopped.')
                break
            stage_start = time.perf_counter()
            sim.step()
            record_stage('step', stage_start)
    except KeyboardInterrupt:
        print('\nInterrupted.')
    finally:
        try:
            stop_motors(sim, handles)
        except Exception:
            # The remote API may already be unavailable during shutdown.
            pass
        try:
            if stepping_enabled:
                sim.setStepping(False)
        finally:
            if writer is not None:
                writer.release()
                print(f'Annotated video saved: {VIDEO_OUTPUT_PATH}')

    print(f'Run ended. Camera frames processed: {frames}.')
    if frames:
        timings = ', '.join(f'{stage}={seconds * 1000 / frames:.2f}'
                            for stage, seconds in stage_seconds.items())
        print(f'Average stage times (ms/frame): {timings}')
        peaks = ', '.join(f'{stage}={seconds * 1000:.2f}'
                          for stage, seconds in stage_peaks.items())
        print(f'Worst stage times (ms/frame): {peaks}')
        camera_average = ', '.join(f'{name}={seconds * 1000 / frames:.2f}'
                                   for name, seconds in camera_seconds.items())
        camera_worst = ', '.join(f'{name}={seconds * 1000:.2f}'
                                 for name, seconds in camera_peaks.items())
        print(f'Camera detail average (ms/frame, included in camera): {camera_average}')
        print(f'Camera detail worst (ms/frame): {camera_worst}')
        vision_average = ', '.join(f'{name}={sum(samples) * 1000 / frames:.2f}'
                                   for name, samples in vision_samples.items())
        print(f'Vision detail average (ms/frame, included in vision): {vision_average}')
        # One scheduler/paging stall can dominate an average. Percentiles show
        # whether conversion, rendering or a detector is consistently slow.
        for group, samples_by_name in (('Stage', stage_samples),
                                       ('Camera', camera_samples), ('Vision', vision_samples)):
            parts = []
            for name, samples in samples_by_name.items():
                if samples:
                    values = np.percentile(samples, (50, 95, 99)) * 1000
                    parts.append(f'{name}=' + '/'.join(f'{value:.2f}' for value in values))
            print(f'{group} percentiles (ms/frame p50/p95/p99): ' + ', '.join(parts))
        print(f'Simulation time step: {time_step:.4f} s; '
              f'{1.0 / time_step:.1f} camera/control updates per simulation second.')
    if wall_start_time is not None:
        wall_seconds = time.perf_counter() - wall_start_time
        if wall_seconds > 0:
            print(f'Average processing rate: {frames / wall_seconds:.1f} '
                  'frames per wall-clock second.')
    return 0

if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr)
        sys.exit(1)

