"""Camera-only obstacle detection, ground ranging and lane annotations."""

from functools import lru_cache

import cv2
import numpy as np

if __package__:
    from .lane_detection import IMAGE_HEIGHT, IMAGE_WIDTH, LANE_LEFT, LANE_RIGHT, WHEELBASE, image_to_ground
else:
    from lane_detection import IMAGE_HEIGHT, IMAGE_WIDTH, LANE_LEFT, LANE_RIGHT, WHEELBASE, image_to_ground


# Require solid red material as well as a supported stepped silhouette.
OBSTACLE_MIN_AREA_PX = 300.0
OBSTACLE_CLIPPED_MIN_AREA_PX = 1000.0  # A tiny edge fragment cannot establish the stepped object identity.
OBSTACLE_EDGE_MARGIN_PX = 3  # Red material can end just inside the sensor edge after antialiasing/compression.
OBSTACLE_MIN_RED_FILL = 0.75  # Red sign borders enclose mostly non-red pixels.
OBSTACLE_MAX_SHAPE_DISTANCE = 0.10
OBSTACLE_MIN_SILHOUETTE_IOU = 0.82
OBSTACLE_CLIPPED_MAX_SHAPE_DISTANCE = 0.15
OBSTACLE_CLIPPED_MIN_SILHOUETTE_IOU = 0.75
OBSTACLE_MAX_ASPECT_SCALE = 1.40  # Do not stretch a cropped silhouette into a red building ledge.
OBSTACLE_LANE_MARGIN_M = 0.01  # Mark contacts near a lane boundary as ambiguous.


@lru_cache(maxsize=1)
def _obstacle_reference():
    """Cache the same stepped silhouette used by the previous obstacle pipeline."""
    # Exact external contour from the cleaned public/Obs_1.png mask,
    # translated to its bounding-box origin (124 x 123 pixels).
    contour = np.array([
        (30, 0), (28, 2), (25, 2), (20, 7), (20, 13), (19, 14),
        (19, 30), (17, 32), (17, 48), (16, 49), (16, 64), (14, 66),
        (14, 67), (7, 74), (7, 75), (8, 76), (2, 82), (2, 83),
        (0, 85), (0, 91), (2, 93), (2, 109), (3, 110), (3, 121),
        (4, 122), (6, 122), (7, 121), (44, 121), (45, 120), (93, 120),
        (94, 119), (121, 119), (122, 118), (122, 112), (123, 111),
        (123, 83), (122, 82), (122, 78), (120, 76), (121, 75),
        (121, 71), (120, 70), (120, 66), (118, 64), (118, 61),
        (117, 60), (117, 55), (115, 53), (115, 50), (113, 48),
        (113, 47), (112, 46), (112, 37), (111, 36), (111, 12),
        (109, 10), (109, 5), (108, 4), (108, 3), (105, 0),
    ], dtype=np.int32).reshape(-1, 1, 2)
    mask = np.zeros((123, 124), np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    pixels = cv2.resize(mask, (96, 96), interpolation=cv2.INTER_NEAREST) != 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return contour, pixels, int(np.count_nonzero(pixels)), kernel


@lru_cache(maxsize=1)
def _obstacle_views():
    """Include angled 3D silhouettes and supported horizontal edge crops.

    The frontal Task 2B outline alone rejects the visible side faces on turns.
    Additional outlines come from clear obstacle views in the user's recorded
    runs (including broad side views), simplified to remove compression noise.
    Mirror each view for either approach direction. Cropped references are
    eligible only when the candidate touches the corresponding image edge.
    """
    frontal, _, _, _ = _obstacle_reference()
    angled = [
        np.array([(0, 60), (12, 65), (69, 75), (117, 61), (123, 56),
                  (130, 37), (114, 30), (114, 2), (46, 0), (20, 34), (7, 38)], np.int32),
        np.array([(0, 49), (2, 72), (5, 75), (70, 83), (102, 63),
                  (111, 54), (113, 33), (99, 27), (97, 8), (92, 0),
                  (31, 0), (26, 5), (18, 37), (3, 44)], np.int32),
        np.array([(45, 4), (38, 11), (32, 64), (27, 68), (5, 74),
                  (0, 79), (0, 85), (17, 121), (124, 127), (168, 89),
                  (170, 90), (186, 73), (191, 72), (189, 41), (184, 38),
                  (169, 38), (155, 9), (148, 2), (77, 0)], np.int32),
        np.array([(41, 4), (30, 31), (7, 54), (0, 78), (3, 81),
                  (104, 95), (119, 63), (112, 45), (123, 7),
                  (118, 2), (50, 0)], np.int32),
        # Broad views from 118 s and 120 s of the curved-road obstacle encounter.
        np.array([(0, 54), (3, 57), (39, 67), (59, 67), (62, 65),
                  (72, 67), (80, 63), (92, 65), (98, 61), (124, 59),
                  (129, 52), (133, 36), (131, 34), (115, 32), (112, 29),
                  (111, 9), (106, 2), (69, 2), (67, 0), (43, 2),
                  (19, 32), (7, 32), (4, 35), (2, 52)], np.int32),
        np.array([(0, 57), (1, 61), (47, 75), (88, 73), (90, 71),
                  (108, 72), (111, 69), (146, 67), (157, 41), (153, 38),
                  (144, 38), (133, 34), (133, 9), (126, 2), (57, 0),
                  (51, 2), (23, 34), (7, 36)], np.int32),
    ]
    views = []
    for outline in [frontal, *angled]:
        outline = outline.reshape(-1, 1, 2)
        _, _, width, height = cv2.boundingRect(outline)
        mask = np.zeros((height, width), np.uint8)
        cv2.drawContours(mask, [outline], -1, 255, cv2.FILLED)
        for full in (mask, cv2.flip(mask, 1)):
            variants = [(None, full)]
            for fraction in (.15, .30, .45, .60, .70):
                cut = int(round(width * fraction))
                variants.extend((('left', full[:, cut:]), ('right', full[:, :width - cut])))
            for edge, variant in variants:
                contours, _ = cv2.findContours(variant.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(contour)
                pixels = cv2.resize(variant[y:y + h, x:x + w], (96, 96),
                                    interpolation=cv2.INTER_NEAREST) != 0
                views.append((edge, contour, pixels, int(np.count_nonzero(pixels)), w / h))
    return tuple(views)


def classify_obstacle_lane(ground_contact, detection):
    """Classify a base centre against the supported curved lane, in rear-axle metres.

    The adjacent lane uses the road's equal-width, parallel-lane assumption.
    Never extend the lane path to assign a distant obstacle a lane.
    """
    return locate_obstacle_on_lane(ground_contact, detection)['lane']


def locate_obstacle_on_lane(ground_contact, detection):
    """Use the full observed divider for distant bends, with a local-path fallback."""
    unknown = dict(lane='unknown', lane_curve_angle_rad=0.0, lane_classification_source='unavailable')
    if not isinstance(detection, dict) or not detection.get('valid', False):
        return unknown
    lane = detection.get('lane')
    width = detection.get('lane_width_m')
    if (lane not in (LANE_LEFT, LANE_RIGHT)
            or not isinstance(width, (int, float, np.number))
            or not np.isfinite(width) or width <= 2 * OBSTACLE_LANE_MARGIN_M):
        return unknown
    point = np.asarray(ground_contact, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return unknown
    paths = [('observed_divider_lookahead', detection.get('divider_lookahead_path_m', [])),
             ('tracked_lane', detection.get('lane_path_m', []))]
    for source, values in paths:
        path = np.asarray(values, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
            continue
        segments = np.diff(path, axis=0)
        squared_lengths = np.sum(segments * segments, axis=1)
        keep = squared_lengths > 1e-12
        if not np.any(keep):
            continue
        starts, segments, squared_lengths = path[:-1][keep], segments[keep], squared_lengths[keep]
        parameter = np.sum((point - starts) * segments, axis=1) / squared_lengths
        nearest = starts + np.clip(parameter, 0., 1.)[:, None] * segments
        index = int(np.argmin(np.sum((point - nearest)**2, axis=1)))
        # A closest point at an interior vertex is supported by both adjacent
        # segments, especially on the outside of a bend. Only the actual ends
        # of the observed chain would require extrapolation.
        if ((index == 0 and parameter[index] < 0)
                or (index == len(segments) - 1 and parameter[index] > 1)):
            continue
        if source == 'observed_divider_lookahead' and squared_lengths[index] > .25**2:
            continue  # A long unobserved gap is not evidence of the road's bend.
        tangent = np.sum(segments[max(0, index - 1):index + 2], axis=0)
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        normal = np.array([-tangent[1], tangent[0]])
        offset = float(np.dot(point - nearest[index], normal))
        side = 1. if lane == LANE_LEFT else -1.
        if source == 'observed_divider_lookahead':
            offset -= side * width / 2  # Express divider distance relative to our lane centre.
        half_width = width / 2
        if abs(offset) < half_width - OBSTACLE_LANE_MARGIN_M:
            membership = 'same_lane'
        elif abs(offset + side * width) < half_width - OBSTACLE_LANE_MARGIN_M:
            membership = 'opposite_lane'
        elif min(abs(offset - side * half_width), abs(offset + side * half_width),
                 abs(offset + side * 3 * half_width)) <= OBSTACLE_LANE_MARGIN_M:
            membership = 'lane_boundary'
        else:
            membership = 'outside_road'
        near_tangent = np.sum(segments[:3], axis=0)
        near_tangent /= max(np.linalg.norm(near_tangent), 1e-12)
        angle = float(np.arctan2(near_tangent[0] * tangent[1] - near_tangent[1] * tangent[0],
                                 np.dot(near_tangent, tangent)))
        return dict(lane=membership, lane_curve_angle_rad=angle,
                    lane_classification_source=source)
    return unknown


def estimate_obstacle_position(contact_pixel, frame_shape, detection=None, base_clipped=False):
    """Estimate horizontal centre-to-base range using flat-ground camera geometry.

    Range is to the visible base centre, not the obstacle's hidden centre or
    bumper clearance. Lane projection retains the rear-axle origin internally.
    """
    result = dict(distance_m=None, forward_m=None, lateral_m=None,
                  distance_status='base clipped' if base_clipped else 'unavailable',
                  lane='unknown', in_current_lane=None)
    if base_clipped:
        return result
    height, width = frame_shape[:2]
    pixel = np.asarray(contact_pixel, dtype=float) * [IMAGE_WIDTH / width, IMAGE_HEIGHT / height]
    ground = image_to_ground([pixel])[0]
    forward = ground[0] - WHEELBASE / 2
    if not np.isfinite(ground).all() or forward <= 0:
        result['distance_status'] = 'base outside forward ground'
        return result
    location = locate_obstacle_on_lane(ground, detection)
    lane = location['lane']
    result.update(location)
    result.update(distance_m=float(np.hypot(forward, ground[1])),
                  forward_m=float(forward), lateral_m=float(ground[1]),
                  distance_status='ground estimate', lane=lane,
                  in_current_lane=(True if lane == 'same_lane' else
                                   False if lane in ('opposite_lane', 'outside_road') else None))
    return result


def detect_obstacles(image, lane_detection=None):
    """Return individual accepted obstacles from an unmodified BGR camera frame.

    Each result includes bbox, outline, area, base pixel, estimated distance,
    forward/left coordinates and same/opposite/unknown lane membership.
    """
    if (image is None or not isinstance(image, np.ndarray) or image.size == 0
            or image.ndim != 3 or image.shape[2] != 3):
        return []
    _, _, _, kernel = _obstacle_reference()
    views = _obstacle_views()
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 40, 25), (15, 255, 255)),
                          cv2.inRange(hsv, (165, 40, 25), (179, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = image.shape[:2]
    edge_margin = max(1, int(round(OBSTACLE_EDGE_MARGIN_PX * width / IMAGE_WIDTH)))
    obstacles = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # Reject tiny red corner markers before the more expensive comparisons.
        if area < OBSTACLE_MIN_AREA_PX:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        silhouette = np.zeros((h, w), np.uint8)
        cv2.drawContours(silhouette, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
        interior = silhouette != 0
        red_fill = np.count_nonzero(mask[y:y + h, x:x + w][interior]) / np.count_nonzero(interior)
        if red_fill < OBSTACLE_MIN_RED_FILL:
            continue
        pixels = cv2.resize(silhouette, (96, 96), interpolation=cv2.INTER_NEAREST) != 0
        at_side_edge = x <= edge_margin or x + w >= width - edge_margin
        if at_side_edge and area < OBSTACLE_CLIPPED_MIN_AREA_PX:
            continue
        shape_limit = (OBSTACLE_CLIPPED_MAX_SHAPE_DISTANCE if at_side_edge
                       else OBSTACLE_MAX_SHAPE_DISTANCE)
        overlap_limit = (OBSTACLE_CLIPPED_MIN_SILHOUETTE_IOU if at_side_edge
                         else OBSTACLE_MIN_SILHOUETTE_IOU)
        matched = False
        for edge, reference_contour, reference_pixels, reference_pixel_count, reference_aspect in views:
            if edge == 'left' and x > edge_margin or edge == 'right' and x + w < width - edge_margin:
                continue
            aspect_scale = (w / h) / reference_aspect
            if not 1 / OBSTACLE_MAX_ASPECT_SCALE <= aspect_scale <= OBSTACLE_MAX_ASPECT_SCALE:
                continue
            if cv2.matchShapes(reference_contour, contour, cv2.CONTOURS_MATCH_I1, 0.) > shape_limit:
                continue
            intersection = int(np.count_nonzero(pixels & reference_pixels))
            union = int(np.count_nonzero(pixels)) + reference_pixel_count - intersection
            if union and intersection / union >= overlap_limit:
                matched = True
                break
        # Require the stepped obstacle silhouette, rather than a similar red sign.
        if not matched:
            continue
        # Use the lower silhouette band, not the elevated object's box centre.
        band_height = max(1, int(round(h * .05)))
        _, base_columns = np.nonzero(silhouette[-band_height:])
        base = (float(x + np.median(base_columns)), float(y + h - 1))
        base_clipped = y + h >= height - edge_margin
        clipped = at_side_edge or base_clipped
        obstacle = dict(bbox=(x, y, w, h), outline=contour.copy(),
                        area=int(round(area)), contact_pixel=base, clipped=clipped,
                        side_clipped=at_side_edge, base_clipped=base_clipped)
        obstacle.update(estimate_obstacle_position(base, image.shape, lane_detection, base_clipped))
        if at_side_edge and not base_clipped and obstacle['distance_m'] is not None:
            obstacle['distance_status'] = 'visible base estimate (side clipped)'
        obstacles.append(obstacle)
    return sorted(obstacles, key=lambda item: item['distance_m'] if item['distance_m'] is not None else np.inf)


def draw_obstacle_annotations(frame, obstacles):
    """Draw contours, boxes, base contacts and readable range/lane labels in place."""
    height, width = frame.shape[:2]
    lane_labels = dict(same_lane='OUR lane', opposite_lane='OPPOSITE lane',
                       lane_boundary='lane BOUNDARY', outside_road='OUTSIDE road', unknown='lane UNKNOWN')
    for obstacle in obstacles:
        color = (0, 80, 255) if obstacle['lane'] == 'same_lane' else (255, 120, 255)
        x, y, w, h = obstacle['bbox']
        cv2.drawContours(frame, [obstacle['outline']], -1, color, 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), color, 1)
        base = tuple(int(round(value)) for value in obstacle['contact_pixel'])
        cv2.circle(frame, base, 3, color, -1, cv2.LINE_AA)
        lines = [f"Obstacle | {lane_labels[obstacle['lane']]}"]
        if obstacle['distance_m'] is None:
            lines.append('Range: ' + obstacle['distance_status'])
        else:
            lines.append(f"Range ~{obstacle['distance_m']:.2f} m | Ahead ~{obstacle['forward_m']:.2f} m")
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, .43
        sizes = [cv2.getTextSize(line, font, scale, 1)[0] for line in lines]
        text_width = max(size[0] for size in sizes)
        line_height = 18
        block_height = line_height * len(lines) + 4
        text_x = max(2, min(x, width - text_width - 4))
        top = y - block_height - 3 if y >= block_height + 3 else y + h + 3
        top = max(0, min(top, height - block_height - 1))
        cv2.rectangle(frame, (text_x - 2, top),
                      (min(width - 1, text_x + text_width + 2), top + block_height), (0, 0, 0), -1)
        for index, line in enumerate(lines):
            cv2.putText(frame, line, (text_x, top + 15 + index * line_height),
                        font, scale, color, 1, cv2.LINE_AA)
