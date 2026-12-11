def decide_action(detections, frame_width, frame_height, emergency=False):
    if emergency:
        return "STOP", 0, "Emergency signal"
    if frame_width <= 0 or frame_height <= 0:
        return "STOP", 0, "Invalid frame dimensions"
    # No detections do not prove the path is clear.
    if not detections:
        return "STOP", 0, "No supported object detected"

    should_stop = False
    should_slow = False
    for obj in detections:
        x1, y1, x2, y2 = obj["x1"], obj["y1"], obj["x2"], obj["y2"]
        box_width, box_height = x2 - x1, y2 - y1
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        width_ratio, height_ratio = box_width / frame_width, box_height / frame_height
        in_center = (
            0.30 * frame_width <= center_x <= 0.70 * frame_width
            and center_y >= 0.35 * frame_height
        )
        if height_ratio >= 0.55 or width_ratio >= 0.65:
            should_stop = True
        elif in_center and height_ratio >= 0.30:
            should_stop = True
        elif in_center or height_ratio >= 0.22:
            should_slow = True

    if should_stop:
        return "STOP", 0, "Object in configured stop zone"
    if should_slow:
        return "SLOW", 60, "Potential obstacle detected"
    return "FORWARD", 80, "Objects detected outside configured risk zone"
