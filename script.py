import cv2
import numpy as np
import threading
import time
import platform
import subprocess
import os

IS_WINDOWS = platform.system().lower() == "windows"
IS_LINUX = platform.system().lower() == "linux"

try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

if IS_WINDOWS:
    try:
        import comtypes.client
        import comtypes
        WINDOWS_TTS_AVAILABLE = True
    except Exception:
        WINDOWS_TTS_AVAILABLE = False
else:
    WINDOWS_TTS_AVAILABLE = False


MODEL_PATH = "custom_detector_float32.tflite"
CLASSES_PATH = "classes.txt"

# Must match CFG["img_size"] / CFG["grid_size"] from the training notebook.
INPUT_SIZE = 224
GRID_SIZE = 7

CONF_THRESH = 0.75
IOU_THRESH = 0.85       # for NMS, only matters if multiple cells fire for the same object
INFER_EVERY = 2
SMOOTH_ALPHA = 0.5
BOX_COLOR = (211, 0, 148)
ANNOUNCE_COOLDOWN = 3.0
CAMERA_DEVICE = 0


def gui_available():
    if IS_WINDOWS:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


SHOW_WINDOW = gui_available()


with open(CLASSES_PATH, "r") as f:
    CLASSES = [line.strip() for line in f if line.strip()]
NUM_CLASSES = len(CLASSES)
CELL_DEPTH = 5 + NUM_CLASSES   # confidence + x + y + w + h + one-hot classes

interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

out_shape = output_details["shape"]
print(f"Model output shape: {out_shape}  (expecting (1, {GRID_SIZE}, {GRID_SIZE}, {CELL_DEPTH}))")


class VoiceAnnouncer:
    def __init__(self):
        self._last = {}
        self._speaking = False
        self._lock = threading.Lock()

    def _speak(self, text):
        try:
            if IS_WINDOWS and WINDOWS_TTS_AVAILABLE:
                comtypes.CoInitialize()
                try:
                    speaker = comtypes.client.CreateObject("SAPI.SpVoice")
                    speaker.Speak(text)
                finally:
                    comtypes.CoUninitialize()
            else:
                subprocess.run(
                    ["espeak-ng", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
        except Exception:
            pass
        finally:
            with self._lock:
                self._speaking = False

    def announce(self, name):
        now = time.time()
        with self._lock:
            if self._speaking:
                return
            if now - self._last.get(name, 0) < ANNOUNCE_COOLDOWN:
                return
            self._last[name] = now
            self._speaking = True
        threading.Thread(target=self._speak, args=(f"{name} detected",), daemon=True).start()

    def reset(self, name):
        with self._lock:
            self._last.pop(name, None)


def preprocess(frame):
    """Manual resize+pad to a square INPUT_SIZE image, matching the training
    pipeline's letterboxing (avoids stretching non-square webcam frames)."""
    h, w = frame.shape[:2]
    scale = INPUT_SIZE / max(h, w)
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    padded = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    y_off = (INPUT_SIZE - new_h) // 2
    x_off = (INPUT_SIZE - new_w) // 2
    padded[y_off:y_off + new_h, x_off:x_off + new_w] = resized

    image = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.expand_dims(image, axis=0), scale, x_off, y_off


def decode_grid_output(grid, conf_thresh):
    """
    grid: (GRID_SIZE, GRID_SIZE, CELL_DEPTH) model output.
    Returns list of (class_id, cx, cy, w, h, conf), all normalised to the
    INPUT_SIZE x INPUT_SIZE letterboxed image (not the original frame yet).
    """
    detections = []
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            conf = float(grid[row, col, 0])
            if conf < conf_thresh:
                continue
            x_offset, y_offset, bw, bh = grid[row, col, 1:5]
            cx = (col + float(x_offset)) / GRID_SIZE
            cy = (row + float(y_offset)) / GRID_SIZE
            class_id = int(np.argmax(grid[row, col, 5:]))
            detections.append((class_id, cx, cy, float(bw), float(bh), conf))
    return detections


def iou(box_a, box_b):
    """box_* = (cx, cy, w, h), normalised."""
    ax1, ay1 = box_a[0] - box_a[2] / 2, box_a[1] - box_a[3] / 2
    ax2, ay2 = box_a[0] + box_a[2] / 2, box_a[1] + box_a[3] / 2
    bx1, by1 = box_b[0] - box_b[2] / 2, box_b[1] - box_b[3] / 2
    bx2, by2 = box_b[0] + box_b[2] / 2, box_b[1] + box_b[3] / 2

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)

    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union = area_a + area_b - inter_area + 1e-7
    return inter_area / union


def non_max_suppression(boxes, iou_thresh):
    """boxes: list of (class_id, cx, cy, w, h, conf). Returns filtered list,
    highest-confidence detections first."""
    boxes = sorted(boxes, key=lambda b: b[5], reverse=True)
    kept = []
    while boxes:
        best = boxes.pop(0)
        kept.append(best)
        boxes = [
            b for b in boxes
            if b[0] != best[0] or iou(b[1:5], best[1:5]) < iou_thresh
        ]
    return kept


def letterboxed_to_frame_coords(cx, cy, bw, bh, scale, x_off, y_off, frame_width, frame_height):
    """
    Converts a box normalised to the INPUT_SIZE x INPUT_SIZE letterboxed image
    back into pixel coordinates on the ORIGINAL frame -- undoes the padding and
    scaling applied in preprocess(), so the box lands in the right place
    regardless of the webcam's aspect ratio.
    """
    cx_px = cx * INPUT_SIZE - x_off
    cy_px = cy * INPUT_SIZE - y_off
    w_px  = bw * INPUT_SIZE
    h_px  = bh * INPUT_SIZE

    cx_orig = cx_px / scale
    cy_orig = cy_px / scale
    w_orig  = w_px / scale
    h_orig  = h_px / scale

    x1 = int(np.clip(cx_orig - w_orig / 2, 0, frame_width - 1))
    y1 = int(np.clip(cy_orig - h_orig / 2, 0, frame_height - 1))
    x2 = int(np.clip(cx_orig + w_orig / 2, 0, frame_width - 1))
    y2 = int(np.clip(cy_orig + h_orig / 2, 0, frame_height - 1))
    return x1, y1, x2, y2


def run_inference(frame):
    """
    Runs the grid detector on a single frame and returns the SINGLE best
    detection by confidence (after NMS) -- not biased toward the center of
    the frame, since this model genuinely predicts boxes across the whole
    image rather than always returning one centered box.

    Returns (x1, y1, x2, y2, conf, class_id) in ORIGINAL frame pixel coords,
    or None if nothing clears CONF_THRESH.
    """
    frame_height, frame_width = frame.shape[:2]
    input_tensor, scale, x_off, y_off = preprocess(frame)

    interpreter.set_tensor(input_details["index"], input_tensor)
    interpreter.invoke()
    grid = interpreter.get_tensor(output_details["index"])[0]   # (GRID, GRID, CELL_DEPTH)

    candidates = decode_grid_output(grid, CONF_THRESH)
    if not candidates:
        return None

    detections = non_max_suppression(candidates, IOU_THRESH)
    # Highest-confidence detection wins -- NMS already sorts by confidence,
    # so the first kept box is the best one, wherever it is in the frame.
    class_id, cx, cy, bw, bh, conf = detections[0]

    x1, y1, x2, y2 = letterboxed_to_frame_coords(
        cx, cy, bw, bh, scale, x_off, y_off, frame_width, frame_height
    )
    return x1, y1, x2, y2, conf, class_id


class BoxSmoother:
    """Smooths a single box across frames (one object at a time)."""
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.previous = None  # (x1, y1, x2, y2, conf)

    def update(self, detection):
        if detection is None:
            self.previous = None
            return None

        x1, y1, x2, y2, conf = detection
        if self.previous is not None:
            px1, py1, px2, py2, pconf = self.previous
            a = self.alpha
            x1 = a * x1 + (1 - a) * px1
            y1 = a * y1 + (1 - a) * py1
            x2 = a * x2 + (1 - a) * px2
            y2 = a * y2 + (1 - a) * py2
            conf = a * conf + (1 - a) * pconf

        self.previous = (x1, y1, x2, y2, conf)
        return int(x1), int(y1), int(x2), int(y2), conf


def draw_detection(frame, detection, class_id):
    if detection is None or not (0 <= class_id < len(CLASSES)):
        return
    x1, y1, x2, y2, conf = detection
    label = CLASSES[class_id]
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
    cv2.putText(
        frame,
        f"{label} {conf:.0%}",
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        BOX_COLOR,
        2,
        cv2.LINE_AA
    )


def open_camera(device):
    attempts = []

    if IS_WINDOWS:
        attempts = [
            lambda: cv2.VideoCapture(device, cv2.CAP_DSHOW),
            lambda: cv2.VideoCapture(device, cv2.CAP_MSMF),
            lambda: cv2.VideoCapture(device)
        ]
    else:
        attempts = [
            lambda: cv2.VideoCapture(device, cv2.CAP_V4L2),
            lambda: cv2.VideoCapture(device)
        ]

    for attempt in attempts:
        cap = attempt()
        if cap is not None and cap.isOpened():
            return cap

    raise RuntimeError(f"Could not open camera device: {device}")


def main():
    cap = open_camera(CAMERA_DEVICE)

    for _ in range(10):
        cap.read()

    smoother = BoxSmoother(alpha=SMOOTH_ALPHA)
    announcer = VoiceAnnouncer()

    frame_index = 0
    last_class_id = None
    last_raw_detection = None  # (x1, y1, x2, y2, conf)
    prev_main = None

    fps_counter = 0
    fps_start = time.time()
    last_print_time = time.time()

    print(f"Detector started. GUI mode: {SHOW_WINDOW}")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read frame from camera.")
                break

            if frame_index % INFER_EVERY == 0:
                result = run_inference(frame)
                if result is not None:
                    x1, y1, x2, y2, conf, class_id = result
                    last_raw_detection = (x1, y1, x2, y2, conf)
                    last_class_id = class_id
                else:
                    last_raw_detection = None
                    last_class_id = None

            smoothed = smoother.update(last_raw_detection)

            if smoothed is not None and last_class_id is not None:
                main_name = CLASSES[last_class_id] if 0 <= last_class_id < len(CLASSES) else None

                if main_name:
                    if prev_main and prev_main != main_name:
                        announcer.reset(prev_main)
                    announcer.announce(main_name)
                    prev_main = main_name

                if time.time() - last_print_time >= 1.0:
                    print(f"Detected: {main_name} {smoothed[4]:.0%}")
                    last_print_time = time.time()
            else:
                if prev_main:
                    announcer.reset(prev_main)
                    prev_main = None

            if SHOW_WINDOW:
                if smoothed is not None and last_class_id is not None:
                    draw_detection(frame, smoothed, last_class_id)
                cv2.imshow("Detector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    break

            fps_counter += 1
            if fps_counter >= 30:
                now = time.time()
                fps = fps_counter / (now - fps_start)
                print(f"FPS: {fps:.2f}")
                fps_counter = 0
                fps_start = now

            frame_index += 1

    except KeyboardInterrupt:
        print("\nStopping detector...")

    finally:
        cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()