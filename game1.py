import cv2
import mediapipe as mp
import numpy as np
import time
import random
import os
import urllib.request
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
WEBCAM_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE  = 0.5

WINDOW_NAME   = "Red Ball Bounce - Hand Gesture Game"
BALL_RADIUS   = 22
BALL_COLOR    = (30, 30, 220)        # Red  (BGR)
BALL_HILIGHT  = (120, 120, 255)      # light-red highlight

PADDLE_HEIGHT    = 16
PADDLE_WIDTH_MAX = 130               # starting paddle width
PADDLE_WIDTH_MIN = 55                # narrowest paddle allowed
PADDLE_Y_OFFSET  = 80               # px from bottom
PADDLE_COLOR     = (255, 255, 255)
PADDLE_FLASH     = (0, 255, 255)    # yellow flash on bounce

GRAVITY               = 0.45
BALL_INITIAL_SPEED_X  = 4.5
BALL_INITIAL_SPEED_Y  = -9.0
SPEED_CAP             = 18.0        # max ball speed

GESTURE_COOLDOWN = 1.5              # seconds between thumbs-up triggers
PADDLE_SPEED     = 15               # px per frame when pointing left/right

FONT = cv2.FONT_HERSHEY_SIMPLEX

# MediaPipe Tasks setup
_MODEL_PATH = "hand_landmarker.task"
_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")

if not os.path.exists(_MODEL_PATH):
    print("Downloading hand landmarker model (~25 MB)…")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    print("Model downloaded.")

# MediaPipe landmark indices (integer constants)
WRIST      = 0
THUMB_TIP  = 4
INDEX_TIP  = 8
INDEX_PIP  = 6
MIDDLE_TIP = 12
MIDDLE_PIP = 10
RING_TIP   = 16
RING_PIP   = 14
PINKY_TIP  = 20
PINKY_PIP  = 18

_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]


# ─────────────────────────────────────────────
#  Game states
# ─────────────────────────────────────────────
class State:
    WAITING   = "waiting"
    PLAYING   = "playing"
    GAME_OVER = "game_over"


# ─────────────────────────────────────────────
#  Ball class
# ─────────────────────────────────────────────
class Ball:
    def __init__(self, x: float, y: float):
        self.x  = x
        self.y  = y
        self.vx = random.choice([-1, 1]) * BALL_INITIAL_SPEED_X
        self.vy = BALL_INITIAL_SPEED_Y
        self.r  = BALL_RADIUS

    # Returns (lost: bool, bounced: bool)
    def update(self, w, h, px, py, pw, ph) -> tuple[bool, bool]:
        self.vy += GRAVITY

        # Cap speed to avoid tunnelling
        speed = (self.vx**2 + self.vy**2) ** 0.5
        if speed > SPEED_CAP:
            self.vx *= SPEED_CAP / speed
            self.vy *= SPEED_CAP / speed

        self.x += self.vx
        self.y += self.vy

        # Wall bounces
        if self.x - self.r <= 0:
            self.x  = self.r
            self.vx = abs(self.vx)
        elif self.x + self.r >= w:
            self.x  = w - self.r
            self.vx = -abs(self.vx)

        if self.y - self.r <= 0:
            self.y  = self.r
            self.vy = abs(self.vy)

        # Paddle collision
        pl = px - pw // 2
        pr = px + pw // 2
        pt = py - ph // 2

        if (pl <= self.x <= pr and pt - 6 <= self.y + self.r <= pt + ph and self.vy > 0):
            self.vy  = -abs(self.vy) * 1.03   # tiny speed boost each bounce
            self.vx += random.uniform(-0.8, 0.8)
            self.y   = pt - self.r
            return False, True  # alive, bounced

        # Ball fell past bottom
        if self.y - self.r > h:
            return True, False  # lost

        return False, False  # alive, not bounced

    def draw(self, frame):
        cx, cy = int(self.x), int(self.y)
        cv2.circle(frame, (cx, cy), self.r, BALL_COLOR, -1)
        # shiny highlight
        cv2.circle(frame, (cx - 6, cy - 6), self.r // 4, BALL_HILIGHT, -1)


# ─────────────────────────────────────────────
#  Helper – draw semi-transparent paddle
# ─────────────────────────────────────────────
def draw_paddle(frame, px, py, pw, ph, color):
    x1, y1 = px - pw // 2, py - ph // 2
    x2, y2 = px + pw // 2, py + ph // 2
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    # outline
    cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)


# ─────────────────────────────────────────────
#  Gesture helpers
# ─────────────────────────────────────────────
def is_thumbs_up(lm) -> bool:
    thumb_high = lm[THUMB_TIP].y < lm[INDEX_TIP].y
    fingers_curled = (
        lm[INDEX_TIP].y  > lm[INDEX_PIP].y  and
        lm[MIDDLE_TIP].y > lm[MIDDLE_PIP].y and
        lm[RING_TIP].y   > lm[RING_PIP].y   and
        lm[PINKY_TIP].y  > lm[PINKY_PIP].y
    )
    return thumb_high and fingers_curled


def get_pointing_direction(lm) -> int:
    """Return -1 (left), +1 (right), or 0 (neutral) based on index-finger direction."""
    dx = lm[INDEX_TIP].x - lm[INDEX_PIP].x
    dy = lm[INDEX_TIP].y - lm[INDEX_PIP].y
    # Horizontal component must dominate and exceed a minimum threshold
    if abs(dx) > abs(dy) * 0.7 and abs(dx) > 0.035:
        return -1 if dx < 0 else 1
    return 0


def draw_hand_landmarks(frame, landmarks, w, h):
    """Draw hand skeleton on frame using raw landmark list."""
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in _HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 180, 40), 2)
    for pt in pts:
        cv2.circle(frame, pt, 3, (0, 255, 60), -1)


# ─────────────────────────────────────────────
#  UI helpers
# ─────────────────────────────────────────────
def center_text(frame, text, y, scale, color, thickness=2):
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(frame, text, (w // 2 - tw // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_hud(frame, score, high_score, hand_detected, state, ball_y=None):
    h, w = frame.shape[:2]

    if state == State.WAITING:
        center_text(frame, "RED BALL BOUNCE", h // 2 - 90, 1.6, (30, 30, 220), 4)
        center_text(frame, "THUMBS UP  to Start", h // 2 - 10, 0.85, (255, 255, 255))
        center_text(frame, "Move INDEX FINGER to control paddle", h // 2 + 45, 0.68, (180, 180, 180))
        if high_score > 0:
            center_text(frame, f"Best: {high_score}", h // 2 + 105, 0.9, (0, 215, 255))

    elif state == State.PLAYING:
        cv2.putText(frame, f"Score : {score}", (12, 42),  FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Best  : {high_score}", (12, 76), FONT, 0.65, (180, 180, 180), 1, cv2.LINE_AA)
        if not hand_detected:
            center_text(frame, "Show your hand!", 55, 0.9, (0, 165, 255))

    elif state == State.GAME_OVER:
        # dark box
        bx1, by1, bx2, by2 = w // 2 - 230, h // 2 - 130, w // 2 + 230, h // 2 + 145
        ov = frame.copy()
        cv2.rectangle(ov, (bx1, by1), (bx2, by2), (10, 10, 10), -1)
        cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)

        center_text(frame, "GAME OVER", h // 2 - 70, 1.9, (30, 30, 220), 4)
        center_text(frame, f"Score : {score}",      h // 2 + 5,  1.0, (255, 255, 255))
        center_text(frame, f"Best  : {high_score}", h // 2 + 52, 0.9, (0, 215, 255))
        center_text(frame, "THUMBS UP to Play Again", h // 2 + 108, 0.78, (200, 200, 200))


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    # Build the hand landmarker (Tasks API, mediapipe 0.10+)
    _opts = _mp_vision.HandLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=_MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    detector = _mp_vision.HandLandmarker.create_from_options(_opts)

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    # Read one frame to get dimensions
    ret, tmp = cap.read()
    if not ret:
        print("ERROR: Could not read from webcam.")
        cap.release()
        return
    tmp  = cv2.flip(tmp, 1)
    H, W = tmp.shape[:2]

    # ── Game state ─────────────────────────────
    state       = State.WAITING
    ball        = None
    score       = 0
    high_score  = 0
    paddle_x    = W // 2
    paddle_y    = H - PADDLE_Y_OFFSET
    paddle_w    = PADDLE_WIDTH_MAX
    bounce_flash_frames = 0
    last_gesture_time   = 0.0

    # Fullscreen window
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame   = cv2.flip(frame, 1)
            H, W    = frame.shape[:2]
            paddle_y = H - PADDLE_Y_OFFSET
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Subtle dark tint so UI is readable over webcam
            dim = frame.copy()
            cv2.rectangle(dim, (0, 0), (W, H), (0, 0, 0), -1)
            frame = cv2.addWeighted(dim, 0.25, frame, 0.75, 0)

            # ── Hand detection ─────────────────────
            mp_img      = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_result = detector.detect(mp_img)
            hand_detected = False

            if hand_result.hand_landmarks:
                for lm in hand_result.hand_landmarks:
                    hand_detected = True

                    # Draw skeleton
                    draw_hand_landmarks(frame, lm, W, H)

                    # Paddle moves by direction of pointed index finger
                    direction = get_pointing_direction(lm)
                    paddle_x += direction * PADDLE_SPEED
                    paddle_x  = max(paddle_w // 2, min(W - paddle_w // 2, paddle_x))

                    # Thumbs-up → start / restart
                    if is_thumbs_up(lm):
                        now = time.time()
                        if now - last_gesture_time > GESTURE_COOLDOWN:
                            if state in (State.WAITING, State.GAME_OVER):
                                state    = State.PLAYING
                                ball     = Ball(float(W // 2), float(H // 2))
                                score    = 0
                                paddle_w = PADDLE_WIDTH_MAX
                                last_gesture_time = now

            # ── Game logic ─────────────────────────
            if state == State.PLAYING and ball is not None:
                lost, bounced = ball.update(W, H, paddle_x, paddle_y, paddle_w, PADDLE_HEIGHT)

                if bounced:
                    score += 1
                    bounce_flash_frames = 9
                    # Gradually shrink paddle (harder as score rises)
                    paddle_w = max(PADDLE_WIDTH_MIN, PADDLE_WIDTH_MAX - score * 2)

                if lost:
                    state      = State.GAME_OVER
                    high_score = max(high_score, score)

            # ── Drawing ────────────────────────────
            # Paddle
            if state in (State.PLAYING, State.GAME_OVER):
                p_color = PADDLE_FLASH if bounce_flash_frames > 0 else PADDLE_COLOR
                draw_paddle(frame, paddle_x, paddle_y, paddle_w, PADDLE_HEIGHT, p_color)
                if bounce_flash_frames > 0:
                    bounce_flash_frames -= 1

            # Ball
            if ball is not None and state == State.PLAYING:
                ball.draw(frame)

            # HUD
            draw_hud(frame, score, high_score, hand_detected, state)

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF in [ord("q"), 27]:
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
