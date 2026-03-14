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

WINDOW_NAME   = "Red Ball Bounce - Enhanced"
BALL_RADIUS   = 22
BALL_COLOR    = (40, 40, 240)        # Red  (BGR)
BALL_HILIGHT  = (150, 150, 255)      # Light-red highlight
TRAIL_LENGTH  = 7                    # Number of trail segments

PADDLE_HEIGHT    = 18
PADDLE_WIDTH_MAX = 140               # starting paddle width
PADDLE_WIDTH_MIN = 55                # narrowest paddle allowed
PADDLE_Y_OFFSET  = 80               # px from bottom
PADDLE_COLOR     = (255, 255, 255)
PADDLE_FLASH     = (0, 255, 255)    # yellow flash on bounce

GRAVITY               = 0.45
BALL_INITIAL_SPEED_X  = 5.0
BALL_INITIAL_SPEED_Y  = -9.0
SPEED_CAP             = 20.0        # max ball speed

GESTURE_COOLDOWN = 1.5              # seconds between thumbs-up triggers
PADDLE_SPEED     = 18               # px per frame (target)
PADDLE_SPEED_MIN = 8                # slowest paddle
PADDLE_SPEED_MAX = 40               # fastest paddle
PADDLE_SPEED_STEP = 4               # change per gesture trigger
SPEED_GESTURE_COOLDOWN = 0.35       # seconds between speed adjustments

FONT = cv2.FONT_HERSHEY_SIMPLEX

# MediaPipe Tasks setup
_MODEL_PATH = "hand_landmarker.task"
_MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
               "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")

if not os.path.exists(_MODEL_PATH):
    print("Downloading hand landmarker model (~25 MB)…")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    print("Model downloaded.")

# MediaPipe landmark indices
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
    PAUSED    = "paused"
    GAME_OVER = "game_over"

# ─────────────────────────────────────────────
#  Visual Effects Classes
# ─────────────────────────────────────────────
class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.vx = random.uniform(-5, 5)
        self.vy = random.uniform(-2, -8)
        self.life = 1.0  # 1.0 to 0.0
        self.color = random.choice([(0, 200, 255), (0, 255, 255), (100, 255, 255)]) # Yellow/Orange sparks
        self.size = random.randint(3, 7)

    def update(self):
        self.vy += GRAVITY * 0.5
        self.x += self.vx
        self.y += self.vy
        self.life -= 0.04

    def draw(self, frame):
        if self.life > 0:
            c = (int(self.color[0]*self.life), int(self.color[1]*self.life), int(self.color[2]*self.life))
            cv2.circle(frame, (int(self.x), int(self.y)), max(1, int(self.size * self.life)), c, -1)

class FloatingText:
    def __init__(self, text, x, y):
        self.text = text
        self.x = x
        self.y = y
        self.life = 1.0
        self.vy = -2.0

    def update(self):
        self.y += self.vy
        self.life -= 0.03

    def draw(self, frame):
        if self.life > 0:
            scale = 0.8 + (1.0 - self.life) * 0.5
            color = (0, int(255*self.life), 0) # Fading green
            cv2.putText(frame, self.text, (int(self.x), int(self.y)), FONT, scale, color, 2, cv2.LINE_AA)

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
        self.history = [] # For trail

    def update(self, w, h, px, py, pw, ph) -> tuple[bool, bool]:
        # Save history for trail
        self.history.insert(0, (self.x, self.y))
        if len(self.history) > TRAIL_LENGTH:
            self.history.pop()

        self.vy += GRAVITY

        # Cap speed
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

        if (pl <= self.x <= pr and pt - 8 <= self.y + self.r <= pt + ph and self.vy > 0):
            self.vy  = -abs(self.vy) * 1.04   # slightly stronger speed boost
            
            # English (spin) based on where it hit the paddle
            hit_offset = (self.x - px) / (pw / 2)
            self.vx += hit_offset * 3.0 + random.uniform(-0.5, 0.5)
            
            self.y   = pt - self.r
            return False, True  # alive, bounced

        # Ball fell past bottom
        if self.y - self.r > h:
            return True, False  # lost

        return False, False  # alive, not bounced

    def draw(self, frame):
        # Draw trail
        for i, (hx, hy) in enumerate(self.history):
            trail_r = int(self.r * (1 - i/TRAIL_LENGTH))
            if trail_r > 0:
                color_intensity = int(255 * (1 - i/TRAIL_LENGTH))
                cv2.circle(frame, (int(hx), int(hy)), trail_r, (40, 40, color_intensity), -1)

        cx, cy = int(self.x), int(self.y)
        cv2.circle(frame, (cx, cy), self.r, BALL_COLOR, -1)
        # shiny highlight
        cv2.circle(frame, (cx - 6, cy - 6), self.r // 4, BALL_HILIGHT, -1)

# ─────────────────────────────────────────────
#  Helper – draw rounded paddle
# ─────────────────────────────────────────────
def draw_paddle(frame, px, py, pw, ph, color):
    x1, y1 = int(px - pw // 2), int(py - ph // 2)
    x2, y2 = int(px + pw // 2), int(py + ph // 2)
    radius = ph // 2

    overlay = frame.copy()
    # Draw central rectangle
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    # Draw rounded ends
    cv2.circle(overlay, (x1 + radius, py), radius, color, -1)
    cv2.circle(overlay, (x2 - radius, py), radius, color, -1)
    
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    # Outline
    cv2.rectangle(frame, (x1 + radius, y1), (x2 - radius, y2), (200, 200, 200), 1)
    cv2.ellipse(frame, (x1 + radius, py), (radius, radius), 90, 0, 180, (200, 200, 200), 1)
    cv2.ellipse(frame, (x2 - radius, py), (radius, radius), 270, 0, 180, (200, 200, 200), 1)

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

def is_hand_open(lm) -> bool:
    """Check if all four main fingers are extended up to detect an open palm."""
    index_up  = lm[INDEX_TIP].y < lm[INDEX_PIP].y
    middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring_up   = lm[RING_TIP].y < lm[RING_PIP].y
    pinky_up  = lm[PINKY_TIP].y < lm[PINKY_PIP].y
    return index_up and middle_up and ring_up and pinky_up

def get_paddle_direction(lm) -> int:
    index_up  = lm[INDEX_TIP].y  < lm[INDEX_PIP].y
    middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring_up   = lm[RING_TIP].y   < lm[RING_PIP].y
    pinky_up  = lm[PINKY_TIP].y  < lm[PINKY_PIP].y

    if index_up and not middle_up and not ring_up and not pinky_up:
        return -1  
    if not index_up and not middle_up and not ring_up and not pinky_up:
        return 1   
    return 0       

def get_speed_gesture(lm) -> int:
    index_up  = lm[INDEX_TIP].y  < lm[INDEX_PIP].y
    middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
    ring_up   = lm[RING_TIP].y   < lm[RING_PIP].y
    pinky_up  = lm[PINKY_TIP].y  < lm[PINKY_PIP].y

    if index_up and middle_up and not ring_up and not pinky_up:
        return 1   
    if ring_up and pinky_up and not index_up and not middle_up:
        return -1  
    return 0

def draw_hand_landmarks(frame, landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in _HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 180, 40), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0, 255, 60), -1)
        cv2.circle(frame, pt, 2, (255, 255, 255), -1) # inner dot for depth

# ─────────────────────────────────────────────
#  UI helpers
# ─────────────────────────────────────────────
def center_text(frame, text, y, scale, color, thickness=2):
    h, w = frame.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(frame, text, (w // 2 - tw // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)

def draw_hud(frame, score, high_score, hand_detected, state):
    h, w = frame.shape[:2]

    if state == State.WAITING:
        center_text(frame, "RED BALL BOUNCE", h // 2 - 90, 1.6, (50, 50, 240), 4)
        center_text(frame, "THUMBS UP  to Start", h // 2 - 10, 0.85, (255, 255, 255))
        center_text(frame, "INDEX finger = Left  |  Fist = Right", h // 2 + 45, 0.68, (180, 180, 180))
        center_text(frame, "Peace = Faster  |  Ring+Pinky = Slower", h // 2 + 82, 0.62, (150, 200, 150))
        center_text(frame, "OPEN HAND = Pause", h // 2 + 115, 0.62, (200, 150, 150))
        if high_score > 0:
            center_text(frame, f"Best: {high_score}", h // 2 + 160, 0.9, (0, 215, 255), 3)

    elif state in (State.PLAYING, State.PAUSED):
        cv2.putText(frame, f"Score : {score}", (15, 45),  FONT, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Best  : {high_score}", (15, 80), FONT, 0.7, (180, 180, 180), 1, cv2.LINE_AA)
        if not hand_detected and state == State.PLAYING:
            center_text(frame, "Show your hand!", 55, 0.9, (0, 165, 255))
            
        if state == State.PAUSED:
            # Dim the screen to indicate pause
            ov = frame.copy()
            cv2.rectangle(ov, (0, 0), (w, h), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
            
            center_text(frame, "PAUSED", h // 2 - 20, 1.8, (0, 215, 255), 4)
            center_text(frame, "Open Hand (or Thumbs Up) to Resume", h // 2 + 30, 0.8, (255, 255, 255))

    elif state == State.GAME_OVER:
        bx1, by1, bx2, by2 = w // 2 - 230, h // 2 - 130, w // 2 + 230, h // 2 + 145
        ov = frame.copy()
        cv2.rectangle(ov, (bx1, by1), (bx2, by2), (10, 10, 10), -1)
        cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)

        center_text(frame, "GAME OVER", h // 2 - 70, 1.9, (40, 40, 240), 4)
        center_text(frame, f"Score : {score}",      h // 2 + 10,  1.1, (255, 255, 255))
        center_text(frame, f"Best  : {high_score}", h // 2 + 55, 0.9, (0, 215, 255))
        center_text(frame, "THUMBS UP to Play Again", h // 2 + 115, 0.78, (200, 200, 200))

# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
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

    ret, tmp = cap.read()
    if not ret:
        print("ERROR: Could not read from webcam.")
        cap.release()
        return
    tmp  = cv2.flip(tmp, 1)
    H, W = tmp.shape[:2]

    # Game state variables
    state       = State.WAITING
    ball        = None
    score       = 0
    high_score  = 0
    
    # Paddle movement mechanics
    paddle_x        = W // 2
    target_paddle_x = W // 2
    paddle_y        = H - PADDLE_Y_OFFSET
    paddle_w        = PADDLE_WIDTH_MAX
    paddle_speed    = PADDLE_SPEED
    
    bounce_flash_frames = 0
    last_gesture_time   = 0.0
    last_pause_time     = 0.0
    last_speed_time     = 0.0
    
    # Visual effect lists
    particles = []
    floating_texts = []

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ret, frame = cap.read()
            if not ret: break

            frame   = cv2.flip(frame, 1)
            H, W    = frame.shape[:2]
            paddle_y = H - PADDLE_Y_OFFSET
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Subtle dark tint
            dim = frame.copy()
            cv2.rectangle(dim, (0, 0), (W, H), (0, 0, 0), -1)
            frame = cv2.addWeighted(dim, 0.35, frame, 0.65, 0) # Made slightly darker for better contrast

            # Hand detection
            mp_img      = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hand_result = detector.detect(mp_img)
            hand_detected = False

            if hand_result.hand_landmarks:
                for lm in hand_result.hand_landmarks:
                    hand_detected = True
                    draw_hand_landmarks(frame, lm, W, H)

                    # Handle Pause/Unpause with Open Hand
                    if is_hand_open(lm):
                        now = time.time()
                        if now - last_pause_time > GESTURE_COOLDOWN:
                            if state == State.PLAYING:
                                state = State.PAUSED
                                last_pause_time = now
                            elif state == State.PAUSED:
                                state = State.PLAYING
                                last_pause_time = now

                    # Only process active gameplay gestures if we are currently PLAYING
                    if state == State.PLAYING:
                        # Update TARGET paddle x (for smooth lerping)
                        direction = get_paddle_direction(lm)
                        target_paddle_x += direction * paddle_speed
                        target_paddle_x = max(paddle_w // 2, min(W - paddle_w // 2, target_paddle_x))

                        # Handle Speed Gestures
                        speed_delta = get_speed_gesture(lm)
                        if speed_delta != 0:
                            now_s = time.time()
                            if now_s - last_speed_time > SPEED_GESTURE_COOLDOWN:
                                paddle_speed = max(PADDLE_SPEED_MIN, min(PADDLE_SPEED_MAX, paddle_speed + speed_delta * PADDLE_SPEED_STEP))
                                last_speed_time = now_s

                    # Handle Start Gesture / Unpause via Thumbs Up
                    if is_thumbs_up(lm):
                        now = time.time()
                        if now - last_gesture_time > GESTURE_COOLDOWN:
                            if state in (State.WAITING, State.GAME_OVER):
                                state    = State.PLAYING
                                ball     = Ball(float(W // 2), float(H // 2))
                                score    = 0
                                paddle_w = PADDLE_WIDTH_MAX
                                paddle_speed = PADDLE_SPEED
                                target_paddle_x = W // 2
                                particles.clear()
                                floating_texts.clear()
                                last_gesture_time = now
                            elif state == State.PAUSED:
                                state = State.PLAYING
                                last_pause_time = now
                                last_gesture_time = now

            # Smooth Paddle Movement (Lerping) - happens even when paused so it gracefully slides to a stop
            paddle_x += (target_paddle_x - paddle_x) * 0.3

            # Game logic (only updates if playing)
            if state == State.PLAYING and ball is not None:
                lost, bounced = ball.update(W, H, paddle_x, paddle_y, paddle_w, PADDLE_HEIGHT)

                if bounced:
                    score += 1
                    bounce_flash_frames = 10
                    paddle_w = max(PADDLE_WIDTH_MIN, PADDLE_WIDTH_MAX - score * 2)
                    
                    # Spawn particles
                    for _ in range(12):
                        particles.append(Particle(ball.x, paddle_y - PADDLE_HEIGHT//2))
                        
                    # Spawn floating text
                    floating_texts.append(FloatingText(f"+1", ball.x - 10, paddle_y - 20))

                if lost:
                    state      = State.GAME_OVER
                    high_score = max(high_score, score)
                    
                    # Screen shake simulation (draw border)
                    cv2.rectangle(frame, (0,0), (W,H), (0,0,255), 15)

            # Update VFX (only process physics if playing, but still draw if paused)
            for p in reversed(particles):
                if state == State.PLAYING:
                    p.update()
                p.draw(frame)
                if p.life <= 0:
                    particles.remove(p)
                    
            for ft in reversed(floating_texts):
                if state == State.PLAYING:
                    ft.update()
                ft.draw(frame)
                if ft.life <= 0:
                    floating_texts.remove(ft)

            # Drawing (Paddle and Ball)
            if state in (State.PLAYING, State.PAUSED, State.GAME_OVER):
                p_color = PADDLE_FLASH if bounce_flash_frames > 0 else PADDLE_COLOR
                draw_paddle(frame, paddle_x, paddle_y, paddle_w, PADDLE_HEIGHT, p_color)
                if bounce_flash_frames > 0 and state == State.PLAYING:
                    bounce_flash_frames -= 1

            if ball is not None and state in (State.PLAYING, State.PAUSED):
                ball.draw(frame)

            # Draw UI (Handles the dark screen overlay for PAUSE internally)
            draw_hud(frame, score, high_score, hand_detected, state)

            if state in (State.PLAYING, State.PAUSED):
                # Progress bar for speed visually indicates power
                speed_ratio = (paddle_speed - PADDLE_SPEED_MIN) / (PADDLE_SPEED_MAX - PADDLE_SPEED_MIN)
                cv2.putText(frame, f"Speed : {paddle_speed}", (15, 115), FONT, 0.65, (150, 200, 150), 1, cv2.LINE_AA)
                cv2.rectangle(frame, (15, 125), (15 + int(100 * speed_ratio), 133), (150, 200, 150), -1)
                cv2.rectangle(frame, (15, 125), (115, 133), (255, 255, 255), 1)

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF in [ord("q"), 27]:
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()