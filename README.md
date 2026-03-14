# 🔴 Red Ball Bounce – Hand Gesture Game

A webcam-based arcade game where you control a paddle using your **index finger** and start/restart with a **thumbs-up** gesture.

---

## How to Play

| Gesture | Action |
|---------|--------|
| 👍 **Thumbs Up** | Start / Restart the game |
| ☝️ **Index Finger** | Move the paddle left/right |
| `Q` or `ESC` | Quit |

- Keep the red ball bouncing off your paddle.
- The **paddle shrinks** as your score increases — stay sharp!
- The game ends when the ball falls below the paddle.

---

## Setup

```bash
# 1. Create & activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the game
python game.py
```

---

## Requirements

- Python 3.8+
- Webcam
- Good lighting for reliable hand detection

---

## Project Structure

```
red-ball-bounce/
├── game.py           # Main game file
├── requirements.txt  # Python dependencies
└── README.md
```
