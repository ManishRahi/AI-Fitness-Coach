import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import sqlite3
import threading
import warnings
from datetime import datetime, timezone, timedelta
from flask import (Flask, render_template, Response,
                   request, jsonify, session, redirect, url_for, flash, get_flashed_messages)
from werkzeug.security import generate_password_hash, check_password_hash

warnings.filterwarnings("ignore", category=UserWarning)


app = Flask(__name__)
app.secret_key = 'aifitness-secret-key-2024'   # change for production

# ── IST timezone helper ───────────────────────────────────────────────────────
IST = timezone(timedelta(hours=5, minutes=30))

def now_ist():
    return datetime.now(IST)

def fmt_ist(dt: datetime) -> str:
    """Return a human-readable IST timestamp string."""
    if dt is None:
        return '—'
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(IST).strftime('%d %b %Y  %I:%M:%S %p IST')

# ── SQLite setup ──────────────────────────────────────────────────────────────
DB_PATH = 'workout_history.db'

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    # Users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            email         TEXT UNIQUE NOT NULL,
            name          TEXT NOT NULL DEFAULT '',
            password_hash TEXT NOT NULL DEFAULT '',
            total_xp      INTEGER DEFAULT 0,
            level         INTEGER DEFAULT 1,
            created_at    TEXT
        )
    ''')
    # Migrations: add columns if upgrading from older schema
    existing_cols = [row[1] for row in c.execute('PRAGMA table_info(users)').fetchall()]
    for col, defn in [('password_hash', 'TEXT NOT NULL DEFAULT ""'),
                      ('total_xp',      'INTEGER DEFAULT 0'),
                      ('level',         'INTEGER DEFAULT 1')]:
        if col not in existing_cols:
            c.execute(f'ALTER TABLE users ADD COLUMN {col} {defn}')
    # Workouts table
    c.execute('''
        CREATE TABLE IF NOT EXISTS workouts (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            exercise   TEXT NOT NULL,
            reps       INTEGER DEFAULT 0,
            start_ist  TEXT,
            end_ist    TEXT,
            duration_s INTEGER DEFAULT 0
        )
    ''')
    # Earned badges table
    c.execute('''
        CREATE TABLE IF NOT EXISTS earned_badges (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email  TEXT NOT NULL,
            badge_name  TEXT NOT NULL,
            date_earned TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ── Global session state (thread-safe) ────────────────────────────────────────
state_lock       = threading.Lock()
TARGET_EXERCISE  = None
REP_COUNT        = 0
MOVEMENT_STAGE   = None        # "down" | "up" | None
LAST_STATUS      = "waiting"   # waiting | wrong_exercise | bad_form | correct
CURRENT_FORM_CUE = "Adjust your posture!"  # granular biomechanical feedback
SESSION_START    = None        # datetime in IST

# ── Label normalisation ───────────────────────────────────────────────────────
LABEL_NORMALISE = {
    "russian twists": "russian twist",
}

# ── Exercise metadata for home grid ──────────────────────────────────────────
EXERCISES = [
    # (slug, display name, icon, category)
    ("squat",               "Squat",               "🦵", "Lower Body"),
    ("deadlift",            "Deadlift",             "🏋", "Lower Body"),
    ("romanian deadlift",   "Romanian Deadlift",    "🏋", "Lower Body"),
    ("hip thrust",          "Hip Thrust",           "🦵", "Lower Body"),
    ("leg extension",       "Leg Extension",        "🦵", "Lower Body"),
    ("leg raises",          "Leg Raises",           "🦵", "Lower Body"),
    ("push up",             "Push Up",              "💪", "Push"),
    ("bench press",         "Bench Press",          "🏋", "Push"),
    ("incline bench press", "Incline Bench Press",  "🏋", "Push"),
    ("decline bench press", "Decline Bench Press",  "🏋", "Push"),
    ("chest fly machine",   "Chest Fly Machine",    "💪", "Push"),
    ("tricep pushdown",     "Tricep Pushdown",      "💪", "Push"),
    ("tricep dips",         "Tricep Dips",          "💪", "Push"),
    ("pull up",             "Pull Up",              "💪", "Pull"),
    ("lat pulldown",        "Lat Pulldown",         "🏋", "Pull"),
    ("t bar row",           "T-Bar Row",            "🏋", "Pull"),
    ("shoulder press",      "Shoulder Press",       "💪", "Shoulders"),
    ("lateral raise",       "Lateral Raise",        "💪", "Shoulders"),
    ("barbell biceps curl", "Barbell Biceps Curl",  "💪", "Arms"),
    ("hammer curl",         "Hammer Curl",          "💪", "Arms"),
    ("jumping jack",        "Jumping Jack",         "⚡", "Cardio"),
    ("russian twist",       "Russian Twist",        "🔄", "Core"),
    ("arm raise",           "Arm Raise",            "💪", "Core"),
    ("plank",               "Plank",                "🧘", "Core"),
    ("knee extension",      "Knee Extension",       "🦵", "Rehab"),
    ("sit to stand",        "Sit to Stand",         "🧍", "Rehab"),
    ("downdog",             "Down Dog",             "🧘", "Yoga"),
    ("goddess",             "Goddess",              "🧘", "Yoga"),
    ("tree",                "Tree Pose",            "🌳", "Yoga"),
    ("warrior2",            "Warrior II",           "🧘", "Yoga"),
]

# ── Exercise display metadata (display names + Icons8 image URLs) ─────────────
# Keys = original dataset labels (must NOT be changed)
EXERCISE_META = {
    'squat':               {'display_name': 'Squat',               'image_url': 'https://img.icons8.com/color/96/barbell-squats.png'},
    'deadlift':            {'display_name': 'Deadlift',            'image_url': 'https://img.icons8.com/color/96/deadlift.png'},
    'romanian deadlift':   {'display_name': 'Romanian Deadlift',   'image_url': 'https://img.icons8.com/color/96/weightlifting.png'},
    'hip thrust':          {'display_name': 'Hip Thrust',          'image_url': 'https://img.icons8.com/color/96/pelvis.png'},
    'leg extension':       {'display_name': 'Leg Extension',       'image_url': 'https://img.icons8.com/color/96/leg-curl.png'},
    'leg raises':          {'display_name': 'Leg Raises',          'image_url': 'https://img.icons8.com/color/96/abdominal.png'},
    'push up':             {'display_name': 'Push-Up',             'image_url': 'https://img.icons8.com/color/96/push-ups.png'},
    'bench press':         {'display_name': 'Bench Press',         'image_url': 'https://img.icons8.com/color/96/bench-press.png'},
    'incline bench press': {'display_name': 'Incline Press',       'image_url': 'https://img.icons8.com/color/96/incline-bench-press.png'},
    'decline bench press': {'display_name': 'Decline Press',       'image_url': 'https://img.icons8.com/color/96/decline-bench-press.png'},
    'chest fly machine':   {'display_name': 'Chest Fly',           'image_url': 'https://img.icons8.com/color/96/chest-fly.png'},
    'tricep pushdown':     {'display_name': 'Tricep Pushdown',     'image_url': 'https://img.icons8.com/color/96/tricep-pushdown.png'},
    'tricep dips':         {'display_name': 'Tricep Dips',         'image_url': 'https://img.icons8.com/color/96/dips.png'},
    'pull up':             {'display_name': 'Pull-Up',             'image_url': 'https://img.icons8.com/color/96/pull-ups.png'},
    'lat pulldown':        {'display_name': 'Lat Pulldown',        'image_url': 'https://img.icons8.com/color/96/lat-pulldown.png'},
    't bar row':           {'display_name': 'T-Bar Row',           'image_url': 'https://img.icons8.com/color/96/rowing.png'},
    'shoulder press':      {'display_name': 'Shoulder Press',      'image_url': 'https://img.icons8.com/color/96/shoulder-press.png'},
    'lateral raise':       {'display_name': 'Lateral Raise',       'image_url': 'https://img.icons8.com/color/96/lateral-raise.png'},
    'barbell biceps curl': {'display_name': 'Bicep Curl',          'image_url': 'https://img.icons8.com/color/96/bicep-curl.png'},
    'hammer curl':         {'display_name': 'Hammer Curl',         'image_url': 'https://img.icons8.com/color/96/dumbbell.png'},
    'jumping jack':        {'display_name': 'Jumping Jacks',       'image_url': 'https://img.icons8.com/color/96/jumping-jack.png'},
    'russian twist':       {'display_name': 'Russian Twist',       'image_url': 'https://img.icons8.com/color/96/russian-twist.png'},
    'arm raise':           {'display_name': 'Front Raise',         'image_url': 'https://img.icons8.com/color/96/arm-raise.png'},
    'plank':               {'display_name': 'Plank',               'image_url': 'https://img.icons8.com/color/96/plank.png'},
    'knee extension':      {'display_name': 'Knee Extension',      'image_url': 'https://img.icons8.com/color/96/knee.png'},
    'sit to stand':        {'display_name': 'Sit-to-Stand',        'image_url': 'https://img.icons8.com/color/96/standing-person.png'},
    'downdog':             {'display_name': 'Downward Dog',        'image_url': 'https://img.icons8.com/color/96/yoga.png'},
    'goddess':             {'display_name': 'Goddess Pose',        'image_url': 'https://img.icons8.com/color/96/meditation.png'},
    'tree':                {'display_name': 'Tree Pose',           'image_url': 'https://img.icons8.com/color/96/tree-pose.png'},
    'warrior2':            {'display_name': 'Warrior II',          'image_url': 'https://img.icons8.com/color/96/warrior.png'},
}

# ── Form confidence threshold ────────────────────────────────────────────────
# Reps are counted when the form model's P(Correct) >= this value.
# 1.0 = only hard "Correct" counts  |  0.0 = always count (ignore form)
# Recommended range: 0.25 – 0.50
FORM_CONFIDENCE_THRESHOLD = 0.35

# ── Exercise thresholds + granular form cues ─────────────────────────────────
# form_cues: list of (joint, operator, threshold, feedback_string)
#   '>' fires when measured angle > threshold
#   '<' fires when measured angle < threshold
# Cues are checked in order; the first match is returned.
EXERCISE_THRESHOLDS = {
    "squat": {
        "joint": "knee", "down": 100, "up": 160,
        "form_cues": [
            ("knee",     ">", 105, "Squat deeper — bend your knees more!"),
            ("hip",      "<",  70, "Keep your chest up and back straight!"),
            ("ankle",    ">", 100, "Drive your knees out over your toes!"),
        ],
    },
    "deadlift": {
        "joint": "hip", "down": 90, "up": 160,
        "form_cues": [
            ("hip",      ">", 110, "Hinge deeper at the hip!"),
            ("knee",     "<",  80, "Keep a soft bend in your knees!"),
            ("shoulder", "<",  40, "Keep your shoulders back and proud!"),
        ],
    },
    "romanian deadlift": {
        "joint": "hip", "down": 100, "up": 160,
        "form_cues": [
            ("hip",      ">", 120, "Push your hips back further!"),
            ("knee",     "<",  60, "Micro-bend your knees — don't fully lock!"),
            ("shoulder", "<",  35, "Retract your shoulder blades!"),
        ],
    },
    "hip thrust": {
        "joint": "hip", "down": 90, "up": 155,
        "form_cues": [
            ("hip",      "<", 140, "Drive your hips higher — full extension!"),
            ("knee",     ">", 110, "Keep shins vertical, knees over ankles!"),
        ],
    },
    "leg extension": {
        "joint": "knee", "down": 80, "up": 155,
        "form_cues": [
            ("knee",     "<", 140, "Extend fully — straighten the leg completely!"),
            ("hip",      "<",  70, "Sit back properly — don't hunch forward!"),
        ],
    },
    "leg raises": {
        "joint": "hip", "down": 80, "up": 155,
        "form_cues": [
            ("hip",      ">", 100, "Raise your legs higher for full range!"),
            ("knee",     "<", 155, "Keep legs straighter — minimal knee bend!"),
        ],
    },
    "push up": {
        "joint": "elbow", "down": 75, "up": 155,
        "form_cues": [
            ("elbow",    ">",  90, "Lower your chest closer to the ground!"),
            ("shoulder", ">",  60, "Keep elbows tucked — don't flare them!"),
            ("hip",      "<", 160, "Keep your body in a straight plank line!"),
        ],
    },
    "bench press": {
        "joint": "elbow", "down": 75, "up": 155,
        "form_cues": [
            ("elbow",    ">",  90, "Lower the bar deeper to your chest!"),
            ("shoulder", ">",  80, "Keep elbows at ~45° — don't flare!"),
        ],
    },
    "incline bench press": {
        "joint": "elbow", "down": 75, "up": 155,
        "form_cues": [
            ("elbow",    ">",  90, "Lower the bar to your upper chest!"),
            ("shoulder", ">",  80, "Control the elbows — tuck slightly!"),
        ],
    },
    "decline bench press": {
        "joint": "elbow", "down": 75, "up": 155,
        "form_cues": [
            ("elbow",    ">",  90, "Lower the bar fully to your lower chest!"),
        ],
    },
    "chest fly machine": {
        "joint": "shoulder", "down": 55, "up": 130,
        "form_cues": [
            ("shoulder", ">",  75, "Open your arms wider — full stretch!"),
            ("elbow",    "<", 140, "Keep a slight bend in your elbows!"),
        ],
    },
    "tricep pushdown": {
        "joint": "elbow", "down": 50, "up": 145,
        "form_cues": [
            ("elbow",    ">",  70, "Push down further — lock out fully!"),
            ("shoulder", ">",  45, "Keep your upper arms pinned to your sides!"),
        ],
    },
    "tricep dips": {
        "joint": "elbow", "down": 75, "up": 145,
        "form_cues": [
            ("elbow",    ">",  95, "Dip lower — elbows to 90°!"),
            ("shoulder", "<",  50, "Keep shoulders down, away from ears!"),
        ],
    },
    "pull up": {
        "joint": "elbow", "down": 160, "up": 60,
        "form_cues": [
            ("elbow",    ">",  90, "Pull higher — chin above the bar!"),
            ("shoulder", "<",  40, "Depress your scapula — shoulders down!"),
        ],
    },
    "lat pulldown": {
        "joint": "elbow", "down": 155, "up": 70,
        "form_cues": [
            ("elbow",    ">", 100, "Pull the bar to your upper chest!"),
            ("shoulder", "<",  45, "Retract your shoulder blades as you pull!"),
        ],
    },
    "t bar row": {
        "joint": "elbow", "down": 155, "up": 75,
        "form_cues": [
            ("elbow",    ">", 100, "Row higher — elbows past your torso!"),
            ("hip",      "<",  60, "Keep your back flat — don't round!"),
        ],
    },
    "shoulder press": {
        "joint": "elbow", "down": 80, "up": 160,
        "form_cues": [
            ("elbow",    "<", 150, "Press all the way up — full extension!"),
            ("shoulder", ">",  90, "Don't flare your elbows — tuck slightly!"),
        ],
    },
    "lateral raise": {
        "joint": "shoulder", "down": 55, "up": 140,
        "form_cues": [
            ("shoulder", "<", 100, "Raise arms to shoulder height — higher!"),
            ("elbow",    "<", 155, "Keep elbows almost fully extended!"),
        ],
    },
    "barbell biceps curl": {
        "joint": "elbow", "down": 160, "up": 55,
        "form_cues": [
            ("elbow",    ">",  80, "Curl higher — bring the bar to your shoulders!"),
            ("shoulder", ">",  40, "Keep upper arms still — don't swing!"),
            ("hip",      "<", 165, "Stand tall — stop using your back!"),
        ],
    },
    "hammer curl": {
        "joint": "elbow", "down": 160, "up": 55,
        "form_cues": [
            ("elbow",    ">",  80, "Curl higher — full range of motion!"),
            ("shoulder", ">",  40, "Keep your upper arm locked to your side!"),
        ],
    },
    "jumping jack": {
        "joint": "shoulder", "down": 30, "up": 110,
        "form_cues": [
            ("shoulder", "<",  90, "Raise arms fully overhead!"),
            ("knee",     "<", 155, "Land softly — keep a slight knee bend!"),
        ],
    },
    "russian twist": {
        "joint": "hip", "down": 80, "up": 130,
        "form_cues": [
            ("hip",      "<",  95, "Lean back further to engage your core!"),
            ("knee",     "<", 100, "Keep feet raised off the ground!"),
        ],
    },
    "arm raise": {
        "joint": "shoulder", "down": 30, "up": 130,
        "form_cues": [
            ("shoulder", "<", 110, "Raise arm to shoulder height or above!"),
            ("elbow",    "<", 160, "Keep your arm straighter as you raise!"),
        ],
    },
    "knee extension": {
        "joint": "knee", "down": 80, "up": 160,
        "form_cues": [
            ("knee",     "<", 145, "Extend your knee fully — straighten the leg!"),
        ],
    },
    "sit to stand": {
        "joint": "knee", "down": 90, "up": 160,
        "form_cues": [
            ("knee",     ">", 110, "Sit back lower before standing!"),
            ("hip",      "<",  80, "Keep your torso upright as you rise!"),
        ],
    },
    "downdog":  {"joint": "hip",  "down": 999, "up": 0,
        "form_cues": [("hip",  "<", 150, "Push hips higher — straighten your body!")]},
    "goddess":  {"joint": "knee", "down": 999, "up": 0,
        "form_cues": [("knee", ">", 110, "Sink lower — knees toward 90°!")]},
    "tree":     {"joint": "knee", "down": 999, "up": 0,
        "form_cues": [("hip",  "<", 170, "Square your hips — keep them level!")]},
    "warrior2": {"joint": "knee", "down": 999, "up": 0,
        "form_cues": [("knee", ">", 110, "Bend your front knee deeper!")]},
    "plank":    {"joint": "hip",  "down": 999, "up": 0,
        "form_cues": [
            ("hip", "<", 155, "Raise your hips — keep a straight line!"),
            ("hip", ">", 185, "Lower your hips — don't pike up!"),
        ]},
}

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading models…")
model      = joblib.load('exercise_classifier.pkl')
form_model = joblib.load('form_checker.pkl')
print("Models loaded.")

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose       = mp_pose.Pose(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5,
                          model_complexity=1)

FEATURE_NAMES = [
    'Shoulder_Angle', 'Elbow_Angle', 'Hip_Angle', 'Knee_Angle', 'Ankle_Angle',
    'Shoulder_Ground_Angle', 'Elbow_Ground_Angle', 'Hip_Ground_Angle',
    'Knee_Ground_Angle', 'Ankle_Ground_Angle'
]

# ── Angle helpers ─────────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y]); b = np.array([b.x, b.y]); c = np.array([c.x, c.y])
    rad = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(rad * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else angle

def calculate_ground_angle(a, b):
    a = np.array([a.x, a.y]); b = np.array([b.x, b.y])
    return np.abs(np.arctan2(b[1]-a[1], b[0]-a[0]) * 180.0 / np.pi)

def extract_angles(landmarks):
    L = mp_pose.PoseLandmark; lm = landmarks
    return {
        "shoulder": calculate_angle(lm[L.LEFT_HIP.value],      lm[L.LEFT_SHOULDER.value], lm[L.LEFT_ELBOW.value]),
        "elbow":    calculate_angle(lm[L.LEFT_SHOULDER.value],  lm[L.LEFT_ELBOW.value],    lm[L.LEFT_WRIST.value]),
        "hip":      calculate_angle(lm[L.LEFT_SHOULDER.value],  lm[L.LEFT_HIP.value],      lm[L.LEFT_KNEE.value]),
        "knee":     calculate_angle(lm[L.LEFT_HIP.value],       lm[L.LEFT_KNEE.value],     lm[L.LEFT_ANKLE.value]),
        "ankle":    calculate_angle(lm[L.LEFT_KNEE.value],      lm[L.LEFT_ANKLE.value],    lm[L.LEFT_FOOT_INDEX.value]),
        "s_grnd":   calculate_ground_angle(lm[L.LEFT_SHOULDER.value], lm[L.LEFT_ELBOW.value]),
        "e_grnd":   calculate_ground_angle(lm[L.LEFT_ELBOW.value],    lm[L.LEFT_WRIST.value]),
        "h_grnd":   calculate_ground_angle(lm[L.LEFT_HIP.value],      lm[L.LEFT_KNEE.value]),
        "k_grnd":   calculate_ground_angle(lm[L.LEFT_KNEE.value],     lm[L.LEFT_ANKLE.value]),
        "a_grnd":   calculate_ground_angle(lm[L.LEFT_ANKLE.value],    lm[L.LEFT_FOOT_INDEX.value]),
    }

def angles_to_df(a):
    return pd.DataFrame([[
        a["shoulder"], a["elbow"], a["hip"], a["knee"], a["ankle"],
        a["s_grnd"],   a["e_grnd"], a["h_grnd"], a["k_grnd"], a["a_grnd"]
    ]], columns=FEATURE_NAMES)

# ── Rep counter ───────────────────────────────────────────────────────────────
def update_rep_count(exercise, angles):
    global REP_COUNT, MOVEMENT_STAGE
    cfg = EXERCISE_THRESHOLDS.get(exercise)
    if cfg is None:
        return
    joint      = cfg["joint"]
    down_angle = cfg["down"]
    up_angle   = cfg["up"]
    angle_val  = angles[joint]
    inverted   = down_angle > up_angle
    if inverted:
        if angle_val > down_angle:  MOVEMENT_STAGE = "down"
        if angle_val < up_angle and MOVEMENT_STAGE == "down":
            REP_COUNT += 1; MOVEMENT_STAGE = "up"
    else:
        if angle_val < down_angle:  MOVEMENT_STAGE = "down"
        if angle_val > up_angle and MOVEMENT_STAGE == "down":
            REP_COUNT += 1; MOVEMENT_STAGE = "up"

# ── Skeleton colours (BGR) ─────────────────────────────────────────────────────
CLR_CORRECT  = (150, 230, 150)
CLR_BAD_FORM = (140, 180, 255)
CLR_WRONG    = (150, 140, 220)
CLR_NEUTRAL  = (200, 200, 200)

# ── Video streaming loop ──────────────────────────────────────────────────────
def _pick_form_cue(exercise: str, angles: dict) -> str:
    """Evaluate form_cues for the active exercise and return the first matching cue."""
    cfg = EXERCISE_THRESHOLDS.get(exercise, {})
    for joint, op, threshold, cue in cfg.get("form_cues", []):
        val = angles.get(joint)
        if val is None:
            continue
        if op == ">" and val > threshold:
            return cue
        if op == "<" and val < threshold:
            return cue
    return "Adjust your posture!"


def generate_frames():
    global TARGET_EXERCISE, REP_COUNT, MOVEMENT_STAGE, LAST_STATUS, CURRENT_FORM_CUE

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame   = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)

        with state_lock:
            target = TARGET_EXERCISE

        if target is None:
            with state_lock:
                LAST_STATUS = "waiting"
        else:
            sk_color = CLR_NEUTRAL
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                try:
                    angles  = extract_angles(lm)
                    feat_df = angles_to_df(angles)
                    raw_pred  = model.predict(feat_df)[0]
                    predicted = LABEL_NORMALISE.get(raw_pred, raw_pred)

                    if predicted != target:
                        sk_color = CLR_WRONG
                        with state_lock:
                            LAST_STATUS = "wrong_exercise"
                    else:
                        form_df = feat_df.copy()
                        form_df.insert(0, 'Label', predicted)
                        # Use probability so we accept reps at lower confidence
                        form_classes = list(form_model.classes_)
                        form_proba   = form_model.predict_proba(form_df)[0]
                        correct_idx  = form_classes.index('Correct') if 'Correct' in form_classes else -1
                        p_correct    = form_proba[correct_idx] if correct_idx >= 0 else 0.0

                        if p_correct < FORM_CONFIDENCE_THRESHOLD:
                            sk_color = CLR_BAD_FORM
                            cue = _pick_form_cue(target, angles)
                            with state_lock:
                                LAST_STATUS = "bad_form"
                                CURRENT_FORM_CUE = cue
                        else:
                            sk_color = CLR_CORRECT
                            with state_lock:
                                update_rep_count(target, angles)
                                LAST_STATUS = "correct"
                except Exception as exc:
                    print(f"Inference error: {exc}")

                # Draw skeleton ONLY — no text overlays on the feed
                spec = mp_drawing.DrawingSpec(color=sk_color, thickness=2, circle_radius=3)
                mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=spec, connection_drawing_spec=spec)

        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

    cap.release()

# ── Auth helpers ──────────────────────────────────────────────────────────────
def get_user_by_email(email: str):
    """Return (email, name, password_hash) row or None."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT email, name, password_hash FROM users WHERE email=?', (email,))
    row = c.fetchone()
    conn.close()
    return row

def create_user(email: str, name: str, password: str) -> str:
    """Insert a new user with hashed password. Returns display name."""
    display = name.strip() or email.split('@')[0]
    pw_hash = generate_password_hash(password)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        'INSERT INTO users (email, name, password_hash, created_at) VALUES (?,?,?,?)',
        (email, display, pw_hash, fmt_ist(now_ist()))
    )
    conn.commit()
    conn.close()
    return display

def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'email' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ── Streak / history helpers ──────────────────────────────────────────────────
def get_streak(email: str) -> int:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT end_ist FROM workouts WHERE user_email=? ORDER BY id DESC', (email,))
    rows = c.fetchall()
    conn.close()
    if not rows:
        return 0
    today = now_ist().date()
    streak = 0
    days_seen = set()
    for (end_str,) in rows:
        try:
            d = datetime.strptime(end_str.split(' IST')[0].strip(), '%d %b %Y  %I:%M:%S %p').date()
            days_seen.add(d)
        except Exception:
            continue
    current = today
    while current in days_seen:
        streak += 1
        current -= timedelta(days=1)
    return streak

def get_history(email: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''SELECT exercise, reps, duration_s, start_ist, end_ist
                 FROM workouts WHERE user_email=? ORDER BY id DESC LIMIT 50''', (email,))
    rows = c.fetchall()
    conn.close()
    result = []
    for exercise, reps, dur_s, start_ist, end_ist in rows:
        m, s = divmod(dur_s, 60)
        result.append({
            'exercise':  exercise,
            'reps':      reps,
            'duration':  f"{m}m {s}s" if m else f"{s}s",
            'start_ist': start_ist,
            'end_ist':   end_ist,
        })
    return result

# ── XP / Level / Badge helpers ────────────────────────────────────────────────
XP_PER_REP   = 10
XP_PER_LEVEL = 500

# 20-tier badge definitions: (badge_name, emoji, condition_fn(lifetime_stats))
# lifetime_stats keys: total_reps, total_sessions, level,
#                      push_up_reps, squat_reps, plank_reps
BADGES = [
    ('The First Step',        '🌱', lambda s: s['total_sessions'] >= 1),
    ('Iron Novice',           '🔩', lambda s: s['level'] >= 2),
    ('Century Club',          '💯', lambda s: s['total_reps'] >= 100),
    ('Push-Up Initiate',      '👊', lambda s: s['push_up_reps'] >= 50),
    ('Squat Initiate',        '🦵', lambda s: s['squat_reps'] >= 50),
    ('Core Crusher',          '🔥', lambda s: s['plank_reps'] >= 50),
    ('Iron Disciple',         '⚙️', lambda s: s['level'] >= 5),
    ('The Spartan',           '🛡️', lambda s: s['total_reps'] >= 300),
    ('Push-Up Centurion',     '💪', lambda s: s['push_up_reps'] >= 100),
    ('Squat Centurion',       '🏆', lambda s: s['squat_reps'] >= 100),
    ('Iron Warrior',          '⚔️', lambda s: s['level'] >= 10),
    ('Half-Millennium',       '🌟', lambda s: s['total_reps'] >= 500),
    ('Push-Up Master',        '🥊', lambda s: s['push_up_reps'] >= 250),
    ('Squat Master',          '🔱', lambda s: s['squat_reps'] >= 250),
    ('The Gladiator',         '⚡', lambda s: s['total_reps'] >= 1000),
    ('Iron Vanguard',         '🌐', lambda s: s['level'] >= 20),
    ('Gravity Defier',        '🚀', lambda s: s['push_up_reps'] >= 500),
    ('Quadzilla',             '🦾', lambda s: s['squat_reps'] >= 500),
    ('The Olympian',          '🏅', lambda s: s['total_reps'] >= 5000),
    ('AI Fitness Grandmaster','👑', lambda s: s['level'] >= 50),
]
BADGE_EMOJI = {name: emoji for name, emoji, _ in BADGES}

# Master badge catalogue — used by the /badges Trophy Room page
MASTER_BADGES = [
    {'name': 'The First Step',         'description': 'Complete your 1st workout',         'icon_url': 'https://img.icons8.com/color/96/finishing-flag.png'},
    {'name': 'Iron Novice',            'description': 'Reach Level 2',                     'icon_url': 'https://img.icons8.com/color/96/dumbbell.png'},
    {'name': 'Century Club',           'description': 'Accumulate 100 total reps',         'icon_url': 'https://img.icons8.com/color/96/prize.png'},
    {'name': 'Push-Up Initiate',       'description': '50 push-up reps completed',         'icon_url': 'https://img.icons8.com/color/96/push-ups.png'},
    {'name': 'Squat Initiate',         'description': '50 squat reps completed',           'icon_url': 'https://img.icons8.com/color/96/barbell.png'},
    {'name': 'Core Crusher',           'description': '50 plank reps completed',           'icon_url': 'https://img.icons8.com/color/96/abdominal.png'},
    {'name': 'Iron Disciple',          'description': 'Reach Level 5',                     'icon_url': 'https://img.icons8.com/color/96/medal2.png'},
    {'name': 'The Spartan',            'description': '300 total reps completed',          'icon_url': 'https://img.icons8.com/color/96/gladiator-helmet.png'},
    {'name': 'Push-Up Centurion',      'description': '100 push-up reps completed',        'icon_url': 'https://img.icons8.com/color/96/muscle-up.png'},
    {'name': 'Squat Centurion',        'description': '100 squat reps completed',          'icon_url': 'https://img.icons8.com/color/96/trophy.png'},
    {'name': 'Iron Warrior',           'description': 'Reach Level 10',                    'icon_url': 'https://img.icons8.com/color/96/spartan-helmet.png'},
    {'name': 'Half-Millennium',        'description': '500 total reps completed',          'icon_url': 'https://img.icons8.com/color/96/star.png'},
    {'name': 'Push-Up Master',         'description': '250 push-up reps completed',        'icon_url': 'https://img.icons8.com/color/96/boxing-glove.png'},
    {'name': 'Squat Master',           'description': '250 squat reps completed',          'icon_url': 'https://img.icons8.com/color/96/strength.png'},
    {'name': 'The Gladiator',          'description': '1,000 total reps completed',        'icon_url': 'https://img.icons8.com/color/96/lightning-bolt.png'},
    {'name': 'Iron Vanguard',          'description': 'Reach Level 20',                    'icon_url': 'https://img.icons8.com/color/96/shield.png'},
    {'name': 'Gravity Defier',         'description': '500 push-up reps completed',        'icon_url': 'https://img.icons8.com/color/96/rocket.png'},
    {'name': 'Quadzilla',              'description': '500 squat reps completed',          'icon_url': 'https://img.icons8.com/color/96/leg-curl.png'},
    {'name': 'The Olympian',           'description': '5,000 total reps completed',        'icon_url': 'https://img.icons8.com/color/96/olympic-rings.png'},
    {'name': 'AI Fitness Grandmaster', 'description': 'Reach Level 50 — true mastery',    'icon_url': 'https://img.icons8.com/color/96/crown.png'},
]


def _calc_level(total_xp: int) -> int:
    return max(1, (total_xp // XP_PER_LEVEL) + 1)


def _award_badges(email: str, conn, c):
    """Check and award any newly earned badges in a single DB round-trip."""
    # Gather lifetime stats
    c.execute('SELECT COUNT(*), COALESCE(SUM(reps),0) FROM workouts WHERE user_email=?', (email,))
    total_sessions, total_reps = c.fetchone()

    c.execute('SELECT COALESCE(SUM(reps),0) FROM workouts WHERE user_email=? AND exercise=?', (email, 'push up'))
    push_up_reps = c.fetchone()[0]

    c.execute('SELECT COALESCE(SUM(reps),0) FROM workouts WHERE user_email=? AND exercise=?', (email, 'squat'))
    squat_reps = c.fetchone()[0]

    c.execute('SELECT COALESCE(SUM(reps),0) FROM workouts WHERE user_email=? AND exercise=?', (email, 'plank'))
    plank_reps = c.fetchone()[0]

    c.execute('SELECT level FROM users WHERE email=?', (email,))
    row   = c.fetchone()
    level = row[0] if row else 1

    stats = {
        'total_sessions': total_sessions,
        'total_reps':     total_reps,
        'push_up_reps':   push_up_reps,
        'squat_reps':     squat_reps,
        'plank_reps':     plank_reps,
        'level':          level,
    }

    # Fetch already-earned badge names
    c.execute('SELECT badge_name FROM earned_badges WHERE user_email=?', (email,))
    earned = {row[0] for row in c.fetchall()}

    now_str = fmt_ist(now_ist())
    for badge_name, _, condition in BADGES:
        if badge_name not in earned and condition(stats):
            c.execute(
                'INSERT INTO earned_badges (user_email, badge_name, date_earned) VALUES (?,?,?)',
                (email, badge_name, now_str)
            )


def save_workout(email: str, exercise: str, reps: int,
                 start_ist: str, end_ist: str, duration_s: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # 1. Insert workout row
    c.execute('''INSERT INTO workouts (user_email, exercise, reps, start_ist, end_ist, duration_s)
                 VALUES (?,?,?,?,?,?)''',
              (email, exercise, reps, start_ist, end_ist, duration_s))

    # 2. Award XP
    session_xp = reps * XP_PER_REP
    c.execute('UPDATE users SET total_xp = total_xp + ? WHERE email=?', (session_xp, email))

    # 3. Recalculate level
    c.execute('SELECT total_xp FROM users WHERE email=?', (email,))
    row      = c.fetchone()
    new_xp   = row[0] if row else 0
    new_level = _calc_level(new_xp)
    c.execute('UPDATE users SET level=? WHERE email=?', (new_level, email))

    # 4. Check & award badges
    _award_badges(email, conn, c)

    conn.commit()
    conn.close()


def get_xp_profile(email: str) -> dict:
    """Return level, total_xp, xp_in_level, xp_to_next, pct for the progress bar."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT total_xp, level FROM users WHERE email=?', (email,))
    row = c.fetchone()
    conn.close()
    total_xp = row[0] if row else 0
    level    = row[1] if row else 1
    xp_in_level  = total_xp % XP_PER_LEVEL
    xp_to_next   = XP_PER_LEVEL - xp_in_level
    pct          = round(xp_in_level / XP_PER_LEVEL * 100, 1)
    return {'level': level, 'total_xp': total_xp,
            'xp_in_level': xp_in_level, 'xp_to_next': xp_to_next, 'pct': pct}


def get_earned_badges(email: str) -> list:
    """Return list of dicts with badge_name, emoji, date_earned."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT badge_name, date_earned FROM earned_badges WHERE user_email=? ORDER BY id', (email,))
    rows = c.fetchall()
    conn.close()
    return [{'name': r[0], 'emoji': BADGE_EMOJI.get(r[0], '🏅'), 'date': r[1]} for r in rows]


def get_totals(email: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT COUNT(*), COALESCE(SUM(reps),0) FROM workouts WHERE user_email=?', (email,))
    total_sessions, total_reps = c.fetchone()
    conn.close()
    return total_sessions, total_reps

# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'email' in session:
        return redirect(url_for('home'))
    return redirect(url_for('login'))

@app.route('/signup', methods=['POST'])
def signup():
    username         = request.form.get('username', '').strip()
    email            = request.form.get('email', '').strip().lower()
    password         = request.form.get('password', '')
    confirm_password = request.form.get('confirm_password', '')

    if not username or not email or not password:
        flash('All fields are required.')
        return redirect(url_for('login') + '?tab=signup')
    if '@' not in email:
        flash('Please enter a valid email address.')
        return redirect(url_for('login') + '?tab=signup')
    if password != confirm_password:
        flash('Passwords do not match.')
        return redirect(url_for('login') + '?tab=signup')
    if len(password) < 6:
        flash('Password must be at least 6 characters.')
        return redirect(url_for('login') + '?tab=signup')
    if get_user_by_email(email):
        flash('An account with this email already exists. Please sign in.')
        return redirect(url_for('login') + '?tab=signup')

    display = create_user(email, username, password)
    session['email']     = email
    session['user_name'] = display
    return redirect(url_for('home'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not email or '@' not in email:
            flash('Please enter a valid email address.')
            return redirect(url_for('login'))

        user = get_user_by_email(email)
        if user is None:
            flash('No account found with this email.')
            return redirect(url_for('login'))

        _, display_name, pw_hash = user
        if not check_password_hash(pw_hash, password):
            flash('Incorrect password.')
            return redirect(url_for('login'))

        session['email']     = email
        session['user_name'] = display_name
        return redirect(url_for('home'))

    return render_template('login.html')

@app.route('/reset_password', methods=['POST'])
def reset_password():
    email            = request.form.get('email', '').strip().lower()
    new_password     = request.form.get('new_password', '')
    confirm_password = request.form.get('confirm_new_password', '')

    if not email or '@' not in email:
        flash('Please enter a valid email address.')
        return redirect(url_for('login') + '?tab=reset')

    if new_password != confirm_password:
        flash('Passwords do not match.')
        return redirect(url_for('login') + '?tab=reset')

    if len(new_password) < 6:
        flash('Password must be at least 6 characters.')
        return redirect(url_for('login') + '?tab=reset')

    user = get_user_by_email(email)
    if user is None:
        flash('No account found with that email.')
        return redirect(url_for('login') + '?tab=reset')

    new_hash = generate_password_hash(new_password)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('UPDATE users SET password_hash=? WHERE email=?', (new_hash, email))
    conn.commit()
    conn.close()

    flash('Password reset successfully! Please log in.')
    return redirect(url_for('login'))

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/home')
@login_required
def home():
    email = session['email']
    streak         = get_streak(email)
    total_sessions, total_reps = get_totals(email)
    xp_profile     = get_xp_profile(email)
    earned_badges  = get_earned_badges(email)

    exercises_ctx = [
        {
            'slug':         slug,
            'name':         EXERCISE_META.get(slug, {}).get('display_name', name),
            'image_url':    EXERCISE_META.get(slug, {}).get('image_url', ''),
            'category':     cat,
        }
        for slug, name, _, cat in EXERCISES
    ]
    return render_template('home.html',
                           streak=streak,
                           exercises=exercises_ctx,
                           exercise_meta=EXERCISE_META,
                           total_sessions=total_sessions,
                           total_reps=total_reps,
                           xp_profile=xp_profile,
                           earned_badges=earned_badges)

@app.route('/history')
@login_required
def history():
    import json as _json
    email = session['email']
    history_rows = get_history(email)

    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()

    # ── Chart 1: Exercise Distribution (total reps per exercise) ─────────────
    c.execute('''SELECT exercise, COALESCE(SUM(reps), 0) AS total
                 FROM workouts WHERE user_email=?
                 GROUP BY exercise ORDER BY total DESC''', (email,))
    dist_rows   = c.fetchall()
    dist_labels = [r[0].title() for r in dist_rows]
    dist_data   = [int(r[1]) for r in dist_rows]

    # ── Chart 2: Activity last 7 days (total reps per calendar day) ──────────
    today = now_ist().date()
    freq_labels, freq_data = [], []
    for i in range(6, -1, -1):
        day     = today - timedelta(days=i)
        day_str = day.strftime('%d %b %Y')        # matches stored IST string
        freq_labels.append(day.strftime('%a %d')) # e.g. "Mon 06"
        c.execute('''SELECT COALESCE(SUM(reps), 0) FROM workouts
                     WHERE user_email=? AND start_ist LIKE ?''',
                  (email, f'{day_str}%'))
        freq_data.append(int(c.fetchone()[0] or 0))

    conn.close()

    return render_template('history.html',
                           history=history_rows,
                           exercises_tried=len(dist_labels),
                           dist_labels=_json.dumps(dist_labels),
                           dist_data=_json.dumps(dist_data),
                           freq_labels=_json.dumps(freq_labels),
                           freq_data=_json.dumps(freq_data))

@app.route('/badges')
@login_required
def badges():
    email = session['email']
    conn  = sqlite3.connect(DB_PATH)
    c     = conn.cursor()
    c.execute('SELECT badge_name FROM earned_badges WHERE user_email=?', (email,))
    earned_names = {row[0] for row in c.fetchall()}
    conn.close()
    return render_template('badges.html',
                           master_badges=MASTER_BADGES,
                           earned_badges=earned_names)

@app.route('/workout/<exercise_name>')
@login_required
def workout(exercise_name):
    # Validate exercise name against known list
    known = {slug for slug, *_ in EXERCISES}
    if exercise_name not in known:
        return redirect(url_for('home'))
    return render_template('workout.html', exercise_name=exercise_name)

# ── Video & API routes ────────────────────────────────────────────────────────
@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_target', methods=['POST'])
@login_required
def set_target():
    global TARGET_EXERCISE, REP_COUNT, MOVEMENT_STAGE, LAST_STATUS, SESSION_START

    data     = request.get_json(force=True)
    exercise = data.get('exercise')

    with state_lock:
        # ── Stopping a session — persist to DB ────────────────────────────────
        if exercise is None and TARGET_EXERCISE is not None:
            end_time  = now_ist()
            reps_done = REP_COUNT
            ex_done   = TARGET_EXERCISE
            start_time = SESSION_START or end_time
            duration_s = int((end_time - start_time).total_seconds())
            # Save asynchronously so we don't block the response
            email = session.get('email', 'unknown')
            threading.Thread(
                target=save_workout,
                args=(email, ex_done, reps_done,
                      fmt_ist(start_time), fmt_ist(end_time), duration_s),
                daemon=True
            ).start()

        TARGET_EXERCISE = exercise
        REP_COUNT       = 0
        MOVEMENT_STAGE  = None
        LAST_STATUS     = "waiting"
        SESSION_START   = now_ist() if exercise else None

    return jsonify(status='ok', exercise=exercise)

@app.route('/stats')
@login_required
def stats():
    with state_lock:
        return jsonify(
            rep_count=REP_COUNT,
            exercise=TARGET_EXERCISE,
            status=LAST_STATUS,
            stage=MOVEMENT_STAGE,
            form_cue=CURRENT_FORM_CUE,
        )

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000, use_reloader=False)
