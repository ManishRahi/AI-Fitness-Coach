import os
import cv2
import mediapipe as mp
import numpy as np
import csv

# ---------------------------------------------------------------------------
# Angle helpers — identical math to extract_wlu_angles.py
# Two variants: one for MediaPipe landmark objects, one for raw coord arrays.
# ---------------------------------------------------------------------------

def calculate_angle(a, b, c):
    """Angle at joint b — takes MediaPipe Landmark objects."""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def calculate_ground_angle(a, b):
    """Angle from horizontal — takes MediaPipe Landmark objects."""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    radians = np.arctan2(b[1]-a[1], b[0]-a[0])
    return np.abs(radians * 180.0 / np.pi)

def calculate_angle_coords(a, b, c):
    """Angle at joint b — takes [x, y, z] numpy arrays (uses x,y only)."""
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    c = np.array(c[:2], dtype=float)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def calculate_ground_angle_coords(a, b):
    """Angle from horizontal — takes [x, y, z] numpy arrays."""
    a = np.array(a[:2], dtype=float)
    b = np.array(b[:2], dtype=float)
    radians = np.arctan2(b[1]-a[1], b[0]-a[0])
    return np.abs(radians * 180.0 / np.pi)

# ---------------------------------------------------------------------------
# MM-Fit joint indices  (15-joint Kinect skeleton used by MM-Fit)
# ---------------------------------------------------------------------------
# Index : Joint
#   0   : Right Shoulder      3 : Left Shoulder
#   1   : Right Elbow         4 : Left Elbow
#   2   : Right Wrist         5 : Left Wrist
#   6   : Right Hip           9 : Left Hip
#   7   : Right Knee         10 : Left Knee
#   8   : Right Ankle        11 : Left Ankle
#  12   : Right Ear          13 : Left Ear
#  14   : Neck / Nose
# No foot-index joint — ankle_angle and ankle_ground_angle will be None.

MM = {
    'RS': 0, 'RE': 1, 'RW': 2,
    'LS': 3, 'LE': 4, 'LW': 5,
    'RH': 6, 'RK': 7, 'RA': 8,
    'LH': 9, 'LK': 10, 'LA': 11,
}

# ---------------------------------------------------------------------------
# MM-Fit: read labels CSV  →  list of (start, end, exercise_name)
# ---------------------------------------------------------------------------

def parse_mmfit_labels(label_path):
    """Returns list of (start_frame, end_frame, exercise_name) tuples."""
    segments = []
    with open(label_path, newline='') as f:
        for row in csv.reader(f):
            row = [r.strip() for r in row if r.strip()]
            if len(row) >= 4:
                try:
                    start, end = int(row[0]), int(row[1])
                    exercise = row[3].strip()
                    segments.append((start, end, exercise))
                except ValueError:
                    pass
    return segments

# ---------------------------------------------------------------------------
# Process MM-Fit  (pose_3d.npy  +  labels CSV)
# ---------------------------------------------------------------------------

def process_mmfit(writer):
    base_dir = 'mm-fit'
    total_rows = 0

    if not os.path.exists(base_dir):
        print(f"[MM-Fit] Directory '{base_dir}' not found — skipping.")
        return total_rows

    workout_dirs = sorted([d.name for d in os.scandir(base_dir) if d.is_dir()])
    print(f"[MM-Fit] Found {len(workout_dirs)} workout sessions.")

    for wdir in workout_dirs:
        wpath = os.path.join(base_dir, wdir)

        # Locate pose_3d.npy and labels CSV
        pose_file   = os.path.join(wpath, f'{wdir}_pose_3d.npy')
        labels_file = os.path.join(wpath, f'{wdir}_labels.csv')

        if not os.path.exists(pose_file) or not os.path.exists(labels_file):
            print(f"  [MM-Fit] {wdir}: missing pose or labels file — skipping.")
            continue

        try:
            pose_3d  = np.load(pose_file)   # shape: (N_frames, N_joints, 3)
            segments = parse_mmfit_labels(labels_file)
        except Exception as e:
            print(f"  [MM-Fit] {wdir}: load error — {e}")
            continue

        if pose_3d.ndim != 3:
            print(f"  [MM-Fit] {wdir}: unexpected pose shape {pose_3d.shape} — skipping.")
            continue

        n_frames, n_joints, _ = pose_3d.shape
        required = max(MM.values()) + 1

        if n_joints < required:
            print(f"  [MM-Fit] {wdir}: only {n_joints} joints, need {required} — skipping.")
            continue

        for (seg_start, seg_end, exercise_name) in segments:
            # Clamp to actual frame count
            seg_end = min(seg_end, n_frames - 1)

            for frame_idx in range(seg_start, seg_end + 1):
                joints = pose_3d[frame_idx]   # shape: (N_joints, 3)

                def j(key):
                    return joints[MM[key]]

                # --- Left side ---
                try:
                    l_shoulder_angle = calculate_angle_coords(j('LH'), j('LS'), j('LE'))
                    l_elbow_angle    = calculate_angle_coords(j('LS'), j('LE'), j('LW'))
                    l_hip_angle      = calculate_angle_coords(j('LS'), j('LH'), j('LK'))
                    l_knee_angle     = calculate_angle_coords(j('LH'), j('LK'), j('LA'))
                    l_ankle_angle    = None   # no foot-index in MM-Fit

                    l_shoulder_grnd  = calculate_ground_angle_coords(j('LS'), j('LE'))
                    l_elbow_grnd     = calculate_ground_angle_coords(j('LE'), j('LW'))
                    l_hip_grnd       = calculate_ground_angle_coords(j('LH'), j('LK'))
                    l_knee_grnd      = calculate_ground_angle_coords(j('LK'), j('LA'))
                    l_ankle_grnd     = None

                    writer.writerow([
                        f'{wdir}_pose_3d.npy', frame_idx, 'Left',
                        l_shoulder_angle, l_elbow_angle, l_hip_angle, l_knee_angle, l_ankle_angle,
                        l_shoulder_grnd,  l_elbow_grnd,  l_hip_grnd,  l_knee_grnd,  l_ankle_grnd,
                        exercise_name, 'Correct'
                    ])
                    total_rows += 1
                except Exception:
                    pass

                # --- Right side ---
                try:
                    r_shoulder_angle = calculate_angle_coords(j('RH'), j('RS'), j('RE'))
                    r_elbow_angle    = calculate_angle_coords(j('RS'), j('RE'), j('RW'))
                    r_hip_angle      = calculate_angle_coords(j('RS'), j('RH'), j('RK'))
                    r_knee_angle     = calculate_angle_coords(j('RH'), j('RK'), j('RA'))
                    r_ankle_angle    = None

                    r_shoulder_grnd  = calculate_ground_angle_coords(j('RS'), j('RE'))
                    r_elbow_grnd     = calculate_ground_angle_coords(j('RE'), j('RW'))
                    r_hip_grnd       = calculate_ground_angle_coords(j('RH'), j('RK'))
                    r_knee_grnd      = calculate_ground_angle_coords(j('RK'), j('RA'))
                    r_ankle_grnd     = None

                    writer.writerow([
                        f'{wdir}_pose_3d.npy', frame_idx, 'Right',
                        r_shoulder_angle, r_elbow_angle, r_hip_angle, r_knee_angle, r_ankle_angle,
                        r_shoulder_grnd,  r_elbow_grnd,  r_hip_grnd,  r_knee_grnd,  r_ankle_grnd,
                        exercise_name, 'Correct'
                    ])
                    total_rows += 1
                except Exception:
                    pass

        print(f"  [MM-Fit] {wdir}: {len(segments)} exercise segments processed.")

    return total_rows

# ---------------------------------------------------------------------------
# Determine Form_Label from a folder/file name
# ---------------------------------------------------------------------------

def detect_form_label(name):
    """Return 'Correct' or 'Incorrect' based on keywords in the name."""
    lower = name.lower()
    if 'incorrect' in lower or 'wrong' in lower or 'bad' in lower or 'error' in lower:
        return 'Incorrect'
    if 'correct' in lower or 'good' in lower or 'right' in lower:
        return 'Correct'
    return 'Correct'   # default

# ---------------------------------------------------------------------------
# Process InfiniteRep  (video files in exercise-named folders)
# ---------------------------------------------------------------------------

def process_infiniterep(writer, pose):
    base_dir    = 'InfiniteRep'
    vid_exts    = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.MOV')
    total_rows  = 0

    if not os.path.exists(base_dir):
        print(f"[InfiniteRep] Directory '{base_dir}' not found — skipping.")
        return total_rows

    # Collect all video files with their exercise/form labels
    video_files = []

    for sub_dataset in sorted(os.listdir(base_dir)):
        sub_path = os.path.join(base_dir, sub_dataset)
        if not os.path.isdir(sub_path):
            continue

        for root, dirs, files in os.walk(sub_path):
            for file in files:
                if not file.lower().endswith(vid_exts):
                    continue

                rel_parts = os.path.relpath(root, base_dir).replace('\\', '/').split('/')

                # Try to find exercise name from path parts
                # Structure: <sub_dataset>/<exercise_name>/[<form_folder>?]/file
                exercise_name = None
                form_label    = 'Correct'

                # Walk parts (skip first = sub_dataset name)
                for i, part in enumerate(rel_parts[1:], 1):
                    lower = part.lower()
                    if any(kw in lower for kw in ['correct', 'incorrect', 'wrong', 'good', 'bad']):
                        form_label = detect_form_label(part)
                    else:
                        exercise_name = part   # last non-form part = exercise

                if exercise_name is None:
                    # Fallback: use immediate parent folder
                    exercise_name = os.path.basename(root)
                    form_label    = detect_form_label(exercise_name)

                # Clean up label
                exercise_name = exercise_name.replace('_', ' ').strip()

                video_files.append((
                    os.path.join(root, file),
                    file,
                    exercise_name,
                    form_label
                ))

    total_vids = len(video_files)
    print(f"[InfiniteRep] Found {total_vids} videos to process.")

    L = mp.solutions.pose.PoseLandmark

    for idx, (video_path, file_name, exercise_name, form_label) in enumerate(video_files, 1):
        cap = cv2.VideoCapture(video_path)
        frame_number = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_number += 1

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results   = pose.process(image_rgb)

            if not results.pose_landmarks:
                continue

            lm = results.pose_landmarks.landmark

            # Left side
            try:
                writer.writerow([
                    file_name, frame_number, 'Left',
                    calculate_angle(lm[L.LEFT_HIP.value],      lm[L.LEFT_SHOULDER.value], lm[L.LEFT_ELBOW.value]),
                    calculate_angle(lm[L.LEFT_SHOULDER.value], lm[L.LEFT_ELBOW.value],    lm[L.LEFT_WRIST.value]),
                    calculate_angle(lm[L.LEFT_SHOULDER.value], lm[L.LEFT_HIP.value],      lm[L.LEFT_KNEE.value]),
                    calculate_angle(lm[L.LEFT_HIP.value],      lm[L.LEFT_KNEE.value],     lm[L.LEFT_ANKLE.value]),
                    calculate_angle(lm[L.LEFT_KNEE.value],     lm[L.LEFT_ANKLE.value],    lm[L.LEFT_FOOT_INDEX.value]),
                    calculate_ground_angle(lm[L.LEFT_SHOULDER.value], lm[L.LEFT_ELBOW.value]),
                    calculate_ground_angle(lm[L.LEFT_ELBOW.value],    lm[L.LEFT_WRIST.value]),
                    calculate_ground_angle(lm[L.LEFT_HIP.value],      lm[L.LEFT_KNEE.value]),
                    calculate_ground_angle(lm[L.LEFT_KNEE.value],     lm[L.LEFT_ANKLE.value]),
                    calculate_ground_angle(lm[L.LEFT_ANKLE.value],    lm[L.LEFT_FOOT_INDEX.value]),
                    exercise_name, form_label
                ])
                total_rows += 1
            except Exception:
                pass

            # Right side
            try:
                writer.writerow([
                    file_name, frame_number, 'Right',
                    calculate_angle(lm[L.RIGHT_HIP.value],      lm[L.RIGHT_SHOULDER.value], lm[L.RIGHT_ELBOW.value]),
                    calculate_angle(lm[L.RIGHT_SHOULDER.value], lm[L.RIGHT_ELBOW.value],    lm[L.RIGHT_WRIST.value]),
                    calculate_angle(lm[L.RIGHT_SHOULDER.value], lm[L.RIGHT_HIP.value],      lm[L.RIGHT_KNEE.value]),
                    calculate_angle(lm[L.RIGHT_HIP.value],      lm[L.RIGHT_KNEE.value],     lm[L.RIGHT_ANKLE.value]),
                    calculate_angle(lm[L.RIGHT_KNEE.value],     lm[L.RIGHT_ANKLE.value],    lm[L.RIGHT_FOOT_INDEX.value]),
                    calculate_ground_angle(lm[L.RIGHT_SHOULDER.value], lm[L.RIGHT_ELBOW.value]),
                    calculate_ground_angle(lm[L.RIGHT_ELBOW.value],    lm[L.RIGHT_WRIST.value]),
                    calculate_ground_angle(lm[L.RIGHT_HIP.value],      lm[L.RIGHT_KNEE.value]),
                    calculate_ground_angle(lm[L.RIGHT_KNEE.value],     lm[L.RIGHT_ANKLE.value]),
                    calculate_ground_angle(lm[L.RIGHT_ANKLE.value],    lm[L.RIGHT_FOOT_INDEX.value]),
                    exercise_name, form_label
                ])
                total_rows += 1
            except Exception:
                pass

        cap.release()

        if idx % 20 == 0 or idx == total_vids:
            print(f"  [InfiniteRep] {idx}/{total_vids} videos processed ...")

    return total_rows

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    output_file = 'extended_angle_data.csv'
    headers = [
        'Video_Name', 'Frame_Number', 'Side',
        'Shoulder_Angle', 'Elbow_Angle', 'Hip_Angle', 'Knee_Angle', 'Ankle_Angle',
        'Shoulder_Ground_Angle', 'Elbow_Ground_Angle', 'Hip_Ground_Angle',
        'Knee_Ground_Angle', 'Ankle_Ground_Angle',
        'Label', 'Form_Label'
    ]

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    total_rows = 0
    all_labels = set()

    with open(output_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        print("=" * 60)
        print("Processing MM-Fit (pre-computed 3D pose data) ...")
        print("=" * 60)
        mm_rows = process_mmfit(writer)
        total_rows += mm_rows
        f.flush()
        print(f"[MM-Fit] Done — {mm_rows} rows written.\n")

        print("=" * 60)
        print("Processing InfiniteRep (video files) ...")
        print("=" * 60)
        ir_rows = process_infiniterep(writer, pose)
        total_rows += ir_rows
        f.flush()
        print(f"[InfiniteRep] Done — {ir_rows} rows written.\n")

    pose.close()

    # --- Collect unique labels from output CSV ---
    print("=" * 60)
    print("Scanning output CSV for unique exercise labels ...")
    with open(output_file, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_labels.add(row['Label'])

    print("=" * 60)
    print(f"  Total rows processed : {total_rows}")
    print(f"  Output file          : {output_file}")
    print(f"  Unique exercise labels ({len(all_labels)}):")
    for label in sorted(all_labels):
        print(f"    - {label}")
    print("=" * 60)
    print("Extraction complete!")

if __name__ == "__main__":
    main()
