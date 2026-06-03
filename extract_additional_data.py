import os
import cv2
import mediapipe as mp
import numpy as np
import csv

# Angle helpers
def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def calculate_ground_angle(a, b):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    radians = np.arctan2(b[1]-a[1], b[0]-a[0])
    return np.abs(radians * 180.0 / np.pi)

def process_file(file_path, file_name, exercise_name, writer, pose):
    vid_exts = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp')
    
    L = mp.solutions.pose.PoseLandmark
    
    total_rows = 0
    
    if file_name.lower().endswith(vid_exts):
        cap = cv2.VideoCapture(file_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
        target_fps = 6.0
        frame_skip = max(1, int(round(fps / target_fps)))

        frame_number = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_number += 1
            if frame_number % frame_skip != 0:
                continue
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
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
                        exercise_name, 'Correct'
                    ])
                    total_rows += 1
                except Exception:
                    pass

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
                        exercise_name, 'Correct'
                    ])
                    total_rows += 1
                except Exception:
                    pass
        cap.release()
    elif file_name.lower().endswith(img_exts):
        frame = cv2.imread(file_path)
        if frame is not None:
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image_rgb)
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                frame_number = 1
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
                        exercise_name, 'Correct'
                    ])
                    total_rows += 1
                except Exception:
                    pass
                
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
                        exercise_name, 'Correct'
                    ])
                    total_rows += 1
                except Exception:
                    pass
    return total_rows

def main():
    output_file = 'additional_angle_data.csv'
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

    datasets = ['Gym Workout Dataset', 'Yoga Pose Dataset']
    valid_exts = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.jpg', '.jpeg', '.png', '.bmp')

    files_to_process = []
    
    for base_dir in datasets:
        if not os.path.exists(base_dir):
            print(f"Directory {base_dir} not found. Skipping.")
            continue
            
        for root, _, files in os.walk(base_dir):
            # Extract exercise name from the parent directory's name
            exercise_name = os.path.basename(root).replace('_', ' ').lower()
            
            for file in files:
                if file.lower().endswith(valid_exts):
                    files_to_process.append((os.path.join(root, file), file, exercise_name))

    print(f"Found {len(files_to_process)} files to process.")

    total_rows = 0
    all_labels = set()

    with open(output_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        
        for idx, (file_path, file_name, exercise_name) in enumerate(files_to_process, 1):
            try:
                rows = process_file(file_path, file_name, exercise_name, writer, pose)
                total_rows += rows
                all_labels.add(exercise_name)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")
                
            if idx % 100 == 0 or idx == len(files_to_process):
                print(f"Processed {idx}/{len(files_to_process)} files...")
                f.flush()

    pose.close()

    print("=" * 60)
    print(f"  Total rows processed : {total_rows}")
    print(f"  Output file          : {output_file}")
    print(f"  New unique exercise labels ({len(all_labels)}):")
    for label in sorted(all_labels):
        print(f"    - {label}")
    print("=" * 60)
    print("Extraction complete!")

if __name__ == "__main__":
    main()
