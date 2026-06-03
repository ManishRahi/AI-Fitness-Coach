import os
import cv2
import mediapipe as mp
import numpy as np
import csv

def calculate_angle(a, b, c):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

def calculate_ground_angle(a, b):
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    radians = np.arctan2(b[1]-a[1], b[0]-a[0])
    angle = np.abs(radians*180.0/np.pi)
    return angle

def extract_wlu_angles():
    base_dir = 'WLU Rehabilitation Posture'
    output_file = 'wlu_angle_data.csv'
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    headers = [
        'Video_Name', 'Frame_Number', 'Side', 
        'Shoulder_Angle', 'Elbow_Angle', 'Hip_Angle', 'Knee_Angle', 'Ankle_Angle', 
        'Shoulder_Ground_Angle', 'Elbow_Ground_Angle', 'Hip_Ground_Angle', 'Knee_Ground_Angle', 'Ankle_Ground_Angle', 
        'Label', 'Form_Label'
    ]

    videos_processed = 0

    with open(output_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        f.flush()

        if not os.path.exists(base_dir):
            print(f"Directory {base_dir} not found.")
            return

        subfolders = [d.name for d in os.scandir(base_dir) if d.is_dir()]

        video_files = []
        for subfolder in subfolders:
            parts = subfolder.rsplit(' ', 1)
            if len(parts) == 2:
                exercise_name, form_label = parts
            else:
                exercise_name = subfolder
                form_label = 'Unknown'

            subfolder_path = os.path.join(base_dir, subfolder)
            for root, _, files in os.walk(subfolder_path):
                for file in files:
                    if file.lower().endswith(video_extensions):
                        video_files.append((os.path.join(root, file), file, exercise_name, form_label))

        total_videos = len(video_files)
        print(f"Found {total_videos} videos to process for angle extraction.")

        for video_path, file_name, exercise_name, form_label in video_files:
            cap = cv2.VideoCapture(video_path)
            frame_number = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_number += 1
                
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(image_rgb)
                
                if results.pose_landmarks:
                    landmarks = results.pose_landmarks.landmark
                    L = mp_pose.PoseLandmark
                    
                    # Left Side
                    try:
                        l_shoulder_angle = calculate_angle(landmarks[L.LEFT_HIP.value], landmarks[L.LEFT_SHOULDER.value], landmarks[L.LEFT_ELBOW.value])
                        l_elbow_angle = calculate_angle(landmarks[L.LEFT_SHOULDER.value], landmarks[L.LEFT_ELBOW.value], landmarks[L.LEFT_WRIST.value])
                        l_hip_angle = calculate_angle(landmarks[L.LEFT_SHOULDER.value], landmarks[L.LEFT_HIP.value], landmarks[L.LEFT_KNEE.value])
                        l_knee_angle = calculate_angle(landmarks[L.LEFT_HIP.value], landmarks[L.LEFT_KNEE.value], landmarks[L.LEFT_ANKLE.value])
                        l_ankle_angle = calculate_angle(landmarks[L.LEFT_KNEE.value], landmarks[L.LEFT_ANKLE.value], landmarks[L.LEFT_FOOT_INDEX.value])
                        
                        l_shoulder_grnd = calculate_ground_angle(landmarks[L.LEFT_SHOULDER.value], landmarks[L.LEFT_ELBOW.value])
                        l_elbow_grnd = calculate_ground_angle(landmarks[L.LEFT_ELBOW.value], landmarks[L.LEFT_WRIST.value])
                        l_hip_grnd = calculate_ground_angle(landmarks[L.LEFT_HIP.value], landmarks[L.LEFT_KNEE.value])
                        l_knee_grnd = calculate_ground_angle(landmarks[L.LEFT_KNEE.value], landmarks[L.LEFT_ANKLE.value])
                        l_ankle_grnd = calculate_ground_angle(landmarks[L.LEFT_ANKLE.value], landmarks[L.LEFT_FOOT_INDEX.value])
                        
                        writer.writerow([
                            file_name, frame_number, 'Left', 
                            l_shoulder_angle, l_elbow_angle, l_hip_angle, l_knee_angle, l_ankle_angle,
                            l_shoulder_grnd, l_elbow_grnd, l_hip_grnd, l_knee_grnd, l_ankle_grnd,
                            exercise_name, form_label
                        ])
                    except Exception as e:
                        pass # Handle missing landmarks if any

                    # Right Side
                    try:
                        r_shoulder_angle = calculate_angle(landmarks[L.RIGHT_HIP.value], landmarks[L.RIGHT_SHOULDER.value], landmarks[L.RIGHT_ELBOW.value])
                        r_elbow_angle = calculate_angle(landmarks[L.RIGHT_SHOULDER.value], landmarks[L.RIGHT_ELBOW.value], landmarks[L.RIGHT_WRIST.value])
                        r_hip_angle = calculate_angle(landmarks[L.RIGHT_SHOULDER.value], landmarks[L.RIGHT_HIP.value], landmarks[L.RIGHT_KNEE.value])
                        r_knee_angle = calculate_angle(landmarks[L.RIGHT_HIP.value], landmarks[L.RIGHT_KNEE.value], landmarks[L.RIGHT_ANKLE.value])
                        r_ankle_angle = calculate_angle(landmarks[L.RIGHT_KNEE.value], landmarks[L.RIGHT_ANKLE.value], landmarks[L.RIGHT_FOOT_INDEX.value])
                        
                        r_shoulder_grnd = calculate_ground_angle(landmarks[L.RIGHT_SHOULDER.value], landmarks[L.RIGHT_ELBOW.value])
                        r_elbow_grnd = calculate_ground_angle(landmarks[L.RIGHT_ELBOW.value], landmarks[L.RIGHT_WRIST.value])
                        r_hip_grnd = calculate_ground_angle(landmarks[L.RIGHT_HIP.value], landmarks[L.RIGHT_KNEE.value])
                        r_knee_grnd = calculate_ground_angle(landmarks[L.RIGHT_KNEE.value], landmarks[L.RIGHT_ANKLE.value])
                        r_ankle_grnd = calculate_ground_angle(landmarks[L.RIGHT_ANKLE.value], landmarks[L.RIGHT_FOOT_INDEX.value])

                        writer.writerow([
                            file_name, frame_number, 'Right', 
                            r_shoulder_angle, r_elbow_angle, r_hip_angle, r_knee_angle, r_ankle_angle,
                            r_shoulder_grnd, r_elbow_grnd, r_hip_grnd, r_knee_grnd, r_ankle_grnd,
                            exercise_name, form_label
                        ])
                    except Exception as e:
                        pass

            cap.release()
            f.flush() # flush after every video so we can view the output quickly
            videos_processed += 1
            if videos_processed % 10 == 0:
                print(f"Processed {videos_processed}/{total_videos} videos...")

    pose.close()
    print("Angle extraction complete.")

if __name__ == "__main__":
    extract_wlu_angles()
