import os
import cv2
import mediapipe as mp
import csv

def extract_wlu_data():
    base_dir = 'WLU Rehabilitation Posture'
    output_file = 'wlu_extracted_data.csv'
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    headers = ['Video_Name', 'Frame_Number', 'Exercise_Name', 'Form_Label']
    for i in range(33):
        headers.extend([f'Landmark_{i}_x', f'Landmark_{i}_y', f'Landmark_{i}_z', f'Landmark_{i}_v'])

    videos_processed = 0
    total_frames_extracted = 0

    with open(output_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)

        if not os.path.exists(base_dir):
            print(f"Directory {base_dir} not found.")
            return

        subfolders = [d.name for d in os.scandir(base_dir) if d.is_dir()]

        # Collect all video paths first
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
        print(f"Found {total_videos} videos to process.")

        for video_path, file_name, exercise_name, form_label in video_files:
            cap = cv2.VideoCapture(video_path)
            frame_number = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_number += 1
                
                # Convert BGR to RGB
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(image_rgb)
                
                if results.pose_landmarks:
                    row = [file_name, frame_number, exercise_name, form_label]
                    for landmark in results.pose_landmarks.landmark:
                        row.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
                    writer.writerow(row)
                    total_frames_extracted += 1
                    
            cap.release()
            videos_processed += 1
            if videos_processed % 10 == 0 or videos_processed == total_videos:
                print(f"Processed {videos_processed}/{total_videos} videos... Total frames extracted so far: {total_frames_extracted}")

    pose.close()
    print(f"Data extraction complete. Total videos: {videos_processed}, Total frames with pose: {total_frames_extracted}")
    print(f"Data saved to {output_file}")

if __name__ == "__main__":
    extract_wlu_data()
