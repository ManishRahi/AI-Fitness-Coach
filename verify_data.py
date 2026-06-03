import os

directories_to_scan = [
    'Exercise Detection Dataset',
    'WLU Rehabilitation Posture'
]

video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

def scan_directories():
    for base_dir in directories_to_scan:
        print(f"Scanning directory: '{base_dir}'")
        if not os.path.exists(base_dir):
            print(f"  -> Directory '{base_dir}' does not exist or cannot be found.\n")
            continue
        if not os.path.isdir(base_dir):
            print(f"  -> Path '{base_dir}' exists but is not a directory.\n")
            continue
        
        subfolders = [f.name for f in os.scandir(base_dir) if f.is_dir()]
        
        if not subfolders:
            print("  -> No subfolders found.\n")
            continue
            
        print(f"  Found {len(subfolders)} subfolders (exercise categories):")
        for subfolder in subfolders:
            subfolder_path = os.path.join(base_dir, subfolder)
            
            video_count = 0
            for root, _, files in os.walk(subfolder_path):
                for file in files:
                    if file.lower().endswith(video_extensions):
                        video_count += 1
                        
            print(f"    - {subfolder}: {video_count} video files")
        print()

if __name__ == '__main__':
    scan_directories()
