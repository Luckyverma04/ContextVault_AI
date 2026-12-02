import os
import subprocess

VIDEO_DIR = "videos"
AUDIO_DIR = "audios"
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")

os.makedirs(AUDIO_DIR, exist_ok=True)

for file in sorted(os.listdir(VIDEO_DIR)):
    if not file.lower().endswith(VIDEO_EXTENSIONS):
        continue

    file_name = os.path.splitext(file)[0]
    print(f"Extracting audio: {file}")
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", os.path.join(VIDEO_DIR, file),
         os.path.join(AUDIO_DIR, f"{file_name}.mp3")],
        capture_output=True,
    )
    if result.returncode != 0:
        print(f"ffmpeg failed for {file}: {result.stderr.decode(errors='replace')[-300:]}")