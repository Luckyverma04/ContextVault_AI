import whisper
import os 
import subprocess

files = os.listdir("videos")
for file in files:
    file_name = os.path.splitext(file)[0]
    parts = file_name.split("_")
    video_number = int(parts[1])
    print(video_number, file_name)
    subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{file_name}.mp3"])