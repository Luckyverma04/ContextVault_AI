import json
import whisper

model = whisper.load_model("medium")

result = model.transcribe(
    "audios/video_01.mp3",
    fp16=False,
    language="hi",
    task="translate",
)

chunks = []

for index, segment in enumerate(result["segments"]):
    chunk = {
        "id": segment.get("id", index),
        "start": segment["start"],
        "end": segment["end"],
        "text": segment["text"].strip(),
    }
    chunks.append(chunk)

with open("output.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=4)

print(json.dumps(chunks, ensure_ascii=False, indent=4))