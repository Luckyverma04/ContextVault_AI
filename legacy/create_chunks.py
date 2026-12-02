import os
import json

import whisper


model = whisper.load_model("medium")
audio_folder = "audios"
output_folder = "jsons"
os.makedirs(output_folder, exist_ok=True)

for audio in sorted(os.listdir(audio_folder)):
    if not audio.lower().endswith(".mp3"):
        continue

    audio_path = os.path.join(audio_folder, audio)
    title = os.path.splitext(audio)[0]
    number = title.split("_")[-1]
    print(f"Transcribing video {number}: {title}")

    result = model.transcribe(
        audio_path,
        fp16=False,
        language="hi",
        task="translate",
    )

    chunks = []
    for index, segment in enumerate(result["segments"]):
        chunks.append({
            "number": number,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"].strip(),
        })
    chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

    output_path = os.path.join(output_folder, f"{title}.json")
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(chunks_with_metadata, output_file, ensure_ascii=False, indent=4)

    print(f"Saved {len(chunks)} chunks to {output_path}")


