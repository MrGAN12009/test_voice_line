import asyncio
import sounddevice as sd
import numpy as np
import os
import tempfile
import wave
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()

RATE = 16000
CHUNK = 1024
RECORD_SECONDS = 3


def record_audio():
    print("Recording...")
    audio = sd.rec(int(RECORD_SECONDS * RATE),
                   samplerate=RATE,
                   channels=1,
                   dtype='int16')
    sd.wait()
    print("Processing...")
    return audio


def save_wav(filename, data):
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(data.tobytes())


while True:
    audio = record_audio()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        save_wav(tmp.name, audio)

        with open(tmp.name, "rb") as f:
            transcript = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",
                file=f,
                language="ru"
            )

        print("You said:", transcript.text)