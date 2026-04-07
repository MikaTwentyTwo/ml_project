import librosa
from transformers import pipeline

audio, sr = librosa.load("audio1.wav", sr=16000)

asr = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-small"
)

result = asr({
    "array": audio,
    "sampling_rate": sr
})

print(result["text"])