import whisper
import librosa
import numpy as np
from pathlib import Path

class AudioAnnotator:
    def __init__(self):
        print("Loading Whisper model...")
        self.model = whisper.load_model("base")

    def transcribe_and_normalize(self, audio_path):
        """
        Step 10: Transcribe audio
        Step 11: Normalize Transcription
        Step 15: Get start time and end time for speech part per file
        """
        print(f"Transcribing {Path(audio_path).name}...")
        result = self.model.transcribe(audio_path)
        
        text = result['text'].strip()
        # Simple normalization: lowercase and strip punctuation if needed
        normalized_text = text.lower()
        
        segments = []
        for seg in result['segments']:
            segments.append({
                "start": seg['start'],
                "end": seg['end'],
                "text": seg['text']
            })
            
        return normalized_text, segments

    def extract_prosody_and_emotion(self, audio_path):
        """
        Step 13: Add Prosody (Pitch, Energy)
        Step 14: Add Emotion Labelling
        """
        print(f"Extracting prosody and emotion for {Path(audio_path).name}...")
        y, sr = librosa.load(audio_path)
        
        # Pitch (F0)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        avg_pitch = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        
        # Energy (RMS)
        rms = librosa.feature.rms(y=y)
        avg_energy = np.mean(rms)
        
        # Emotion (Placeholder for a transformer model)
        # In full: classifier = pipeline("audio-classification", model="...")
        emotion = "neutral" 
        
        return {
            "pitch": float(avg_pitch),
            "energy": float(avg_energy),
            "emotion": emotion
        }

if __name__ == "__main__":
    pass
