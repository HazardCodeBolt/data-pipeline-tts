# Pipeline Research Findings

## 1. Instagram Data Collection
- **Library**: `instaloader` or `instagrapi`
- **Choice**: `instaloader` is robust for public profiles. `instagrapi` is more powerful for Reels and complex interactions.
- **Action**: Use `instaloader` to download videos/reels from a specific account.

## 2. Audio Extraction & Standardization (Steps 1-4)
- **Library**: `moviepy` or `pydub` + `ffmpeg`
- **Steps**:
    - Extract audio from video (`moviepy`).
    - Convert to 22.05 kHz, Mono, FLAC (`pydub` or direct `ffmpeg` command).

## 3. Speaker Identification & Separation (Steps 5-6)
- **Library**: `pyannote.audio`
- **Function**: Speaker Diarization (identifying who spoke when).
- **Separation**: Once segments are identified, use `pydub` to slice the audio into speaker-specific files.

## 4. Audio Cleaning (Steps 7-9)
- **Noise Removal**: `noisereduce` or `pedalboard`.
- **Music Removal**: `demucs` (State-of-the-art for stem separation).
- **Silence Removal**: `pydub.silence` or `librosa.effects.trim`.

## 5. Transcription & Normalization (Steps 10-11)
- **Transcription**: `whisper` (OpenAI's model, highly accurate).
- **Normalization**: `whisper`'s built-in normalization or custom regex-based text cleaning.

## 6. Prosody & Emotion (Steps 13-14)
- **Prosody**: `librosa` (pitch, energy) or `parselmouth` (Praat wrapper).
- **Emotion**: Pre-trained models from `HuggingFace` (e.g., `hubert-large-ls960-ft-fleurs-emotion-recognition`).

## 7. Timing & Export (Steps 15-16)
- **Timing**: `whisper` provides start/end timestamps for each segment.
- **Export**: Structure as a JSON/CSV dataset with paths to FLAC files and metadata.

## Pipeline Architecture
1. **Collector**: Downloads videos.
2. **Preprocessor**: Extracts and standardizes audio.
3. **Separator**: Runs Demucs (vocal extraction) and Pyannote (diarization).
4. **Cleaner**: Removes noise and silence.
5. **Annotator**: Whisper (transcription), Librosa (prosody), HuggingFace (emotion).
6. **Exporter**: Bundles everything into a dataset format.
