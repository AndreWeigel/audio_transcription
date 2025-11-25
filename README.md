# MP3 Transcription Tool (Whisper CLI)

A simple Python command-line tool for transcribing `.mp3` (and other audio formats) using the open-source **Whisper** speech-to-text model by OpenAI.

This tool outputs:

- **Plain transcript** (`.txt`)
- **Subtitle file** (`.srt`) with timestamps

Perfect for podcasts, interviews, lectures, voice memos, or any long-form audio.

---

## Features

- 🎧 Transcribe MP3 and most other audio formats  
- 🤖 Uses Whisper models: `tiny`, `base`, `small`, `medium`, or `large`  
- 📝 Outputs both **.txt transcript** and **.srt subtitles**  
- 🌍 Automatic language detection (or specify manually)  
- ⚙️ Fully command-line driven  
- 💻 Works on Mac, Linux, and Windows  
- 💨 GPU acceleration if available (via PyTorch)

---

## Installation

### 1. Install Python dependencies

```bash
pip install openai-whisper
```

> Note: If you want GPU acceleration, install PyTorch with CUDA first:  
> https://pytorch.org/get-started/locally/

### 2. Save the script

Save `transcribe_mp3.py` to your project folder.

Make it executable (optional):

**macOS/Linux:**

```bash
chmod +x transcribe_mp3.py
```

---

## Usage

### Basic transcription

```bash
python transcribe_mp3.py my_audio.mp3
```

This generates:

- `my_audio.txt` — full transcript  
- `my_audio.srt` — subtitles with timestamps  

---

## Examples

### 1. Use a larger model for better accuracy

```bash
python transcribe_mp3.py interview.mp3 --model medium
```

### 2. Specify the language

```bash
python transcribe_mp3.py podcast.mp3 --language en
```

### 3. Custom output names

```bash
python transcribe_mp3.py audio.mp3 \
  --txt transcript_output.txt \
  --srt subtitles_output.srt
```

### 4. Transcribe non-MP3 formats

```bash
python transcribe_mp3.py audio.wav
python transcribe_mp3.py talk.m4a
python transcribe_mp3.py recording.flac
```

### 5. Automate for a folder of audio files

```bash
#!/bin/bash
for f in *.mp3; do
    python transcribe_mp3.py "$f" --model small
done
```

---

## Recommended Models

### For podcast-length recordings (30–90 minutes):

- Good accuracy + reasonable speed:  
  `--model small`

- Best accuracy (slower):  
  `--model medium`

### For long multi-hour interviews:

- If you have a GPU:  
  `--model large`

- If CPU only:  
  `--model small`

---

## Output Files

### Transcript (.txt)

```
This is the transcript of the audio...
```

### Subtitles (.srt)

```
1
00:00:00,000 --> 00:00:03,210
Hello and welcome to the show.

2
00:00:03,210 --> 00:00:05,890
Today we'll be talking about...
```

---

## Troubleshooting

### Whisper runs slowly

Use a smaller model:

```bash
--model base
```

### CUDA not detected (but you have a GPU)

Install PyTorch with CUDA: https://pytorch.org/get-started/locally/

### “ffmpeg not found” error

**macOS:**

```bash
brew install ffmpeg
```

**Ubuntu:**

```bash
sudo apt install ffmpeg
```

**Windows:**  
Download from https://ffmpeg.org/download.html

---

## License

MIT License — free to use, modify, and distribute.
