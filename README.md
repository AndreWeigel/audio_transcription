# MP3 Transcription Tool (WhisperX CLI)

A Python command-line tool for transcribing `.mp3` and other audio formats using **WhisperX**, which combines:

- Whisper speech-to-text  
- Improved timestamp alignment  
- Optional **speaker diarization** (who said what)

The tool outputs:

- **Plain transcript** (`.txt`)
- **Subtitle file** (`.srt`)
- Optional **speaker-labelled transcript + subtitles**

Perfect for podcasts, interviews, lectures, meetings, and long-form recordings.

---

## 🚀 Features

- Transcribe MP3 and most audio formats  
- WhisperX-based transcription  
- High-accuracy timestamps  
- **Two modes**:
  - `simple` → plain transcript  
  - `speakers` → diarization + speaker labels  
- Optional automatic diarization using pyannote.audio  
- Reads **HF_TOKEN from `.env`**  
- Supports CPU & GPU (CUDA)  
- Creates `.txt` and `.srt` simultaneously  

---

## 📦 Installation

### 1. Install required Python packages

```bash
pip install whisperx torch python-dotenv
```

> For GPU acceleration, install the correct CUDA-enabled version of PyTorch:  
> https://pytorch.org/get-started/locally/

---

### 2. (Optional for diarization) — Set up Hugging Face token

Speaker diarization requires access to a Hugging Face model.

#### Create a token:

1. Visit https://huggingface.co/settings/tokens  
2. Click **New Token**  
3. Choose **Read** access  
4. Copy your token (starts with `hf_...`)

---

### 3. Use a `.env` file to store your HF token

Create a file named:

```
.env
```

Add:

```
HF_TOKEN=hf_your_token_here
```

Make sure `.env` is in your `.gitignore`.

The tool automatically loads this token.

---

# 🎙️ Usage

The tool supports two modes:

- **simple** → no speaker labels  
- **speakers** → diarization + speaker-labelled output  

---

## 🧩 Simple transcription (default)

```bash
python transcribe_mp3.py my_audio.mp3
```

Or explicitly:

```bash
python transcribe_mp3.py my_audio.mp3 --mode simple
```

Produces:

- `my_audio.txt`
- `my_audio.srt`

---

## 🗣️ Speaker-labelled transcription (diarization mode)

```bash
python transcribe_mp3.py my_podcast.mp3 --mode speakers
```

Since the script loads `.env`, no need to pass the token manually.

Output example (`.txt`):

```
[00:00:00,000 - 00:00:05,210] SPEAKER_00: Hello and welcome.
[00:00:05,210 - 00:00:09,800] SPEAKER_01: Thanks for having me.
```

Output example (`.srt`):

```
1
00:00:00,000 --> 00:00:05,210
SPEAKER_00: Hello and welcome.

2
00:00:05,210 --> 00:00:09,800
SPEAKER_01: Thanks for having me.
```

---

## ⚙️ Additional Examples

### Choose a model

```bash
python transcribe_mp3.py interview.mp3 --model medium
```

With diarization:

```bash
python transcribe_mp3.py interview.mp3 --mode speakers --model medium
```

---

### Specify language manually

```bash
python transcribe_mp3.py audio.mp3 --language en
```

---

### Control number of speakers

Exact number:

```bash
python transcribe_mp3.py panel.mp3 --mode speakers --num-speakers 3
```

Speaker range:

```bash
python transcribe_mp3.py meeting.mp3 --mode speakers --min-speakers 2 --max-speakers 5
```

---

### Custom output filenames

```bash
python transcribe_mp3.py audio.mp3   --mode speakers   --txt transcript_output.txt   --srt subtitles_output.srt
```

---

### Process a whole folder

```bash
for f in *.mp3; do
    python transcribe_mp3.py "$f" --mode speakers
done
```

---

# 📊 Model Recommendations

### Podcasts (30–90 min)

- **Balanced**: `small`
- **Higher accuracy**: `medium`

### Long-form / noisy audio

- **Best accuracy (GPU)**: `large-v2`
- **CPU-only**: `small` (fastest)

---

# 📁 Output Files

### `yourfile.txt`

- Simple mode → plain transcript  
- Speakers mode → labeled transcript with timestamps  

### `yourfile.srt`

- Fully timestamped subtitles  
- Speaker mode adds `SPEAKER_XX:` prefix  

---

# ❗ Troubleshooting

### “ffmpeg not found”

Install FFmpeg:

**macOS:**

```bash
brew install ffmpeg
```

**Ubuntu:**

```bash
sudo apt install ffmpeg
```

**Windows:**

```powershell
choco install ffmpeg
```

---

### Diarization errors

Make sure `.env` contains:

```
HF_TOKEN=your_token_here
```

---

# 📝 License

MIT License — free to use, modify, and distribute.
