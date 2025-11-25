#!/usr/bin/env python3
import argparse
import os
import pathlib
import sys
from typing import List, Dict, Optional

from dotenv import load_dotenv
load_dotenv()

import torch
import whisperx


def format_timestamp(seconds: float) -> str:
    """
    Convert seconds (float) into SRT timestamp: HH:MM:SS,mmm
    """
    if seconds < 0:
        seconds = 0
    millis = int(round(seconds * 1000))

    hours = millis // (3600 * 1000)
    millis %= 3600 * 1000
    minutes = millis // (60 * 1000)
    millis %= 60 * 1000
    secs = millis // 1000
    millis %= 1000

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(
    segments: List[Dict],
    srt_path: pathlib.Path,
    include_speakers: bool = False,
) -> None:
    """
    Write segments to an SRT file.

    If include_speakers is True, prefix each line with "SPEAKER_X: ".
    """
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])

        text = seg["text"].strip()
        if include_speakers:
            speaker = seg.get("speaker", "UNKNOWN")
            text = f"{speaker}: {text}"

        block = f"{i}\n{start} --> {end}\n{text}\n"
        lines.append(block)

    srt_path.write_text("\n".join(lines), encoding="utf-8")


def write_plain_text_simple(
    segments: List[Dict],
    txt_path: pathlib.Path,
) -> None:
    """
    Simple plain-text transcript without speaker labels.
    """
    chunks = [seg["text"].strip() for seg in segments]
    txt = "\n".join(chunks)
    txt_path.write_text(txt + "\n", encoding="utf-8")


def group_segments_by_speaker(segments: List[Dict]) -> List[Dict]:
    """
    Merge consecutive segments that belong to the same speaker
    into larger blocks for a cleaner text transcript.
    """
    grouped = []
    current = None

    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg["text"].strip()
        start = seg["start"]
        end = seg["end"]

        if current is None:
            current = {
                "speaker": speaker,
                "start": start,
                "end": end,
                "text": text,
            }
            continue

        if speaker == current["speaker"]:
            # Extend current block
            current["end"] = end
            current["text"] += " " + text
        else:
            grouped.append(current)
            current = {
                "speaker": speaker,
                "start": start,
                "end": end,
                "text": text,
            }

    if current is not None:
        grouped.append(current)

    return grouped


def write_plain_text_with_speakers(
    segments: List[Dict],
    txt_path: pathlib.Path,
) -> None:
    """
    Write a plain-text transcript with speaker labels, using grouped segments.
    """
    grouped = group_segments_by_speaker(segments)

    lines = []
    for seg in grouped:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg["text"].strip()
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        lines.append(f"[{start} - {end}] {speaker}: {text}")

    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def transcribe_file(
    input_path: pathlib.Path,
    model_name: str = "small",
    language: Optional[str] = None,
    mode: str = "simple",  # "simple" or "speakers"
    hf_token: Optional[str] = None,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    output_txt: Optional[pathlib.Path] = None,
    output_srt: Optional[pathlib.Path] = None,
    batch_size: int = 16,
) -> None:
    """
    Transcribe an audio file with WhisperX.

    mode = "simple"   -> no speaker labels
    mode = "speakers" -> run diarization and label speakers
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Default outputs
    if output_txt is None:
        output_txt = input_path.with_suffix(".txt")
    if output_srt is None:
        output_srt = input_path.with_suffix(".srt")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    print(f"[+] Device: {device}, compute_type: {compute_type}")
    print(f"[+] Loading WhisperX model: {model_name}")
    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
    )

    print(f"[+] Transcribing: {input_path}")
    result = model.transcribe(
        str(input_path),
        batch_size=batch_size,
        language=language,
    )

    # Alignment model for better timestamps
    print("[+] Loading alignment model...")
    align_model, metadata = whisperx.load_align_model(
        language_code=result["language"],
        device=device,
    )

    print("[+] Aligning words...")
    result = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        str(input_path),
        device,
        return_char_alignments=False,
    )

    segments = result["segments"]

    if mode == "speakers":
        if not hf_token:
            raise RuntimeError(
                "Speaker mode selected but no HF token provided. "
                "Set HF_TOKEN env var or use --hf-token."
            )

        print("[+] Running speaker diarization...")
        diarize_model = whisperx.DiarizationPipeline(
            use_auth_token=hf_token,
            device=device,
        )

        diarize_kwargs = {}
        if num_speakers is not None:
            diarize_kwargs["num_speakers"] = num_speakers
        if min_speakers is not None or max_speakers is not None:
            if min_speakers is not None:
                diarize_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                diarize_kwargs["max_speakers"] = max_speakers

        diarize_segments = diarize_model(str(input_path), **diarize_kwargs)

        print("[+] Assigning speakers to words/segments...")
        result = whisperx.assign_word_speakers(
            diarize_segments,
            result,
            fill_nearest=True,
        )
        segments = result["segments"]

        print(f"[+] Writing speaker-labelled transcript to: {output_txt}")
        write_plain_text_with_speakers(segments, output_txt)

        print(f"[+] Writing speaker-labelled SRT to: {output_srt}")
        write_srt(segments, output_srt, include_speakers=True)
    else:
        # Simple mode – just write plain text + SRT
        print(f"[+] Writing transcript to: {output_txt}")
        write_plain_text_simple(segments, output_txt)

        print(f"[+] Writing SRT to: {output_srt}")
        write_srt(segments, output_srt, include_speakers=False)

    print("[✓] Done!")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Transcribe audio using WhisperX, with optional speaker diarization."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to the input audio file (e.g. podcast.mp3)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="small",
        help="WhisperX model name (e.g. small, medium, large-v2). Default: small",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g. 'en', 'pt', 'es'). Leave empty for auto-detect.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for WhisperX transcription (default: 16).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["simple", "speakers"],
        default="simple",
        help="Transcription mode: 'simple' (no speaker labels) or 'speakers' (with diarization). Default: simple.",
    )
    parser.add_argument(
        "--txt",
        type=str,
        default=None,
        help="Path for the output .txt file (default: same name as input).",
    )
    parser.add_argument(
        "--srt",
        type=str,
        default=None,
        help="Path for the output .srt file (default: same name as input).",
    )

    # Diarization-related flags (only used in speakers mode)
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face token for diarization (default: read from HF_TOKEN or HUGGINGFACE_TOKEN env vars).",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers (passed to diarization model).",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers (for diarization).",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers (for diarization).",
    )

    args = parser.parse_args(argv)

    input_path = pathlib.Path(args.input)
    output_txt = pathlib.Path(args.txt) if args.txt else None
    output_srt = pathlib.Path(args.srt) if args.srt else None

    hf_token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")

    try:
        transcribe_file(
            input_path=input_path,
            model_name=args.model,
            language=args.language,
            mode=args.mode,
            hf_token=hf_token,
            num_speakers=args.num_speakers,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
            output_txt=output_txt,
            output_srt=output_srt,
            batch_size=args.batch_size,
        )
    except Exception as e:
        print(f"[!] Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
