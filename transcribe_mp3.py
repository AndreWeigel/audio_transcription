#!/usr/bin/env python3
import argparse
import pathlib
import sys
from typing import Optional

import whisper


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


def write_srt(segments, srt_path: pathlib.Path) -> None:
    """
    Write Whisper segments as an SRT subtitle file.
    """
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        text = seg["text"].strip()

        block = f"{i}\n{start} --> {end}\n{text}\n"
        lines.append(block)

    srt_path.write_text("\n".join(lines), encoding="utf-8")


def transcribe_file(
    input_path: pathlib.Path,
    model_name: str = "small",
    language: Optional[str] = None,
    output_txt: Optional[pathlib.Path] = None,
    output_srt: Optional[pathlib.Path] = None,
) -> None:
    """
    Transcribe an audio file using Whisper.

    :param input_path: Path to the .mp3 (or other audio) file.
    :param model_name: Whisper model name: tiny, base, small, medium, large.
    :param language: Language code (e.g. 'en', 'pt', 'es') or None for auto-detect.
    :param output_txt: Where to save plain-text transcript. If None, uses input name + .txt
    :param output_srt: Where to save SRT subtitles. If None, uses input name + .srt
    """

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"[+] Loading Whisper model: {model_name}")
    model = whisper.load_model(model_name)

    print(f"[+] Transcribing: {input_path}")
    result = model.transcribe(str(input_path), language=language)

    # Determine default output paths
    if output_txt is None:
        output_txt = input_path.with_suffix(".txt")
    if output_srt is None:
        output_srt = input_path.with_suffix(".srt")

    # Write plain text
    print(f"[+] Writing transcript to: {output_txt}")
    output_txt.write_text(result["text"].strip() + "\n", encoding="utf-8")

    # Write SRT
    print(f"[+] Writing subtitles to: {output_srt}")
    write_srt(result["segments"], output_srt)

    print("[✓] Done!")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Transcribe an MP3 (or other audio) file using Whisper."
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
        help="Whisper model name: tiny, base, small, medium, large (default: small)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language code (e.g. 'en', 'pt', 'es'). Leave empty for auto-detect.",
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

    args = parser.parse_args(argv)

    input_path = pathlib.Path(args.input)
    output_txt = pathlib.Path(args.txt) if args.txt else None
    output_srt = pathlib.Path(args.srt) if args.srt else None

    try:
        transcribe_file(
            input_path=input_path,
            model_name=args.model,
            language=args.language,
            output_txt=output_txt,
            output_srt=output_srt,
        )
    except Exception as e:
        print(f"[!] Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
