#!/usr/bin/env python3
"""
split_audio.py — Splits a WAV/OGG file into named mono+stereo OGG clips.

Detects silent gaps to find individual sounds, then exports each as:
  <name>_01.ogg
  <name>_01_Stereo.ogg
  ...

Requirements:
  pip install librosa numpy
  ffmpeg must be installed and on PATH

Usage:
  python split_audio.py <input_file> <output_name> [options]

Examples:
  python split_audio.py fire.wav Blaster_Fire
  python split_audio.py fire.wav Blaster_Fire --pad-start 30 --pad-end 80 --quality 9
  python split_audio.py fire.wav Blaster_Fire --no-stereo
  python split_audio.py fire.wav Blaster_Fire --no-mono
"""

import argparse
import json
import os
import subprocess
import sys

import librosa
import numpy as np


def run_detection(audio: np.ndarray, sr: int, top_db: int) -> list[tuple[float, float]]:
    """Run silence detection and merge nearby intervals."""
    intervals_raw = librosa.effects.split(audio, top_db=top_db, frame_length=2048, hop_length=512)
    if len(intervals_raw) == 0:
        return []

    merged = []
    current_start, current_end = intervals_raw[0]
    for start, end in intervals_raw[1:]:
        gap = (start - current_end) / sr
        if gap < 0.15:
            current_end = end
        else:
            merged.append((current_start / sr, current_end / sr))
            current_start, current_end = start, end
    merged.append((current_start / sr, current_end / sr))

    # Drop very short clips (< 50ms) — likely noise artifacts
    return [(s, e) for s, e in merged if (e - s) >= 0.05]


def level_at(audio: np.ndarray, sr: int, t: float, window: float = 0.02) -> float:
    """Return RMS level in dB at time t over a short window."""
    start = max(0, int((t - window) * sr))
    end = min(len(audio), int(t * sr))
    chunk = audio[start:end]
    if len(chunk) == 0:
        return -200.0
    rms = np.sqrt(np.mean(chunk ** 2))
    return 20 * np.log10(rms + 1e-10)


def detect_segments(path: str) -> list[tuple[float, float]]:
    """Detect non-silent segments, auto-tuning top_db so tails are not cut short."""
    audio, sr = librosa.load(path, sr=None, mono=True)

    # Try increasing top_db until all segment ends land in true silence (< -60dB)
    # Stop early if segment count changes — means we've merged too much
    best = None
    prev_count = None

    for top_db in range(50, 76, 5):
        segments = run_detection(audio, sr, top_db)
        if not segments:
            break

        count = len(segments)
        if prev_count is not None and count != prev_count:
            # Segment count changed — previous threshold was the sweet spot
            print(f"  (auto top_db: settled at {top_db - 5}dB — {len(best)} segment(s))")
            break

        # Check if any segment ends while audio is still audible
        all_tails_silent = all(level_at(audio, sr, end) < -60.0 for _, end in segments)

        prev_count = count
        best = segments

        if all_tails_silent:
            print(f"  (auto top_db: {top_db}dB — all tails silent)")
            break
    else:
        print(f"  (auto top_db: reached max 75dB — using best result)")

    if not best:
        print("ERROR: No audio segments detected — file may be silent.")
        sys.exit(1)

    return best


def validate_output(path: str) -> bool:
    """Check that the output file contains only a single Vorbis audio stream."""
    result = subprocess.run(
        ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', path],
        capture_output=True
    )
    if result.returncode != 0:
        return False
    streams = json.loads(result.stdout)['streams']
    codecs = [s['codec_name'] for s in streams]
    return codecs == ['vorbis'] or codecs == ['vorbis', 'vorbis']


def export_segment(
    src: str,
    out_path: str,
    start: float,
    duration: float,
    channels: int,
    fade_dur: float,
    quality: int,
    sample_rate: int,
) -> bool:
    af = (
        f"atrim=start={start}:duration={duration},"
        f"asetpts=PTS-STARTPTS,"
        f"afade=t=in:st=0:d={fade_dur},"
        f"afade=t=out:st={duration - fade_dur}:d={fade_dur}"
    )
    cmd = [
        'ffmpeg', '-y',
        '-i', src,
        '-map', '0:a:0',        # audio stream only — drops embedded album art
        '-af', af,
        '-ac', str(channels),
        '-ar', str(sample_rate),
        '-acodec', 'libvorbis',
        '-q:a', str(quality),
        out_path
    ]
    result = subprocess.run(cmd, capture_output=True)
    return result.returncode == 0


def get_sample_rate(path: str) -> int:
    result = subprocess.run(
        ['ffprobe', '-v', 'quiet', '-print_format', 'json', '-show_streams', path],
        capture_output=True
    )
    streams = json.loads(result.stdout)['streams']
    for s in streams:
        if s.get('codec_type') == 'audio':
            return int(s['sample_rate'])
    return 96000


def main():
    parser = argparse.ArgumentParser(
        description='Split a WAV/OGG into named mono+stereo OGG clips.'
    )
    parser.add_argument('input', help='Input audio file path')
    parser.add_argument('name', help='Output base name (e.g. Blaster_Fire)')
    parser.add_argument('--pad-start', type=float, default=50,
                        help='Silence padding at start of each clip in ms (default: 50)')
    parser.add_argument('--pad-end', type=float, default=50,
                        help='Silence padding at end of each clip in ms (default: 50)')
    parser.add_argument('--quality', type=int, default=8, choices=range(0, 11),
                        metavar='[0-10]', help='OGG export quality (default: 8)')
    parser.add_argument('--output-dir', default=None,
                        help='Output directory (default: same as input file)')
    parser.add_argument('--no-mono', action='store_true',
                        help='Skip mono export')
    parser.add_argument('--no-stereo', action='store_true',
                        help='Skip stereo export')
    args = parser.parse_args()

    if args.no_mono and args.no_stereo:
        print("ERROR: --no-mono and --no-stereo cannot be used together.")
        sys.exit(1)

    if not os.path.isfile(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    # Check ffmpeg is available
    if subprocess.run(['ffmpeg', '-version'], capture_output=True).returncode != 0:
        print("ERROR: ffmpeg not found. Install it and make sure it's on your PATH.")
        sys.exit(1)

    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.input))
    os.makedirs(out_dir, exist_ok=True)

    pad_start = args.pad_start / 1000.0
    pad_end = args.pad_end / 1000.0
    fade_dur = 0.008  # 8ms fixed — just enough to prevent clicks

    sample_rate = get_sample_rate(args.input)
    print(f"Source sample rate: {sample_rate} Hz")

    print(f"Detecting segments in: {args.input}")
    segments = detect_segments(args.input)
    print(f"Found {len(segments)} segment(s):")
    for i, (s, e) in enumerate(segments, 1):
        print(f"  {i:02d}: {s:.3f}s — {e:.3f}s ({(e-s)*1000:.0f}ms)")

    print()
    errors = []

    for i, (start, end) in enumerate(segments, 1):
        padded_start = max(0.0, start - pad_start)
        duration = (end + pad_end) - padded_start
        number = f"{i:02d}"

        variants = [(1, ''), (2, '_Stereo')]
        if args.no_mono:
            variants = [(2, '_Stereo')]
        elif args.no_stereo:
            variants = [(1, '')]

        for channels, suffix in variants:
            filename = f"{args.name}_{number}{suffix}.ogg"
            out_path = os.path.join(out_dir, filename)

            ok = export_segment(
                src=args.input,
                out_path=out_path,
                start=padded_start,
                duration=duration,
                channels=channels,
                fade_dur=fade_dur,
                quality=args.quality,
                sample_rate=sample_rate,
            )

            if not ok:
                print(f"  ERR: {filename}")
                errors.append(filename)
                continue

            valid = validate_output(out_path)
            status = "OK " if valid else "WARN (unexpected streams)"
            print(f"  {status}: {filename} ({duration*1000:.0f}ms)")

    print()
    if errors:
        print(f"Finished with {len(errors)} error(s): {errors}")
        sys.exit(1)
    else:
        variants_count = 1 if (args.no_mono or args.no_stereo) else 2
        print(f"Done. {len(segments) * variants_count} files written to: {out_dir}")


if __name__ == '__main__':
    main()