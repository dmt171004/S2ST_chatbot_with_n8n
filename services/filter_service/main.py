"""CLI entrypoint for the filter service.

This can be used by n8n by invoking the script with the input audio path, or by writing the file
contents to stdin and passing --stdin true. The script writes an enhanced file into
./storage/output_audio and prints a small JSON result to stdout with keys: enhanced_path, vad_segments.
"""

import argparse
import json
import os
import sys
import tempfile

from denoise import process_audio
from vad import get_speech_regions


def main():
    p = argparse.ArgumentParser(description="Filter service CLI")
    p.add_argument("--input", "-i", help="Path to input audio file. If omitted and --stdin passed, reads from stdin.")
    p.add_argument("--stdin", action="store_true", help="Read raw audio bytes from stdin and write a temp WAV file")
    p.add_argument("--outdir", default="./storage/output_audio", help="Directory to write enhanced files")
    p.add_argument("--sr", type=int, default=16000, help="Target sample rate")
    p.add_argument("--rms", type=float, default=-20.0, help="Target RMS dB")
    p.add_argument("--print-vad", action="store_true", help="Run VAD and include segments in JSON output")
    args = p.parse_args()

    input_path = args.input
    tmp_path = None

    try:
        if args.stdin:
            # read bytes from stdin and write to a temp file
            data = sys.stdin.buffer.read()
            if not data:
                print(json.dumps({"error": "no data on stdin"}))
                sys.exit(1)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp.write(data)
            tmp.flush()
            tmp.close()
            input_path = tmp.name
            tmp_path = tmp.name

        if not input_path or not os.path.exists(input_path):
            print(json.dumps({"error": "input file not found"}))
            sys.exit(1)

        enhanced_path = process_audio(input_path, save_dir=args.outdir, target_sr=args.sr, target_rms_db=args.rms)

        result = {"enhanced_path": enhanced_path}

        if args.print_vad:
            try:
                segments = get_speech_regions(enhanced_path)
                result["vad_segments"] = segments
            except Exception as e:
                result["vad_error"] = str(e)

        print(json.dumps(result))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


if __name__ == "__main__":
    main()
