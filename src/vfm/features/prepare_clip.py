"""Cut a clip out of a source video and store it as 1920x1080 PNG frames.

    python -m vfm.features.prepare_clip NAME SOURCE --start 20 --frames 160 [--crop W:H:X:Y] [--fps 25]

``--crop`` is an ffmpeg crop expression applied before scaling, for zooming
into a 4K source. Title, author and licence are stored next to the frames, as
a record of where the clip came from.
"""

from __future__ import annotations

import argparse
import json
import subprocess

from vfm.common import CLIPS

WIDTH, HEIGHT = 1920, 1080


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("source")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the source")
    parser.add_argument("--frames", type=int, default=160)
    parser.add_argument("--fps", type=float, default=None, help="resample to this rate (default: keep)")
    parser.add_argument("--crop", default=None, help="ffmpeg crop expression W:H:X:Y, before scaling")
    parser.add_argument("--title", default="")
    parser.add_argument("--author", default="")
    parser.add_argument("--licence", default="")
    parser.add_argument("--url", default="")
    args = parser.parse_args()

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,codec_name", "-of", "json", args.source],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    num, den = (int(v) for v in stream["r_frame_rate"].split("/"))
    fps = args.fps or num / den

    out = CLIPS / args.name / "frames"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    filters = []
    if args.fps:
        filters.append(f"fps={args.fps}")
    if args.crop:
        filters.append(f"crop={args.crop}")
    filters.append(f"scale={WIDTH}:{HEIGHT}:flags=lanczos")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(args.start), "-i", args.source,
         "-vf", ",".join(filters), "-frames:v", str(args.frames), "-start_number", "0",
         str(out / "%05d.png")],
        check=True,
    )
    count = len(list(out.glob("*.png")))
    meta = {
        "name": args.name,
        "fps": fps,
        "frames": count,
        "width": WIDTH,
        "height": HEIGHT,
        "source": {
            "file": args.source,
            "resolution": f"{stream['width']}x{stream['height']}",
            "start_seconds": args.start,
            "crop": args.crop,
            "title": args.title,
            "author": args.author,
            "licence": args.licence,
            "url": args.url,
        },
    }
    (CLIPS / args.name / "clip.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{args.name}: {count} frames at {fps:g} fps -> {out}")


if __name__ == "__main__":
    main()
