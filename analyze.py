#!/usr/bin/env python3
"""SoccerClips - Scan soccer footage and identify saves and foot plays."""

import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import click
import cv2

try:
    import anthropic
except ImportError:
    click.echo("Error: anthropic not installed. Run: pip install -e .", err=True)
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SYSTEM_PROMPT = """You are a soccer action detector. Analyze individual video frames and identify specific actions.

For each frame, determine if it contains:
- save: The goalkeeper making a save (catching, punching, or deflecting a shot)
- foot_play: A player playing the ball with their feet (passing, shooting, dribbling, first touch)
- none: No significant ball action in frame

Respond with JSON only — no other text:
{"action": "save" | "foot_play" | "none", "confidence": 0.0-1.0}

Only flag frames where the action is clearly visible and in progress. Ignore frames of players running without the ball, celebrations, or unclear situations."""


def check_ffmpeg() -> None:
    if subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0:
        raise click.ClickException("ffmpeg not found. Install it: https://ffmpeg.org/download.html")


def extract_frames(video_path: str, interval: float) -> list[tuple[float, bytes]]:
    """Extract one JPEG frame every `interval` seconds. Returns (timestamp, jpeg_bytes) pairs."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise click.ClickException(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    click.echo(f"Video: {duration:.0f}s at {fps:.1f} fps → sampling every {interval}s")

    frame_step = max(1, int(fps * interval))
    frames: list[tuple[float, bytes]] = []
    idx = 0

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break

        # Resize to max 800px wide to keep token costs reasonable
        h, w = frame.shape[:2]
        if w > 800:
            frame = cv2.resize(frame, (800, int(h * 800 / w)))

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            frames.append((idx / fps, buf.tobytes()))

        idx += frame_step

    cap.release()
    click.echo(f"Extracted {len(frames)} frames")
    return frames


async def analyze_frame(
    client: anthropic.AsyncAnthropic,
    timestamp: float,
    jpeg_bytes: bytes,
    semaphore: asyncio.Semaphore,
    model: str,
    confidence_threshold: float,
) -> Optional[tuple[float, str]]:
    """Return (timestamp, action) if an action is detected above the confidence threshold."""
    async with semaphore:
        b64 = base64.standard_b64encode(jpeg_bytes).decode()
        try:
            resp = await client.messages.create(
                model=model,
                max_tokens=80,
                system=[{
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                        },
                        {"type": "text", "text": "Classify this frame."},
                    ],
                }],
            )
            raw = next((b.text for b in resp.content if b.type == "text"), "{}")
            # Strip markdown fences if present
            raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(raw)
            action = str(data.get("action", "none")).lower()
            confidence = float(data.get("confidence", 0))
            if action in ("save", "foot_play") and confidence >= confidence_threshold:
                return (timestamp, action)
        except (json.JSONDecodeError, anthropic.APIError, KeyError, ValueError):
            pass
        return None


def cluster_events(detections: list[tuple[float, str]], gap: float) -> list[dict]:
    """Group detections within `gap` seconds of each other into single events."""
    if not detections:
        return []

    detections = sorted(detections, key=lambda d: d[0])
    groups: list[list[tuple[float, str]]] = [[detections[0]]]

    for ts, action in detections[1:]:
        if ts - groups[-1][-1][0] <= gap:
            groups[-1].append((ts, action))
        else:
            groups.append([(ts, action)])

    events = []
    for group in groups:
        timestamps = [d[0] for d in group]
        actions = [d[1] for d in group]
        center = sum(timestamps) / len(timestamps)
        primary = max(set(actions), key=actions.count)
        events.append({"center": center, "action": primary, "count": len(group)})

    return events


def cut_clip(video_path: str, start: float, end: float, out_path: str) -> bool:
    """Cut a clip using ffmpeg stream copy (fast, no re-encode)."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{max(0.0, start):.3f}",
        "-i", video_path,
        "-t", f"{end - start:.3f}",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        out_path,
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0


@click.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", default="clips", show_default=True,
              help="Directory to write clip files into")
@click.option("--interval", "-i", default=2.0, show_default=True,
              help="Sample one frame every N seconds")
@click.option("--padding", "-p", default=5.0, show_default=True,
              help="Seconds of footage to include before and after each event")
@click.option("--gap", "-g", default=8.0, show_default=True,
              help="Detections closer than this (seconds) are merged into one clip")
@click.option("--confidence", default=0.65, show_default=True,
              help="Minimum confidence to count a frame as an action (0–1)")
@click.option("--model", "-m", default="claude-opus-4-7", show_default=True,
              help="Claude model to use for frame analysis")
@click.option("--concurrency", "-c", default=5, show_default=True,
              help="Max parallel API calls")
@click.option("--action", "filter_action", default=None,
              type=click.Choice(["save", "foot_play"]),
              help="Limit detection to one action type only")
def main(video, output, interval, padding, gap, confidence, model, concurrency, filter_action):
    """Scan a soccer video and extract clips of saves and foot plays.

    \b
    VIDEO  Path to an MP4 (or any ffmpeg-supported format) video file.

    \b
    Examples:
      soccerclips match.mp4
      soccerclips match.mp4 --action save --output saves/
      soccerclips match.mp4 --interval 1 --confidence 0.7
    """
    asyncio.run(_run(video, output, interval, padding, gap, confidence, model, concurrency, filter_action))


async def _run(video, output, interval, padding, gap, confidence, model, concurrency, filter_action):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise click.ClickException(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file or export it in your shell."
        )

    check_ffmpeg()

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = extract_frames(video, interval)
    if not frames:
        raise click.ClickException("No frames could be extracted from the video.")

    client = anthropic.AsyncAnthropic(api_key=api_key)
    semaphore = asyncio.Semaphore(concurrency)

    click.echo(f"Analyzing frames with {model} (concurrency={concurrency})…")

    tasks = [
        analyze_frame(client, ts, img, semaphore, model, confidence)
        for ts, img in frames
    ]

    detections: list[tuple[float, str]] = []
    done = 0
    total = len(tasks)

    for coro in asyncio.as_completed(tasks):
        result = await coro
        done += 1
        if result and (filter_action is None or result[1] == filter_action):
            detections.append(result)
        # Print progress every 10 frames or at the end
        if done % 10 == 0 or done == total:
            click.echo(f"  {done}/{total} frames analyzed, {len(detections)} actions found", nl=done == total)

    click.echo(f"\nDetected {len(detections)} action frame(s)")

    if not detections:
        click.echo("No actions detected. Try --interval 1, lower --confidence, or a different video.")
        return

    events = cluster_events(detections, gap)
    click.echo(f"Merged into {len(events)} event(s)\n")

    stem = Path(video).stem
    clipped = 0

    for i, ev in enumerate(events, 1):
        center = ev["center"]
        action = ev["action"]
        m, s = divmod(int(center), 60)
        name = f"{stem}_{action}_{i:03d}_{m:02d}m{s:02d}s.mp4"
        dest = str(out_dir / name)

        if cut_clip(video, center - padding, center + padding, dest):
            click.echo(f"  [{i}/{len(events)}] {action:9s}  {m:02d}:{s:02d}  →  {name}")
            clipped += 1
        else:
            click.echo(f"  [{i}/{len(events)}] ffmpeg failed for {action} at {m:02d}:{s:02d}", err=True)

    click.echo(f"\n✓ {clipped} clip(s) saved to {out_dir}/")


if __name__ == "__main__":
    main()
