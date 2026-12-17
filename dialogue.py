"""Turn a script file into one recording, loading the model only once.

A script is a text file with one line per spoken line:

    female happy: Wait, hold on... you actually got the apartment?
    male: I did. <p:500> I, um... I still can't believe it.
    male excited seed=7: Okay, we're celebrating!

Each line starts with the voice (female or male), then an optional tone (normal, thinking, happy,
excited, serious or shout) and an optional seed, then a colon and the words. Blank lines and lines
starting with # are skipped.

    .venv\Scripts\python.exe dialogue.py examples\phone-call.txt            # make every line, join, play
    .venv\Scripts\python.exe dialogue.py examples\phone-call.txt --redo 3   # line 3 again with new seeds
    .venv\Scripts\python.exe dialogue.py examples\phone-call.txt --only 3   # only line 3, same seed
    .venv\Scripts\python.exe dialogue.py examples\phone-call.txt --no-play

The lines go to generations/<script name>/01.wav, 02.wav, ... and the joined recording to
generations/<script name>.wav. Seeds used are remembered in generations/<script name>/seeds.json.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from caramel import OUT_DIR, SAMPLE_RATE, STYLES, CaramelEngine

VOICE_NAMES = {"female": "caramel-2-female", "male": "caramel-2-male",
               "caramel-2-female": "caramel-2-female", "caramel-2-male": "caramel-2-male"}
LINE_RE = re.compile(r"^\s*([^:]+?)\s*:\s*(.+?)\s*$")


def parse_script(path: Path):
    lines = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        m = LINE_RE.match(raw)
        if not m:
            sys.exit(f"{path.name} line {n}: expected 'voice [tone] [seed=N]: words', got {raw!r}")
        words = m.group(1).split()
        voice = VOICE_NAMES.get(words[0].lower())
        if voice is None:
            sys.exit(f"{path.name} line {n}: unknown voice {words[0]!r}, use female or male")
        tone, seed = "normal", None
        for w in words[1:]:
            if w.lower() in STYLES:
                tone = w.lower()
            elif w.lower().startswith("seed="):
                seed = int(w[5:])
            else:
                sys.exit(f"{path.name} line {n}: unknown word {w!r} before the colon")
        lines.append({"voice": voice, "tone": tone, "seed": seed, "text": m.group(2)})
    if not lines:
        sys.exit(f"{path.name} has no lines to say")
    return lines


def join(files, out_path: Path, gap: float):
    """Join the lines with a short silence between them, as one 48 kHz WAV."""
    silence = np.zeros(int(SAMPLE_RATE * gap), dtype=np.float32)
    parts = []
    for i, f in enumerate(files):
        audio, rate = sf.read(str(f), dtype="float32")
        assert rate == SAMPLE_RATE, f"{f} is {rate} Hz"
        parts.append(audio)
        if i < len(files) - 1:
            parts.append(silence)
    sf.write(str(out_path), np.concatenate(parts), SAMPLE_RATE, subtype="PCM_24")


def play(path: Path):
    for player in (["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"], ["afplay"]):
        exe = shutil.which(player[0])
        if exe:
            subprocess.run([exe] + player[1:] + [str(path)])
            return
    if hasattr(os, "startfile"):
        os.startfile(str(path))  # Windows: the default audio player
        return
    print(f"No audio player found. Open {path} to listen.")


def main():
    p = argparse.ArgumentParser(description="Make a recording from a script file with Caramel-2.")
    p.add_argument("script", type=Path, help="The script file.")
    p.add_argument("--redo", type=int, action="append", default=[],
                   help="Make this line number again with a new seed (can repeat).")
    p.add_argument("--only", type=int, action="append", default=[],
                   help="Make only this line number, with its saved seed (can repeat).")
    p.add_argument("--gap", type=float, default=0.25, help="Seconds of silence between lines (default 0.25).")
    p.add_argument("--best-of", type=int, default=4, choices=(1, 2, 3, 4), help="Takes per line (default 4).")
    p.add_argument("--no-play", action="store_true", help="Don't play the result.")
    args = p.parse_args()

    lines = parse_script(args.script)
    name = args.script.stem
    folder = OUT_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    seeds_file = folder / "seeds.json"
    seeds = json.loads(seeds_file.read_text()) if seeds_file.exists() else {}
    files = [folder / f"{i:02d}.wav" for i in range(1, len(lines) + 1)]

    todo = set(args.redo) | set(args.only)
    if not todo:
        todo = {i for i in range(1, len(lines) + 1)}
        if seeds.get("_texts") != [l["text"] for l in lines]:
            seeds = {}
    for i in sorted(todo):
        if not 1 <= i <= len(lines):
            sys.exit(f"There is no line {i}; the script has {len(lines)} lines.")

    print("Loading Caramel-2...", flush=True)
    t0 = time.perf_counter()
    engine = CaramelEngine()
    print(f"Ready in {time.perf_counter() - t0:.1f}s on {engine.device} ({str(engine.dtype).replace('torch.', '')})", flush=True)

    for i in sorted(todo):
        line = lines[i - 1]
        key = str(i)
        if line["seed"] is not None:
            seed = line["seed"]
        elif i in args.redo:
            # A line's takes use seeds seed .. seed + best_of - 1, so skip past all of them
            seed = seeds.get(key, 697) + args.best_of
        else:
            seed = seeds.get(key, 697)
        path, dur, took = engine.generate(line["text"], voice=line["voice"], style=line["tone"], seed=seed,
                                          output=files[i - 1], best_of=args.best_of)
        seeds[key] = seed
        voice = line["voice"].replace("caramel-2-", "")
        print(f"{i:02d}  {voice:6} {line['tone']:8} seed {seed:<5} {dur:5.2f}s audio in {took:5.1f}s  {line['text']}",
              flush=True)

    seeds["_texts"] = [l["text"] for l in lines]
    seeds_file.write_text(json.dumps(seeds, indent=1))
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"Some lines haven't been made yet: {', '.join(f.name for f in missing)}")
    out = OUT_DIR / f"{name}.wav"
    join(files, out, args.gap)
    total = sf.info(str(out)).duration
    print(f"Saved {out} ({total:.1f}s)")
    if not args.no_play:
        play(out)


if __name__ == "__main__":
    main()
