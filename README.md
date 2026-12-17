# Caramel-2 for Windows

![Caramel-2](cover.png)

**[Caramel-2](https://github.com/naklecha/caramel-2) is a free, open source text-to-speech model by [Cloudy](https://cloudy.so) that sounds like a real person talking.** It laughs, hesitates and stutters the way people do, and it has two English voices, so two people can talk to each other.

The original only runs on Macs with Apple Silicon. This is an unofficial Windows edition: the same model and weights, with the Mac-only (MLX) code rewritten in PyTorch so it runs on NVIDIA graphics cards. It also has a web page for everything Caramel-2 can do, and a `start.bat` you double-click to install and open it.

Everything runs on your computer, offline, once the model is downloaded.

## start it

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it, or `git clone` it.
2. Double-click **`start.bat`**.

The first time, it installs what it needs into the folder: [uv](https://docs.astral.sh/uv/), Python 3.12, PyTorch and the 2.4 GB model. That is about 8 GB, so it takes a while on slow internet, and much longer on a hard drive than on an SSD. After that, the page opens in your browser right away and is ready as soon as the model has loaded, usually about ten seconds. Keep the black window open while you use it; close it to stop. Double-clicking `start.bat` again while it runs just opens the page again.

**You need** Windows 10 or 11 and about 8 GB of free disk space. An NVIDIA graphics card from the GTX 16 series or newer with 6 GB of memory makes it fast (it was tested on a GTX 1660). Without one, or with an older card, it runs on the processor, which works but is very slow.

## what the page does

It works like an app: sections down the left, the editor in the middle, settings on the right, and a player along the bottom.

| section | what it's for |
| --- | --- |
| **Text to speech** | One voice, any length. Long text is split into short pieces and joined, since long lines cause most of the mistakes. |
| **Conversation** | Two people talking: a row per line, each with its own voice, tone and seed. Make one line again without redoing the rest, or edit the whole thing as a script. |
| **Live** | Starts speaking while the rest is still being made, about a quarter to half a second after you press Speak. |
| **Library** | Every recording, to search, play, download or delete. |
| **Guide** | How to get the best takes, the script format and the keyboard shortcuts. |

In the settings you can pick:

- **voice**: female or male
- **tone**: normal, thinking, happy, excited, serious or shout
- **pauses**: `<p:200>`, `<p:500>` or `<p:900>` in the text for a short, medium or long one (hints, so the length varies)
- **hesitations and stutters**: just type them, like `um,` or `I... I think so`
- **laughs and breaths**: these come by themselves when a line calls for them
- **seed**: a different number gives a different take of the same line
- **takes per line**: by default it makes four and keeps the cleanest; one is about twice as fast
- **steps and guidance**: finer quality settings

Everything is saved as 48 kHz WAV files in `generations/`. New recordings play right away in the player. Each voice has its own blob, and only the blob of the voice that is speaking moves, bending with the sound; a conversation shows both blobs, which take turns as the lines play. `Ctrl + Enter` generates, `Space` plays or pauses, and the page remembers your settings and text.

The page is one file, `page.html`, which the server reads each time the page loads, so you can change it and just reload.

## how fast it is

Measured on a GTX 1660 (6 GB), a budget card from 2019, after the model has loaded:

| | audio | time to make it |
| --- | ---: | ---: |
| a short line, one take | 3.5 s | 3.8 s |
| the same line, four takes (default) | 3.7 s | 9.3 s |
| a two-sentence line, four takes | 6.4 s | 18.8 s |
| live, until you hear the first sound | | about 0.5 s |

So one take is ready in about the time it takes to play, and the default takes two to three times as long. Newer NVIDIA cards should be faster. The first few lines after starting are slower while it warms up, and the very first line after installing can take a couple of minutes from a hard drive while Windows reads PyTorch's 4 GB of CUDA libraries. It uses up to about 4.5 GB of graphics memory.

Starting takes about 10 seconds when the 2.2 GB model file was read recently or sits on an SSD. Reading it from a hard drive takes longer: about 35 seconds on the drive it was tested on.

## how good it is

The original authors measured 3.6% of words wrong over almost 20,000 words, as heard by a speech recognizer, with a naturalness score of 3.74 out of 5. See [how the port was checked](#how-the-port-was-checked) for this version.

What it's bad at, from the original README:

- **Long replies.** Keep each line to one to three sentences.
- **Numbers and letters.** It gets about 1 in 10 wrong. Write numbers as words (`seven thirty`) and spell letters with spaces (`G T X`).
- **Other languages.** It only speaks English.

## from the command line

```powershell
.venv\Scripts\python.exe caramel.py "Hey, um... I'm Caramel. This is actually my voice."
.venv\Scripts\python.exe caramel.py --voice caramel-2-male --tone happy -o hello.wav "I can't believe you remembered."
```

Options: `--voice`, `--tone`, `--seed`, `--best-of 1` to `4`, `--steps`, `--schedule`, `-o` for the file name, `--device cpu`.

A conversation from a script file, one line per spoken line:

```text
female excited: Wait, hold on... you actually got the apartment?
male happy: I did. <p:500> I, um... I still can't believe it.
```

```powershell
.venv\Scripts\python.exe dialogue.py examples\apartment.txt            # make every line, join them, play
.venv\Scripts\python.exe dialogue.py examples\apartment.txt --redo 2   # line 2 again with new seeds
```

## from Python

```python
from caramel import CaramelEngine

engine = CaramelEngine()  # loads once; then generate as many lines as you like
path, seconds, took = engine.generate("Honestly, you can make me say anything.",
                                      voice="caramel-2-female", style="happy")

for chunk in engine.stream("This starts playing right away."):  # 48 kHz mono float32 chunks
    ...
```

## how the port was checked

The model code in `caramel.py` was rewritten from Apple's MLX to PyTorch, step for step. The original MLX code was then run on the same inputs (with MLX's CPU build on Linux), and every intermediate result was compared: the text pass, each audio piece, the stop decision and the vocoder, whole and streamed. In float32 the two agree to about one part in a million.

On GPUs older than the RTX 30 series (GTX 16, RTX 20) the language model runs in bfloat16, like the original on a Mac, and the audio decoder in float32, because these cards are slow at float16. Against an exact float32 run, this is as close as the original MLX code's own bfloat16 run (what a Mac uses), and about ten times closer for the audio. RTX 30 series and newer run everything in bfloat16, like the original; that setting was checked on the GTX 1660, not on a newer card.

A speech recognizer (Whisper) checked the recordings for the right words: 12 test lines across both voices and all six tones had 2.9% of words wrong, and recordings made through the web page had 1.0%.

## license and credit

Caramel-2 is made by [Cloudy](https://cloudy.so) and released under the Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model is distilled from VoxCPM2 by OpenBMB. This Windows edition is not made by or affiliated with Cloudy. Changes from the original: `caramel.py` was ported from MLX to PyTorch, `web.py` was extended and its page moved to a redesigned `page.html` (the blobs are drawn in code, in the spirit of the [Caramel-2 page](https://cloudy.so/caramel)), and `dialogue.py`, `start.bat` and `examples/` were added. For Macs, use the [original](https://github.com/naklecha/caramel-2).
