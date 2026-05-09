# HytaleAudioSplit

A Python script that automatically splits a multi-sound WAV/OGG file into individual named clips, exported as both mono and stereo OGG files.

Designed for game audio workflows where a single source file contains multiple sound variations separated by silence.

## Features

- **Automatic segment detection** — finds individual sounds by analyzing silence gaps
- **Auto-tuned silence threshold** — adjusts sensitivity per file so long decay tails are never cut short
- **Dual export** — outputs mono (world/spatialized) and stereo (local) variants per clip
- **Click prevention** — applies fade in/out to every clip
- **Safe OGG output** — strips embedded metadata (album art, etc.) that can corrupt game engine audio decoders

## Requirements

- Python 3.10+
- ffmpeg (must be on PATH)

```bash
# Install ffmpeg
brew install ffmpeg        # macOS
sudo apt install ffmpeg    # Ubuntu/Debian
winget install ffmpeg      # Windows
```

```bash
# Install Python dependencies
pip install librosa numpy
```

## Usage

```bash
python split_audio.py <input_file> <output_name> [options]
```

### Arguments

| Argument | Description |
|---|---|
| `input` | Path to the source audio file (WAV or OGG) |
| `name` | Base name for output files (e.g. `MySword_Attack`) |

### Options

| Option | Default | Description |
|---|---|---|
| `--pad-start <ms>` | `50` | Silence padding at the start of each clip (ms) |
| `--pad-end <ms>` | `50` | Silence padding at the end of each clip (ms) |
| `--quality <0-10>` | `8` | OGG export quality |
| `--output-dir <path>` | Input file directory | Output directory |
| `--no-mono` | — | Skip mono export |
| `--no-stereo` | — | Skip stereo export |

### Examples

```bash
# Basic usage — outputs MySword_Attack_01.ogg, MySword_Attack_01_Stereo.ogg, ...
python split_audio.py fire_sounds.wav MySword_Attack

# Custom padding and quality
python split_audio.py fire_sounds.wav MySword_Attack --pad-start 30 --pad-end 80 --quality 9

# Stereo only, custom output directory
python split_audio.py fire_sounds.wav MySword_Attack --no-mono --output-dir ./output
```

### Output naming

```
<name>_01.ogg
<name>_01_Stereo.ogg
<name>_02.ogg
<name>_02_Stereo.ogg
...
```

## AI Usage Disclaimer

This script was developed with the assistance of Claude (Anthropic). The silence detection logic, ffmpeg pipeline, and auto-tuning threshold were designed and iterated through an AI-assisted workflow. The code has been tested and validated on real game audio assets, but may require tuning for edge cases outside the tested scenarios.