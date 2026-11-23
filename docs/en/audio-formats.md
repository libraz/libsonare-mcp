# Audio formats

## Reading

The decoder is chosen from the file's first bytes, and from its extension when the bytes do not identify it:

| Format | Read by | Note |
| --- | --- | --- |
| WAV, MP3 | libsonare | every channel kept |
| FLAC, Ogg Vorbis, Opus, AIFF | soundfile (libsndfile) | |
| anything else (M4A, AAC, WMA, …) | `ffmpeg` on `PATH` | converted to a temporary WAV, then read |

ffmpeg is optional. Without it, a file that needs it is refused with a message to install ffmpeg or convert the file to WAV or FLAC. A conversion that runs longer than `SONARE_MCP_FFMPEG_TIMEOUT` seconds (default 120) is stopped, and the temporary files are always removed.

Decoded audio must have a sample rate from 8000 to 384000 Hz. The size and length limits are in [Limits and response size](limits-and-budget.md).

## Writing

All encoding goes through soundfile, except M4A, which goes through ffmpeg.

| `format` | Encoding | Controlled by |
| --- | --- | --- |
| `wav` | PCM 16 or 24 bit, or 32-bit float | `bit_depth`: `16`, `24`, `"float32"` |
| `aiff` | PCM 16 or 24 bit, or 32-bit float | `bit_depth` |
| `flac` | 16 or 24 bit | `bit_depth`: `16`, `24` |
| `ogg` | Vorbis | `quality` |
| `opus` | Opus in Ogg, always 48000 Hz | `quality` |
| `mp3` | MPEG layer III, at most 2 channels | `quality` |
| `m4a` | AAC at 192 kbit/s; needs ffmpeg | — |

- `bit_depth` applies to the PCM formats and `quality` to the lossy ones; passing both, or one that does not fit the format, is refused.
- `quality` runs from 0 (best quality, largest file) to 1 (smallest file); the default is 0.3.
- PCM output at 16 and 24 bit is dithered with TPDF dither.
- MP3 stores 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 or 48000 Hz; other rates are resampled to the next one up, with a warning.

### Defaults

When a call does not say, the output follows the input:

- **Format**: the extension of `output`, else the input's format, else WAV. An input in a format that cannot be written here (M4A without ffmpeg) produces WAV, with a warning.
- **Sample rate**: the input's, unless `sample_rate` is given. A different rate is resampled.
- **Bit depth**: the input's, else 24 bit.

`audio_edit` with `ops: []` uses these rules to convert: `{"path": "take.flac", "format": "mp3", "quality": 0.2}`.

### Tags

Text tags (title, artist, album and the like) are read from WAV, FLAC, Ogg, Opus and AIFF and written to an output in one of those formats. MP3 ID3 tags, cover art and ReplayGain values are neither read nor written.

### Known encoder issue

libsndfile can write an empty or truncated Ogg file. Every written file is reopened and its length checked, so this shows up as an error suggesting FLAC or WAV, not as a silent empty file.

## Channels

Analysis runs on the mono downmix at the file's own sample rate. Processing keeps the channels: stereo processors run in stereo, and pitch shift, time stretch and resampling run on each channel separately, without phase locking between them.

Tools that need mono or stereo refuse a file with more than two channels and say so; `audio_edit` with `{"op": "channels", "to": "stereo"}` folds it down. `audio_repair` with `stages` or `auto` handles any channel count.
