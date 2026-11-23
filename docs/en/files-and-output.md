# Files and the output directory

Tools exchange file paths. Inputs are read where they are; outputs are new files, and an existing file is replaced only when the call asks for it.

## Input paths

- `~` expands to the home directory.
- A relative path resolves against the server's working directory, which is the directory the client started it in.
- `file://` URIs are accepted.
- Any readable file can be an input; the server reads with the same permissions as the client that launched it.

A missing file, a directory, an unreadable file and an empty or corrupt file are each refused with a message saying which. For the formats that can be read, see [Audio formats](audio-formats.md).

## The output directory

Auto-named outputs go to the first of these that applies:

1. `$SONARE_MCP_OUTPUT_DIR`, when it is set.
2. `./sonare-out/` under the server's working directory, when that directory is writable and is not the filesystem root.
3. `~/Music/libsonare-mcp/`.

The directory is created on first use. The server does not touch `.gitignore`; when it runs inside a repository, add `sonare-out/` there if the outputs should not be committed. `music_capabilities` reports the directory in effect.

## Auto-naming

A writing tool called without `output` names the file after its input:

```
<input stem>.<tool>[.<ops>].<ext>
```

`<tool>` is the tool name without its prefix. `audio_edit`, `audio_process` and `midi_edit` add a short summary of their first ops or processors, and `audio_vocal` its mode. When the name is taken, `-2`, `-3` and so on are appended.

| Call | File |
| --- | --- |
| `audio_master` on `song.wav` | `song.master.wav` |
| `audio_edit` on `song.wav` with `trim` and `fade_out`, `format: "mp3"` | `song.edit.trim-fade.mp3` |
| the same call again | `song.edit.trim-fade-2.mp3` |

The name is reserved atomically, so two calls running at the same time never pick the same file.

## Explicit output paths

With `output`, the file goes exactly there and its parent directories are created. An existing file is refused unless `overwrite: true`; the refusal names a free auto-named path to use instead. Writing over the input file itself is allowed with `overwrite: true`.

For audio, the extension of `output` sets the format when `format` is not given, and the two must agree when both are. For symbolic tools, `.mid` (or `.midi`) writes a Standard MIDI File; project files end in `.sonare.json` ([Project files](project-files.md)).

The one exception to "outputs are new files" is a project: `project_edit`, and `midi_edit` on a project file, update the file they were given. Pass `output` to write a copy instead, or `dry_run: true` to preview ([Project files](project-files.md#updating-in-place)).

## Several files from one call

`audio_split` and `audio_separate` write several files. They take `output_dir` (default: the output directory) and `prefix` (default: the input's stem), and name the files `<prefix>.<tool>.<part>.<ext>`, for example `session.split.001.wav`, `session.split.002.wav`.

All files are written to a temporary directory first and moved into place only when every one of them succeeded. If any part fails, none is left behind. Existing files are refused as a group unless `overwrite: true`.

`audio_transcribe` and `midi_compose` write one `.mid` file.

## Every write is atomic

A file is written under a temporary name in the target directory and renamed into place when complete, so a reader never sees half a file. After an audio file is written it is opened again and its length checked; an empty or truncated result is an error, not a success.

## Dry runs

Every tool that writes a file accepts `dry_run: true`, except `audio_play` (its only file is a temporary clip) and the `listDevices` op of `audio_device` (it writes nothing). It resolves everything a real call would (format, sample rate, bit depth, quality, output paths) and returns that plan without writing a file. Some tools return more: `audio_master` returns the suggested mastering chain with its reasons and a streaming normalization preview, and `project_edit` returns the project the ops would produce.

## Files that read-only tools write

Read-only tools never change an existing file. Three of them can add a new file to the output directory:

- A result too large for the response budget is written in full to `<stem>.<tool>.json`, and the reply carries the summary and that path ([Limits and response size](limits-and-budget.md)).
- `audio_features` with `aggregate: "export"` writes its matrices as `.npy` or `.csv`.
- `audio_visualize` and `midi_visualize` with `save: true` keep the PNG.
