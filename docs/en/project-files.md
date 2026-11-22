# Project files

A project file is the workspace that carries one song from tool to tool: audio and MIDI tracks, the clips placed on them, the tempo map and time signatures, key, chord and section annotations, the mixer scene and automation. Its name ends in lowercase `.sonare.json`, and its content is libsonare's own project JSON, which the server does not reinterpret. Any other `.json` file is refused as not being a music reference.

`project_create` makes one from audio and MIDI files, `project_read` lists what is in it, `project_edit` changes it and `project_render` turns it into audio. The `midi_` tools read and edit the notes of its MIDI tracks, `midi_compose` can take a project as its `context`, and `theory_analyze` and `theory_check` accept one as a source. Positions are quarter notes (`_ppq`) with `_sec` beside them in replies ([Time units](time-units.md)).

## Audio sources

A project does not hold audio. Each audio source is stored as an absolute path, and relative paths are resolved against the server's working directory before they are stored. Next to the path the project keeps the sha256 of the file's bytes, taken when the audio was added.

Opening a project has two modes:

- **Loose load**, used by `project_read` and by edits that need no audio. The file is parsed without decoding anything. Diagnostics from the parser are returned as `warnings`, and a source whose file is missing does not stop the call.
- **Full load**, used by `project_render` and the `suggestMix` op. The sources that a clip uses are decoded again, through the decode cache, and their sha256 is compared with the stored one. A changed file is refused with the source id and path and the fix: `relinkSource` re-attaches the source and records the new hash. Sources that no clip uses stay unresolved; `project_read` with `list: "sources"` shows them as orphans. A project that contains vocal edits is refused.

`project_read` shows for every source whether it resolved and whether its hash matches.

## Updating in place

`project_edit`, and `midi_edit` on a project, rewrite the file they were given. Pass `output` (a name ending in `.sonare.json`) to write a copy and keep the original, or `dry_run: true` to apply the ops to a throwaway copy and see the result. The project format keeps no undo history, so use one of the two before an edit you may want to take back.

A write goes to a temporary file that is renamed into place. The file's modification time is read when the project is loaded and checked again just before the rename; if it changed, the call fails and asks for a re-read. This guards one call against another that finished in between. It is not a lock: two calls running at the same moment can still overwrite each other.

`project_edit` applies its ops in order and writes only when all of them succeed. A failure names the op's number and name, and nothing is written. An op can address what an earlier op in the same batch created as `{"op": n}`, and the reply lists created ids.

## Tracks, clips and ids

- A track is addressed by its integer id, by its name when the name is unique in the project, or by `{"op": n}`. Names imported from a MIDI file can be empty or repeated, so use ids for those.
- A clip is addressed by its integer id or `{"op": n}`; a source by its id.
- Ids survive saving and loading.

## MIDI tracks and instruments

Every MIDI track has its own destination, created with the track, so two tracks on the same channel never overwrite each other's program. Notes are written with the `midi_` tools; `project_edit` places a `.mid` file on a track as a clip with `addMidiClip` and never takes notes itself.

A track with no instrument assigned plays through the General MIDI fallback bank, and the program stored on its clips picks the sound. `setInstrument` assigns a synth preset or a SoundFont, and `instruments` on `project_render` changes the sound for that render only. `project_read` reports each track's `instrument`.

## A typical chain

1. `audio_analyze` the song for tempo and key.
2. `midi_compose` a part with `context` set to the song; the `.mid` carries the song's tempo map.
3. `project_create` with the song and the `.mid` as inputs, or `project_edit` with `addTrack` and `addMidiClip`.
4. `project_render`, then `audio_master` and `audio_loudness` on the result.

To get one track's sound alone, copy the project with `project_edit` (`output`, `setTrack` with `solo: true`) and render the copy. To process a MIDI part as audio, render it that way, run `audio_process`, put the result back with `addAudioClip` and mute the MIDI track.
