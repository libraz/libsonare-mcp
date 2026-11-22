# Questions and limitations

## Estimates

**The tempo is half or double what I hear.** Tempo estimators often lock onto half or double time. `audio_analyze` returns the alternatives it considered with their confidences; pick the reading that matches the music, and pass it explicitly where a tool takes a tempo, such as `audio_transcribe` `tempo_bpm`.

**The key is the relative minor (or major).** A major key and its relative minor share their notes, so key detection confuses them more than any other pair. The ranked candidates (`key_candidates`, default 3) usually hold both.

**The meter is wrong.** Meter detection is the weakest estimate, and a 4/4 song can come back as 3/4. The meter always carries a confidence, a value below 0.5 adds a warning, and bar numbers inherit the error. When you know the meter, count bars from the beat times rather than trusting `bar`.

**Chords disagree with what I know.** The chord timeline is an estimate from audio, and each chord carries a confidence. For a MIDI file, `theory_analyze` reads the notes directly.

**Transcription of drums or a full mix is poor.** `audio_transcribe` is built for pitched parts: a melody, a bass line, a piano part. Polyphonic mode follows simultaneous notes, but a dense mix still produces unreliable notes.

## Audio

**Can it isolate the vocal?** No. `audio_separate` splits into harmonic and percussive parts or NMF components, which are not named instruments. Learned stem separation needs model weights that neither library ships.

**Why is my stereo file processed as mono?** Analysis always runs on the mono downmix. `audio_vocal` processes the mono downmix of its input. `audio_compare` measures the time offset and the null residual on mono downmixes. Effects, mastering, editing and mixing keep both channels.

**After pitch shift or time stretch the stereo image moved.** Pitch shift, time stretch and resampling process each channel separately, without phase locking between channels; the reply warns about it.

**An M4A file will not open.** M4A, AAC and WMA are read through ffmpeg. Install ffmpeg so it is on the server's `PATH`, or convert the file to WAV or FLAC first. `music_capabilities` shows whether ffmpeg was found.

**An Ogg output failed as empty or truncated.** libsndfile occasionally writes a broken Ogg file. The server checks every written file and reports this as an error instead of returning a broken file; write FLAC or WAV instead.

**A long file is refused.** See [Limits and response size](limits-and-budget.md): pass a `range`, or raise `SONARE_MCP_MAX_SECONDS` or `SONARE_MCP_MAX_HEAVY_SECONDS`.

## Results and files

**The reply says `truncated`.** The result was larger than the response budget. Page with `offset` set to `next_offset`, narrow the request with `range` or `track`, or open the JSON file the reply names when the whole result was written to disk.

**Where did the output go?** To the output directory: `$SONARE_MCP_OUTPUT_DIR`, else `./sonare-out/` under the server's working directory, else `~/Music/libsonare-mcp/`. Each reply's `files` lists the absolute paths, and `music_capabilities` reports the directory.

**Will it overwrite my file?** Not unless the call passes `overwrite: true`. Without it, an existing output is an error that names a free path.

**Are results reproducible?** `midi_compose` with the same arguments and `seed` writes identical files, and `audio_generate` noise is seeded.

## Playback

**`audio_play` cannot stop a sound.** `stop` ends only the playbacks this server process started. After the server restarts, players it started earlier keep running and can only be stopped from the machine itself.

**Can the model hear the result?** No. Claude clients do not pass audio to the model, so the model judges audio from numbers and images, and the person listens through `audio_play` or by opening the file.

## Theory

**`theory_lookup` refused an op.** Operations that take callbacks or keep handles between calls cannot run through it. `music_catalog` with kind `theoryOps` lists the ops that can. Chord timelines, cadences, phrases and reductions are available from `theory_analyze`, and generation from `midi_compose`. A call that runs longer than 30 seconds is stopped.

**Note names in other languages.** Note names are passed to libcantus as given, and it recognizes several naming systems; `theory_lookup` with `query: "convert"` and `name_system` shows how a name is read.
