# Speaker clips

`dialogue_data/speaker_clip.py` cuts one speaker from a stereo HCRC clip. It does this for the target clip and for the before, after, and surrounding clips. It adds up to 150 ms of pad from the surrounding stereo wav. It flags a partner word that falls inside the padded clip.

## Channel map

Channel 0 is the giver (`g`). Channel 1 is the follower (`f`). Branch `audit/hcrc-channel-map` checked this map on `q1ec1`, `q2nc1`, `q5ec8`, and `q8nc4`. The check agreed on those four mix files.

## Batch command

Run this from the `audio-llm-prosody` directory. Replace `exports` with the export folder.

```bash
python -m dialogue_data.speaker_clip padded exports
```

`--padding` sets the pad in seconds. The default is `0.15`. When a surrounding wav contains that pad, both sides use the full amount. `full_pad` is false when the wav ends before the pad is complete.

## Files

The command writes four kinds of clip. Widths run from 1 through 8 when those windows exist. Each wav has a JSON sidecar with the same name. The originals stay beside them.

```
instance_1/
  instance_1.wav
  before/1.wav
  after/1.wav
  surrounding/1.wav
  padded/
    instance_1.padded.target.wav
    instance_1.padded.target.json
    instance_1.padded.before.1.wav
    instance_1.padded.before.1.json
    instance_1.padded.after.1.wav
    instance_1.padded.after.1.json
    instance_1.padded.surrounding.1.wav
    instance_1.padded.surrounding.1.json
```

The JSON sidecar stores `partner_overlap`, `full_pad`, `pad_before`, `pad_after`, and `boundary_mismatches`. Read the sidecar. You do not need to recompute the flag. The command does not change the original wavs. A second run leaves a padded wav that is already present. It writes a sidecar that is missing. A surrounding wav whose length does not match its JSON `start` and `end` is skipped. The command prints `skipped duration:` and that wav path, then continues with the next window.

## Overlap record

The overlap command reads the instances that are already in the export folder. It does not export the corpus. It does not write a wav.

```bash
python -m dialogue_data.speaker_clip overlap exports
```

The command adds two fields to each `instance_1/instance_1.json`. Every other field stays.

`partner_overlap` is true when a partner word falls inside the `start` and `end` already stored in that file. A shared boundary does not count. `partner_words` lists each partner word that falls inside the window. Each word has `utterance_id`, `speaker`, `id`, `text`, `start`, and `end`.

The same two fields are added to the JSON list in each context folder:

```
instance_1/before/instance_1.json
instance_1/after/instance_1.json
instance_1/surrounding/instance_1.json
```

Each object in that list uses its own `start` and `end`. The partner is any speaker other than the instance `speaker_id`. A before clip does not use the target window. There is no separate `surrounding/1.json`. Width 1 is the object whose `context_words` is 1 inside `surrounding/instance_1.json`.

A padded JSON that is already under `padded/` gets the same two fields for that sidecar's own `start` and `end`. The command does not create a padded wav. An instance with no padded clip still gets the two fields in `instance_1.json`.

A missing or unreadable `instance_1.json` is skipped. A missing or unreadable context JSON is skipped the same way. The command prints `skipped missing` or `skipped unreadable` and continues with the other files.

The `padded` command also adds these fields when it saves clips.

## Channel check

`check_available_mixes` runs the channel check on every `*.mix.wav` in a signals directory. It reports one result per file.

```bash
python -m dialogue_data.channel_map --available --signals /path/to/signals
```

A dialogue with no mix file is left out.

## Boundaries

`check_instance_boundaries` compares the target bounds with the move's word times. It compares a target wav's duration with those bounds. It checks that the speaker's channel is the louder channel in the surrounding stereo wav during the target span. A context wav whose duration differs from its window is listed in `boundary_mismatches`.

## Writes

`build_instance_speaker_clip` reads audio and returns the target clip. `build_instance_padded_clips` also returns the before, after, and surrounding clips. Neither function writes a file. `save_instance_speaker_clip` and the `padded` command write the files under `padded/` and add the overlap fields to the instance JSON. `save_export_overlap` and the `overlap` command add the overlap fields to the instance JSON, the before, after, and surrounding JSON lists, and padded JSON files that already exist. They do not write a wav.
