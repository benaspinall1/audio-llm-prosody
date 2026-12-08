# HCRC stereo channels

Each dialogue has one mix file, `<id>.mix.wav`. The file is stereo. The sample rate is 20 kHz. Each sample is 16 bits.

`HCRCAdapter.audio_source` copies this map:

- Channel 0 is the instruction giver (`g`).
- Channel 1 is the instruction follower (`f`).

`audio_source` copies the map from `ASSUMED_SPEAKER_CHANNELS`. `audio_source` does not open the wav file. The map is present when the mix file is absent.

`maptask.xml` names one signal, `mix`. That entry has no channel for `g` or `f`. The [download page](https://groups.inf.ed.ac.uk/maptask/maptasknxt.html) says the original CD audio is one mono file per speaker, and the released wav is a stereo mix of those two files. The page gives no channel order.

Clips under `exports/` are one channel. Use the mix file for this check.

## The check

`check_speaker_channels` reads a mix file. It keeps a word when the other speaker has no word inside that span. A shared boundary stays in the span. It computes the RMS of each channel on the kept samples.

`agrees` is true only when all of these hold:

- The sample frames were read. `examined` is yes.
- Each speaker has at least 1 second of solo speech.
- The louder channel is the mapped channel.
- The louder RMS is at least twice the other channel.

| Status | When the check returns it |
| --- | --- |
| `audio_missing` | The path is not a file. `examined` is no. `agrees` is empty. |
| `insufficient_solo_speech` | A speaker has less than 1 second of solo speech, or those spans contain no samples. |
| `unsupported_audio` | The file is not 16-bit PCM, or it has too few channels. |
| `ambiguous` | The file was read. The louder RMS is below twice the other channel. `agrees` is empty. |
| `disagrees` | The file was read. The louder channel differs from the map. `agrees` is false. |
| `agrees` | The file was read. The louder channel matches the map for both speakers. |

Run this command from the repository root. Pass the directory that holds the mix files.

```
python -m dialogue_data.channel_map q1ec1 q2nc1 q5ec8 q8nc4 --signals /path/to/signals
```

The command returns exit code 1 when a dialogue has a status other than `agrees`.

## Audit on 5 December 2026

The four mix files were downloaded from `https://groups.inf.ed.ac.uk/maptask/signals/dialogues/`. Those files are not in this checkout. The check read each file.

| Dialogue | Giver solo | Giver ch0 | Giver ch1 | Follower solo | Follower ch0 | Follower ch1 | Louder |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q1ec1 | 127.18 s | 466.0 | 54.2 | 10.50 s | 89.3 | 627.5 | g 0, f 1 |
| q2nc1 | 79.64 s | 679.2 | 107.7 | 27.50 s | 76.8 | 538.7 | g 0, f 1 |
| q5ec8 | 97.70 s | 939.8 | 107.8 | 49.99 s | 81.4 | 782.7 | g 0, f 1 |
| q8nc4 | 119.48 s | 2085.6 | 306.5 | 44.77 s | 133.9 | 1385.3 | g 0, f 1 |

Each file has status `agrees`. The quiet channel still has energy. Anderson et al. (1993) report faint bleed of one talker onto the other channel. The ratio test allows that bleed.

This audit read q1ec1, q2nc1, q5ec8, and q8nc4.
