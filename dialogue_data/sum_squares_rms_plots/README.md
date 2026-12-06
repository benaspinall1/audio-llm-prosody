# Sum of squares and RMS plots

These plots compare the energy of the two stereo channels on the target word span.

`check_instance_boundaries` in `dialogue_data/speaker_clip.py` makes this comparison. The check adds the message `speaker channel is not the louder channel` when the talking channel has less energy than the other channel.

## Clean example

The clean example is q5ec1 instance 1. The follower says "aye". Channel 1 is talking. Channel 1 is louder.

The files are in `clean/`.

## Audio bleed example

The audio bleed example is q4nc4 instance 1. The giver says "aye". Channel 0 is talking. Channel 1 is louder.

The files are in `audio-bleed/`.

## Panels

Each example has four panels.

**Raw waveform.** This panel shows the sample values of channel 0 and channel 1 on the target span. A short shaded band marks the samples in the small inset.

**Squared samples.** This panel shows each sample after the plot squares it. A negative sample becomes a positive value.

**Sum of squares.** This panel adds the squared samples for each channel. The axis uses a log scale. The black edge marks the talking channel.

**RMS.** RMS is the square root of the mean of the squared samples. The dashed lines show that amplitude on each channel.

## Talking and louder

The talking label marks the channel of the speaker who says the target word. The giver uses channel 0. The follower uses channel 1.

The louder result is the channel with the larger sum of squares on that span.

On the clean example, the talking channel is the louder channel. On the audio bleed example, the other channel has more energy.

## Hypothesis (for final report)

It is possible that the other mic is picking up the current speaker. Depending on how far apart the speakers are, the giver could be looking at the follower while speaking, and the second mic could be picking up what he is saying.

## Cross-correlation check

`instance_bleed_correlation` in `dialogue_data/bleed_correlation.py` tests that idea on one target span.

The check reads the surrounding stereo wav. It takes the talking channel and the other channel on the target span. It computes the Pearson correlation at each lag from −20 ms to 20 ms. A positive lag means the other channel is delayed. The result keeps the largest correlation. Equal peaks keep the lag closest to zero.

The result supports bleed when that peak is at least 0.5 and the absolute lag is at most 5 ms. The check does not write a file.

On q5ec1 instance 1 the follower is talking on channel 1. Channel 0 is quieter. The peak correlation is 0.222 at 3.20 ms (64 samples). The correlation at lag zero is −0.020. The span is solo. The boundary check does not flag this span. The result does not support bleed.

On q4nc4 instance 1 the giver is talking on channel 0. Channel 0 is the quieter channel, so channel 1 has more energy. The peak correlation between the two channels is 0.233 at 3.25 ms (65 samples). The correlation at lag zero is −0.052. The boundary check flags this span. The span is not solo: the partner's words overlap it. The result does not support bleed.

These two peaks are both weak. The other channel is not a strong copy of the talking voice. On q4nc4 the extra energy on channel 1 can be the partner's own voice or other background noise in general.
