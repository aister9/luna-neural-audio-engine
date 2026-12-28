# Trained instruments, research use only

Learned from **NSynth**, CC BY 4.0: Engel et al., "Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders", 2017,
arXiv:1704.01279. The notes come from commercial sample libraries whose terms are not known, so do not sell music made with
these weights ([details](../../docs/DATA_LICENSES.md)). **The weights are not distributed.** To make them, download NSynth
validation and test, unpack them into `data/`, then run `scripts/train_instruments.py` and
`scripts/publish_weights.py NAME`. `research/instruments.yaml` says how each is played; scores need `purpose: research`.
The rest of LNAE works without the folder `research/`. Written by `scripts/publish_weights.py`.

| File | Learned from | License | Steps |
|---|---|---|---|
| bass.pt | nsynth/bass_electronic_018 | CC BY 4.0 | 10,000 |
| brass.pt | nsynth/brass_acoustic_006 | CC BY 4.0 | 30,000 |
| clav.pt | nsynth/keyboard_electronic_002 | CC BY 4.0 | 10,000 |
| eguitar.pt | nsynth/guitar_electronic_028 | CC BY 4.0 | 10,000 |
| flute.pt | nsynth/flute_acoustic_002 | CC BY 4.0 | 10,000 |
| guitar.pt | nsynth/guitar_acoustic_010 | CC BY 4.0 | 10,000 |
| highreed.pt | nsynth/reed_acoustic_018 | CC BY 4.0 | 10,000 |
| keys.pt | nsynth/keyboard_electronic_003 | CC BY 4.0 | 15,000 |
| lowbrass.pt | nsynth/brass_acoustic_059 | CC BY 4.0 | 10,000 |
| lowreed.pt | nsynth/reed_acoustic_037 | CC BY 4.0 | 30,000 |
| lowstrings.pt | nsynth/string_acoustic_071 | CC BY 4.0 | 10,000 |
| mallet.pt | nsynth/mallet_acoustic_056 | CC BY 4.0 | 10,000 |
| nylon.pt | nsynth/guitar_acoustic_014 | CC BY 4.0 | 10,000 |
| organ.pt | nsynth/organ_electronic_104 | CC BY 4.0 | 60,000 |
| pad.pt | nsynth/organ_electronic_028 | CC BY 4.0 | 30,000 |
| piano.pt | nsynth/keyboard_acoustic_004 | CC BY 4.0 | 30,000 |
| pizzicato.pt | nsynth/string_acoustic_056 | CC BY 4.0 | 10,000 |
| pluck.pt | nsynth/bass_synthetic_068 | CC BY 4.0 | 10,000 |
| reed.pt | nsynth/reed_acoustic_011 | CC BY 4.0 | 10,000 |
| synthbass.pt | nsynth/bass_synthetic_135 | CC BY 4.0 | 10,000 |
| trumpet.pt | nsynth/brass_acoustic_016 | CC BY 4.0 | 10,000 |
