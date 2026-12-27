# Trained instruments

Weights for playing only: no recordings, and no optimizer state to continue training. `instruments.yaml` says how each is
played. Written by `scripts/publish_weights.py`.

They inherit the terms of the recordings they learned from ([details](../docs/DATA_LICENSES.md)). Whoever passes on
the weights or music made with them must keep these credits:

- **NSynth**, CC BY 4.0: Engel et al., "Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders", 2017,
  arXiv:1704.01279. The notes come from commercial sample libraries whose terms are not known, so this project treats
  these weights as **research only**.
- **TinySOL 6.0**, CC BY 4.0: Cella et al., Ircam, https://zenodo.org/records/3685367
- **VocalSet 1.0**, CC BY 4.0: Wilkins et al., https://zenodo.org/records/1193957. These models imitate the voices of
  real singers; selling music with them needs its own review.
- **VSCO 2 Community Edition**, CC0 1.0: Versilian Studios / Sam Gossner, Simon Dalzell.

| File | Learned from | License | Data allows commercial use | Steps |
|---|---|---|---|---|
| accordion44.pt | tinysol/Accordion | CC BY 4.0 | yes | 30,000 |
| altosax44.pt | tinysol/Alto Saxophone | CC BY 4.0 | yes | 15,000 |
| baritone.pt | vocalset/male1 | CC BY 4.0 | yes | 30,000 |
| bass.pt | nsynth/bass_electronic_018 | CC BY 4.0 | **no** | 10,000 |
| bassoon44.pt | tinysol/Bassoon | CC BY 4.0 | yes | 15,000 |
| brass.pt | nsynth/brass_acoustic_006 | CC BY 4.0 | **no** | 30,000 |
| cello44.pt | tinysol/Cello | CC BY 4.0 | yes | 30,000 |
| clarinet44.pt | tinysol/Clarinet in Bb | CC BY 4.0 | yes | 30,000 |
| clav.pt | nsynth/keyboard_electronic_002 | CC BY 4.0 | **no** | 10,000 |
| contrabass44.pt | tinysol/Contrabass | CC BY 4.0 | yes | 30,000 |
| eguitar.pt | nsynth/guitar_electronic_028 | CC BY 4.0 | **no** | 10,000 |
| flute.pt | nsynth/flute_acoustic_002 | CC BY 4.0 | **no** | 10,000 |
| flute44.pt | tinysol/Flute | CC BY 4.0 | yes | 15,000 |
| guitar.pt | nsynth/guitar_acoustic_010 | CC BY 4.0 | **no** | 10,000 |
| highreed.pt | nsynth/reed_acoustic_018 | CC BY 4.0 | **no** | 10,000 |
| horn44.pt | tinysol/French Horn | CC BY 4.0 | yes | 15,000 |
| keys.pt | nsynth/keyboard_electronic_003 | CC BY 4.0 | **no** | 15,000 |
| lowbrass.pt | nsynth/brass_acoustic_059 | CC BY 4.0 | **no** | 10,000 |
| lowreed.pt | nsynth/reed_acoustic_037 | CC BY 4.0 | **no** | 30,000 |
| lowstrings.pt | nsynth/string_acoustic_071 | CC BY 4.0 | **no** | 10,000 |
| mallet.pt | nsynth/mallet_acoustic_056 | CC BY 4.0 | **no** | 10,000 |
| nylon.pt | nsynth/guitar_acoustic_014 | CC BY 4.0 | **no** | 10,000 |
| oboe44.pt | tinysol/Oboe | CC BY 4.0 | yes | 15,000 |
| organ.pt | nsynth/organ_electronic_104 | CC BY 4.0 | **no** | 60,000 |
| pad.pt | nsynth/organ_electronic_028 | CC BY 4.0 | **no** | 30,000 |
| piano.pt | nsynth/keyboard_acoustic_004 | CC BY 4.0 | **no** | 30,000 |
| pizzicato.pt | nsynth/string_acoustic_056 | CC BY 4.0 | **no** | 10,000 |
| pizzicato44.pt | vsco2/Strings/Solo Contrabass/Pizz+Strings/Cello Section/pizzT+Strings/Viola Section/pizz+Strings/Violin Section/Pizz | CC0 1.0 | yes | 10,000 |
| pluck.pt | nsynth/bass_synthetic_068 | CC BY 4.0 | **no** | 10,000 |
| reed.pt | nsynth/reed_acoustic_011 | CC BY 4.0 | **no** | 10,000 |
| soprano1.pt | vocalset/female8 | CC BY 4.0 | yes | 30,000 |
| soprano2.pt | vocalset/female2 | CC BY 4.0 | yes | 30,000 |
| spiccato44.pt | vsco2/Strings/Solo Contrabass/Spic+Strings/Cello Section/spic+Strings/Viola Section/spic+Strings/Violin Section/Spic | CC0 1.0 | yes | 10,000 |
| synthbass.pt | nsynth/bass_synthetic_135 | CC BY 4.0 | **no** | 10,000 |
| tenor.pt | vocalset/male3 | CC BY 4.0 | yes | 30,000 |
| trombone44.pt | tinysol/Trombone | CC BY 4.0 | yes | 30,000 |
| trumpet.pt | nsynth/brass_acoustic_016 | CC BY 4.0 | **no** | 10,000 |
| trumpet44.pt | tinysol/Trumpet in C | CC BY 4.0 | yes | 15,000 |
| tuba44.pt | tinysol/Bass Tuba | CC BY 4.0 | yes | 15,000 |
| viola44.pt | tinysol/Viola | CC BY 4.0 | yes | 30,000 |
| violin44.pt | tinysol/Violin | CC BY 4.0 | yes | 15,000 |
