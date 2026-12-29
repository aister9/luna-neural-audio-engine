# Trained instruments, cleared for commercial use

Weights for playing only: no recordings, and no optimizer state to continue training. `instruments.yaml` says how each is
played. Written by `scripts/publish_weights.py`.

They inherit the terms of the recordings they learned from ([details](../docs/DATA_LICENSES.md)). Whoever passes on
the weights or music made with them must keep these credits:

- **TinySOL 6.0**, CC BY 4.0: Cella et al., Ircam, https://zenodo.org/records/3685367
- **VSCO 2 Community Edition**, CC0 1.0: Versilian Studios / Sam Gossner, Simon Dalzell.
- **Versilian Community Sample Library**, **FreePats** (Electric Guitar FSBS) and **Meta Open Sound**, CC0 1.0: no credit required, given gladly.

Files marked "measured" hold the partials of struck and plucked notes, found by `scripts/model_struck.py` without training.

The choirs have no weights: `lnae.models.vocal_tract` computes them.

| File | Learned from | License | Steps |
|---|---|---|---|
| accordion44.pt | tinysol/Accordion | CC BY 4.0 | 30,000 |
| altosax44.pt | tinysol/Alto Saxophone | CC BY 4.0 | 15,000 |
| bassoon44.pt | tinysol/Bassoon | CC BY 4.0 | 15,000 |
| cello44.pt | tinysol/Cello | CC BY 4.0 | 30,000 |
| clarinet44.pt | tinysol/Clarinet in Bb | CC BY 4.0 | 30,000 |
| cleanguitar.pt | fsbs/samples | CC0 1.0 | measured |
| contrabass44.pt | tinysol/Contrabass | CC BY 4.0 | 30,000 |
| fingerbass.pt | meta_bass | CC0 1.0 | measured |
| flute44.pt | tinysol/Flute | CC BY 4.0 | 15,000 |
| glockenspiel.pt | vsco2/Percussion/Glock | CC0 1.0 | measured |
| harp.pt | vsco2/Strings/Harp | CC0 1.0 | measured |
| horn44.pt | tinysol/French Horn | CC BY 4.0 | 15,000 |
| marimba.pt | vsco2/Percussion/Marimba | CC0 1.0 | measured |
| oboe44.pt | tinysol/Oboe | CC BY 4.0 | 15,000 |
| piano.pt | vsco2/Keys/Upright Piano | CC0 1.0 | measured |
| pickbass.pt | meta_bass | CC0 1.0 | measured |
| pizzicato44.pt | vsco2/Strings | CC0 1.0 | measured |
| spiccato44.pt | vsco2/Strings | CC0 1.0 | measured |
| steelguitar.pt | meta_steel | CC0 1.0 | measured |
| trombone44.pt | tinysol/Trombone | CC BY 4.0 | 30,000 |
| trumpet44.pt | tinysol/Trumpet in C | CC BY 4.0 | 15,000 |
| tuba44.pt | tinysol/Bass Tuba | CC BY 4.0 | 15,000 |
| vibraphone.pt | vcsl/Vibraphone | CC0 1.0 | measured |
| viola44.pt | tinysol/Viola | CC BY 4.0 | 30,000 |
| violin44.pt | tinysol/Violin | CC BY 4.0 | 30,000 |
| xylophone.pt | vsco2/Percussion/Xylo | CC0 1.0 | measured |
