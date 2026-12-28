Writing music for games. Pick the closest kind, then adapt; these are habits, not laws.

For every loop
- Set `loop`. 60 to 120 s of loop suits exploration, 45 to 90 s suits battle. Shorter loops tire the player.
- End the loop on a chord that wants to go to its first chord (V, or bVII in minor), and avoid a big final hit:
  a loop that says "the end" every minute annoys.
- No fade, no tie across the edge of the loop. The first bar of the loop should enter without a pickup.
- One theme of 2 to 4 bars, heard at least three times: plain, changed, at the climax with more parts.
- Leave holes. Dialogue and sound effects live at 1 to 4 kHz, so do not fill that range all the time.
- Layers: `base` must sound complete alone (harmony, pulse, some theme). `tension` adds movement, `battle` adds
  drums and brass, `choir` adds size. Every layer has to fit when any other is silent.

Dark fantasy boss: 90 to 130 bpm in 3 or 4, minor with b2 and raised 7th, pedal notes in the bass. Low strings
  and choir (men_oo, men_ah), horn44, tuba44, trombone44; timpani, bassdrum and taiko on strong beats, gong or clang once per phase.
  Quiet intro, first phase without the full choir, a bare lament in the middle, a second phase with a new idea.
  Mistakes: heroic major cadences, cymbals in every bar, everybody loud all the time.
Battle: 130 to 170 bpm, short strings with accents (length 0.5), bass on eighths, drums with a fill every 4th or
  8th bar, theme in trumpet44 or violin44. Change the harmony every bar or two. Use tremolo only for climbs.
Exploration, fields: 80 to 110 bpm, major or mixolydian, flute44, oboe44, horn44, pizzicato44, light bass; long
  phrases, one new colour every 8 bars, hardly any drums.
Town: 90 to 120 bpm, often in 3, clear I-IV-V with passing chords, accordion44 or oboe44 over pizzicato44.
Dungeon: 60 to 80 bpm or no pulse, two or three voices, semitone steps, long rests, room 4 to 6, low men_oo.
Sad or ending: 60 to 76 bpm, clarinet44 or cello44 alone first, violin44 or flute44 with small vibrato, choir only at the end.
Retro: 120 to 160 bpm, pizzicato44, spiccato44, clarinet44 with length 0.5, kick, snare, hats; melody busy, humanize 0, room 0.3.
Stinger (victory, defeat, discovery, boss appears): one section of 1 to 3 bars without `loop`, in the key and
  tempo of the music it interrupts. Victory climbs to the fifth or octave in 2 s; defeat falls by step;
  discovery is an open rising chord (sus2, maj9); a boss entry is one low hit, silence, then a cluster.

Themes: `themes: {hero: "C4:1 D4:1 | Eb4:2"}` names a melody. Write {hero} in any part to play it, {hero+5} five
semitones higher, {hero-12} an octave lower. Reuse a theme between songs to tie a game together.
Selling the game: the listed instruments are cleared. `purpose: commercial` checks it; keep the CREDITS.txt of the export.
