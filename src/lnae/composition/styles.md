Writing music for games, and electronic music and pop further down. Pick the closest kind, then adapt; these are habits, not laws.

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

Electronic music and pop (synths, dancedrums and effects)

Artcore: 170 to 200 bpm in 4, minor, a piano or bell motif (piano, synthbell) against fast drums, strings and choir.
  Form: quiet intro 8 bars, build 8, drop 16, breakdown 8 with the motif alone, longer build, last drop with a new chord or key.
  Chords: bVI bVII i, or IV V iii vi; add9 and maj7 colours. supersaw chords ducked by the kick, sawlead or violin44 on the theme,
  piano or synthpluck in sixteenths (piano: comp 0.35, low_cut 200, eq {450: -3, 3500: 4}), reese or sawbass under it. Drums: hardkick or kick on 1 and off beats, snare on 2 and 4, breakbeat hats.
  Build: snare rolls 1/4 then 1/8, `auto` cutoff [400, 14000] on the chords, riser, one beat of silence, then impact and crash.
Noises: vinyl as one long quiet note under lo-fi and sad pieces; glitch for one or two beats at the end of a phrase, best where the
  drums stop; zap on an accent or before a drop; radio or spark for broken machines and horror. See examples/noise_lab.yaml.
Vocal synth rock, instrumental: 150 to 200 bpm, IV V iii vi, busy bass in eighths, snare on 2 and 4, a hook of piano or sawlead that
  answers where the voice rests. driveguitar in power chords, one part left and
  one right (pan -0.8 and 0.8, volume 0.4, eq {350: -3, 2800: -3}) an octave apart; in the verse one part with mute 0.6 in eighths. pickbass,
  piano in sixteenths, steelguitar strummed on one side. See examples/paper_comet.yaml.
Pop: 90 to 125 bpm. Verse with piano, cleanguitar (mute 0.3, short notes) or synthkeys, fingerbass, bass808 or sawbass and few drums; pre-chorus lifts with synthpad and a cymbalswell; chorus adds
  supersaw, clap on the snare and wide parts. swing sixteenths 0.2 to 0.4 for a groove; ghost snares at velocity 25 to 40.
Piano ballad: 60 to 80 bpm, piano in two parts with pedal: 2 or 4 (as often as the harmony changes), left hand in broken tenths at velocity
  50 to 70, melody 75 to 100. Strings enter late and soft; harp and glockenspiel only colour the climax. See examples/window_seat.yaml.
Real instruments keep a track from sounding electronic: let piano, strings or harp carry the theme and synths only fill behind them.
Room for a singer: keep the middle (pan within 0.2) free from C4 to C5 while the voice sings, eq {2500: -3} on chords and pads, and put
  hooks into the gaps between its lines.

Mixing, in the order that helps most
- Balance first. Kick and snare lead in dance music, about 3 to 6 dB above the bass; the melody sits on top of the chords.
- One owner per range: the kick and a sub below 100 Hz, nothing else. low_cut 150 to 250 on chords, pads and leads.
- duck the bass (duck_db 6 to 10, duck_time 0.15 to 0.2) and the chords and pads (8 to 14, 0.2 to 0.3) by the kick; above 160 bpm
  only 5 to 7 and 0.15, or the chords never come back up. Leads: 2 to 4 or not at all.
- Mud: eq {300: -3} on chords and pads. Dull lead: eq {4000: 2}. Harsh saws: high_cut 12000. Cut before you boost.
- 250 to 1000 Hz fills up first. A hardkick needs eq {320: -6, 650: -5}; strings that double the lead an octave below: volume about a
  third of the lead's, low_cut 380, eq {600: -5}. Mono synths sound closed in: chorus 0.4 on lead and arpeggio, width 2 on supersaw.
- Kick, bass, snare and lead in the middle; plucks, arpeggios and doubles to the sides; width 1.3 to 1.6 on pads, width 0 on bass.
- Fast music needs little reverb (0.05 to 0.2, room 0.8 to 1.2); use delay [0.75, 0.2, 0.35] on leads instead.
- Drums: comp 0.3 to 0.5, drive 0.05 to 0.15. Bass: comp 0.3. Do not compress everything.
- Contrast makes a drop big: fewer parts, narrower and quieter before it. loudness -10 to -8.5 and glue 0.3 for club music, -14 for orchestra.

Themes: `themes: {hero: "C4:1 D4:1 | Eb4:2"}` names a melody. Write {hero} in any part to play it, {hero+5} five
semitones higher, {hero-12} an octave lower. Reuse a theme between songs to tie a game together.
Selling the game: the listed instruments are cleared. `purpose: commercial` checks it; keep the CREDITS.txt of the export.
