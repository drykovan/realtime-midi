# Jaw-harp articulation regression recordings

Mono PCM16, 44.1 kHz. Excerpts from the user's dry-microphone recording made
in Nota on 2026-11-25 (no Dexed in the recorded mix), without normalization.
The complete 29.26-second take remains in `/private/tmp/jaw-onset-take` for
this session; only these small regression excerpts are included here.

- `jaw-fast-plucks.wav`: original 18.5–23.5 seconds. Twenty visible plucks,
  approximately 0.2 seconds apart. The previous detector emitted 26 note-ons,
  including tail repeats and a missed second pluck.
- `jaw-single-tail.wav`: original 23.5–25.1 seconds. One pluck and its decay.
  The previous detector emitted two note-ons.

These are regression examples, not a comprehensive annotated evaluation set.
Synthetic tests separately cover weaker alternating attacks every 80/100/150 ms,
long held notes, modulated decay, release, and multiple sample rates.

Continuous tracking is opt-in with `enableContinuousPitchTracking()`, alongside
`enableSustain()`. It reuses the pitch frame as a rolling window and evaluates
every 10 ms between attacks. Three reliable matching frames confirm a legato
change (five for an octave); initial/repeated attacks use two matching frames.
Tests also cover phase-continuous legato, octave transitions, and rejection of
15 ms pitch excursions. The musical YouTube take has no manually annotated
melody, so replay statistics alone are not a pitch-accuracy score.
