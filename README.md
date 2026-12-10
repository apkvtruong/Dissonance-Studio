# Dissonance Studio

An interactive app for deriving consonant intervals and chords from sound spectra, using the psychoacoustic model of sensory dissonance developed by Plomp, Levelt, and Sethares.

Given any sound spectrum (set of partials), Dissonance Studio computes which intervals and triads sound most consonant—and the results depend entirely on the timbre. Harmonic timbres produce the familiar Western intervals; inharmonic timbres (bells, metallophones) produce entirely different scales. Everything updates live while you edit, and every point on every plot can be heard.

The main version is the **`dissonance`** package, launched with **`dissonance_studio.py`**.

---

## Features

- **Three voices (A, B, C)**, each with its own spectrum: pick a preset, mirror another voice, edit the partials by dragging or typing, or save your own presets.
- **Overtone Extraction**: open an audio file, choose the part to analyse on its waveform, and pick peaks from its spectrum; they become the voice's partials (ratios to a reference peak, amplitudes relative to the loudest), optionally with the reference as the fundamental. Reads WAV (8/16/24/32-bit PCM and 32/64-bit float); MP3, FLAC, Ogg and M4A use Qt Multimedia's decoder when it is available. The `samples` folder has three test recordings (a harmonic tone and two Javanese saron keys).
- **Three linked views**
  - **Curve**: dissonance of A with B swept across the ratio range, with consonant minima labelled.
  - **Surface**: 3D dissonance surface over every B and C ratio.
  - **Heatmap**: the same triad space from above, with iso-contours.
- **Ranked results**: the most consonant intervals and triads, linked to the plots.
- **Hear everything**: click any point or result to play it, or drag on the curve or heatmap to glide the pitch. Sounds can be plucked (the default) or sustained, and played as an arpeggio. Typed notes accept decimals, fractions or cents (`1.5`, `3/2`, `702c`); ratios are shown to at most three decimal places, while sound and analysis use the exact value.
- **Sweeps**: move one partial's amplitude or pitch, or the fundamental (in Hz or as a note such as `C4`, typed or picked on a piano beside each endpoint), between two values at a set rate and watch, and hear, every view follow. Scrub through it, or keep one scale for the whole sweep so overall changes show.
- **Inspector**: cents, nearest 12-TET interval, nearest just ratio, dissonance and shared partials of the last sound, with its overtones shown on one axis.
- **Fundamental**: type a frequency or pick a note on a piano keyboard.
- **Pinned reference**: pin the current curve and surface, change the timbre or fundamental, and compare. The pinned curve stays as a faint dashed line and the pinned surface as a faint wireframe over the live analysis. While pinned, the live analysis is always divided by the reference's peak (it overrides a sweep's shared scale), so values above 1 are stronger than the reference. Figures use that scale too; they don't draw the overlay.
- **Scale overlay** (curve): 12-TET, n-TET, 5-limit just intonation, or your own saved ratios. 12-TET and just modes have a major-only overlay option. Scale toggles the overlay and keyboard playing together; its arrow opens the scale choices. Ctrl-click the curve to add or remove a degree. The figure editor has independent scale controls, including separate switches for lines and names.
- **Play scales**: playing is active whenever Scale is on, using the selected voice and Pluck/Sustain style with polyphonic notes. In 12-TET and just modes, `A S D F G H J K` are piano white keys and `W E T Y U` are black keys. Major-only filters the overlay, not the playable notes. n-TET/custom modes use successive degrees (`ASDFGHJKL`, then `QWERTYUIOP`). **MIDI** plays the fundamental on the key nearest FUNDAMENTAL Hz (exact frequency kept); up to 7 notes per octave go on that key's major-scale keys (D fundamental, three notes: D, E, F♯; G–C♯ silent), 8–12 notes on consecutive black and white keys, repeating every octave. Octave duplicates such as 2/1 don't count as extra notes. Custom/saved notes entered below 1/1 are placed from the back instead, nearest first on the keys just under the fundamental: with a C fundamental, 15/16 plays on the B below C (repeating as 15/8 on the next B), not as 15/8 on D, and the next lower note on A (A♯ with 8–12 notes); keys between the upper and lower notes stay silent. **Octave repetition** (MIDI keyboard settings, on by default, saved) can be switched off so each pitch gets the next key once (custom/saved scales exactly as entered, built-in scales one octave); it switches off by itself when a scale has a 13th distinct note, after which notes continue into the next octave. Computer A is always the fundamental, even if a custom scale omits 1/1. On the computer keyboard, custom and saved scales play only the entered degrees, exactly and in order, without octave folding or repetition; keys beyond the last degree stay silent (Scala export still folds into a repeating 2/1 octave). Green markers light a sounding note's overlay degree instead of its own pitch when the overlay has that note in any octave, so notes (including octave repeats) played above or below the degree show as one line on it, not a second line at the played octave; the guide from 1/1 up to (not including) 2/1 is used when there is one, else the entered guide nearest that octave. A note the overlay has in no octave lights a marker at its own pitch. `Z`/`X` lower or raise the computer keyboard's pitch by one octave. Sounding notes appear as green lines without value labels that fade smoothly once the note is no longer audible, as the top-right level meter drains (a Pluck's line goes with its decay rather than lasting through its near-silent tail); the scale overlay preserves the graph's vertical range. The top-right **Settings gear** opens a separate resizable window with visual PC/piano remapping, complete note values (cents for TET, ratios for just), saved assignments, MIDI Learn and device connection; a MIDI input detected at startup or while the app is open is offered at the bottom right with **Connect** (**Switch** if another input is connected).
  Per-key Pitch assignments offer octave shifts from −4 to +4 relative to the fundamental; existing assignments outside that range are preserved.
- **Export**: publication figures (PDF, SVG, PNG), sweep animations (GIF, MP4) and 24-bit WAV files. The figure editor has its own sweep settings, so animations can be set up and saved with the sweep bar closed, without changing the app's voices or fundamental.
- **Live analysis**: compiled, multi-threaded Numba kernels recompute everything as you edit.

### Controls

| Action | Input |
|--------|-------|
| Hear a point | Click a plot or a result |
| Glide | Press and drag on the curve or heatmap |
| Pan / zoom | Shift-drag / scroll wheel |
| Rotate the surface | Drag on the Surface view |
| Pick the fundamental on a piano | Click the note button beside FUNDAMENTAL Hz; ←/→ semitone, ↑/↓ octave |
| Take a voice's partials from a recording | Microphone button beside the voice's preset menu opens **Overtone Extraction**; drag the range on the waveform, click peaks to select them, right-click a peak to make it the reference, then **Apply** |
| Compare against a reference | **Pin** above the plot; it becomes **Unpin** while pinned (to replace a reference, unpin and pin again) |
| Sweep a partial or the fundamental over time | **Sweep** beside the **A/B/C** voice selector: choose the partial (or **Fundamental**) and its range, then ▶; drag the timeline (under the plot) to scrub |
| Play a preset or custom scale | Turn **Scale** on; the top-right **Settings gear** opens keyboard maps and MIDI connection in a separate window |
| Set the fundamental from MIDI | Connect a MIDI input in **Settings**, turn **Scale** off, and press a key to set **FUNDAMENTAL Hz** to its standard 12-TET pitch and hear voice A |
| Replay the last sound | Space |
| Undo / redo a change to the shown voice | Ctrl+Z / Ctrl+Y |
| Stop audio | Esc |

---

## The Research

### Why Do Some Note Combinations Sound Good?

In 1965, Dutch researchers **Reinier Plomp** and **Willem Levelt** conducted experiments measuring how pleasant or unpleasant pairs of pure tones (sine waves) sounded when played together. They found that dissonance (roughness) between two pure tones depends on their frequency separation relative to the **critical bandwidth** of the auditory system—a frequency-dependent range determined by the physical structure of the inner ear (the basilar membrane).

> R. Plomp and W.J.M. Levelt, "Tonal Consonance and Critical Bandwidth," *Journal of the Acoustical Society of America*, 38, 548–560 (1965).

In 1993, **William Sethares** extended this work by showing that the consonance of complex tones (real musical sounds with multiple partials) can be predicted by summing the dissonance contributions of every pair of partials. Crucially, he demonstrated that **musical scales are not universal—they emerge from timbre**. The Western 12-tone equal temperament scale is well-suited to harmonic timbres (strings, winds), but instruments with inharmonic spectra (bells, gamelans) are naturally consonant with entirely different scales.

> W.A. Sethares, "Local Consonance and the Relationship Between Timbre and Scale," *Journal of the Acoustical Society of America*, 94(3), 1218–1228 (1993).
>
> W.A. Sethares, *Tuning, Timbre, Spectrum, Scale*, Springer (1998/2005).

---

## The Math

### Step 1: Dissonance Between Two Pure Tones

The Plomp-Levelt model gives the sensory dissonance $d$ between two sine tones at frequencies $f_1$ and $f_2$ with loudnesses $\ell_1$ and $\ell_2$:

$$
d(f_1, f_2, \ell_1, \ell_2) = \ell_{12} \left( e^{-b_1 p} - e^{-b_2 p} \right)
$$

where:

- $\ell_{12} = \min(\ell_1, \ell_2)$ — dissonance is limited by the quieter tone
- $p = s \cdot (f_{\max} - f_{\min})$ — frequency difference scaled to the critical bandwidth
- $s = \dfrac{x}{s_1 \cdot f_{\min} + s_2}$ — critical bandwidth scaling factor

The constants, fit to Plomp and Levelt's experimental data by Sethares:

| Parameter | Value | Meaning |
|-----------|-------|---------|
| $b_1$ | 3.51 | Controls the rise of dissonance |
| $b_2$ | 5.75 | Controls the fall of dissonance |
| $x$ | 0.24 | Peak dissonance at ~24% of critical bandwidth |
| $s_1$ | 0.0207 | Critical bandwidth slope |
| $s_2$ | 18.96 | Critical bandwidth offset |

The function rises quickly from zero (unison) to a peak near 25% of the critical bandwidth, then falls off gradually. Two tones very close together "beat" and sound rough; tones far apart don't interact.

### Step 2: Loudness from Amplitude

Amplitudes are converted to a perceptual loudness scale:

$$
\ell = \frac{2^{(\text{dB}/10)}}{16}, \qquad \text{dB} = 20 \log_{10}(a)
$$

This approximates Stevens' power law for loudness perception.

### Step 3: Dissonance of Complex Tones (Intervals)

A real musical sound is a spectrum of partials: a fundamental frequency $f_0$ multiplied by frequency ratios $r_1, r_2, \ldots, r_n$ with amplitudes $a_1, a_2, \ldots, a_n$.

To find which **intervals** sound consonant, we fix one voice (voice A at pitch ratio 1) and sweep a second voice (voice B at pitch ratio $c$) from 0.9 up to **MAX RATIO** (2.3 by default) in steps of 0.002. The total dissonance at ratio $c$ is the sum over all pairs of partials between and within the two voices:

$$
D(c) = \frac{1}{2} \sum_{i,j} \Big[ d(f_i^A,\, f_j^A) + d(c \cdot f_i^B,\, c \cdot f_j^B) + 2\, d(f_i^A,\, c \cdot f_j^B) \Big]
$$

where $f_i^A = f_0 \cdot r_i$ are the partial frequencies of voice A, and similarly for B.

The first term is the self-dissonance of voice A (constant), the second is the self-dissonance of voice B (varies with $c$ because the Plomp-Levelt model is frequency-dependent), and the third is the cross-dissonance between voices.

The curve is normalised so its peak is 1. During a sweep, **Shared scale** instead divides every frame by the highest peak of the whole sweep, so the curve visibly rises and falls with it. **Local minima** in $D(c)$ correspond to consonant intervals—pitch ratios where partials tend to align rather than clash.

### Step 4: Dissonance of Triads (3D Surface)

For three voices A, B and C at pitch ratios $1$, $r$ and $s$ (each voice may have its own spectrum), the total dissonance sums every pair of partials in the combined chord—within each voice and between each pair of voices:

$$
D(r, s) = \tfrac{1}{2}\big[S_A + S_B(r) + S_C(s)\big] + X_{AB}(r) + X_{AC}(s) + X_{BC}(r, s)
$$

where $S_V = \sum_{i,j} d(f_i^V, f_j^V)$ is the self-dissonance of a voice and $X_{UV} = \sum_{i,j} d(f_i^U, f_j^V)$ the cross-dissonance between two voices, each evaluated at that voice's ratio.

$r$ and $s$ both run from 1 to MAX RATIO in steps of **3D STEP** (0.005 by default; the grid is capped at 1600 × 1600 points), and the surface is normalised so its peak is 1. **Valleys** in this surface are consonant triads—three-note chords with minimal roughness.

### Step 5: Finding Consonant Intervals and Triads

- **Intervals**: a point is a minimum if it is the lowest within ±5 samples, and it is kept only if it sits at least 0.002 (on the normalised scale) below the lower of the two peaks that separate it from lower ground.
- **Triads**: every grid point lower than its eight neighbours seeds a pattern search on the exact model in $(\ln r, \ln s)$, moving along the six directions in which A–B, A–C and B–C partial coincidences form valleys. This places each triad off the grid and merges the ripples a grid leaves along narrow valleys. Minima that leave the grid are dropped, minima within 2 cents of each other are merged, and triads in which two voices share (almost) the same pitch are removed. Results are ranked by dissonance.

---

## What the Results Show

For a **harmonic spectrum** (partials at 1×, 2×, 3×, 4×, 5×, 6× the fundamental), the dissonance curve minima land on the familiar just intonation intervals:

| Ratio | Interval | Cents |
|-------|----------|-------|
| 1:1 | Unison | 0 |
| 6:5 | Minor third | 316 |
| 5:4 | Major third | 386 |
| 4:3 | Perfect fourth | 498 |
| 3:2 | Perfect fifth | 702 |
| 5:3 | Major sixth | 884 |
| 2:1 | Octave | 1200 |

Other spectra produce different intervals. With only odd harmonics (pan flute, clarinet-like), minima appear at ratios such as 1.400 (7:5) and 1.800 (9:5) that a harmonic tone doesn't favour. An ideal glockenspiel bar (partials at 1, 2.758, 5.406, 8.936, …) gives minima at 1.272, 1.396, 1.654 and 1.790—none of them a Western interval, and its curve has no minimum at the octave at all.

This is the core insight of Sethares' work: **scales and timbre are fundamentally linked**.

---

## Spectrum Presets

| Preset | Partial ratios | Amplitudes | Notes |
|--------|---------------|------------|-------|
| Harmonic | 1, 2, 3, 4, 5, 6 | 1/√n | Harmonic tone — produces the Western intervals |
| Pan Flute (Odd Harmonics) | 1, 3, 5, 7, 9, 11 | 1/√n | Odd partials as in Sethares' measured pan flute; clarinets are similar |
| Glockenspiel (Ideal Bar) | 1, 2.758, 5.406, 8.936, 13.35, 18.645 | 1/√n | Free–free Euler–Bernoulli bar |
| Bonang | 1, 1.52, 3.46, 3.92 | 1/√n | Sethares' generic Javanese bonang kettle |
| Saron (Swastigitha) | 1, 2.76, 4.72, 5.92 | 1/√n | Sethares' generic saron for gamelan Swastigitha |
| Saron (Kyai Kaduk Manis) | 1, 2.39, 2.78, 4.75, 5.08, 5.96 | 1/√n | Saron with split partial pairs near 2.7 and 4.8 |

Every preset uses a generic 1/√n roll-off (3 dB per octave, where n is the partial's frequency ratio), not measured amplitudes. For the source spectra, see Sethares' *Tuning, Timbre, Spectrum, Scale*, Fig. 6.8 (pan flute), section 10.3.1 (saron), and section 10.3.3 (bonang). Voices B and C can also mirror another voice ("Same as A") or use any custom spectrum.

---

## Running Dissonance Studio

### Windows app (no Python needed)

Download `DissonanceStudio.zip` from the [Releases](../../releases) page, unzip it anywhere and run `DissonanceStudio.exe`. Keep the `.exe` next to its `_internal` folder. The first launch compiles the analysis engine (a few seconds); later launches reuse it.

Windows may show a SmartScreen warning because the app isn't signed: choose **More info → Run anyway**.

### From source

Requires Python 3.12 (64-bit) and a graphics driver with OpenGL for the 3D view.

```bash
pip install -r requirements.txt
python dissonance_studio.py
```

The first run compiles the Numba kernels and caches them in `dissonance/__pycache__`; later runs start in about a second. Without Numba the app falls back to plain NumPy, which is much slower. `python -m dissonance` also starts the app.

### Code layout

| Module | Contents |
|--------|----------|
| `model.py` | Plomp–Levelt model, Numba kernels, curves, surfaces and their minima |
| `audio.py` | Synthesis, WAV export and the audio engine |
| `music.py` | Interval and note names, just ratios, shared partials |
| `presets.py` | Built-in spectra, spectrum parsing and saved presets |
| `scale.py`, `scale_panel.py` | Scale overlay: scale definitions, ratio parsing, saved scales, Scala (.scl + .kbm) export, the scale popover |
| `scale_player.py`, `midi.py` | Scale playing from computer keys and MIDI, with the Settings window's key maps and assignments; MIDI input |
| `theme.py` | Palettes, stylesheet and drawing helpers |
| `widgets.py` | Shared animated controls and the popover |
| `piano.py` | Piano picker for the fundamental |
| `spectrum.py` | Spectrum editor and voice cards |
| `recording.py`, `recording_panel.py` | Overtone Extraction: audio decoding, spectrum peak picking and its window |
| `plots.py`, `surface.py` | Curve, overtone and heatmap views; the 3D surface |
| `results.py` | Ranked results and the inspector |
| `worker.py` | Background analysis thread |
| `reference.py` | The pinned reference: its snapshot, cropping to the live range, and surface height fit |
| `sweep.py`, `sweep_panel.py` | Sweeps: frame analysis, real-time playback, the sweep bar and its settings |
| `export.py`, `surface_export.py`, `animation.py` | Publication figure export; GIF and MP4 animations |
| `main_window.py`, `app.py` | The main window and application entry point |

### Analysis settings

| Setting | Default | Meaning |
|---------|---------|---------|
| FUNDAMENTAL Hz | 261.63 | Pitch of voice A (middle C) |
| MAX RATIO | 2.3 | Upper end of the curve and of both triad axes |
| 3D STEP | 0.005 | Grid spacing of the triad surface; smaller is finer but slower |

---

## Other Versions

The repository keeps the earlier versions for reference:

| File | Description |
|------|-------------|
| `dissonance/` + `dissonance_studio.py` | **The main version** |
| `dissonance_calculation.py` | Original calculation script with matplotlib plots |
| `dissonance_prototype.py` | First prototype with a basic UI |

---

## References

1. R. Plomp and W.J.M. Levelt, "Tonal Consonance and Critical Bandwidth," *J. Acoust. Soc. Am.*, 38, 548–560 (1965).
2. W.A. Sethares, "Local Consonance and the Relationship Between Timbre and Scale," *J. Acoust. Soc. Am.*, 94(3), 1218–1228 (1993).
3. W.A. Sethares, *Tuning, Timbre, Spectrum, Scale*, 2nd ed., Springer (2005).
4. H. Helmholtz, *On the Sensations of Tone*, Dover (1877/1954).
