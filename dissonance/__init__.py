"""
Dissonance Studio — a fluid, live front-end for the Plomp-Levelt / Sethares
sensory-dissonance model, built with PySide6 + pyqtgraph + OpenGL and Numba.

* dissonance curve, 3D dissonance surface and triad map, with the most consonant
  intervals and triads ranked and playable
* live analysis while you type or drag partials (compiled, multi-threaded kernels)
* a click-free audio engine with crossfades, press-and-drag glides and volume
* polyphonic scale playing from computer keys or a MIDI keyboard
* a draggable spectrum editor, hover readouts, linked highlights, a detail panel
* publication figure export (PDF, SVG, PNG), sweep animations (GIF, MP4) and WAV export
* animated controls, view and theme transitions, toasts and a themed title bar

Requirements: numpy, sounddevice, PySide6, pyqtgraph, PyOpenGL, numba, qtawesome,
              Pillow (GIF export), mido (MIDI input)
Run:          python dissonance_studio.py   (or python -m dissonance)
"""
