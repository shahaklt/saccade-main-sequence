# Saccade Main Sequence

![Demo](assets/demo.gif)

*Illustrative animation rendered with Remotion (simulated data, not real webcam footage). The live demo plots your own eyes.*

Your eyes do not glide. They jump. Each jump is a saccade, and saccades follow a rule:
the longer the jump, the faster it peaks, and that speed levels off once jumps get large.
That rule is the main sequence, and it shows up in every healthy eye.

This is a webcam demo that lets you watch the rule appear from your own eyes. Look around
your screen and the camera measures each jump, then drops a dot on a plot for how far it
went and how fast it moved. After a handful of jumps a curve fits itself over the dots,
the same shape you find in the oculomotor papers.

No headset, no electrodes, no dataset to download. Just a webcam and your eyes.

## Run

    pip install -r requirements.txt
    python src/demo.py

Open localhost:7860, allow webcam access, and start glancing around the screen. Dots fill
in, the curve grows. Hit "Reset plot" to start over.

    pytest tests/

## How it works

- `src/gaze.py` turns each webcam frame into a gaze angle using MediaPipe's face mesh and
  the iris landmarks, plus a blink score.
- `src/saccades.py` watches the angle over time and flags a saccade when the eye speeds
  past a threshold, then records its size and peak speed once it settles.
- `src/mainseq.py` fits the saturating curve relating peak speed to jump size.
- `src/demo.py` is the Gradio app: live webcam, iris dots and a flash on each jump, and a
  plot that redraws as the jumps come in.

## What it measures

- Amplitude: how far the eye jumped, in approximate degrees.
- Peak velocity: the fastest point of the jump, in degrees per second.
- The fitted main-sequence curve, with its asymptotic peak velocity Vmax.

## Caveats

The degree axis is approximate. The demo converts iris offset to an angle with a fixed
gain rather than calibrating to you personally, so the shape of the curve is solid but the
exact numbers on the axes are ballpark. A short per-user calibration would make them exact.
Keep your head reasonably still, which is the usual ask for webcam eye tracking.

## Science

Bahill, Clark & Stark (1975), "The main sequence, a tool for studying human eye movements."
The rising-and-saturating peak-velocity-vs-amplitude relationship is replicated widely.
