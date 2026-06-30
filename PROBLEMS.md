# Problems

P1 — Iris glitches cause phantom saccades. DONE.
  Single-frame MediaPipe iris jumps spike the velocity. A median-of-3 prefilter was tried
  first but it flattened the velocity of real saccades (a saccade is itself a steep ramp),
  closing them one frame in. Dropped it. A glitch spikes out and back, so its start-to-end
  amplitude is ~0 and the MIN_AMP_DEG filter rejects it without distorting real jumps.

P2 — Blinks look like huge fast saccades. DONE.
  Eyelid closing drags the iris landmark fast. Any frame with blink score >= 0.4 during
  an event kills that event (saccades.py BLINK_REJECT).

P3 — Plot redraw every frame lagged the stream. DONE.
  demo.py only rebuilds the matplotlib figure when a new saccade lands (state["dirty"]),
  reusing the cached figure otherwise.
