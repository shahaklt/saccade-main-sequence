# Velocity-threshold saccade detector. Feed timestamped gaze angles, get completed
# saccade events back as {amplitude_deg, peak_velocity_dps, duration_s}.
#
# Classic velocity-threshold scheme: a saccade starts when angular speed crosses an
# upper threshold and ends when it drops below a lower one (hysteresis). Amplitude is
# the start-to-end angular distance; peak velocity is the max speed during the event.

import math

ENTER_DPS = 40.0      # speed to declare a saccade has started
EXIT_DPS = 20.0       # speed to declare it has ended
MIN_AMP_DEG = 1.0     # smaller moves are drift/noise, not saccades
MAX_DURATION_S = 0.25 # longer "events" are tracking drift, not saccades
MAX_DT_S = 0.1        # gaps bigger than this (dropped frames) break the velocity estimate
BLINK_REJECT = 0.4    # any frame this blinky during an event kills it


class SaccadeDetector:
    def __init__(self):
        self.prev = None          # (t, ax, ay)
        self.in_saccade = False
        self.start = None         # (ax, ay) at saccade onset
        self.peak = 0.0
        self.onset_t = None
        self.blinked = False

    def update(self, t, ax, ay, blink):
        sx, sy = ax, ay

        event = None
        if self.prev is not None:
            pt, px, py = self.prev
            dt = t - pt
            if 1e-4 < dt <= MAX_DT_S:
                vx = (sx - px) / dt
                vy = (sy - py) / dt
                speed = math.hypot(vx, vy)

                if not self.in_saccade:
                    if speed > ENTER_DPS and blink < BLINK_REJECT:
                        self.in_saccade = True
                        self.start = (px, py)
                        self.peak = speed
                        self.onset_t = pt
                        self.blinked = False
                else:
                    self.peak = max(self.peak, speed)
                    if blink >= BLINK_REJECT:
                        self.blinked = True
                    dur = t - self.onset_t
                    if speed < EXIT_DPS or dur > MAX_DURATION_S:
                        event = self._close(sx, sy, t)
        self.prev = (t, sx, sy)
        return event

    def _close(self, ex, ey, t):
        amp = math.hypot(ex - self.start[0], ey - self.start[1])
        dur = t - self.onset_t
        good = (not self.blinked) and amp >= MIN_AMP_DEG and dur <= MAX_DURATION_S
        self.in_saccade = False
        if not good:
            return None
        return {"amplitude_deg": amp, "peak_velocity_dps": self.peak, "duration_s": dur}
