import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from saccades import SaccadeDetector, ENTER_DPS


def feed(det, samples):
    events = []
    for t, ax, ay, bl in samples:
        e = det.update(t, ax, ay, bl)
        if e:
            events.append(e)
    return events


def make_saccade(amp_deg, dur_s, dt=0.01, start_t=0.0, blink=0.0):
    # smooth ramp from 0 to amp over dur, then hold — one clean horizontal jump
    n = int(dur_s / dt)
    hold = int(0.15 / dt)
    samples = []
    for i in range(n + 1):
        ax = amp_deg * i / n
        samples.append((start_t + i * dt, ax, 0.0, blink))
    for j in range(1, hold + 1):
        samples.append((start_t + (n + j) * dt, amp_deg, 0.0, blink))
    return samples


def test_detects_one_saccade():
    det = SaccadeDetector()
    ev = feed(det, make_saccade(15.0, 0.05))
    assert len(ev) == 1


def test_amplitude_recovered():
    det = SaccadeDetector()
    ev = feed(det, make_saccade(20.0, 0.05))
    assert abs(ev[0]["amplitude_deg"] - 20.0) < 3.0


def test_peak_velocity_positive_and_above_enter():
    det = SaccadeDetector()
    ev = feed(det, make_saccade(15.0, 0.05))
    assert ev[0]["peak_velocity_dps"] >= ENTER_DPS


def test_bigger_jump_faster_peak():
    a = feed(SaccadeDetector(), make_saccade(8.0, 0.05))
    b = feed(SaccadeDetector(), make_saccade(25.0, 0.05))
    assert b[0]["peak_velocity_dps"] > a[0]["peak_velocity_dps"]


def test_tiny_drift_ignored():
    det = SaccadeDetector()
    # slow 0.5 deg wander over 1s — below amplitude and speed thresholds
    samples = [(i * 0.01, 0.5 * i / 100.0, 0.0, 0.0) for i in range(100)]
    assert feed(det, samples) == []


def test_blink_during_saccade_rejected():
    det = SaccadeDetector()
    ev = feed(det, make_saccade(20.0, 0.05, blink=0.9))
    assert ev == []


def test_no_saccade_when_still():
    det = SaccadeDetector()
    samples = [(i * 0.01, 0.0, 0.0, 0.0) for i in range(50)]
    assert feed(det, samples) == []


def test_two_separate_saccades():
    det = SaccadeDetector()
    s1 = make_saccade(15.0, 0.05, start_t=0.0)
    s2 = make_saccade(15.0, 0.05, start_t=1.0)
    assert len(feed(det, s1 + s2)) == 2


def test_duration_within_bounds():
    det = SaccadeDetector()
    ev = feed(det, make_saccade(15.0, 0.05))
    assert 0.0 < ev[0]["duration_s"] <= 0.25
