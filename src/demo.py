# Live web demo. Webcam in -> your eye jumps (saccades) get measured and dropped onto the
# main-sequence plot as dots, with the fitted curve redrawn as more dots come in.
#
# How this works (3 lines):
# Your eyes move in fast jumps called saccades. We watch them through the webcam and, for
# each jump, measure how far it went and how fast it peaked. Plotting fast-vs-far for every
# jump traces the "main sequence", a curve every healthy eye follows.

import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gradio as gr

from gaze import GazeTracker
from saccades import SaccadeDetector
from mainseq import fit

_tracker = None


def tracker():
    global _tracker
    if _tracker is None:
        _tracker = GazeTracker()
    return _tracker


def new_state():
    return {
        "det": SaccadeDetector(),
        "amps": [],
        "vpeaks": [],
        "flash": 0,
        "dirty": True,
        "fig": None,
    }


def draw_plot(state):
    fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
    amps, vpeaks = state["amps"], state["vpeaks"]
    if amps:
        ax.scatter(amps, vpeaks, s=28, c="#2a9d8f", edgecolors="white",
                   linewidths=0.5, zorder=3, label="your saccades")
    f = fit(amps, vpeaks)
    if f:
        ax.plot(f["xs"], f["ys"], c="#e76f51", lw=2.5, zorder=2,
                label=f"main sequence  (Vmax≈{f['vmax']:.0f}°/s)")
    ax.set_xlabel("saccade amplitude  (degrees)")
    ax.set_ylabel("peak velocity  (degrees / second)")
    ax.set_title(f"Saccade main sequence — {len(amps)} jumps")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    if amps:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def annotate(frame, res, state):
    if res is not None:
        for pt in res["iris"].values():
            cv2.circle(frame, pt, 4, (42, 157, 143), -1)
    if state["flash"] > 0:
        cv2.putText(frame, "SACCADE!", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (81, 111, 231), 3)
        state["flash"] -= 1
    cv2.putText(frame, f"jumps: {len(state['amps'])}", (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def on_frame(frame_rgb, state):
    if state is None:
        state = new_state()
    if frame_rgb is None:
        return frame_rgb, state["fig"] or draw_plot(state), state

    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    res = tracker().process(bgr)
    if res is not None:
        ax, ay = res["angle"]
        event = state["det"].update(time.time(), ax, ay, res["blink"])
        if event:
            state["amps"].append(event["amplitude_deg"])
            state["vpeaks"].append(event["peak_velocity_dps"])
            state["flash"] = 6
            state["dirty"] = True

    out = annotate(bgr, res, state)
    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

    if state["dirty"] or state["fig"] is None:
        if state["fig"] is not None:
            plt.close(state["fig"])
        state["fig"] = draw_plot(state)
        state["dirty"] = False
    return out_rgb, state["fig"], state


def reset():
    s = new_state()
    return s, draw_plot(s)


with gr.Blocks(title="Saccade Main Sequence") as demo:
    gr.Markdown(
        "# Saccade Main Sequence\n"
        "Look around your screen — read these words, glance at the corners, jump between "
        "points. Each **eye jump** lands a dot on the plot. As dots pile up, the **main "
        "sequence** curve (fast jumps go far, slow jumps stay near) draws itself.")
    state = gr.State(new_state)
    with gr.Row():
        cam = gr.Image(sources=["webcam"], streaming=True, label="webcam")
        tracked = gr.Image(label="tracking (iris dots + jump flash)")
        plot = gr.Plot(label="main sequence")
    reset_btn = gr.Button("Reset plot")
    cam.stream(on_frame, [cam, state], [tracked, plot, state],
               stream_every=0.05, concurrency_limit=1)
    reset_btn.click(reset, outputs=[state, plot])


if __name__ == "__main__":
    demo.launch()
