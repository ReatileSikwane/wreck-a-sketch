import base64
import hashlib
import io
import json
import math
import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from src import theme
from src.model import SketchCNN
from src.preprocess import preprocess

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
CANVAS_W = 840
CANVAS_H = 440
STROKE_WIDTH = 18             # tunable: sets how thick strokes look after downscaling
ROUND_SECONDS = 20
WIN_THRESHOLD = 0.50          # top guess must be the prompt with at least this confidence
CONFIDENCE_THRESHOLD = 0.40   # below this we show a "can't tell yet" hint

st.set_page_config(page_title="Wreck-A-Sketch", page_icon="✏️", layout="wide")


@st.cache_resource
def load_model():
    torch.set_num_threads(1)  # predictable speed on a small cloud machine
    labels = json.loads((ARTIFACTS_DIR / "labels.json").read_text())
    model = SketchCNN(num_classes=len(labels))
    state = torch.load(ARTIFACTS_DIR / "wreck_a_sketch.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()  # switches off dropout and fixes batch norm, essential for stable predictions
    return model, labels


def predict(model, labels, image_data):
    start = time.perf_counter()
    result = preprocess(image_data)
    if result is None:
        return None
    arr28, tensor = result
    pre_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    infer_ms = (time.perf_counter() - start) * 1000

    top = torch.topk(probs, 3)
    return {
        "top3": list(zip([labels[i] for i in top.indices.tolist()], top.values.tolist())),
        "probs": probs.tolist(),
        "arr28": arr28,
        "tensor": tensor,
        "pre_ms": pre_ms,
        "infer_ms": infer_ms,
        "canvas_info": f"shape {image_data.shape}, dtype {image_data.dtype}",
    }


def upscale(arr28, scale=8):
    # nearest-neighbor keeps the pixels crisp so you can see the real 28x28 grid
    return Image.fromarray(arr28).resize((28 * scale, 28 * scale), Image.Resampling.NEAREST)


def with_article(name):
    return ("an " if name[0] in "aeiou" else "a ") + name


def png_data_uri(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba.astype("uint8")).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def init_state():
    defaults = {
        "phase": "idle",   # idle, playing, over
        "target": None,
        "round_id": 0,
        "clear_n": 0,
        "start_time": 0.0,
        "over_time": 0.0,
        "history": [],
        "last_hash": None,
        "last_pred": None,
        "last_canvas": None,
        "shake_once": False,
        "result": None,    # "win" or "lose"
        "points": 0,
        "score": 0,
        "wins": 0,
        "rounds": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def start_round(labels):
    choices = [name for name in labels if name != st.session_state.target]
    st.session_state.target = random.choice(choices)
    st.session_state.round_id += 1
    st.session_state.clear_n = 0
    st.session_state.start_time = time.time()
    st.session_state.history = []
    st.session_state.last_hash = None
    st.session_state.last_pred = None
    st.session_state.last_canvas = None
    st.session_state.result = None
    st.session_state.points = 0
    st.session_state.phase = "playing"


def end_round(result):
    remaining = max(0.0, ROUND_SECONDS - (time.time() - st.session_state.start_time))
    st.session_state.phase = "over"
    st.session_state.over_time = time.time()
    st.session_state.result = result
    st.session_state.rounds += 1
    if result == "win":
        points = 100 + int(remaining * 10)
        st.session_state.points = points
        st.session_state.score += points
        st.session_state.wins += 1


@st.fragment(run_every=1)
def countdown():
    """Authoritative server-side clock: shows whole seconds and ends the round at zero."""
    if st.session_state.phase != "playing":
        return
    remaining = ROUND_SECONDS - (time.time() - st.session_state.start_time)
    if remaining <= 0:
        end_round("lose")
        st.rerun()
    st.markdown(f'<div class="wreck-time">{math.ceil(remaining)}s left</div>', unsafe_allow_html=True)


@st.fragment(run_every=1)
def advance_when_ready():
    """After the erase animation has played, start the next round."""
    if st.session_state.phase != "over":
        return
    if time.time() - st.session_state.over_time >= theme.ERASE_TOTAL_S:
        start_round(labels)
        st.rerun()


def smooth_bar():
    """The bar's HTML must stay identical for the whole round, so the offset is saved once."""
    ss = st.session_state
    if ss.get("bar_round") != ss.round_id:
        ss.bar_round = ss.round_id
        ss.bar_offset = min(ROUND_SECONDS, max(0.0, time.time() - ss.start_time))
    st.markdown(theme.timer_bar_html(ss.round_id, ss.bar_offset, ROUND_SECONDS), unsafe_allow_html=True)


def header(prompt_text):
    ss = st.session_state
    st.markdown('<div class="wreck-title">Wreck-A-Sketch</div>', unsafe_allow_html=True)
    if ss.rounds:
        st.markdown(
            f'<div class="wreck-score">Score {ss.score} · Won {ss.wins} of {ss.rounds}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(f'<div class="wreck-prompt">{prompt_text}</div>', unsafe_allow_html=True)


def under_the_hood(pred):
    with st.expander("Under the Hood (for the curious)", expanded=False):
        if pred is None:
            st.write("Draw something first and the model's view will appear here.")
            return
        left, right = st.columns(2)
        with left:
            st.image(upscale(pred["arr28"]), caption="What the model sees (28x28)")
            m1, m2 = st.columns(2)
            m1.metric("Preprocessing", f"{pred['pre_ms']:.1f} ms")
            m2.metric("Model forward pass", f"{pred['infer_ms']:.1f} ms")
            t = pred["tensor"]
            st.code(
                f"canvas image: {pred['canvas_info']}\n"
                f"tensor: shape {tuple(t.shape)}, dtype {t.dtype}, "
                f"min {t.min().item():.2f}, max {t.max().item():.2f}"
            )
        with right:
            st.write("Top 3 guesses")
            for name, p in pred["top3"]:
                st.progress(float(p), text=f"{name}: {p:.0%}")
            if st.session_state.history:
                st.caption("Confidence after each stroke")
                st.line_chart(pd.DataFrame(st.session_state.history).set_index("stroke"))


model, labels = load_model()
init_state()
ss = st.session_state

st.markdown(theme.base_css(CANVAS_W, CANVAS_H), unsafe_allow_html=True)

if ss.phase == "idle":
    with st.container(key="frame"):
        header("Can the AI guess your doodle?")
        with st.container(key="screen"):
            st.markdown(
                f'<div class="wreck-intro">You get {ROUND_SECONDS} seconds to draw each prompt. '
                "The AI guesses after every stroke, so keep it simple and draw big.</div>",
                unsafe_allow_html=True,
            )
            if st.button("Start", key="start"):
                start_round(labels)
                st.rerun()

elif ss.phase == "playing":
    if time.time() - ss.start_time >= ROUND_SECONDS:  # safety net if a timer tick was missed
        end_round("lose")
        st.rerun()
    if ss.shake_once:
        ss.shake_once = False
        st.markdown(theme.shake_once_css(), unsafe_allow_html=True)

    with st.container(key="frame"):
        header(f"Draw: {ss.target}")
        smooth_bar()
        countdown()

        with st.container(key="screen"):
            canvas = st_canvas(
                fill_color="rgba(0, 0, 0, 0)",
                stroke_width=STROKE_WIDTH,
                stroke_color="#1f1f1f",
                background_color="",  # transparent, so the grey screen shows through
                height=CANVAS_H,
                width=CANVAS_W,
                drawing_mode="freedraw",
                update_streamlit=True,
                return_image_data=True,
                key=f"canvas_{ss.round_id}_{ss.clear_n}",
            )

        image_data = canvas.image_data
        pred = predict(model, labels, image_data) if image_data is not None else None

        if pred is not None:
            ss.last_pred = pred
            digest = hashlib.md5(image_data.tobytes()).hexdigest()
            if digest != ss.last_hash:  # the image changed, so a new stroke was finished
                ss.last_hash = digest
                ss.last_canvas = image_data
                ss.history.append({
                    "stroke": len(ss.history) + 1,
                    "target": pred["probs"][labels.index(ss.target)],
                    "top guess": pred["top3"][0][1],
                })
                top_name, top_p = pred["top3"][0]
                if top_name == ss.target and top_p >= WIN_THRESHOLD:
                    end_round("win")
                    st.rerun()

        see_col, shake_col = st.columns([4, 1])
        with see_col:
            if pred is None:
                see_text = "Waiting for your first stroke..."
            elif pred["top3"][0][1] < CONFIDENCE_THRESHOLD:
                see_text = "Hmm, I can't tell yet..."
            else:
                a, b, c = (name for name, _ in pred["top3"])
                see_text = f"I see {a}, or {b}, or {c}..."
            st.markdown(f'<div class="wreck-see">{see_text}</div>', unsafe_allow_html=True)
        with shake_col:
            if st.button("Shake to clear", key="shake"):
                ss.clear_n += 1
                ss.history = []
                ss.last_hash = None
                ss.last_pred = None
                ss.last_canvas = None
                ss.shake_once = True
                st.rerun()

    under_the_hood(pred)

else:  # the round is over: show the drawing, shake the frame, erase it, then move on
    if ss.result == "win":
        message = f"That's {with_article(ss.target)}!"
    else:
        message = f"Time's up! It was {with_article(ss.target)}."
    st.markdown(theme.erase_css(), unsafe_allow_html=True)

    with st.container(key="frame"):
        header(message)
        st.markdown(theme.EMPTY_TRACK, unsafe_allow_html=True)
        with st.container(key="screen"):
            if ss.last_canvas is not None:
                src = png_data_uri(ss.last_canvas)
                st.markdown(
                    f'<div class="wreck-shot"><img class="wreck-drawing" src="{src}"></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown('<div class="wreck-shot"></div>', unsafe_allow_html=True)

    under_the_hood(ss.last_pred)
    advance_when_ready()