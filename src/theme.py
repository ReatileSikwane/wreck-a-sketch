"""Visual theme for Wreck-A-Sketch: an Etch A Sketch inspired look built from CSS."""

import base64
import io
from urllib.parse import quote

import numpy as np
from PIL import Image

ERASE_TOTAL_S = 3.5  # length of the "shake and erase" transition before the next prompt

EMPTY_TRACK = '<div class="wreck-track"></div>'

# Faint doodle wallpaper for the page background (drawn as SVG, tiled by CSS)
_DOODLE_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='320' height='320' viewBox='0 0 320 320' "
    "fill='none' stroke='#a07f4f' stroke-opacity='0.22' stroke-width='3' "
    "stroke-linecap='round' stroke-linejoin='round'>"
    "<polygon points='60,40 64.7,53.5 79,53.8 67.6,62.5 71.8,76.2 60,68 48.2,76.2 52.4,62.5 41,53.8 55.3,53.5'/>"
    "<circle cx='230' cy='70' r='10'/>"
    "<path d='M245 70L254 70M240.6 80.6L247 87M230 85L230 94M219.4 80.6L213 87M215 70L206 70"
    "M219.4 59.4L213 53M230 55L230 46M240.6 59.4L247 53'/>"
    "<path d='M32 214L60 190L88 214'/><rect x='38' y='214' width='44' height='32'/>"
    "<rect x='54' y='228' width='12' height='18'/>"
    "<path d='M200 250C190 250 188 234 202 232C202 216 226 212 232 226C246 220 262 232 254 246"
    "C262 250 258 252 250 252Z'/>"
    "<path d='M150 150a4 4 0 1 1 8 0a8 8 0 1 1 -16 0a12 12 0 1 1 24 0a16 16 0 1 1 -32 0'/>"
    "<path d='M262 168L276 142L286 158L294 146L310 168'/>"
    "<path d='M120 262a22 22 0 1 0 22 30a17 17 0 1 1 -22 -30Z'/>"
    "<path d='M20 150h12M26 144v12M300 24h12M306 18v12M168 40h10M173 35v10'/>"
    "<circle cx='110' cy='110' r='2'/><circle cx='290' cy='110' r='2'/><circle cx='20' cy='290' r='2'/>"
    "</svg>"
)


def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml," + quote(svg, safe="")


def _grain_uri(seed: int, gray: int, power: float, max_alpha: int, size: int = 96) -> str:
    """A small tile of random specks, like the aluminium powder behind a real toy's glass."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((size, size, 4), dtype="uint8")
    arr[..., :3] = gray
    arr[..., 3] = (rng.random((size, size)) ** power * max_alpha).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_DOODLES = _svg_uri(_DOODLE_SVG)
_GRAIN_DARK = _grain_uri(seed=7, gray=30, power=2.2, max_alpha=110)
_GRAIN_LIGHT = _grain_uri(seed=11, gray=255, power=2.8, max_alpha=160)

_BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bungee&display=swap');
header[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.stApp {
  background:
    radial-gradient(ellipse at 50% 30%, rgba(255, 251, 238, 0.9) 0%, rgba(255, 251, 238, 0) 62%),
    url("__DOODLES__"),
    linear-gradient(180deg, #efe4c8 0%, #dccba3 100%);
}
.block-container, [data-testid="stMainBlockContainer"] { max-width: 960px; padding: 1.2rem 1rem 3rem 1rem; }

.st-key-frame {
  position: relative;
  background: linear-gradient(180deg, #dc3a31 0%, #b3251e 100%);
  border-radius: 24px;
  padding: 20px 34px 118px 34px;
  gap: 0.6rem;
  box-shadow: 0 10px 0 #84190f, 0 26px 40px rgba(60, 20, 10, 0.35), inset 0 2px 0 rgba(255, 255, 255, 0.3);
}
.st-key-frame::before, .st-key-frame::after {
  content: "";
  position: absolute;
  bottom: 24px;
  width: 80px;
  height: 80px;
  border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, #ffffff 0%, #ececec 50%, #b9b9b9 100%);
  box-shadow: 0 6px 0 #8a8a8a, 0 14px 16px rgba(0, 0, 0, 0.35);
}
.st-key-frame::before { left: 44px; }
.st-key-frame::after { right: 44px; }

.st-key-screen {
  position: relative;
  gap: 1.6rem;
  background: linear-gradient(145deg, #d9d9d2 0%, #c2c2ba 100%);
  border-radius: 10px;
  min-height: __H__px;
  align-items: center;
  justify-content: center;
  padding: 0;
  margin: 12px 0 14px 0;
  overflow: hidden;
  box-shadow: inset 0 8px 18px rgba(0, 0, 0, 0.45), 0 0 0 9px #9e1f18, 0 0 0 11px rgba(0, 0, 0, 0.3);
}

.st-key-screen > div { width: 100%; display: flex; justify-content: center; }
.st-key-screen::after {
  content: "";
  position: absolute;
  inset: 0;
  z-index: 50;
  pointer-events: none;
  border-radius: inherit;
  background:
    linear-gradient(115deg, rgba(255, 255, 255, 0.26) 0%, rgba(255, 255, 255, 0) 32%, rgba(255, 255, 255, 0) 68%, rgba(255, 255, 255, 0.12) 100%),
    url("__GRAIN_LIGHT__"),
    url("__GRAIN_DARK__");
}

.wreck-title {
  font-family: 'Bungee', Impact, 'Arial Black', sans-serif;
  font-size: clamp(2rem, 5.5vw, 3.6rem);
  line-height: 1.05;
  text-align: center;
  color: #fff1c9;
  text-shadow: 0 3px 0 #7a160f;
  letter-spacing: 0.03em;
}
.wreck-score {
  text-align: center;
  color: #ffd9d4;
  font-size: 0.85rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.wreck-prompt {
  font-family: 'Bungee', Impact, 'Arial Black', sans-serif;
  text-align: center;
  color: #fff1c9;
  font-size: 1.5rem;
  text-transform: uppercase;
  min-height: 2.2rem;
}
.wreck-time { text-align: right; color: #ffd9d4; font-size: 0.8rem; margin-top: -0.3rem; }
.wreck-track {
  width: 100%;
  height: 12px;
  background: rgba(0, 0, 0, 0.28);
  border-radius: 6px;
  overflow: hidden;
  box-shadow: inset 0 2px 3px rgba(0, 0, 0, 0.4);
}
.wreck-fill { height: 100%; background: #ffe08a; border-radius: 6px; }
.wreck-intro { margin: 0 auto; text-align: center; color: #3a3a36; font-size: 1.15rem; line-height: 1.5; max-width: 560px; }
.wreck-see { color: #fff1c9; font-size: 1.05rem; min-height: 2.4rem; display: flex; align-items: center; }
.wreck-shot { width: __W__px; height: __H__px; }
.wreck-shot img { width: 100%; height: 100%; display: block; }

.st-key-start button, .st-key-shake button {
  font-family: 'Bungee', Impact, 'Arial Black', sans-serif !important;
  border: none !important;
  border-radius: 999px !important;
  letter-spacing: 0.06em;
  box-shadow: 0 5px 0 rgba(0, 0, 0, 0.35) !important;
}
.st-key-start button { background: #c8312b !important; color: #fff1c9 !important; font-size: 1.6rem !important; padding: 0.6rem 3.2rem !important; }
.st-key-shake button { background: #fff1c9 !important; color: #7a160f !important; font-size: 0.8rem !important; }
.st-key-start button *, .st-key-shake button * { color: inherit !important; font: inherit !important; }
.st-key-start button:hover, .st-key-shake button:hover { filter: brightness(1.08); }

[data-testid="stExpander"] { background: rgba(255, 255, 255, 0.5); border-radius: 12px; margin-top: 1.2rem; }
"""

_SHAKE_KEYFRAMES = """
@keyframes wreck-shake {
  0%, 100% { transform: translate(0, 0) rotate(0deg); }
  10% { transform: translate(-10px, 4px) rotate(-1.4deg); }
  20% { transform: translate(9px, -5px) rotate(1.2deg); }
  30% { transform: translate(-8px, 6px) rotate(-1deg); }
  40% { transform: translate(10px, -3px) rotate(1.4deg); }
  50% { transform: translate(-9px, 4px) rotate(-1.1deg); }
  60% { transform: translate(8px, -5px) rotate(1deg); }
  70% { transform: translate(-6px, 3px) rotate(-0.8deg); }
  80% { transform: translate(5px, -2px) rotate(0.6deg); }
  90% { transform: translate(-3px, 1px) rotate(-0.3deg); }
}
"""


def _wrap(css: str) -> str:
    """Put CSS on one line inside a style tag so Streamlit's markdown renderer leaves it alone."""
    one_line = " ".join(line.strip() for line in css.splitlines() if line.strip())
    return "<style>" + one_line + "</style>"


def base_css(canvas_w: int, canvas_h: int) -> str:
    css = (
        _BASE_CSS.replace("__W__", str(canvas_w))
        .replace("__H__", str(canvas_h))
        .replace("__DOODLES__", _DOODLES)
        .replace("__GRAIN_LIGHT__", _GRAIN_LIGHT)
        .replace("__GRAIN_DARK__", _GRAIN_DARK)
    )
    return _wrap(css)


def shake_once_css() -> str:
    """A quick shake of the whole frame, used by the 'Shake to clear' button."""
    return _wrap(_SHAKE_KEYFRAMES + ".st-key-frame { animation: wreck-shake 0.6s linear 1 both; }")


def erase_css() -> str:
    """Hold the finished drawing, shake the frame, then dissolve the drawing like a cleared toy."""
    return _wrap(
        _SHAKE_KEYFRAMES
        + """
        @keyframes wreck-erase {
          from { opacity: 1; filter: blur(0px); }
          to { opacity: 0; filter: blur(8px); }
        }
        .st-key-frame { animation: wreck-shake 0.8s linear 2s 1 both; }
        .wreck-drawing { animation: wreck-erase 1s ease-in 2.4s 1 forwards; }
        """
    )


def timer_bar_html(round_id: int, offset_s: float, seconds: int) -> str:
    """Countdown bar animated by the browser. The HTML must not change during a round."""
    name = "wreck-shrink-" + str(round_id)  # a new name makes every round restart the animation
    return (
        "<style>"
        "@keyframes " + name + " {from {width: 100%;} to {width: 0%;}}"
        ".wreck-fill {animation: " + name + " " + str(seconds) + "s linear forwards;"
        " animation-delay: -" + f"{offset_s:.2f}" + "s;}"
        "</style>"
        '<div class="wreck-track"><div class="wreck-fill"></div></div>'
    )