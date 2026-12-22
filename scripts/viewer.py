"""Local-only inspector. Start with python -m streamlit run scripts/viewer.py."""

import pickle
import time
from pathlib import Path

import numpy as np
import streamlit as st
import yaml

from artic_gap.metrics.geometry import ttc
from artic_gap.scenarios.contracts import Scenario
from artic_gap.vehicles.artic import FR, bodies, box, follow, unit

st.set_page_config(page_title="artic-gap | Replay", layout="wide")
st.title("Articulated vehicle replay")
st.caption("Five-second interaction windows · Local recordings · 25 Hz")


@st.cache_resource
def tracks(site):
    with Path(f"data/{site}.pkl").open("rb") as f:
        return pickle.load(f)


@st.cache_data
def cases():
    out = []
    for file in sorted(Path("data/scenarios").glob("*/*.yaml")):
        s = Scenario.model_validate(yaml.safe_load(file.read_text()))
        tr = tracks(s.site)
        ids = [i for i, c, *_ in s.actors if c in ("truck", "truck_bus", "bus")]
        if not ids:
            continue
        i = max(ids, key=lambda i: tr[i]["L"])
        if tr[i]["L"] >= 14 and tr[i]["kind"] != "bus":
            out.append((file.parent.name, s.site, *s.frames, i))
    return sorted(set(out))


def frame(site, number, i, mode):
    tr = tracks(site)
    g = tr[i]
    k = number - round(g["t"][0] * 25)
    if not 0 <= k < len(g["t"]):
        return None
    p = g["p"][k]
    h = g["h"][k]
    v = unit(h) * g["v"][k]
    rear = g["p"] + (8.25 - FR) * unit(g["h"])
    b = follow(rear, g["h"])[k]
    tractor, trailer = bodies(rear[k], h, b)
    rigid = box(p, h, 16.5, 2.5)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 460"><rect width="900" height="460" rx="14" fill="#0d202f"/>'
    ]

    def xy(a):
        x, y = (a - p) * 8
        return f"{450 + x:.1f},{230 - y:.1f}"

    def polygon(poly, fill, stroke, dash="none"):
        points = " ".join(xy(q) for q in poly.exterior.coords)
        svg.append(
            f'<polygon points="{points}" fill="{fill}" stroke="{stroke}" stroke-width="2" stroke-dasharray="{dash}"/>'
        )

    for dx in range(-50, 51, 5):
        svg.append(f'<path d="M{450 + dx * 8} 0v460 M0 {230 + dx * 8}h900" stroke="#263e4f"/>')
    a = r = np.inf
    d = np.inf
    for j, q in tr.items():
        m = number - round(q["t"][0] * 25)
        if not 0 <= m < len(q["t"]) or np.linalg.norm(q["p"][m] - p) > 55:
            continue
        points = " ".join(xy(t) for t in q["p"][max(0, m - 100) : m + 1 : 3])
        svg.append(
            f'<polyline points="{points}" stroke="#6a8493" opacity=".68" stroke-width="2" fill="none"/>'
        )
        if j == i:
            continue
        car = box(q["p"][m], q["h"][m], q["L"], q["W"])
        w = unit(q["h"][m]) * q["v"][m]
        ar = min(ttc(body, v, car, w) for body in [tractor, trailer])
        rr = ttc(rigid, v, car, w)
        a = min(a, ar)
        r = min(r, rr)
        d = min(
            d,
            *[body.distance(car) for body in ([rigid] if mode == "Rigid" else [tractor, trailer])],
        )
        polygon(car, "#f97356" if min(ar, rr) <= 1.5 else "#7898ad", "#adc8d7")
    if mode != "Rigid":
        polygon(trailer, "#1e776f", "#6ae3c8")
        polygon(tractor, "#dde9ec", "#ffffff")
    if mode != "Articulated":
        polygon(rigid, "none", "#ffc56a", "6 4")
    svg.append(
        '<text x="28" y="430" fill="#a5c4d1" font-family="sans-serif" font-size="14">5 m grid   /   north up   /   relative to vehicle centre</text></svg>'
    )
    return "".join(svg), a, r, d


options = cases()
if not options:
    st.info("No local interaction windows found. Run make fetch and make prepare first.")
    st.stop()
left, right = st.columns([1, 3])
with left:
    indexed = {f"{n + 1:02} · {x[1]} · {x[0]} · frame {x[2]}": x for n, x in enumerate(options)}
    case = indexed[st.selectbox("Scenario", list(indexed))]
    mode = st.radio("Footprint", ["Both", "Articulated", "Rigid"])
    _, site, start, end, i = case
    last = min(end, round(tracks(site)[i]["t"][-1] * 25))
    offset = st.slider("Frame offset", 0, max(1, last - start), 0)
    play = st.button("Play from here", type="primary")
    st.caption(
        "Teal marks the modelled trailer, white the tractor and amber the rigid outline. Coral highlights traffic within the TTC screen under either model."
    )
    st.caption(
        "The measured box is replaced by the design vehicle. Its true articulated pose is unknown. Keep replay output private."
    )
view = right.empty()
for n in range(start + offset, last + 1 if play else start + offset + 1):
    f = frame(site, n, i, mode)
    if f is None:
        break
    svg, a, r, d = f
    with view.container():
        st.image(svg, width="stretch")

        def show(t):
            return f"{t:.2f} s" if np.isfinite(t) else ">5 s"

        cols = st.columns(4)
        cols[0].metric("Elapsed", f"{(n - start) / 25:.2f} s")
        cols[1].metric("Articulated TTC", show(a))
        cols[2].metric("Rigid TTC", show(r))
        cols[3].metric("Separation", f"{d:.2f} m" if np.isfinite(d) else "—")
    if play:
        time.sleep(0.04)
