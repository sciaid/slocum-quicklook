"""Slocum Quick Look: check a test dive's engineering and science data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import glider_data as gd
import plots

HERE = Path(__file__).parent
SETTINGS = HERE / "settings.json"

st.set_page_config(page_title="Slocum Quick Look", layout="wide")


def load_settings():
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {}


@st.cache_resource(show_spinner="Reading files…", max_entries=4)
def load(files, cache_dir, cache_stamp):
    """files: tuple of (dive name, ((type, path, modified, size), ...))."""
    dives = [gd.Dive(name, {ext: Path(p) for ext, p, *_ in parts}) for name, parts in files]
    return gd.GliderData(dives, cache_dir)


def fingerprint(dive):
    return dive.name, tuple((ext, str(p), p.stat().st_mtime, p.stat().st_size)
                            for ext, p in sorted(dive.files.items()))


def to_csv(data, names):
    """Long format, because sensors are sampled at different times."""
    parts = [pd.DataFrame({"time_utc": plots.to_dates(data.series[n][0]), "sensor": n,
                           "value": data.series[n][1]}) for n in names if n in data.series]
    return pd.concat(parts).sort_values("time_utc", kind="stable").to_csv(index=False).encode()


def show(fig, name):
    st.plotly_chart(fig, theme=None, key=name, config={
        "displaylogo": False, "toImageButtonOptions": {"filename": name, "scale": 2}})


settings = load_settings()
with st.sidebar:
    st.title("Slocum Quick Look")
    root = st.text_input("Data folder", settings.get("data", "")).strip().strip('"')
    cache = st.text_input("Cache folder", settings.get("cache", str(HERE / "cache"))).strip().strip('"')
    if st.button("Update cache files from GitHub"):
        try:
            st.success(f"Downloaded {gd.download_cache(cache)} cache files.")
        except Exception as error:
            st.error(f"The download failed, so your existing cache files are still in use. ({error})")

if not root:
    st.info("Enter the folder that holds your glider files in the sidebar.")
    st.stop()
if not Path(root).is_dir():
    st.error(f"I can't find the folder {root}.")
    st.stop()
if not Path(cache).is_dir():
    st.error(f"I can't find the cache folder {cache}. Update the cache files to create it.")
    st.stop()
if {"data": root, "cache": cache} != settings:
    try:
        SETTINGS.write_text(json.dumps({"data": root, "cache": cache}))
    except OSError:
        pass  # a read-only install still works; it just won't remember the folders

with st.sidebar:
    folder = Path(root)
    dives = gd.find_dives(folder)
    subfolders = sorted(p.name for p in folder.iterdir() if p.is_dir())
    if not dives and subfolders:
        folder = folder / st.selectbox("Glider", subfolders)
        dives = gd.find_dives(folder)
    if not dives:
        st.warning("No sbd, tbd, dbd or ebd files in this folder.")
        st.stop()
    # Files of about 1 kB are short surface segments with almost no data.
    if st.checkbox("Hide very small files", True):
        dives = [d for d in dives if d.size > 3000] or dives
    by_name = {d.name: d for d in dives}

    def label(name):
        d = by_name[name]
        kinds = " + ".join(p.suffix.lstrip(".") for p in (d.flight, d.science) if p)
        return f"{name} ({kinds}, {d.size / 1000:.0f} kB)"

    complete = [d.name for d in dives if d.flight and d.science]
    chosen = st.multiselect("Files, newest first", list(by_name), format_func=label,
                            default=(complete or list(by_name))[:1], key=f"files-{folder}")
    st.button("Check for new files")

if not chosen:
    st.info("Choose at least one file in the sidebar.")
    st.stop()

stamp = tuple(sorted(p.name for p in Path(cache).iterdir()))
data = load(tuple(fingerprint(by_name[n]) for n in chosen), cache, stamp)

for problem in data.problems:
    st.warning(problem)
if not data.series:
    st.error("None of the chosen files could be read.")
    st.stop()

times = np.concatenate([t for t, _ in data.series.values()])
first, last = (pd.Timestamp(x, unit="s") for x in (times.min(), times.max()))
st.subheader(", ".join(sorted(chosen, key=gd.natural_key)))
st.caption(f"{first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC")

rows = pd.DataFrame(data.summary())
tag = folder.name
engineering_tab, science_tab, other_tab = st.tabs(["Engineering", "Science", "Any sensor"])


def table(group):
    st.dataframe(rows[rows.Group == group].drop(columns="Group"), hide_index=True, column_config={
        "Min": st.column_config.NumberColumn(format="%.6g"),
        "Max": st.column_config.NumberColumn(format="%.6g")})


with engineering_tab:
    table("Engineering")
    more = st.checkbox("Add heading, fin, battery voltage, vacuum and leak detect")
    specs = gd.ENGINEERING + (gd.MORE_ENGINEERING if more else [])
    fig = plots.engineering(data, specs)
    if fig is None:
        st.warning("No engineering plots, because no flight data could be read from the chosen files. "
                   "They need a flight file (sbd or dbd). See the messages at the top of the page.")
    else:
        st.caption("A diamond marks each recorded command, and the dashed line holds it until the next one. "
                   "Short files (sbd) may record commands only every several minutes, so a step can "
                   "look later than it was.")
        show(fig, f"{tag}_engineering")
        st.download_button("Download engineering CSV", to_csv(data, [n for s in specs for n in s[2:4]]),
                           f"{tag}_engineering.csv", "text/csv")

with science_tab:
    table("Science")
    state, message = data.camera()
    {"good": st.success, "warning": st.warning, "missing": st.info}[state](f"**Camera:** {message}")
    if gd.CAMERA_COMMAND in data.series and data.series[gd.CAMERA_COMMAND][1].max() < 0:
        st.caption(f"{gd.CAMERA_COMMAND} was below 0 throughout, so the camera was commanded off.")
    if gd.CAMERA in data.series:
        show(plots.single(data, gd.CAMERA, "images"), f"{tag}_camera")
    fig = plots.science(data)
    if fig is None:
        st.info("These files have no CTD or optical data.")
    else:
        show(fig, f"{tag}_science")
    names = [data.find(names) for _, _, names in gd.SCIENCE] + [gd.CAMERA, "sci_water_cond", "sci_water_pressure"]
    if any(n in data.series for n in names):
        st.download_button("Download science CSV", to_csv(data, names), f"{tag}_science.csv", "text/csv")

with other_tab:
    name = st.selectbox("Sensor", sorted(n for n in data.series if n != "salinity"))
    show(plots.single(data, name, data.sensors[name]), f"{tag}_{name}")
    empty = sorted(set(data.sensors) - set(data.series))
    if empty:
        st.caption("Listed in the files but without values: " + ", ".join(empty))
