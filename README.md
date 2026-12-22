# Slocum Quick Look

A small local app for checking a test dive from Slocum glider files
(`.sbd`, `.tbd`, `.dbd`, `.ebd` and their compressed forms).

## Start it

1. Install Python 3.11, 3.12 or 3.13. Version 3.14 won't work yet, because the
   file reader has no ready-made Windows package for it.
2. Unzip this folder and double-click `run.bat`. The first start needs internet
   access to install packages. Later starts work offline.
3. Enter your data folder in the sidebar. It can be one glider's folder or a
   folder that holds several gliders.

On Mac or Linux: `pip install -r requirements.txt`, then `streamlit run app.py`.

## What it shows

- **Engineering:** depth, pitch, roll, oil volume (or ballast) and battery
  position, with commanded values over measured ones.
- **Science:** temperature, salinity, oxygen, chlorophyll, DOM and backscatter
  against time and depth, and whether the camera's image count increased.
- **Any sensor:** a time series for anything else in the files.

"Not in these files" does not mean a sensor isn't installed. It may only have
been left out of the list of sensors to send.

## Notes

- All times are UTC. Angles are converted from radians to degrees.
- Salinity is practical salinity from conductivity, temperature and pressure
  (TEOS-10 `gsw`). It has no thermal lag correction or quality control.
- Profile depth comes from CTD pressure, using the glider's GPS latitude.
- If a dive has both full and short files, the app reads the full ones
  (`.dbd`, `.ebd`).
- `cache` holds the `.cac` files from
  https://github.com/SWFSC/standard-glider-files. The sidebar button updates them.
