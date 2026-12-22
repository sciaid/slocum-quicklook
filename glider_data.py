"""Find, read and summarize Slocum glider binary files."""
import io
import re
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import dbdreader
import gsw
import lz4.block
import numpy as np

CACHE_URL = "https://github.com/SWFSC/standard-glider-files/archive/refs/heads/main.zip"

# Each dive uses one flight and one science file, taking the first type found.
# The last letter "cd" marks the compressed form of the same file.
FLIGHT_TYPES = ("dbd", "dcd", "sbd", "scd")
SCIENCE_TYPES = ("ebd", "ecd", "tbd", "tcd")

RAD, NONE = np.degrees, None

# label, unit, measured sensor, commanded sensor, conversion
ENGINEERING = [
    ("Depth", "m", "m_depth", None, NONE),
    ("Pitch", "deg", "m_pitch", "c_pitch", RAD),
    ("Roll", "deg", "m_roll", "c_roll", RAD),
    ("Oil volume", "cc", "m_de_oil_vol", "c_de_oil_vol", NONE),
    ("Ballast pumped", "cc", "m_ballast_pumped", "c_ballast_pumped", NONE),
    ("Battery position", "in", "m_battpos", "c_battpos", NONE),
]
MORE_ENGINEERING = [
    ("Heading", "deg", "m_heading", "c_heading", RAD),
    ("Fin", "deg", "m_fin", "c_fin", RAD),
    ("Battery voltage", "V", "m_battery", None, NONE),
    ("Vacuum", "inHg", "m_vacuum", None, NONE),
    ("Leak detect, aft", "V", "m_leakdetect_voltage", None, NONE),
    ("Leak detect, forward", "V", "m_leakdetect_voltage_forward", None, NONE),
    ("Leak detect, science", "V", "m_leakdetect_voltage_science", None, NONE),
]
# Shallow gliders report ballast and deep gliders report oil volume, so the one
# that is absent is left out of the summary instead of being shown as missing.
ALTERNATIVES = {"m_de_oil_vol": "m_ballast_pumped", "m_ballast_pumped": "m_de_oil_vol"}

# label, unit, candidate sensors in order of preference
SCIENCE = [
    ("Temperature", "°C", ("sci_water_temp",)),
    ("Salinity", "PSS-78", ("salinity",)),
    ("Oxygen", "µmol/L", ("sci_oxy4_oxygen", "sci_oxy3835_oxygen")),
    ("Chlorophyll", "µg/L", ("sci_flbbcd_chlor_units", "sci_flbb_chlor_units",
                             "sci_flntu_chlor_units", "sci_bbfl2s_chlor_scaled")),
    ("DOM", "ppb", ("sci_flbbcd_cdom_units", "sci_bbfl2s_cdom_scaled")),
    ("Backscatter", "as reported", ("sci_flbbcd_bb_units", "sci_flbb_bb_units",
                                    "sci_bbfl2s_bb_scaled")),
]
CAMERA = "sci_solocam_image_files"
CAMERA_COMMAND = "c_solocam_on"


@dataclass
class Dive:
    name: str
    files: dict = field(default_factory=dict)  # file type -> path
    opened: str = ""

    def pick(self, types):
        return next((self.files[t] for t in types if t in self.files), None)

    @property
    def flight(self):
        return self.pick(FLIGHT_TYPES)

    @property
    def science(self):
        return self.pick(SCIENCE_TYPES)

    @property
    def size(self):
        return sum(p.stat().st_size for p in (self.flight, self.science) if p)


def lz4_start(block):
    """Decode as much as possible of an LZ4 block that was cut off.

    The lz4 package refuses such a block, but each part of one only refers back
    to earlier output, so everything before the cut can still be decoded.
    """
    out, i = bytearray(), 0

    def extended(n, i):
        while n >= 15:
            n += block[i]
            i += 1
            if block[i - 1] != 255:
                break
        return n, i

    try:
        while i < len(block):
            token = block[i]
            count, i = extended(token >> 4, i + 1)
            out += block[i:i + count]
            i += count
            offset = block[i] | block[i + 1] << 8
            count, i = extended(token & 15, i + 2)
            if not 0 < offset <= len(out):
                break
            for _ in range(count + 4):
                out.append(out[-offset])
    except IndexError:
        pass  # reached the cut
    return bytes(out)


def decompress(path, max_blocks=None):
    """Return (content, whether the file was cut off) for a compressed file.

    The file is a series of blocks, each a two-byte length and then LZ4 data.
    """
    content = b""
    with open(path, "rb") as f:
        while max_blocks is None or max_blocks > 0:
            length = f.read(2)
            if not length:
                break
            block = f.read(int.from_bytes(length, "big"))
            try:
                content += lz4.block.decompress(block, 32 * 1024)
            except lz4.block.LZ4BlockError:
                return content + lz4_start(block), True
            max_blocks = max_blocks and max_blocks - 1
    return content, False


def read_header(path):
    """Return a file's text header as a dict."""
    if path.suffix.lower().endswith("cd"):
        start = decompress(path, max_blocks=1)[0]
    else:
        with open(path, "rb") as f:
            start = f.read(3000)
    header = {}
    for line in start.split(b"\n")[:14]:
        key, _, value = line.decode("latin-1").partition(":")
        header[key.strip()] = value.strip()
    return header


def natural_key(name):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


def find_dives(folder):
    """Group a folder's files by dive, newest first.

    The same file is often present under a short name (02680012.sbd), a long
    name (amlr08-2026-352-0-12.sbd) and compressed (02680012.scd). The header
    holds both names, so all copies end up in one dive.
    """
    dives = {}
    for path in sorted(Path(folder).iterdir()):
        ext = path.suffix.lower().lstrip(".")
        if ext not in FLIGHT_TYPES + SCIENCE_TYPES or not path.is_file():
            continue
        if path.stat().st_size == 0:
            continue
        header = read_header(path)
        name = header.get("full_filename") or path.stem
        dive = dives.setdefault(name, Dive(name))
        dive.files[ext] = path
        dive.opened = dive.opened or header.get("fileopen_time", "").replace("_", " ")
    return sorted(dives.values(), key=lambda d: natural_key(d.name), reverse=True)


def download_cache(cache_dir):
    """Copy the .cac files from the SWFSC GitHub repository. Returns the count."""
    with urllib.request.urlopen(CACHE_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    count = 0
    for item in archive.namelist():
        name = item.rsplit("/", 1)[-1].lower()
        if re.fullmatch(r"[0-9a-f]{8}\.cac", name):
            (Path(cache_dir) / name).write_bytes(archive.read(item))
            count += 1
    return count


class GliderData:
    """All sensors from the chosen dives, each as a (time, value) pair."""

    def __init__(self, dives, cache_dir):
        self.problems = []
        self.sensors = {}  # name -> unit, for every sensor listed in the files
        self.series = {}   # name -> (epoch seconds, values), only if it has data
        parts = {}
        # Oldest first, so that series run forward in time.
        for dive in sorted(dives, key=lambda d: natural_key(d.name)):
            for kind, path in (("flight", dive.flight), ("science", dive.science)):
                if path is None:
                    self.problems.append(f"{dive.name}: no {kind} file in the folder.")
                    continue
                compressed = path.suffix.lower().endswith("cd")
                (self._read_compressed if compressed else self._read)(path, cache_dir, parts)
        for name, pieces in parts.items():
            t = np.concatenate([p[0] for p in pieces])
            v = np.concatenate([p[1] for p in pieces])
            order = np.argsort(t, kind="stable")
            self.series[name] = (t[order], v[order])
        self._add_salinity()

    def _read(self, path, cache_dir, parts):
        try:
            # The first record repeats values from before the file opened. It is
            # skipped for measurements but kept for commands, which stay in force.
            measured = dbdreader.DBD(str(path), cacheDir=str(cache_dir))
            commands = dbdreader.DBD(str(path), cacheDir=str(cache_dir),
                                     skip_initial_line=False)
        except dbdreader.DbdError as error:
            self.problems.append(f"{path.name}: {self._explain(error, cache_dir)}")
            return
        failed = []
        for name in measured.parameterNames:
            self.sensors[name] = measured.parameterUnits.get(name, "")
            source = commands if name.startswith("c_") else measured
            try:
                t, v = source.get(name)
            except dbdreader.DbdError as error:
                failed.append(name)
                continue
            t, v = np.asarray(t, float), np.asarray(v, float)
            # A partial transfer can end in a garbled record with an impossible time.
            good = np.isfinite(t) & np.isfinite(v) & (t > 1e8) & (t < 4.1e9)
            if good.any():
                parts.setdefault(name, []).append((t[good], v[good]))
        if failed:
            self.problems.append(f"{path.name}: {len(failed)} of {len(measured.parameterNames)} sensors "
                                 "could not be read. It may be a partial transfer.")
        measured.close()
        commands.close()

    def _read_compressed(self, path, cache_dir, parts):
        """Read a compressed file, including the intact start of a cut-off one."""
        content, cut_off = decompress(path)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            plain = Path(folder) / (path.stem + path.suffix[:2] + "bd")
            plain.write_bytes(content)
            self._read(plain, cache_dir, parts)
        if cut_off:
            self.problems.append(f"{path.name}: the transfer was cut off. Only the part that arrived "
                                 "can be shown, so the end is missing.")

    @staticmethod
    def _explain(error, cache_dir):
        if error.value == dbdreader.DBD_ERROR_CACHE_NOT_FOUND:
            return (f"its cache file is not in {cache_dir}. Update the cache files, "
                    f"then try again. ({error})")
        return str(error)

    def _add_salinity(self):
        """Practical salinity from conductivity (S/m), temperature and pressure (bar)."""
        ctd = [self.series.get("sci_water_" + s) for s in ("cond", "temp", "pressure")]
        if any(s is None for s in ctd):
            return
        (t, c), temp, pres = ctd
        temp = np.interp(t, *temp)
        pres = np.interp(t, *pres)
        good = c > 0.01  # out of water, or not sampled
        if good.any():
            sal = gsw.SP_from_C(c[good] * 10, temp[good], pres[good] * 10)
            ok = np.isfinite(sal)
            self.series["salinity"] = (t[good][ok], sal[ok])

    def science_depth(self, t):
        """Depth (m) at times t, from CTD pressure or else from m_depth."""
        if "sci_water_pressure" in self.series:
            tp, bar = self.series["sci_water_pressure"]
            lat = np.median(self.series["m_gps_lat"][1]) if "m_gps_lat" in self.series else 45.0
            depth = -gsw.z_from_p(bar * 10, lat)
        elif "m_depth" in self.series:
            tp, depth = self.series["m_depth"]
        else:
            return None
        return np.interp(t, tp, depth, left=np.nan, right=np.nan)

    def state(self, name):
        """Say what the files show for one sensor, without guessing why."""
        needed = [name]
        if name == "salinity":
            needed = ["sci_water_cond", "sci_water_temp", "sci_water_pressure"]
        if any(s not in self.sensors for s in needed):
            return "Not in these files"
        if name not in self.series:
            return "Listed, but no values"
        v = self.series[name][1]
        if len(v) > 2 and np.ptp(v) == 0:
            return "Constant value"
        return "Has data"

    def find(self, candidates):
        """The first candidate with data, else one that is listed, else the first."""
        for group in (self.series, self.sensors):
            for name in candidates:
                if name in group:
                    return name
        return candidates[0]

    def camera(self):
        """Return (state, sentence) for the camera image count."""
        if CAMERA not in self.sensors:
            return "missing", f"No camera image count ({CAMERA}) in these files."
        if CAMERA not in self.series or len(self.series[CAMERA][1]) < 2:
            return "warning", "Fewer than two image counts were recorded, so I can't tell if it increased."
        v = self.series[CAMERA][1]
        steps = np.diff(v)
        added = int(steps[steps > 0].sum())
        if added == 0:
            return "warning", f"The image count did not increase. It stayed at or below {int(v[0]):,}."
        text = f"The image count increased by {added:,} (from {int(v[0]):,} to {int(v[-1]):,})."
        if (steps < 0).any():
            return "warning", text + " It also dropped at least once, so check the plot."
        return "good", text

    def summary(self):
        rows = []

        def add(group, label, unit, name, convert=NONE):
            row = {"Group": group, "Sensor": label, "Name in file": name,
                   "Status": self.state(name), "Samples": 0,
                   "Min": None, "Max": None, "Unit": unit}
            if name in self.series:
                v = self.series[name][1]
                v = convert(v) if convert else v
                row.update(Samples=len(v), Min=float(v.min()), Max=float(v.max()))
            rows.append(row)

        for label, unit, name, _, convert in ENGINEERING:
            if name in ALTERNATIVES and name not in self.series and (
                    ALTERNATIVES[name] in self.series or name == "m_ballast_pumped"):
                continue
            add("Engineering", label, unit, name, convert)
        for label, unit, names in SCIENCE:
            name = self.find(names)
            add("Science", label, unit, name)
        add("Science", "Camera images", "count", CAMERA)
        return rows
