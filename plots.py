"""Build the engineering and science figures."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import glider_data as gd

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
GAP = 1800  # seconds; a longer gap breaks the line


def to_dates(t):
    return (np.asarray(t) * 1e3).astype("datetime64[ms]")


def with_gaps(t, v):
    """Insert a blank after long gaps so that the line does not bridge them."""
    at = np.flatnonzero(np.diff(t) > max(GAP, 10 * np.median(np.diff(t)) if len(t) > 1 else GAP)) + 1
    return np.insert(t, at, t[at - 1] + 1) if len(at) else t, np.insert(v, at, np.nan) if len(at) else v


def style(fig, rows, height=210):
    fig.update_layout(
        template="plotly_white", height=height * rows + 90, hovermode="closest",
        margin=dict(l=70, r=20, t=60, b=50), font=dict(color=INK, size=13),
        legend=dict(orientation="h", y=1, yanchor="bottom", yref="container", x=0, xanchor="left"),
    )
    fig.update_layout(legend=dict(yref="paper", y=1 + 34 / (height * rows)))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showticklabels=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_annotations(font=dict(size=14, color=INK))
    return fig


def engineering(data, specs):
    """One row per sensor on a shared time axis, commanded over measured."""
    specs = [s for s in specs if s[2] in data.series]
    if not specs:
        return None
    rows = len(specs)
    fig = make_subplots(rows, 1, shared_xaxes=True, vertical_spacing=0.25 / rows,
                        subplot_titles=[f"{s[0]} ({s[2]})" for s in specs])
    shown = set()
    for row, (label, unit, measured, commanded, convert) in enumerate(specs, 1):
        convert = convert or (lambda v: v)
        t, v = data.series[measured]
        end = t[-1]
        t, v = with_gaps(t, convert(v))
        fig.add_scatter(x=to_dates(t), y=v, name="Measured", legendgroup="m",
                        showlegend="m" not in shown, mode="lines+markers", row=row, col=1,
                        line=dict(color=BLUE, width=2), marker=dict(size=4),
                        hovertemplate=f"%{{x|%b %d %H:%M:%S}}<br>{measured}: %{{y:.4g}} {unit}<extra></extra>")
        shown.add("m")
        if commanded in data.series:
            t, v = data.series[commanded]
            n = len(t)  # recorded commands, which get a marker
            # A command holds until the next one, so draw steps out to the end.
            if end > t[-1]:
                t, v = np.append(t, end), np.append(v, v[-1])
            fig.add_scatter(x=to_dates(t), y=convert(v), name="Commanded", legendgroup="c",
                            showlegend="c" not in shown, mode="lines+markers", row=row, col=1,
                            marker=dict(size=[6] * n + [0] * (len(t) - n), symbol="diamond"), line=dict(color=ORANGE, width=2, dash="dash", shape="hv"),
                            hovertemplate=f"%{{x|%b %d %H:%M:%S}}<br>{commanded}: %{{y:.4g}} {unit}<extra></extra>")
            shown.add("c")
        fig.update_yaxes(title_text=unit, row=row, col=1)
        if measured == "m_depth":
            fig.update_yaxes(autorange="reversed", row=row, col=1)
    fig.update_xaxes(title_text="Time (UTC)", row=rows, col=1)
    return style(fig, rows)


def diving(t, depth):
    """True where the glider is descending, judged over about five samples.

    Each run of samples is judged alone, because many gliders only sample on
    the way down and the jump to the next dive would look like a climb.
    """
    down = np.ones(len(t), bool)
    for run in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 300) + 1):
        if len(run) > 2:
            smooth = np.convolve(np.pad(depth[run], 2, mode="edge"), np.ones(5) / 5, "valid")
            down[run] = np.gradient(smooth) >= 0
    return down


def science(data):
    """One row per sensor: against time on the left, against depth on the right."""
    found = [(label, unit, data.find(names)) for label, unit, names in gd.SCIENCE]
    found = [f for f in found if f[2] in data.series]
    if not found:
        return None
    rows = len(found)
    titles = [x for f in found for x in (f"{f[0]} ({f[2]})", f"{f[0]} profile")]
    fig = make_subplots(rows, 2, column_widths=[0.64, 0.36], vertical_spacing=0.25 / rows,
                        horizontal_spacing=0.09, subplot_titles=titles)
    for row, (label, unit, name) in enumerate(found, 1):
        t, v = data.series[name]
        tg, vg = with_gaps(t, v)
        fig.add_scatter(x=to_dates(tg), y=vg, mode="lines+markers", showlegend=False,
                        line=dict(color=BLUE, width=2), marker=dict(size=4), row=row, col=1,
                        hovertemplate=f"%{{x|%b %d %H:%M:%S}}<br>{label}: %{{y:.4g}} {unit}<extra></extra>")
        fig.update_yaxes(title_text=unit, row=row, col=1)
        fig.update_xaxes(matches="x", row=row, col=1)
        depth = data.science_depth(t)
        if depth is None:
            continue
        ok = np.isfinite(depth)
        depth, vd = depth[ok], v[ok]
        down = diving(t[ok], depth)
        for title, mask, color, symbol in (("Dive", down, BLUE, "circle"),
                                           ("Climb", ~down, ORANGE, "diamond")):
            fig.add_scatter(x=vd[mask], y=depth[mask], name=title, legendgroup=title,
                            showlegend=row == 1, mode="markers", row=row, col=2,
                            marker=dict(size=5, color=color, symbol=symbol),
                            hovertemplate=f"{title}<br>{label}: %{{x:.4g}} {unit}<br>Depth: %{{y:.0f}} m<extra></extra>")
        fig.update_yaxes(title_text="Depth (m)", autorange="reversed", row=row, col=2)
        fig.update_xaxes(title_text=unit, row=row, col=2)
    fig.update_xaxes(title_text="Time (UTC)", row=rows, col=1)
    return style(fig, rows, 280)


def single(data, name, unit):
    """A plain time series for any one sensor."""
    t, v = with_gaps(*data.series[name])
    fig = make_subplots(1, 1, subplot_titles=[name])
    fig.add_scatter(x=to_dates(t), y=v, mode="lines+markers", showlegend=False,
                    line=dict(color=BLUE, width=2), marker=dict(size=6),
                    hovertemplate="%{x|%b %d %H:%M:%S}<br>%{y:,.6g} " + unit + "<extra></extra>")
    fig.update_xaxes(title_text="Time (UTC)")
    fig.update_yaxes(title_text=unit)
    return style(fig, 1, 260)
