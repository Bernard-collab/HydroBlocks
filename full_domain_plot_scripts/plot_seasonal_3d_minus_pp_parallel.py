#!/usr/bin/env python3
"""Seasonal independently averaged raw-HRU differences reconstructed on domain-wide HRU/CID VRT rasters.
All CIDs are processed by default; use --cids to select a subset. No spatial interpolation.
Histograms and CSV describe reconstructed pixels, not independent HRUs.
"""

import argparse
import csv
import glob
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt

# Plot figure text specifications
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})
import netCDF4 as nc
import numpy as np
import rasterio


SEASONS = {'Winter': (12, 1, 2), 'Spring': (3, 4, 5), 'Summer': (6, 7, 8), 'Fall': (9, 10, 11)}

DEFAULT_EDIR_3D = (
    "/scratch/alpine/battobrah@xsede.org/Rice_NMT_Snow/upper_colorado/"
    "experiments/simulations/"
    "MSWX_3h_Snow_Project3_3d_upper_colorado_11yr_50hru_"
    "full_domain_downscaled_forcing_elevation_area_correction_midpoint_final"
)

DEFAULT_EDIR_PP = (
    "/scratch/alpine/battobrah@xsede.org/Rice_NMT_Snow/upper_colorado/"
    "experiments/simulations/"
    "MSWX_3h_Snow_Project3_pp_upper_colorado_11yr_50hru_"
    "full_domain_downscaled_forcing_elevation_area_correction_midpoint_final"
)

DEFAULT_OUTDIR = '/projects/battobrah@xsede.org/Final_Full_HB_NOAH_MP_PLOTS/90m_3D_minus_PP'

RUNOFF_TO_MM_DAY = 86400.0/10800.0   # stored runoff is mm per 3-h step (dt = 10800 s)

VARIABLES = (
    {'name': 'swdn_3d', 'three_d': ('swdn_3d',), 'pp': ('swdn_3d', 'swdn'), 'unit': 'W m$^{-2}$'},
    {'name': 'swnet', 'three_d': ('swnet',), 'pp': ('swnet',), 'unit': 'W m$^{-2}$'},
    {'name': 'lwdn_3d', 'three_d': ('lwdn_3d',), 'pp': ('lwdn',), 'unit': 'W m$^{-2}$'},
    {'name': 'lwnet', 'three_d': ('lwnet',), 'pp': ('lwnet',), 'unit': 'W m$^{-2}$'},
    {'name': 'rnet', 'three_d': ('swnet', 'lwnet'), 'pp': ('swnet', 'lwnet'), 'unit': 'W m$^{-2}$'},
    {'name': 'totsmc', 'three_d': ('totsmc',), 'pp': ('totsmc',), 'unit': 'm$^3$ m$^{-3}$'},
    {'name': 'smc', 'three_d': ('smc',), 'pp': ('smc',), 'unit': 'm$^3$ m$^{-3}$'},
    {'name': 'swe', 'three_d': ('swe',), 'pp': ('swe',), 'unit': 'mm'},
    {'name': 'snowh', 'three_d': ('snowh',), 'pp': ('snowh',), 'unit': 'm'},
    {'name': 'fsno', 'three_d': ('fsno',), 'pp': ('fsno',), 'unit': 'unitless'},
    {'name': 'qsnow', 'three_d': ('qsnow',), 'pp': ('qsnow',), 'unit': 'mm s$^{-1}$'},
    {'name': 'snow_t', 'three_d': ('snow_t',), 'pp': ('snow_t',), 'unit': 'K'},
    {'name': 't2mb', 'three_d': ('t2mb',), 'pp': ('t2mb',), 'unit': 'K'},
    {'name': 't2mv', 'three_d': ('t2mv',), 'pp': ('t2mv',), 'unit': 'K'},
    {'name': 'trad', 'three_d': ('trad',), 'pp': ('trad',), 'unit': 'K'},
    {'name': 'tv', 'three_d': ('tv',), 'pp': ('tv',), 'unit': 'K'},
    {'name': 'sh', 'three_d': ('sh',), 'pp': ('sh',), 'unit': 'W m$^{-2}$'},
    {'name': 'lh', 'three_d': ('lh',), 'pp': ('lh',), 'unit': 'W m$^{-2}$'},
    {'name': 'salb', 'three_d': ('salb',), 'pp': ('salb',), 'unit': 'unitless'},
    {'name': 'qsurface', 'three_d': ('qsurface',), 'pp': ('qsurface',), 'unit': 'mm day$^{-1}$'},
    {'name': 'runoff', 'three_d': ('runoff',), 'pp': ('runoff',), 'unit': 'mm day$^{-1}$'},
)

PAIRS = (
    ("shortwave", "swdn_3d", "swnet"),
    ("longwave", "lwdn_3d", "lwnet"),
    ("soil_moisture", "smc", "qsurface"),
    # ("snow_amount", "swe", "snowh"),
    ("snow_amount", "swe", "fsno"),
    ("snow_state", "fsno", "qsnow"),
    ("near_surface_temperature", "t2mb", "t2mv"),
    ("surface_temperature", "trad", "tv"),
    ("turbulent_fluxes", "sh", "lh"),
    ("surface_water", "qsurface", "runoff"),
    ("snow_temperature_albedo", "lwnet", "salb"),
    ("net_radiation", "rnet", None),
)

# Fixed symmetric linear color limits for variables shown as done by Hao et al. (2025)
# These limits affect map colors only; values outside them saturate at the
# endpoint color and remain available to the histogram and statistics.
FIXED_MAP_LIMITS = {
    "swdn_3d": 50.0,
    "swnet": 40.0,
    "lwdn_3d": 30.0,
    "lwnet": 10.0,
    "t2mb": 0.15,
    "t2mv": 1.0,
    "trad": 1.0,
    "tv": 1.0,
    "sh": 30.0,
    "lh": 3.0,
    "fsno": 0.03,
    "qsnow": 1.0e-7,
    "snowh": 0.05,
    "smc": 0.03,
    "totsmc": 0.01,
    "swe": 10.0,
    "salb": 0.03,
    "qsurface": 0.010,
    "runoff": 0.025,
}

# Fixed symmetric histogram limits. Each variable uses the same bin edges in
# all four seasons, which makes the seasonal distributions directly comparable.
# These limits affect the displayed histogram only; metrics use all valid data.
FIXED_HISTOGRAM_LIMITS = {
    "swdn_3d": 100.0,
    "swnet": 90.0,
    "lwdn_3d": 30.0,
    "lwnet": 30.0,
    "totsmc": 0.01,
    "smc": 0.04,
    "swe": 10.0,
    "snowh": 0.10,
    "fsno": 0.06,
    "qsnow": 2.0e-7,
    "snow_t": 3.0,
    "t2mb": 1.2,
    "t2mv": 1.0,
    "trad": 2.0,
   # "tv": 4.0,
    "sh": 50.0,
    "lh": 3.0,
    "salb": 0.10,
    "qsurface": 0.002,
    "runoff": 0.005,
}

SNOW_MASK_THRESHOLD = 0.00
SNOW_MASKED_VARIABLES = ("fsno", "swe")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edir-3d', default=DEFAULT_EDIR_3D, help='3D experiment directory')
    parser.add_argument('--edir-pp', default=DEFAULT_EDIR_PP, help='PP experiment directory')
    parser.add_argument("--start-year", type=int, default=2014)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument('--border', type=float, default=0.02)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help=(
            "Number of parallel CID readers. Defaults to "
            "SLURM_CPUS_PER_TASK, or 1 outside Slurm."
        ),
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        choices=("all",) + tuple(pair[0] for pair in PAIRS),
        default=("all",),
        help="Variable pair(s) to plot; default: all",
    )
    parser.add_argument(
        "--soil-layer",
        type=int,
        default=0,
        help="Layer selected if a postprocessed variable still has a soil axis",
    )
    parser.add_argument("--cids", type=int, nargs="+", default=None, help="CID numbers; default: all CIDs")
    parser.add_argument("--hru-base", type=int, choices=(0,1), default=0, help="Raster HRU numbering; notebook uses zero-based IDs")
    return parser.parse_args()


def raw_files(edir, cid):
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(edir, "output_data", str(cid), "*.nc"))}
    if not files:
        raise FileNotFoundError(f"No raw files for CID {cid} in {edir}")
    return files


def dates(ds):
    t = ds.groups["metadata"].variables["date"]
    return nc.num2date(t[:], t.units, calendar=getattr(t, "calendar", "standard"))


def read_var(ds, candidates, layer):
    group = ds.groups["data"]
    v = next((group.variables[n] for n in candidates if n in group.variables), None)
    if v is None:
        raise KeyError(f"Missing {candidates} in {ds.filepath()}")
    dims = [d.lower() for d in v.dimensions]
    if "time" not in dims or "hru" not in dims:
        raise ValueError(f"Unexpected dimensions: {v.name} {dims}")
    selection = tuple(slice(None) if d in ("time", "hru") else layer for d in dims)
    arr = np.ma.asarray(v[selection], dtype=float).filled(np.nan)
    if dims.index("time") > dims.index("hru"):
        arr = arr.T
    arr[arr <= -9000] = np.nan
    return arr


def process_cid(task):
    args, cid, specs, run = task
    import hashlib
    edir = args.edir_3d if run == "three_d" else args.edir_pp
    acc = {}
    seen = set()
    for key, path in sorted(raw_files(edir, cid).items()):
        with nc.Dataset(path) as ds:
            times = dates(ds)
            if len(set(times)) != len(times) or seen.intersection(times):
                raise ValueError(f"{run} CID {cid}: duplicate timestamps")
            seen.update(times)
            years = np.array([t.year for t in times]); months = np.array([t.month for t in times])
            selected = (years >= args.start_year) & (years <= args.end_year)
            if not selected.any():
                continue
            for spec in specs:
                name = spec["name"]
                if name == "rnet":
                    sw = read_var(ds, ("swnet",), args.soil_layer)
                    lw = read_var(ds, ("lwnet",), args.soil_layer)
                    if sw.shape != lw.shape:
                        raise ValueError(f"{run} CID {cid}: SWNET/LWNET shape mismatch")
                    x = sw - lw
                else:
                    x = read_var(ds, spec[run], args.soil_layer)
                    x = x*spec.get("scale", 1.0)
                if x.shape[0] != len(times):
                    raise ValueError(f"{run} CID {cid}: time dimension mismatch")
                #valid = np.isfinite(x)
                valid = np.isfinite(x)

                if name == "swdn_3d":
                    valid &= (x >= 0.0)
                if name not in acc:
                    acc[name] = np.zeros((4, 2, x.shape[1]), dtype=np.float64)
                if acc[name].shape[-1] != x.shape[1]:
                    raise ValueError(f"{run} CID {cid}: HRU count changed")
                for i, season_months in enumerate(SEASONS.values()):
                    sel = selected & np.isin(months, season_months)
                    v = valid[sel]
                    acc[name][i, 0] += np.where(v, x[sel], 0).sum(axis=0)
                    acc[name][i, 1] += v.sum(axis=0)
    if not acc:
        raise ValueError(f"{run} CID {cid}: no selected timestamps")
    selected_times = sorted(t for t in seen if args.start_year <= t.year <= args.end_year)
    signature = hashlib.sha256("\n".join(str(t) for t in selected_times).encode()).hexdigest()
    means = {name: np.divide(arr[:,0], arr[:,1], out=np.full_like(arr[:,0], np.nan), where=arr[:,1]>0) for name, arr in acc.items()}
    if "fsno" in acc:
        annual = acc["fsno"].sum(axis=0)
        means["annual_fsno"] = np.divide(annual[0], annual[1], out=np.full_like(annual[0], np.nan), where=annual[1]>0)
    return run, cid, means, signature


def read_mapping(args):
    """Build independent pixel-to-HRU mappings on a strictly aligned grid."""
    from contextlib import ExitStack
    mappings = {}
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(os.path.join(edir, "postprocess", name + ".vrt")))
                   for edir in (args.edir_3d, args.edir_pp) for name in ("hrus", "cids")]
        ref = sources[0]
        t = ref.transform
        if not ref.crs or not ref.crs.is_geographic or t.b or t.d or t.a <= 0 or t.e >= 0:
            raise ValueError("Expected north-up geographic VRTs")
        for src in sources[1:]:
            if (src.shape, src.transform, src.crs) != (ref.shape, t, ref.crs):
                raise ValueError("VRT grids differ; cannot subtract corresponding pixels")
        height, width = ref.shape
        for run, edir, hs, cs in (("three_d", args.edir_3d, *sources[:2]), ("pp", args.edir_pp, *sources[2:])):
            chunks = {}
            for row in range(0, height, 256):
                win = rasterio.windows.Window(0, row, width, min(256, height-row))
                h, c = [src.read(1, window=win, masked=True) for src in (hs, cs)]
                valid = ~(np.ma.getmaskarray(h) | np.ma.getmaskarray(c))
                valid &= np.isfinite(h.data) & np.isfinite(c.data) & (h.data != -9999) & (c.data != -9999)
                pos = np.flatnonzero(valid)
                ids, labels = c.data.ravel()[pos], h.data.ravel()[pos]
                if np.any(ids != np.floor(ids)) or np.any(labels != np.floor(labels)):
                    raise ValueError("Noninteger CID/HRU labels")
                order = np.argsort(ids, kind="stable")
                ids, pos, labels = ids[order], pos[order], labels[order]
                keys, starts = np.unique(ids, return_index=True)
                for cid, start, end in zip(keys, starts, list(starts[1:])+[len(ids)]):
                    if args.cids is None or int(cid) in args.cids:
                        chunks.setdefault(int(cid), []).append((pos[start:end].astype(np.int64)+row*width, labels[start:end].astype(np.int32)))
            mapping = {cid: (np.concatenate([p for p,h in parts]), np.concatenate([h for p,h in parts])) for cid,parts in chunks.items()}
            del chunks
            available = {int(d) for d in os.listdir(os.path.join(edir,"output_data")) if d.isdigit() and os.path.isdir(os.path.join(edir,"output_data",d))}
            wanted = set(mapping) if args.cids is None else set(args.cids)
            if not wanted or not wanted <= (available & set(mapping)) or (args.cids is None and available != wanted):
                raise ValueError(f"{run}: VRT and requested output CID sets differ")
            mappings[run] = mapping
            print(f"{run}: {len(mapping)} CIDs mapped independently", flush=True)
        lon = t.c + (np.arange(width)+0.5)*t.a
        lat = t.f + (np.arange(height)+0.5)*t.e
        print(f"VRT shape: {height} x {width}; pixel size: {t.a}, {t.e}; CRS: {ref.crs}", flush=True)
    return lon, lat, mappings


def read_seasonal_means(args, specifications, mapping_data):
    lon, lat, mappings = mapping_data
    height, width = len(lat), len(lon)
    gb = height*width*len(specifications)*4*3*4/1e9
    print(f"Seasonal arrays ~{gb:.2f} GB before plotting", flush=True)
    seasonal = {s["name"]: {season: {field: np.full((height,width),np.nan,dtype=np.float32) for field in ("three_d","pp")} for season in SEASONS} for s in specifications}
    annual = {run: np.full((height,width),np.nan,dtype=np.float32) for run in mappings} if any(s["name"] == "fsno" for s in specifications) else {}
    tasks = [(args,cid,specifications,run) for run,mapping in mappings.items() for cid in mapping]
    signature_ref = None
    with ProcessPoolExecutor(max_workers=min(max(1,args.workers),len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        for run, cid, means, signature in pool.map(process_cid,tasks):
            if signature_ref is None:
                signature_ref = signature
            elif signature != signature_ref:
                raise ValueError(f"{run} CID {cid}: selected timestamps differ across domain/runs")
            pos, raw_labels = mappings[run][cid]
            labels = raw_labels.astype(np.int64)-args.hru_base
            for name, m in means.items():
                if np.any(labels < 0) or np.any(labels >= m.shape[-1]):
                    raise ValueError(f"{run} CID {cid}: invalid HRU labels for {name}; check --hru-base")
                if name == "annual_fsno":
                    annual[run].ravel()[pos] = m[labels]
                else:
                    for i, season in enumerate(SEASONS):
                        seasonal[name][season][run].ravel()[pos] = m[i,labels]
            print(f"{run} CID {cid} reconstructed",flush=True)
    if annual:
        x,y = annual["three_d"],annual["pp"]
        keep = np.isfinite(x) & np.isfinite(y) & ((x >= SNOW_MASK_THRESHOLD) | (y >= SNOW_MASK_THRESHOLD))
        for name in SNOW_MASKED_VARIABLES:
            if name in seasonal:
                for fields in seasonal[name].values():
                    for arr in fields.values():
                        arr[~keep] = np.nan
        del annual, x, y, keep
    for seasons in seasonal.values():
        for fields in seasons.values():
            fields["difference"] = fields["three_d"] - fields["pp"]
    return lon, lat, seasonal


def metrics(three_d, pp):
    valid = np.isfinite(three_d) & np.isfinite(pp)
    values_3d = np.asarray(three_d[valid], dtype=float)
    values_pp = np.asarray(pp[valid], dtype=float)
    difference = values_3d - values_pp
    n_valid = difference.size
    if n_valid == 0:
        return difference, np.nan, np.nan, np.nan, np.nan, 0
    md = float(np.mean(difference))
    mad = float(np.mean(np.abs(difference)))
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    if n_valid >= 2 and np.std(values_3d) > 0 and np.std(values_pp) > 0:
        correlation = float(np.corrcoef(values_3d, values_pp)[0, 1])
    else:
        correlation = np.nan
    return difference, md, mad, rmse, correlation, n_valid


def display_limit(arrays):
    """Return the full maximum absolute value across all supplied maps."""
    values = [np.abs(array[np.isfinite(array)]) for array in arrays]
    values = [value for value in values if value.size]
    if not values:
        return 0.1
    return max(float(np.max(np.concatenate(values))), 1.0e-12)


def plot_maps(lon, lat, seasonal, specifications, output, dpi, border):
    """Plot paired differences in the SMC/FSNO seasonal-map style."""
    if border < 0:
        raise ValueError("--border must be zero or greater")

    dx, dy = abs(lon[1]-lon[0]), abs(lat[1]-lat[0])
    extent = [lon.min()-dx/2, lon.max()+dx/2, lat.min()-dy/2, lat.max()+dy/2]

    # Frame the figure around the union of valid pixels, with a small border.
    valid_domain = None
    for specification in specifications:
        name = specification["name"]
        for season in SEASONS:
            finite = np.isfinite(seasonal[name][season]["difference"])
            valid_domain = finite if valid_domain is None else (valid_domain | finite)
    if valid_domain is None or not np.any(valid_domain):
        raise RuntimeError("No valid paired seasonal pixels are available for plotting")

    valid_rows, valid_columns = np.where(valid_domain)
    valid_x = lon[valid_columns]
    valid_y = lat[valid_rows]
    xmin, xmax = float(np.nanmin(valid_x))-dx/2, float(np.nanmax(valid_x))+dx/2
    ymin, ymax = float(np.nanmin(valid_y))-dy/2, float(np.nanmax(valid_y))+dy/2
    pad_x = border * max(xmax - xmin, np.finfo(float).eps)
    pad_y = border * max(ymax - ymin, np.finfo(float).eps)
    plot_xlim = (xmin - pad_x, xmax + pad_x)
    plot_ylim = (ymin - pad_y, ymax + pad_y)

    fig, axes = plt.subplots(len(specifications), 4, figsize=(20, 4.5 * len(specifications)), sharex=False, sharey=False, squeeze=False)
    cmap = plt.get_cmap("RdBu_r").copy()
    # Show excluded pixels in white, including the margin outside valid data.
    cmap.set_bad("white")
    fig.subplots_adjust(left=0.045, right=0.94, bottom=0.07, top=0.97, wspace=0.1, hspace=0.3)

    for row, specification in enumerate(specifications):
        name = specification["name"]
        display_name = {"swdn_3d": "swdn", "lwdn_3d": "lwdn"}.get(name, name)
        unit = specification["unit"]
        differences = [seasonal[name][season]["difference"] for season in SEASONS]
        # Use a fixed paper-style range when defined. Values outside the range
        # are color-saturated, not removed from the data or calculations.
        limit = FIXED_MAP_LIMITS.get(name, display_limit(differences))
        norm = colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

        for column, season in enumerate(SEASONS):
            axis = axes[row, column]
            image = axis.imshow(
                np.ma.masked_invalid(seasonal[name][season]["difference"]),
                origin="upper",
                extent=extent,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
                resample=False,
                aspect="equal",
            )
            #axis.set_title(f"{display_name} – {season}",fontweight="bold",)
            axis.set_title(f"({chr(97 + row * 4 + column)}) {display_name} – {season}", fontweight="bold")
            axis.set_xlabel("Longitude [°]")
            axis.set_ylabel("Latitude [°]")
            axis.set_facecolor("white")
            axis.set_xlim(plot_xlim)
            axis.set_ylim(plot_ylim)

        # Match the SMC/FSNO layout: one full-height colorbar beside each row.
        fall_position = axes[row, -1].get_position()
        colorbar_axis = fig.add_axes([fall_position.x1 + 0.006, fall_position.y0, 0.008, fall_position.height])
        colorbar = fig.colorbar(
            image, cax=colorbar_axis, orientation="vertical",
            extend="both" if name in FIXED_MAP_LIMITS else "neither",
            extendrect=False,
        )
        colorbar.set_label(f"{display_name}: 3D − PP [{unit}]")

    # Intentionally omit an overall title to match the SMC/FSNO map figure.
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}", flush=True)


def plot_histograms(seasonal, specifications, output, dpi):
    """Plot two variables (rows) across four seasonal histograms (columns)."""
    fig, axes = plt.subplots(len(specifications), 4, figsize=(20, 4.5 * len(specifications)), squeeze=False)

    for row, specification in enumerate(specifications):
        name = specification["name"]
        display_name = {"swdn_3d": "swdn", "lwdn_3d": "lwdn"}.get(name, name)
        unit = specification["unit"]
        seasonal_differences = [seasonal[name][season]['difference'] for season in SEASONS]
        # Use one fixed linear range and the same 50 bins for every season.
        # Fall back to the complete range only for variables not listed above.
        limit = FIXED_HISTOGRAM_LIMITS.get(name, display_limit(seasonal_differences))
        bin_edges = np.linspace(-limit, limit, 51)
        for column, season in enumerate(SEASONS):
            axis = axes[row, column]
            difference, md, mad, rmse, correlation, n_valid = metrics(
                seasonal[name][season]["three_d"], seasonal[name][season]["pp"]
            )

            # Percentage change for all variables, relative to PP.
            values_3d = seasonal[name][season]["three_d"]
            values_pp = seasonal[name][season]["pp"]

            valid_pct = np.isfinite(values_3d) & np.isfinite(values_pp)

            delta_pct_text = "\nΔ% = NA"

            if np.any(valid_pct):
                pp_values = values_pp[valid_pct]
                differences = values_3d[valid_pct] - pp_values

                denominator = np.sum(pp_values)
                scale = np.sum(np.abs(pp_values))

                # Avoid unstable percentages from cancellation or near-zero PP means.
                if scale > 0 and abs(denominator) > 1e-6 * scale:
                    delta_pct = 100.0 * np.sum(differences) / denominator
                    delta_pct_text = f"\nΔ% = {delta_pct:+.2f}%"

            if n_valid == 0:
                axis.set_title(f"({chr(97 + row * 4 + column)}) {season}: no valid pixels")
                axis.axis("off")
                continue

            # The plotted distribution is restricted to the fixed visible
            # range. Metrics above are calculated from the complete array.
            visible = difference[(difference >= -limit) & (difference <= limit)]
            if visible.size:
                axis.hist(visible, bins=bin_edges, density=True)
            else:
                axis.text(0.5, 0.5, 'No values within display range', transform=axis.transAxes, ha='center', va='center')
            axis.set_xlim(-limit, limit)
            axis.axvline(0.0, linewidth=1, color="black")
            axis.axvline(md, linestyle="dashed", linewidth=3, color="darkred")
            correlation_text = f'{correlation:.3f}' if np.isfinite(correlation) else 'NA'
            axis.text(
                0.98,
                0.98,
                (
                    f"MD = {md:.3g}\n"
                    f"MAD = {mad:.3g}\n"
                    f"RMSE = {rmse:.3g}\n"
                    f"r = {correlation_text}\n"
                    f"n = {n_valid:,}{delta_pct_text}"
                ),
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                bbox={'boxstyle': 'round', 'facecolor': 'lightgray', 'edgecolor': 'black', 'alpha': 0.6},
            )
            #if row == 0:
             #   axis.set_title(season)
            axis.set_title(f"({chr(97 + row * 4 + column)}) {season}", fontweight="bold")
            if column == 0:
                axis.set_ylabel(f"{display_name}\nProbability density")
            axis.set_xlabel(f"3D − PP [{unit}]")


    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.08, top=0.91, hspace=0.32, wspace=0.24)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}", flush=True)


def write_metrics(seasonal, specifications, output):
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(['variable', 'season', 'unit', 'MD', 'MAD', 'RMSE', 'r', 'n'])
        for specification in specifications:
            name = specification["name"]

            for season in SEASONS:
                _, md, mad, rmse, correlation, n_valid = metrics(
                    seasonal[name][season]["three_d"],
                    seasonal[name][season]["pp"],
                )
                writer.writerow([name, season, specification['unit'], md, mad, rmse, correlation, n_valid])
    print(f"Saved: {output}", flush=True)


def main():
    args = arguments()
    if args.end_year < args.start_year:
        raise ValueError("--end-year must not precede --start-year")
    selected_pairs = PAIRS if 'all' in args.pairs else tuple((pair for pair in PAIRS if pair[0] in args.pairs))
    variable_names = {
        variable_name
        for _, first_name, second_name in selected_pairs
        for variable_name in (first_name, second_name)
        if variable_name is not None
    }
    specifications = tuple((item for item in VARIABLES if item['name'] in variable_names))
    specification_by_name = {item["name"]: item for item in specifications}
    os.makedirs(args.outdir, exist_ok=True)
    metrics_rows = []
    mapping_data = read_mapping(args)

    for pair_name, first_name, second_name in selected_pairs:
        pair_specifications = tuple(specification_by_name[name] for name in (first_name, second_name) if name is not None)
        read_specs = pair_specifications
        if "swe" in (first_name, second_name) and "fsno" not in (first_name, second_name):
            read_specs += (next(v for v in VARIABLES if v["name"] == "fsno"),)
        lon, lat, seasonal = read_seasonal_means(args, read_specs, mapping_data)
        suffix = f"90m_{pair_name}_{args.start_year}_{args.end_year}"
        map_output = os.path.join(args.outdir, f'seasonal_3D_minus_PP_maps_{suffix}.png')
        histogram_output = os.path.join(args.outdir, f'seasonal_3D_minus_PP_histograms_{suffix}.png')
        plot_maps(lon, lat, seasonal, pair_specifications, map_output, args.dpi, args.border)
        plot_histograms(seasonal, pair_specifications, histogram_output, args.dpi)

        for spec in pair_specifications:
            name = spec["name"]
            for season in SEASONS:
                _, md, mad, rmse, corr, n = metrics(seasonal[name][season]["three_d"], seasonal[name][season]["pp"])
                metrics_rows.append([name, season, spec["unit"], md, mad, rmse, corr, n])
        del seasonal
    metrics_output = os.path.join(args.outdir, f'seasonal_3D_minus_PP_90m_metrics_{args.start_year}_{args.end_year}.csv')
    with open(metrics_output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variable", "season", "unit", "MD", "MAD", "RMSE", "r", "n"])
        writer.writerows({(r[0],r[1]):r for r in metrics_rows}.values())


if __name__ == "__main__":
    main()