# app.py — Well Locator & Geologic Slice Builder
# ------------------------------------------------
# Features:
# - Data Entry: add/update wells, paste Enverus formations, upload CSV (restored), export CSVs
# - Wells of Interest: add (Name/Lat/Long). Gold markers on map and gold vertical bars on slice with labels
# - Viewer: pick A & B by dropdown or map click; shows A–B line, corridor polygon, perpendiculars to included wells
# - Adjustable corridor slider; only A, B, and corridor wells (plus interest wells inside corridor) are shown when slicing
# - Small map markers; reset button to clear selection and show all wells
# - Cross-section: all formations always visible; inverted depth axis; vertical exaggeration; fixed-width figure
# - Right-side vertical legend (shallow→deep) with matching colors
# - Formation callouts: choose formations to label on the chart without hiding others

import re
from typing import Optional, List

import streamlit as st
import pandas as pd
import numpy as np
from geopy.distance import geodesic
from pyproj import CRS, Transformer
from streamlit_folium import st_folium
import folium
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

st.set_page_config(page_title="Well Cross-Section Dashboard", layout="wide")

# ---------- Session state ----------
def init_state():
    if "wells" not in st.session_state:
        st.session_state["wells"] = pd.DataFrame(columns=["Identifier", "Lat", "Long"])
    if "tops" not in st.session_state:
        st.session_state["tops"] = pd.DataFrame(columns=["Identifier", "Formation Name", "Formation Top"])
    if "interest" not in st.session_state:
        st.session_state["interest"] = pd.DataFrame(columns=["Identifier", "Lat", "Long"])
    if "selA" not in st.session_state:
        st.session_state["selA"] = None
    if "selB" not in st.session_state:
        st.session_state["selB"] = None
    if "corridor_mi" not in st.session_state:
        st.session_state["corridor_mi"] = 5.0

def to_numeric(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def _normalize_ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Identifier" in out.columns:
        out["Identifier"] = out["Identifier"].astype(str).str.strip()
    return out

def _safe_pick_row(wells_df: pd.DataFrame, well_id: Optional[str]):
    if well_id is None:
        return None
    well_id = str(well_id).strip()
    hits = wells_df.loc[wells_df["Identifier"].astype(str).str.strip() == well_id]
    if hits.empty:
        return None
    return hits.iloc[0]

def utm_zone_from_lon(lon: float) -> int:
    return int((lon + 180) / 6) + 1

def get_transformer_for_local(wells_df: pd.DataFrame) -> Transformer:
    # Choose a UTM zone near dataset center
    if wells_df.empty:
        proj_crs = CRS.from_epsg(32614)  # fallback UTM 14N
    else:
        mean_lon = float(wells_df["Long"].mean())
        mean_lat = float(wells_df["Lat"].mean())
        zone = utm_zone_from_lon(mean_lon)
        epsg = 32600 + zone if mean_lat >= 0 else 32700 + zone
        proj_crs = CRS.from_epsg(epsg)
    return Transformer.from_crs(CRS.from_epsg(4326), proj_crs, always_xy=True)

def project_points(lons: np.ndarray, lats: np.ndarray, transformer: Transformer) -> np.ndarray:
    x, y = transformer.transform(lons, lats)
    return np.vstack([x, y]).T

def point_to_segment_distance_xy(p: np.ndarray, a: np.ndarray, b: np.ndarray):
    ap = p - a
    ab = b - a
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 == 0.0:
        return float(np.linalg.norm(ap)), 0.0, a
    t = float(np.dot(ap, ab) / ab_len2)
    t = max(0.0, min(1.0, t))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj)), t, proj

# ---------- Slice math ----------
def compute_slice_table(wells_df, tops_df, idA, idB, threshold_miles=5.0):
    """Rows for wells within 'threshold_miles' of A–B line; includes per-formation."""
    if wells_df.empty or idA is None or idB is None:
        return pd.DataFrame()

    wells_df = _normalize_ids(wells_df)
    tops_df = _normalize_ids(tops_df)

    Arow = _safe_pick_row(wells_df, idA)
    Brow = _safe_pick_row(wells_df, idB)
    if Arow is None or Brow is None:
        return pd.DataFrame()

    t = get_transformer_for_local(wells_df)

    A_xy = project_points(np.array([Arow["Long"]]), np.array([Arow["Lat"]]), t)[0]
    B_xy = project_points(np.array([Brow["Long"]]), np.array([Brow["Lat"]]), t)[0]

    pts_xy = project_points(wells_df["Long"].to_numpy(), wells_df["Lat"].to_numpy(), t)

    wells_out = []
    thresh_m = threshold_miles * 1609.344
    for i, row in wells_df.reset_index(drop=True).iterrows():
        P = pts_xy[i]
        perp_m, tau, foot = point_to_segment_distance_xy(P, A_xy, B_xy)
        if perp_m <= thresh_m:
            s_m = float(np.linalg.norm(foot - A_xy))
            wells_out.append({
                "Identifier": row["Identifier"],
                "Lat": row["Lat"],
                "Long": row["Long"],
                "PerpDist_m": perp_m,
                "AlongDist_m": s_m,
                "AlongDist_mi": s_m / 1609.344,
            })
    near_wells = pd.DataFrame(wells_out)
    if near_wells.empty:
        return near_wells

    tops_df["Formation Top"] = pd.to_numeric(tops_df["Formation Top"], errors="coerce")
    out = near_wells.merge(tops_df, on="Identifier", how="left").sort_values(
        ["AlongDist_m", "Formation Name"]
    ).reset_index(drop=True)
    return out

def compute_near_wells_for_map(wells_df, idA, idB, threshold_miles):
    """Like compute_slice_table, but also returns foot-of-perpendicular lat/lon for map drawing."""
    cols = ["Identifier", "Lat", "Long", "PerpDist_m", "AlongDist_m", "AlongDist_mi", "FootLat", "FootLon"]
    if wells_df.empty or idA is None or idB is None:
        return pd.DataFrame(columns=cols)

    df = _normalize_ids(wells_df.copy())
    Arow = _safe_pick_row(df, idA)
    Brow = _safe_pick_row(df, idB)
    if Arow is None or Brow is None:
        return pd.DataFrame(columns=cols)

    mean_lon = float(df["Long"].mean())
    mean_lat = float(df["Lat"].mean())
    zone = utm_zone_from_lon(mean_lon)
    epsg = 32600 + zone if mean_lat >= 0 else 32700 + zone
    fwd = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(epsg), always_xy=True)
    inv = Transformer.from_crs(CRS.from_epsg(epsg), CRS.from_epsg(4326), always_xy=True)

    Ax, Ay = fwd.transform(float(Arow["Long"]), float(Arow["Lat"]))
    Bx, By = fwd.transform(float(Brow["Long"]), float(Brow["Lat"]))
    AB = np.array([Bx - Ax, By - Ay], dtype=float)

    xs, ys = fwd.transform(df["Long"].to_numpy(dtype=float), df["Lat"].to_numpy(dtype=float))
    pts = np.vstack([xs, ys]).T

    out = []
    thresh_m = threshold_miles * 1609.344
    for i, row in df.reset_index(drop=True).iterrows():
        P = pts[i]
        ap = P - np.array([Ax, Ay])
        ab = AB
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 == 0.0:
            tau = 0.0
            perp_m = float(np.linalg.norm(ap))
            foot_xy = np.array([Ax, Ay])
        else:
            tau = max(0.0, min(1.0, float(np.dot(ap, ab) / ab_len2)))
            foot_xy = np.array([Ax, Ay]) + tau * ab
            perp_m = float(np.linalg.norm(P - foot_xy))
        if perp_m <= thresh_m:
            s_m = float(np.linalg.norm(foot_xy - np.array([Ax, Ay])))
            foot_lon, foot_lat = inv.transform(float(foot_xy[0]), float(foot_xy[1]))
            out.append({
                "Identifier": row["Identifier"],
                "Lat": float(row["Lat"]),
                "Long": float(row["Long"]),
                "PerpDist_m": perp_m,
                "AlongDist_m": s_m,
                "AlongDist_mi": s_m / 1609.344,
                "FootLat": float(foot_lat),
                "FootLon": float(foot_lon),
            })
    return pd.DataFrame(out, columns=cols)

def compute_interest_positions(interest_df, wells_df, idA, idB, threshold_miles):
    """Project wells of interest onto the A–B line; keep only those inside corridor."""
    cols = ["Identifier","Lat","Long","AlongDist_m","AlongDist_mi","PerpDist_m","FootLat","FootLon"]
    if interest_df.empty or wells_df.empty or idA is None or idB is None:
        return pd.DataFrame(columns=cols)

    df = _normalize_ids(interest_df.copy())

    mean_lon = float(wells_df["Long"].mean())
    mean_lat = float(wells_df["Lat"].mean())
    zone = utm_zone_from_lon(mean_lon)
    epsg = 32600 + zone if mean_lat >= 0 else 32700 + zone
    fwd = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(epsg), always_xy=True)
    inv = Transformer.from_crs(CRS.from_epsg(epsg), CRS.from_epsg(4326), always_xy=True)

    Arow = _safe_pick_row(wells_df, idA)
    Brow = _safe_pick_row(wells_df, idB)
    if Arow is None or Brow is None:
        return pd.DataFrame(columns=cols)

    Ax, Ay = fwd.transform(float(Arow["Long"]), float(Arow["Lat"]))
    Bx, By = fwd.transform(float(Brow["Long"]), float(Brow["Lat"]))
    AB = np.array([Bx - Ax, By - Ay], dtype=float)
    thresh_m = threshold_miles * 1609.344

    out = []
    for _, r in df.iterrows():
        lon = float(r["Long"]); lat = float(r["Lat"])
        Px, Py = fwd.transform(lon, lat)
        P = np.array([Px, Py], dtype=float)

        ap = P - np.array([Ax, Ay])
        ab = AB
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 == 0.0:
            tau = 0.0
            foot_xy = np.array([Ax, Ay])
        else:
            tau = max(0.0, min(1.0, float(np.dot(ap, ab) / ab_len2)))
            foot_xy = np.array([Ax, Ay]) + tau * ab

        perp_m = float(np.linalg.norm(P - foot_xy))
        if perp_m <= thresh_m:
            s_m = float(np.linalg.norm(foot_xy - np.array([Ax, Ay])))
            foot_lon, foot_lat = inv.transform(float(foot_xy[0]), float(foot_xy[1]))
            out.append({
                "Identifier": str(r["Identifier"]),
                "Lat": lat,
                "Long": lon,
                "AlongDist_m": s_m,
                "AlongDist_mi": s_m / 1609.344,
                "PerpDist_m": perp_m,
                "FootLat": float(foot_lat),
                "FootLon": float(foot_lon),
            })
    return pd.DataFrame(out, columns=cols)

# ---------- Plot ----------
def cross_section_plot(
    slice_df: pd.DataFrame,
    idA: str,
    idB: str,
    height_px: int = 750,
    ve: float = 1.0,
    fig_width_in: float = 16.0,   # fixed wider figure
    interest_positions: Optional[pd.DataFrame] = None,
    callout_formations: Optional[List[str]] = None,
):
    """Draw cross-section and return (figure, legend_items). Legend ordered shallow→deep."""
    if slice_df.empty:
        fig = plt.figure(figsize=(fig_width_in, max(4.0, height_px/150)), dpi=150)
        return fig, []

    work = slice_df.copy()

    # Figure size
    dpi = 150
    fig_h_in = max(4.0, height_px / dpi)
    fig, ax = plt.subplots(figsize=(fig_width_in, fig_h_in), dpi=dpi)

    names = work["Formation Name"].fillna("—").astype(str)
    formations = sorted(names.unique().tolist())
    cmap = plt.get_cmap("tab20", max(3, len(formations)))
    color_map = {f: cmap(i % cmap.N) for i, f in enumerate(formations)}

    # Plot all formations
    for f in formations:
        sub = work[names == f].copy().sort_values("AlongDist_mi")
        if sub.empty: 
            continue
        xs = (sub["AlongDist_mi"].astype(float) / max(ve, 1e-6)).values
        ys = sub["Formation Top"].astype(float).values
        ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=5, color=color_map[f])

    # Wells of interest: gold vertical bars
    if interest_positions is not None and not interest_positions.empty:
        deepest = float(work["Formation Top"].max())
        gold = "#FFD700"
        for _, r in interest_positions.iterrows():
            x = float(r["AlongDist_mi"]) / max(ve, 1e-6)
            ax.plot([x, x], [0, deepest], color=gold, linewidth=3.0, alpha=0.9)
            ax.text(x, 0, str(r["Identifier"]), rotation=90, va="bottom", ha="center", fontsize=9, color=gold)

    # Optional callout labels for chosen formations
    if callout_formations:
        for f in callout_formations:
            if f not in formations:
                continue
            sub = work[names == f].copy().sort_values("AlongDist_mi")
            if sub.empty: 
                continue
            xs = (sub["AlongDist_mi"].astype(float) / max(ve, 1e-6)).values
            ys = sub["Formation Top"].astype(float).values
            mid_idx = len(xs) // 2
            x0, y0 = xs[mid_idx], ys[mid_idx]
            c = mcolors.to_hex(color_map[f])
            ax.text(
                x0, y0, f, fontsize=11, color=c, weight="bold",
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=c, alpha=0.7)
            )

    xe_note = f" (VE ×{ve:g})" if abs(ve - 1.0) > 1e-6 else ""
    ax.set_xlabel(f"Distance along line {idA} \u2192 {idB} (miles){xe_note}")
    ax.set_ylabel("Formation Top (depth units)")
    ax.invert_yaxis()  # shallow up, deeper (bigger number) down
    ax.grid(True, linestyle="--", alpha=0.35)

    # Legend items shallow→deep
    legend_items = []
    for f in formations:
        sub = work[names == f]
        if sub.empty:
            continue
        legend_items.append({
            "name": f,
            "color": mcolors.to_hex(color_map[f]),
            "mean_top": float(sub["Formation Top"].mean()),
        })
    legend_items.sort(key=lambda d: d["mean_top"])
    return fig, legend_items

# ---------- Paste parser ----------
def parse_pasted_formations(text: str):
    rows = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.search(r'formation', line, re.I) and re.search(r'top', line, re.I):
            continue

        name = None
        val = None

        if "\t" in line:
            parts = [p.strip() for p in line.split("\t") if p.strip()]
            if len(parts) >= 2:
                name, val = parts[0], parts[1]
        if name is None and "," in line:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if len(parts) >= 2:
                name = ", ".join(parts[:-1])
                val = parts[-1]
        if name is None or val is None:
            m = re.search(r"(.+?)\s+([0-9,]+(?:\.\d+)?)\s*(?:ft|feet|m|meters)?$", line, re.I)
            if m:
                name = m.group(1).strip(":- \t")
                val = m.group(2)

        if name and val:
            num = re.sub(r"[,\s]", "", str(val))
            try:
                top = float(num)
            except ValueError:
                continue
            rows.append({"Formation Name": name, "Formation Top": top})

    return pd.DataFrame(rows)

# ---------- Export helper ----------
def get_combined_dataset():
    wells = st.session_state["wells"]
    tops = st.session_state["tops"]
    if wells.empty and tops.empty:
        return pd.DataFrame()
    combined = tops.merge(wells, on="Identifier", how="left")
    return combined[["Identifier", "Lat", "Long", "Formation Name", "Formation Top"]]

# ---------- App ----------
init_state()
st.title("Well Locator & Geologic Slice Builder (Multi-Formation)")

st.sidebar.header("Mode")
mode = st.sidebar.radio("Choose a workspace:", ["Data Entry", "Viewer"], index=0)

st.sidebar.markdown("---")
st.sidebar.subheader("Export")
st.sidebar.download_button(
    "Download wells.csv",
    st.session_state["wells"].to_csv(index=False),
    file_name="wells.csv",
    mime="text/csv",
)
st.sidebar.download_button(
    "Download tops.csv",
    st.session_state["tops"].to_csv(index=False),
    file_name="tops.csv",
    mime="text/csv",
)
combined_df = get_combined_dataset()
if not combined_df.empty:
    st.sidebar.download_button(
        "Export Full Dataset as CSV",
        data=combined_df.to_csv(index=False),
        file_name="well_dataset_full.csv",
        mime="text/csv",
    )
else:
    st.sidebar.caption("No data yet to export.")
st.sidebar.caption("Tip: Select wells by clicking markers in Viewer (or use dropdowns).")

# ===== Data Entry =====
if mode == "Data Entry":
    st.header("Enter or Upload Well & Formation Data")

    # Wells
    with st.expander("Add / Update Well Coordinates", expanded=True):
        with st.form("well_entry"):
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                identifier = st.text_input("Identifier", placeholder="Well 1")
            with c2:
                lat = st.number_input("Latitude", format="%.6f")
            with c3:
                lon = st.number_input("Longitude", format="%.6f")
            submitted = st.form_submit_button("Save Well")
        if submitted:
            if identifier and not pd.isna(lat) and not pd.isna(lon):
                df = st.session_state["wells"]
                identifier = str(identifier).strip()
                if identifier in df["Identifier"].astype(str).str.strip().values:
                    df.loc[df["Identifier"].astype(str).str.strip() == identifier, ["Lat", "Long"]] = [lat, lon]
                    st.success(f"Updated coordinates for '{identifier}'.")
                else:
                    df = pd.concat([df, pd.DataFrame([{"Identifier": identifier, "Lat": lat, "Long": lon}])], ignore_index=True)
                    st.success(f"Added well '{identifier}'.")
                st.session_state["wells"] = to_numeric(df, ["Lat", "Long"]).dropna(subset=["Lat", "Long"])
            else:
                st.error("Identifier, Latitude, and Longitude are required.")

    # Wells of Interest
    with st.expander("Wells of Interest (gold overlay)", expanded=True):
        with st.form("interest_entry"):
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                iid = st.text_input("Well of Interest Name", placeholder="Target 12H")
            with c2:
                ilat = st.number_input("Latitude (interest)", format="%.6f")
            with c3:
                ilon = st.number_input("Longitude (interest)", format="%.6f")
            add_interest = st.form_submit_button("Add Well of Interest")
        if add_interest:
            if iid and not pd.isna(ilat) and not pd.isna(ilon):
                df_i = st.session_state["interest"]
                row = {"Identifier": str(iid).strip(), "Lat": float(ilat), "Long": float(ilon)}
                df_i = pd.concat([df_i, pd.DataFrame([row])], ignore_index=True)
                st.session_state["interest"] = to_numeric(df_i, ["Lat", "Long"]).dropna(subset=["Lat", "Long"])
                st.success(f"Added well of interest '{iid}'.")
            else:
                st.error("Name, Latitude, and Longitude are required.")
        c1, c2 = st.columns([3, 1])
        with c1:
            st.dataframe(st.session_state["interest"], use_container_width=True)
        with c2:
            if st.button("Clear all wells of interest"):
                st.session_state["interest"] = pd.DataFrame(columns=["Identifier","Lat","Long"])
                st.warning("Cleared wells of interest.")

    # Add one-well/many-formations quickly
    with st.expander("Add Formation Tops (one well, many formations)", expanded=True):
        wells_list = st.session_state["wells"]["Identifier"].astype(str).tolist()
        if not wells_list:
            st.info("Add at least one well above, then you can add formation tops.")
        else:
            with st.form("tops_entry"):
                c1, c2, c3 = st.columns([2, 2, 1])
                with c1:
                    well_sel = st.selectbox("Well", wells_list, index=0, key="well_sel_single")
                with c2:
                    formation_name = st.text_input("Formation Name", placeholder="Wolfcamp A")
                with c3:
                    ftop = st.number_input("Formation Top (depth/elev)", format="%.2f")
                add_top = st.form_submit_button("Add Formation Top")
            if add_top:
                if well_sel and formation_name:
                    new_row = {"Identifier": well_sel, "Formation Name": formation_name.strip(), "Formation Top": ftop}
                    st.session_state["tops"] = pd.concat([st.session_state["tops"], pd.DataFrame([new_row])], ignore_index=True)
                    st.success(f"Added top '{formation_name}' for well '{well_sel}'.")
                else:
                    st.error("Select a well and enter a formation name.")

    # Paste formations (fast from Enverus)
    with st.expander("Paste multiple formations (fast from Enverus)", expanded=True):
        wells_list = st.session_state["wells"]["Identifier"].astype(str).tolist()
        if not wells_list:
            st.info("Add at least one well above, then paste formations here.")
        else:
            well_sel_paste = st.selectbox("Well for these pasted formations", wells_list, index=0, key="well_sel_paste")
            st.markdown(
                "Paste two columns: **Formation** and **Top** (tabs/commas/spaces OK). "
                "Header is ignored; commas in numbers are fine."
            )
            pasted = st.text_area("Paste here:", height=180, placeholder="RUSTLER\t1,053\nWOLFCAMP\t7,635\n...")

            c1, c2 = st.columns([1, 1])
            with c1:
                if st.button("Preview parsed rows"):
                    parsed = parse_pasted_formations(pasted)
                    if parsed.empty:
                        st.warning("No rows parsed. Make sure each line has a formation name and a numeric top.")
                    else:
                        st.dataframe(parsed, use_container_width=True)
                        st.session_state["__paste_preview__"] = parsed
            with c2:
                if st.button("Add parsed rows to this well"):
                    parsed = st.session_state.get("__paste_preview__")
                    if parsed is None or parsed.empty:
                        parsed = parse_pasted_formations(pasted)
                    if parsed is None or parsed.empty:
                        st.error("Nothing to add. Click 'Preview parsed rows' first or ensure valid content.")
                    else:
                        parsed["Identifier"] = well_sel_paste
                        st.session_state["tops"] = pd.concat(
                            [st.session_state["tops"], parsed[["Identifier", "Formation Name", "Formation Top"]]],
                            ignore_index=True,
                        )
                        st.success(f"Added {len(parsed)} formation tops to well '{well_sel_paste}'.")

    # >>> RESTORED: CSV Upload <<<
    with st.expander("Upload CSV (optional, long format)"):
        st.write(
            "CSV can include: Identifier, Lat, Long, Formation Name, Formation Top. "
            "Rows without Lat/Long still add tops to existing wells."
        )
        f = st.file_uploader("Choose CSV", type=["csv"])
        if f is not None:
            up = pd.read_csv(f)
            missing_core = [c for c in ["Identifier", "Formation Name", "Formation Top"] if c not in up.columns]
            if missing_core:
                st.error(
                    "CSV must include at least: Identifier, Formation Name, Formation Top. "
                    f"Found columns: {list(up.columns)}"
                )
            else:
                # Merge wells if coordinates present
                if {"Lat", "Long"}.issubset(up.columns):
                    wells_part = up[["Identifier", "Lat", "Long"]].dropna(subset=["Lat", "Long"]).drop_duplicates(subset=["Identifier"])
                    if not wells_part.empty:
                        wells_existing = st.session_state["wells"]
                        merged = pd.concat([wells_existing, wells_part]).drop_duplicates(subset=["Identifier"], keep="last")
                        st.session_state["wells"] = to_numeric(merged, ["Lat", "Long"]).dropna(subset=["Lat", "Long"])
                # Add tops
                tops_part = up[["Identifier", "Formation Name", "Formation Top"]].copy()
                st.session_state["tops"] = pd.concat([st.session_state["tops"], tops_part], ignore_index=True)
                st.success(f"Loaded {len(up)} rows from CSV.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Wells (coordinates)")
        st.dataframe(st.session_state["wells"], use_container_width=True)
    with c2:
        st.subheader("Formation Tops")
        st.dataframe(st.session_state["tops"], use_container_width=True)

# ===== Viewer =====
else:
    st.header("Viewer")

    wells_df = to_numeric(st.session_state["wells"], ["Lat", "Long"]).dropna(subset=["Lat", "Long"])
    wells_df = _normalize_ids(wells_df)
    valid_ids = wells_df["Identifier"].astype(str).tolist()
    if st.session_state["selA"] not in valid_ids:
        st.session_state["selA"] = None
    if st.session_state["selB"] not in valid_ids:
        st.session_state["selB"] = None

    tops_df = _normalize_ids(st.session_state["tops"].copy())
    interest_df = to_numeric(_normalize_ids(st.session_state["interest"]), ["Lat","Long"]).dropna(subset=["Lat","Long"])

    if wells_df.empty:
        st.info("No wells yet. Add some in the Data Entry tab.")
        st.stop()

    colA, colB = st.columns([2, 1])

    with colB:
        st.subheader("Selections")
        wells_list = wells_df["Identifier"].astype(str).tolist()
        st.session_state["selA"] = st.selectbox(
            "Well A",
            options=["—"] + wells_list,
            index=(wells_list.index(st.session_state["selA"]) + 1) if st.session_state["selA"] in wells_list else 0,
        )
        st.session_state["selA"] = None if st.session_state["selA"] == "—" else st.session_state["selA"]
        st.session_state["selB"] = st.selectbox(
            "Well B",
            options=["—"] + wells_list,
            index=(wells_list.index(st.session_state["selB"]) + 1) if st.session_state["selB"] in wells_list else 0,
        )
        st.session_state["selB"] = None if st.session_state["selB"] == "—" else st.session_state["selB"]

        # Corridor
        st.session_state["corridor_mi"] = st.slider(
            "Inclusion corridor (miles)",
            min_value=0.5, max_value=20.0, step=0.5, value=float(st.session_state["corridor_mi"]),
            help="Wells within this perpendicular distance to the A–B line are included.",
        )

        # Reset
        if st.button("🔄 Reset selection & show all wells"):
            st.session_state["selA"] = None
            st.session_state["selB"] = None

        # Plot options
        plot_height_px = st.slider("Plot height (pixels)", 400, 1200, 800, 50)
        ve = st.slider(
            "Vertical exaggeration (X)", 1.0, 10.0, 3.0, 0.5,
            help="Compresses the X axis by VE so gentle slopes look steeper (labels still show miles)."
        )
        show_table = st.checkbox("Show slice table", value=True)
        show_plot = st.checkbox("Show cross-section plot", value=True)

    with colA:
        st.subheader("Map")

        mean_lat, mean_lon = float(wells_df["Lat"].mean()), float(wells_df["Long"].mean())
        m = folium.Map(location=[mean_lat, mean_lon], zoom_start=9, control_scale=True)

        show_ids = set(wells_df["Identifier"].astype(str).tolist())
        included_map_df = pd.DataFrame()

        # If A & B are chosen, draw line/corridor and restrict display to corridor wells
        if st.session_state["selA"] and st.session_state["selB"]:
            ids = wells_df["Identifier"].astype(str).values
            if (st.session_state["selA"] in ids) and (st.session_state["selB"] in ids):
                A = wells_df.loc[wells_df["Identifier"].astype(str) == st.session_state["selA"]].iloc[0]
                B = wells_df.loc[wells_df["Identifier"].astype(str) == st.session_state["selB"]].iloc[0]
                A_lat, A_lon = float(A["Lat"]), float(A["Long"])
                B_lat, B_lon = float(B["Lat"]), float(B["Long"])

                # Corridor polygon in local UTM
                mean_lon_local = float(wells_df["Long"].mean())
                mean_lat_local = float(wells_df["Lat"].mean())
                zone = utm_zone_from_lon(mean_lon_local)
                epsg = 32600 + zone if mean_lat_local >= 0 else 32700 + zone
                fwd = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_epsg(epsg), always_xy=True)
                inv = Transformer.from_crs(CRS.from_epsg(epsg), CRS.from_epsg(4326), always_xy=True)

                Ax, Ay = fwd.transform(A_lon, A_lat)
                Bx, By = fwd.transform(B_lon, B_lat)
                AB = np.array([Bx - Ax, By - Ay], dtype=float)
                L = np.hypot(AB[0], AB[1]) or 1.0
                n = np.array([-AB[1] / L, AB[0] / L], dtype=float)  # unit normal

                buf = float(st.session_state["corridor_mi"]) * 1609.344
                A_left  = (Ax + n[0] * buf, Ay + n[1] * buf)
                B_left  = (Bx + n[0] * buf, By + n[1] * buf)
                B_right = (Bx - n[0] * buf, By - n[1] * buf)
                A_right = (Ax - n[0] * buf, Ay - n[1] * buf)

                poly_ll = []
                for x, y in [A_left, B_left, B_right, A_right]:
                    lon, lat = inv.transform(x, y)
                    poly_ll.append((lat, lon))

                # A–B line
                folium.PolyLine(
                    locations=[(A_lat, A_lon), (B_lat, B_lon)],
                    weight=5, opacity=0.9, color="black"
                ).add_to(m)
                # Corridor polygon
                folium.Polygon(
                    locations=poly_ll, color="purple", weight=2, fill=True, fill_opacity=0.15,
                    tooltip=f"{st.session_state['corridor_mi']}-mile corridor"
                ).add_to(m)

                # Compute included wells & perpendiculars
                included_map_df = compute_near_wells_for_map(
                    wells_df, st.session_state["selA"], st.session_state["selB"],
                    threshold_miles=float(st.session_state["corridor_mi"])
                )
                show_ids = set(included_map_df["Identifier"].astype(str).tolist()) | {
                    st.session_state["selA"], st.session_state["selB"]
                }

                for _, r in included_map_df.iterrows():
                    folium.PolyLine(
                        locations=[(r["Lat"], r["Long"]), (r["FootLat"], r["FootLon"])],
                        weight=2, opacity=0.8, color="orange", dash_array="6,6",
                        tooltip=f"{r['Identifier']} | offset: {r['PerpDist_m']/1609.344:.2f} mi | along: {r['AlongDist_mi']:.2f} mi",
                    ).add_to(m)
                    folium.CircleMarker(
                        location=(r["FootLat"], r["FootLon"]), radius=3, color="black",
                        fill=True, fill_opacity=1.0, tooltip=f"Foot of ⟂ for {r['Identifier']}"
                    ).add_to(m)

                # Interest wells: only those inside corridor
                interest_inside = compute_interest_positions(
                    interest_df, wells_df, st.session_state["selA"], st.session_state["selB"],
                    float(st.session_state["corridor_mi"])
                )
            else:
                interest_inside = pd.DataFrame(columns=["Identifier"])
        else:
            interest_inside = interest_df.copy()
            interest_inside["AlongDist_mi"] = np.nan

        # Wells layer (small markers). Hide outside-corridor wells when slicing.
        marker_fg = folium.FeatureGroup(name="Wells", show=True)
        for _, row in wells_df.iterrows():
            ident = str(row["Identifier"])
            if st.session_state["selA"] and st.session_state["selB"]:
                if ident not in show_ids:
                    continue
            lat = float(row["Lat"]); lon = float(row["Long"])
            radius = 4; color = "#1f77b4"
            if st.session_state["selA"] and ident == st.session_state["selA"]:
                color = "green"; radius = 7
            if st.session_state["selB"] and ident == st.session_state["selB"]:
                color = "red"; radius = 7
            folium.CircleMarker(
                location=[lat, lon], radius=radius, color=color, fill=True, fill_opacity=0.95,
                popup=folium.Popup(ident, max_width=240), tooltip=ident
            ).add_to(marker_fg)
        marker_fg.add_to(m)

        # Wells of interest (gold)
        if interest_inside is not None and not interest_inside.empty:
            interest_fg = folium.FeatureGroup(name="Wells of Interest", show=True)
            for _, r in interest_inside.iterrows():
                folium.CircleMarker(
                    location=[float(r["Lat"]), float(r["Long"])],
                    radius=6, color="#FFD700", fill=True, fill_opacity=0.95,
                    popup=folium.Popup(str(r["Identifier"]), max_width=240),
                    tooltip=f"★ {r['Identifier']}"
                ).add_to(interest_fg)
            interest_fg.add_to(m)

        folium.LayerControl().add_to(m)
        map_ret = st_folium(m, height=560, use_container_width=True, returned_objects=[])

        # Click-to-pick A/B from map if not already set
        if map_ret is not None and (not (st.session_state["selA"] and st.session_state["selB"])):
            click = map_ret.get("last_clicked")
            last_marker = map_ret.get("last_object_clicked_popup")
            picked_id = None
            if last_marker:
                picked_id = str(last_marker)
                if picked_id not in wells_df["Identifier"].astype(str).values:
                    picked_id = None
            if picked_id is None and click and "lat" in click and "lng" in click:
                dists = wells_df.apply(
                    lambda r: geodesic((click["lat"], click["lng"]), (r["Lat"], r["Long"])).meters,
                    axis=1
                )
                idx = int(dists.idxmin())
                picked_id = wells_df.loc[idx, "Identifier"]
            if picked_id:
                if st.session_state["selA"] is None:
                    st.session_state["selA"] = picked_id
                elif st.session_state["selB"] is None and picked_id != st.session_state["selA"]:
                    st.session_state["selB"] = picked_id

    # Slice table + plot
    st.markdown("---")
    if st.session_state["selA"] and st.session_state["selB"] and st.session_state["selA"] != st.session_state["selB"]:
        slice_df = compute_slice_table(
            wells_df, tops_df, st.session_state["selA"], st.session_state["selB"],
            threshold_miles=float(st.session_state["corridor_mi"])
        )

        # Formation callouts (labels only; all formations still drawn)
        formations_all = sorted(slice_df["Formation Name"].dropna().astype(str).unique().tolist())
        with st.expander("Add formation callouts (labels) on the slice", expanded=False):
            callouts = st.multiselect(
                "Pick formations to label on the chart (all formations remain visible):",
                options=formations_all, default=[]
            )

        if show_table:
            st.subheader(f"Wells within {st.session_state['corridor_mi']} miles of the A–B line")
            st.dataframe(
                slice_df[["Identifier", "Formation Name", "Formation Top", "AlongDist_mi"]],
                use_container_width=True, hide_index=True
            )

        if show_plot:
            st.subheader("Geologic Slice (Formation Tops)")
            interest_positions = compute_interest_positions(
                interest_df, wells_df, st.session_state["selA"], st.session_state["selB"],
                float(st.session_state["corridor_mi"])
            )
            left, right = st.columns([6, 1])
            fig, legend_items = cross_section_plot(
                slice_df, st.session_state["selA"], st.session_state["selB"],
                height_px=int(plot_height_px), ve=float(ve), fig_width_in=16.0,
                interest_positions=interest_positions, callout_formations=callouts
            )
            with left:
                st.pyplot(fig)
            with right:
                st.markdown("**Formations**")
                if len(legend_items) == 0:
                    st.caption("No formations found in the current corridor.")
                else:
                    for item in legend_items:
                        color = item["color"]; name = item["name"]
                        st.markdown(
                            f'<div style="margin:4px 0;">'
                            f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
                            f'background:{color};margin-right:8px;"></span>'
                            f'<span style="font-size:13px;">{name}</span></div>',
                            unsafe_allow_html=True
                        )
    else:
        st.info("Select two wells (A and B) by clicking markers on the map or using the dropdowns).")
