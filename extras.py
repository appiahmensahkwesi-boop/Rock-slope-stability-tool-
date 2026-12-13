"""extras.py: 3D view and site map for the Slope Stability Tool.

Keep this file next to app.py in the same GitHub repository.
"""
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


# ---------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------
def _ground_z(x, height, slope_deg):
    """Ground elevation along the profile. Toe at x = 0, crest at height."""
    x = np.asarray(x, dtype=float)
    return np.clip(x * np.tan(np.radians(slope_deg)), 0.0, height)


def _flat(colour):
    return [[0, colour], [1, colour]]


def _surface(X, Y, Z, colour, opacity, name):
    return go.Surface(x=X, y=Y, z=Z, colorscale=_flat(colour),
                      showscale=False, opacity=opacity, name=name,
                      showlegend=True, hoverinfo="name")


def _ground_traces(height, slope_deg, width, x_min, x_max):
    """Ground surface plus a black outline of the profile at both ends."""
    xs = np.linspace(x_min, x_max, 80)
    X, Y = np.meshgrid(xs, np.array([0.0, width]))
    Z = _ground_z(X, height, slope_deg)
    traces = [_surface(X, Y, Z, "#c9b79c", 0.9, "Ground")]
    zline = _ground_z(xs, height, slope_deg)
    for y0 in (0.0, width):
        traces.append(go.Scatter3d(x=xs, y=np.full_like(xs, y0), z=zline,
                                   mode="lines",
                                   line=dict(color="black", width=4),
                                   showlegend=False, hoverinfo="skip"))
    return traces


def _show(fig):
    fig.update_layout(
        scene=dict(aspectmode="data",
                   xaxis_title="Distance (m)",
                   yaxis_title="Along strike (m)",
                   zaxis_title="Elevation (m)"),
        margin=dict(l=0, r=0, t=0, b=0), height=520,
        legend=dict(orientation="h", y=-0.05))
    st.plotly_chart(fig)


# ---------------------------------------------------------------
# Rock mode: slope, joint plane and tension crack
# ---------------------------------------------------------------
def rock_3d(face_dip, height, results):
    st.subheader("3D view")
    if not HAS_PLOTLY:
        st.warning("Add the word plotly to requirements.txt to see the "
                   "3D view.")
        return
    ok = [r for r in results if r["fos"] is not None]
    if not ok:
        st.info("Enter at least one valid joint to see the 3D view.")
        return
    pick = st.selectbox("Joint to show", [r["name"] for r in ok],
                        key="view3d_joint")
    jr = next(r for r in ok if r["name"] == pick)

    H = height
    pf = np.radians(face_dip)
    pp = np.radians(jr["dip"])
    cot_f = 1 / np.tan(pf)
    cot_p = 1 / np.tan(pp)
    run = H * cot_f
    width = 1.5 * H

    # the plane runs from the toe to the bottom of the tension crack
    x_end = H * np.sqrt(cot_f * cot_p)
    z_end = x_end * np.tan(pp)
    x_min = -0.5 * H
    x_max = max(run + 1.5 * H, x_end + 0.5 * H)

    fig = go.Figure()
    for t in _ground_traces(H, face_dip, width, x_min, x_max):
        fig.add_trace(t)

    # joint (sliding) plane
    PX, PY = np.meshgrid(np.array([0.0, x_end]), np.array([0.0, width]))
    PZ = PX * np.tan(pp)
    fig.add_trace(_surface(PX, PY, PZ, "#d62728", 0.6,
                           f"Joint {jr['name']} (dip {jr['dip']:.0f} deg)"))

    # tension crack, a vertical plane at the back of the sliding block
    CX, CY = np.meshgrid(np.array([x_end, x_end]), np.array([0.0, width]))
    CZ = np.array([[z_end, H], [z_end, H]])
    fig.add_trace(_surface(CX, CY, CZ, "#ff7f0e", 0.5, "Tension crack"))

    _show(fig)
    st.caption("Schematic. The face is drawn facing left, with the strike "
               "along the horizontal axis. The red plane is the joint and "
               "the orange plane is the tension crack at the back of the "
               "sliding block. True compass directions are on the "
               "stereonet. Drag to rotate, scroll to zoom.")


# ---------------------------------------------------------------
# Soil mode: ground, layers, water table and critical slip surface
# ---------------------------------------------------------------
def soil_3d(layers, height, slope_deg, water_depth, best):
    st.subheader("3D view")
    if not HAS_PLOTLY:
        st.warning("Add the word plotly to requirements.txt to see the "
                   "3D view.")
        return

    H = height
    run = H / np.tan(np.radians(slope_deg))
    width = 1.5 * H
    x_min, x_max = -0.5 * H, run + 1.5 * H
    xc, yc, R = best["xc"], best["yc"], best["radius"]
    deepest = yc - R - 0.25 * H  # ignore planes far below the slip surface

    fig = go.Figure()
    for t in _ground_traces(H, slope_deg, width, x_min, x_max):
        fig.add_trace(t)

    def flat_plane(z_level, colour, opacity, name):
        """Horizontal plane that only exists below the ground surface."""
        if z_level >= H or z_level < deepest:
            return
        x_start = z_level / np.tan(np.radians(slope_deg)) if z_level > 0 \
            else x_min
        X, Y = np.meshgrid(np.array([x_start, x_max]),
                           np.array([0.0, width]))
        Z = np.full_like(X, z_level)
        fig.add_trace(_surface(X, Y, Z, colour, opacity, name))

    # layer boundaries (the last layer continues downward)
    palette = ["#8d6e63", "#6d4c41", "#5d4037", "#4e342e"]
    cum = 0.0
    for i, (_, row) in enumerate(layers.iterrows()):
        cum += row["thickness"]
        if i == len(layers) - 1:
            break
        flat_plane(H - cum, palette[i % len(palette)], 0.35,
                   f"Base of layer {i + 1}")

    # water table
    if water_depth is not None:
        flat_plane(H - water_depth, "#1f77b4", 0.35, "Water table")

    # critical slip surface, a cylinder section along strike
    sl = best["slices"]
    x0 = sl[0]["x"] - sl[0]["b"] / 2
    x1 = sl[-1]["x"] + sl[-1]["b"] / 2
    xs = np.linspace(x0, x1, 60)
    zs = yc - np.sqrt(np.clip(R**2 - (xs - xc) ** 2, 0, None))
    SX, SY = np.meshgrid(xs, np.array([0.0, width]))
    SZ = np.vstack([zs, zs])
    fig.add_trace(_surface(SX, SY, SZ, "#d62728", 0.7,
                           "Critical slip surface"))

    _show(fig)
    st.caption("Red is the critical slip surface from the analysis, brown "
               "planes are the bases of the soil layers, and blue is the "
               "water table. Drag to rotate, scroll to zoom.")


# ---------------------------------------------------------------
# Site map
# ---------------------------------------------------------------
def site_map(mode, fos_now, empty_note="Run a valid analysis first, then "
                                       "add the site."):
    st.subheader("Site map")
    if "sites" not in st.session_state:
        st.session_state["sites"] = []

    c1, c2, c3 = st.columns(3)
    with c1:
        name = st.text_input("Site name", placeholder="e.g. Site 1")
    with c2:
        lat = st.number_input("Latitude", -90.0, 90.0, value=None,
                              format="%.5f", placeholder="e.g. 6.60")
    with c3:
        lon = st.number_input("Longitude", -180.0, 180.0, value=None,
                              format="%.5f", placeholder="e.g. 0.47")

    b1, b2 = st.columns(2)
    with b1:
        add = st.button("Add current result to map")
    with b2:
        clear = st.button("Clear all sites")

    if clear:
        st.session_state["sites"] = []
    if add:
        if lat is None or lon is None:
            st.warning("Enter the latitude and longitude of the site.")
        elif fos_now is None:
            st.warning(empty_note)
        else:
            st.session_state["sites"].append({
                "Site": name.strip() or f"Site {len(st.session_state['sites']) + 1}",
                "Mode": mode.split()[0],
                "Factor of safety": round(float(fos_now), 3),
                "Status": "Stable" if fos_now >= 1.0 else "Unstable",
                "lat": lat,
                "lon": lon,
            })

    sites = pd.DataFrame(st.session_state["sites"])
    if sites.empty:
        if lat is not None and lon is not None:
            st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}))
        else:
            st.info("Enter a latitude and longitude to see the site on the "
                    "map. Saved sites appear here as well.")
    else:
        st.map(sites[["lat", "lon"]])
        st.dataframe(sites.rename(columns={"lat": "Latitude",
                                           "lon": "Longitude"}),
                     hide_index=True)
        st.download_button("Download sites (CSV)",
                           data=sites.to_csv(index=False),
                           file_name="sites.csv", mime="text/csv")
    st.caption("Sites are kept only while this page stays open. Download "
               "the CSV to keep them.")
