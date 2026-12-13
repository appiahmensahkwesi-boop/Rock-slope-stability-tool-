import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    import mplstereonet
    HAS_STEREONET = True
except ImportError:
    HAS_STEREONET = False

GAMMA_W = 9.81  # unit weight of water, kN/m3


# ---------------------------------------------------------------
# ROCK MODE: calculations
# ---------------------------------------------------------------
def angle_diff(a, b):
    """Smallest difference between two directions in degrees."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def rock_validate(face_dip, face_dir, joint_dip, joint_dir, height,
                  gamma, cohesion, phi, water_ratio):
    """Return a list of error messages. Empty list means valid."""
    errors = []
    if not 0 < face_dip <= 90:
        errors.append("Face dip must be between 0 and 90 degrees.")
    if not 0 < joint_dip <= 90:
        errors.append("Joint dip must be between 0 and 90 degrees.")
    if not 0 <= face_dir <= 360:
        errors.append("Face dip direction must be between 0 and 360 degrees.")
    if not 0 <= joint_dir <= 360:
        errors.append("Joint dip direction must be between 0 and 360 degrees.")
    if height <= 0:
        errors.append("Slope height must be greater than zero.")
    if gamma <= 0:
        errors.append("Unit weight must be greater than zero.")
    if cohesion < 0:
        errors.append("Cohesion cannot be negative.")
    if not 0 <= phi < 90:
        errors.append("Friction angle must be between 0 and 90 degrees.")
    if not 0 <= water_ratio <= 1:
        errors.append("Water ratio must be between 0 and 1.")
    if not errors and joint_dip >= face_dip:
        errors.append("Joint dip must be less than the face dip, or the "
                      "plane cannot daylight in the slope face.")
    return errors


def rock_kinematic(face_dip, face_dir, joint_dip, joint_dir, phi, tol=20):
    """Planar failure kinematic check. Returns (possible, checks)."""
    diff = angle_diff(face_dir, joint_dir)
    c1 = diff <= tol
    c2 = joint_dip < face_dip
    c3 = joint_dip > phi
    checks = [
        (f"Joint dip direction within {tol} deg of face", c1,
         f"difference = {diff:.1f} deg"),
        ("Joint daylights in the face (joint dip < face dip)", c2,
         f"{joint_dip:.1f} < {face_dip:.1f}"),
        ("Joint dip exceeds friction angle", c3,
         f"{joint_dip:.1f} > {phi:.1f}"),
    ]
    return (c1 and c2 and c3), checks


def rock_planar_fos(height, face_dip, joint_dip, gamma, cohesion, phi,
                    water_ratio=0.0):
    """Planar failure, upper slope horizontal, tension crack in the upper
    slope (Hoek and Bray). Returns (fos, steps).
    steps = list of (label, formula, value)."""
    H = height
    pf = np.radians(face_dip)
    pp = np.radians(joint_dip)
    ph = np.radians(phi)
    cot_f = 1 / np.tan(pf)
    cot_p = 1 / np.tan(pp)
    steps = []

    b = H * (np.sqrt(cot_f * cot_p) - cot_f)
    steps.append(("Crack distance behind crest, b",
                  "b = H (sqrt(cot psi_f * cot psi_p) - cot psi_f)",
                  f"{b:.3f} m"))

    z = H * (1 - np.sqrt(cot_f * np.tan(pp)))
    steps.append(("Tension crack depth, z",
                  "z = H (1 - sqrt(cot psi_f * tan psi_p))",
                  f"{z:.3f} m"))

    zw = water_ratio * z
    steps.append(("Water depth in crack, zw", "zw = ratio * z",
                  f"{zw:.3f} m"))

    A = (H - z) / np.sin(pp)
    steps.append(("Sliding plane length, A", "A = (H - z) / sin psi_p",
                  f"{A:.3f} m"))

    W = 0.5 * gamma * H**2 * ((1 - (z / H)**2) * cot_p - cot_f)
    steps.append(("Block weight per metre, W",
                  "W = 0.5 gamma H^2 ((1 - (z/H)^2) cot psi_p - cot psi_f)",
                  f"{W:.2f} kN/m"))

    U = 0.5 * GAMMA_W * zw * A
    V = 0.5 * GAMMA_W * zw**2
    steps.append(("Uplift on plane, U", "U = 0.5 gamma_w zw A",
                  f"{U:.2f} kN/m"))
    steps.append(("Thrust in crack, V", "V = 0.5 gamma_w zw^2",
                  f"{V:.2f} kN/m"))

    resisting = cohesion * A + (W * np.cos(pp) - U - V * np.sin(pp)) * np.tan(ph)
    driving = W * np.sin(pp) + V * np.cos(pp)
    steps.append(("Resisting force, R",
                  "R = cA + (W cos psi_p - U - V sin psi_p) tan phi",
                  f"{resisting:.2f} kN/m"))
    steps.append(("Driving force, D",
                  "D = W sin psi_p + V cos psi_p",
                  f"{driving:.2f} kN/m"))

    fos = resisting / driving if driving > 0 else float("inf")
    steps.append(("Factor of safety", "FoS = R / D", f"{fos:.3f}"))
    return fos, steps


def rock_monte_carlo(height, face_dip, joint_dip, gamma, c_mean, c_sd,
                     phi_mean, phi_sd, water_ratio, n=2000, seed=1):
    """Probability of failure from random cohesion and friction."""
    rng = np.random.default_rng(seed)
    cs = np.clip(rng.normal(c_mean, c_sd, n), 0, None)
    phis = np.clip(rng.normal(phi_mean, phi_sd, n), 0.1, 89)
    out = np.array([rock_planar_fos(height, face_dip, joint_dip, gamma,
                                    c, p, water_ratio)[0]
                    for c, p in zip(cs, phis)])
    return out, float(np.mean(out < 1))


# ---------------------------------------------------------------
# SOIL MODE: calculations
# ---------------------------------------------------------------
def soil_validate(layers, height, slope_deg, water_depth):
    """layers = DataFrame with thickness, unit_weight, cohesion, phi."""
    errors = []
    if height <= 0:
        errors.append("Slope height must be greater than zero.")
    if not 5 <= slope_deg <= 85:
        errors.append("Slope angle must be between 5 and 85 degrees.")
    if len(layers) == 0:
        errors.append("Add at least one soil layer.")
        return errors
    if (layers["thickness"] <= 0).any():
        errors.append("Every layer thickness must be greater than zero.")
    if (layers["unit_weight"] <= 0).any():
        errors.append("Every unit weight must be greater than zero.")
    if (layers["cohesion"] < 0).any():
        errors.append("Cohesion cannot be negative.")
    if ((layers["phi"] < 0) | (layers["phi"] >= 90)).any():
        errors.append("Friction angle must be between 0 and 90 degrees.")
    if water_depth is not None and water_depth < 0:
        errors.append("Water table depth cannot be negative.")
    return errors


def ground_y(x, height, slope_deg, toe_x=0.0):
    """Ground surface elevation. Toe at (toe_x, 0), crest at height H."""
    run = height / np.tan(np.radians(slope_deg))
    if x <= toe_x:
        return 0.0
    if x >= toe_x + run:
        return height
    return (x - toe_x) * np.tan(np.radians(slope_deg))


def layer_at_depth(layers, depth_below_ground_top):
    """Return the row for the layer at a depth measured from the top of
    the crest ground. Below the last layer, the last layer continues."""
    cum = 0.0
    for _, row in layers.iterrows():
        cum += row["thickness"]
        if depth_below_ground_top <= cum:
            return row
    return layers.iloc[-1]


def make_slices(layers, height, slope_deg, xc, yc, radius, water_depth,
                n_slices=20):
    """Cut the circle into vertical slices. Returns a list of dicts, or None
    if the circle does not cross the slope properly.
    Water table is a horizontal line at depth water_depth below the crest
    (elevation = height - water_depth)."""
    xs = np.linspace(xc - radius, xc + radius, 2000)
    ys_circle = yc - np.sqrt(np.clip(radius**2 - (xs - xc)**2, 0, None))
    ys_ground = np.array([ground_y(x, height, slope_deg) for x in xs])
    inside = (ys_circle < ys_ground) & (np.abs(xs - xc) < radius)
    if inside.sum() < 5:
        return None
    x_start, x_end = xs[inside][0], xs[inside][-1]
    if x_end - x_start < 0.5:
        return None
    edges = np.linspace(x_start, x_end, n_slices + 1)
    slices = []
    water_elev = height - water_depth if water_depth is not None else None
    for i in range(n_slices):
        xm = 0.5 * (edges[i] + edges[i + 1])
        b = edges[i + 1] - edges[i]
        y_top = ground_y(xm, height, slope_deg)
        dx = xm - xc
        if abs(dx) >= radius:
            return None
        y_base = yc - np.sqrt(radius**2 - dx**2)
        h = y_top - y_base
        if h <= 0:
            continue
        alpha = np.arcsin(dx / radius)  # base angle, positive downslope
        weight = 0.0
        for k in range(10):
            ya = y_base + h * k / 10
            yb = y_base + h * (k + 1) / 10
            ym = 0.5 * (ya + yb)
            depth = height - ym
            row = layer_at_depth(layers, max(depth, 0))
            weight += row["unit_weight"] * (yb - ya) * b
        base_row = layer_at_depth(layers, max(height - y_base, 0))
        if water_elev is not None and y_base < water_elev:
            u = GAMMA_W * (water_elev - y_base)
        else:
            u = 0.0
        slices.append(dict(x=xm, b=b, h=h, alpha=alpha, W=weight,
                           c=base_row["cohesion"],
                           phi=base_row["phi"], u=u,
                           l=b / np.cos(alpha)))
    if len(slices) < 3:
        return None
    return slices


def fellenius_fos(slices):
    """Ordinary method of slices."""
    resisting = 0.0
    driving = 0.0
    for s in slices:
        phi = np.radians(s["phi"])
        N_eff = s["W"] * np.cos(s["alpha"]) - s["u"] * s["l"]
        resisting += s["c"] * s["l"] + max(N_eff, 0) * np.tan(phi)
        driving += s["W"] * np.sin(s["alpha"])
    return resisting / driving if driving > 0 else float("inf")


def bishop_fos(slices, tol=1e-4, max_iter=50):
    """Bishop simplified method, solved by iteration."""
    driving = sum(s["W"] * np.sin(s["alpha"]) for s in slices)
    if driving <= 0:
        return float("inf")
    fos = fellenius_fos(slices)
    if not np.isfinite(fos) or fos <= 0:
        fos = 1.0
    for _ in range(max_iter):
        total = 0.0
        for s in slices:
            phi = np.radians(s["phi"])
            m_alpha = np.cos(s["alpha"]) + np.sin(s["alpha"]) * np.tan(phi) / fos
            if m_alpha <= 0.05:
                m_alpha = 0.05
            total += (s["c"] * s["b"]
                      + (s["W"] - s["u"] * s["b"]) * np.tan(phi)) / m_alpha
        new_fos = total / driving
        if abs(new_fos - fos) < tol:
            return new_fos
        fos = new_fos
    return fos


def soil_search(layers, height, slope_deg, water_depth, n_slices=20,
                n_centres=9, n_radii=9):
    """Grid search for the lowest Bishop factor of safety.
    Returns dict with the critical circle, or None."""
    run = height / np.tan(np.radians(slope_deg))
    best = None
    xs = np.linspace(-0.5 * height, run + 1.0 * height, n_centres)
    ys = np.linspace(1.1 * height, 3.0 * height, n_centres)
    for xc in xs:
        for yc in ys:
            r_min = max(yc - height, 0.5 * height)
            r_max = yc + 0.5 * height
            for radius in np.linspace(r_min, r_max, n_radii):
                sl = make_slices(layers, height, slope_deg, xc, yc, radius,
                                 water_depth, n_slices)
                if sl is None:
                    continue
                f = bishop_fos(sl)
                if np.isfinite(f) and (best is None or f < best["fos_bishop"]):
                    best = dict(xc=xc, yc=yc, radius=radius,
                                fos_bishop=f,
                                fos_fellenius=fellenius_fos(sl),
                                slices=sl)
    return best


def soil_steps(best):
    """Calculation steps for the critical circle: slice table and totals."""
    rows = []
    for i, s in enumerate(best["slices"], start=1):
        phi = np.radians(s["phi"])
        rows.append({
            "Slice": i,
            "Width b (m)": round(s["b"], 3),
            "Height h (m)": round(s["h"], 3),
            "Weight W (kN/m)": round(s["W"], 2),
            "Base angle (deg)": round(np.degrees(s["alpha"]), 2),
            "Base length l (m)": round(s["l"], 3),
            "c (kPa)": s["c"],
            "phi (deg)": s["phi"],
            "Pore pressure u (kPa)": round(s["u"], 2),
            "W sin(alpha)": round(s["W"] * np.sin(s["alpha"]), 2),
            "c l + (W cos a - u l) tan phi": round(
                s["c"] * s["l"]
                + max(s["W"] * np.cos(s["alpha"]) - s["u"] * s["l"], 0)
                * np.tan(phi), 2),
        })
    df = pd.DataFrame(rows)
    formulas = [
        ("Fellenius",
         "FoS = sum[c l + (W cos a - u l) tan phi] / sum[W sin a]",
         f"{best['fos_fellenius']:.3f}"),
        ("Bishop simplified",
         "FoS = sum[(c b + (W - u b) tan phi) / m_a] / sum[W sin a], "
         "m_a = cos a + sin a tan phi / FoS",
         f"{best['fos_bishop']:.3f}"),
    ]
    return df, formulas


def soil_monte_carlo(layers, height, slope_deg, water_depth, best,
                     cv=0.2, n=300, seed=1):
    """Probability of failure on the critical circle with c and phi varied
    by a coefficient of variation (default 20 percent)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sl = []
        for s in best["slices"]:
            t = dict(s)
            out_c = max(rng.normal(s["c"], cv * s["c"]), 0)
            out_phi = float(np.clip(rng.normal(s["phi"], cv * s["phi"]),
                                    0, 89))
            t["c"], t["phi"] = out_c, out_phi
            sl.append(t)
        out.append(bishop_fos(sl))
    out = np.array(out)
    return out, float(np.mean(out < 1))

# ---------------------------------------------------------------
# APP
# ---------------------------------------------------------------
st.set_page_config(page_title="Slope Stability Tool", layout="wide")
st.title("Slope Stability Tool")
st.caption("Limit equilibrium analysis for rock and soil slopes. "
           "Preliminary checks only, not a replacement for a full site "
           "assessment.")

mode = st.sidebar.radio("Analysis mode", ["Rock (discontinuities)",
                                          "Soil (layers)"])


def report_download(name, text):
    st.download_button("Download report (text)", data=text,
                       file_name=name, mime="text/plain")


# ===============================================================
# ROCK MODE
# ===============================================================
if mode.startswith("Rock"):
    st.sidebar.header("Slope")
    face_dip = st.sidebar.number_input("Face dip (deg)", 1.0, 90.0, 60.0)
    face_dir = st.sidebar.number_input("Face dip direction (deg)",
                                       0.0, 360.0, 120.0)
    height = st.sidebar.number_input("Slope height (m)", 0.1, 500.0, 20.0)
    gamma = st.sidebar.number_input("Rock unit weight (kN/m3)", 1.0, 40.0,
                                    26.0)
    st.sidebar.header("Strength and water")
    cohesion = st.sidebar.number_input("Joint cohesion (kPa)", 0.0, 2000.0,
                                       10.0)
    phi = st.sidebar.number_input("Joint friction angle (deg)", 0.0, 89.0,
                                  30.0)
    water_ratio = st.sidebar.slider("Water in tension crack (fraction of "
                                    "crack depth)", 0.0, 1.0, 0.0, 0.05)

    tab_in, tab_res, tab_steps, tab_sens, tab_rep = st.tabs(
        ["Joint worksheet", "Results and stereonet", "Calculation steps",
         "Sensitivity and probability", "Report"])

    with tab_in:
        st.subheader("Joint worksheet")
        st.write("Edit the table, add rows, or upload a CSV or Excel file "
                 "with columns dip and dip_direction (optional name).")
        up = st.file_uploader("Upload joints", type=["csv", "xlsx"])
        if up is not None:
            joints = (pd.read_csv(up) if up.name.endswith(".csv")
                      else pd.read_excel(up))
        else:
            joints = pd.DataFrame({"name": ["J1", "J2", "J3"],
                                   "dip": [40.0, 55.0, 25.0],
                                   "dip_direction": [125.0, 110.0, 200.0]})
        joints = st.data_editor(joints, num_rows="dynamic",
                                use_container_width=True)

    results = []
    all_errors = []
    for i, r in joints.iterrows():
        try:
            jd, jdir = float(r["dip"]), float(r["dip_direction"])
        except Exception:
            all_errors.append(f"Row {i + 1}: dip and dip_direction must "
                              "be numbers.")
            continue
        nm = str(r.get("name", f"J{i + 1}"))
        errs = rock_validate(face_dip, face_dir, jd, jdir, height, gamma,
                             cohesion, phi, water_ratio)
        possible, checks = rock_kinematic(face_dip, face_dir, jd, jdir, phi)
        if errs:
            results.append(dict(name=nm, dip=jd, dip_dir=jdir,
                                possible=possible, fos=None,
                                note="; ".join(errs), steps=None,
                                checks=checks))
            continue
        fos, steps = rock_planar_fos(height, face_dip, jd, gamma, cohesion,
                                     phi, water_ratio)
        results.append(dict(name=nm, dip=jd, dip_dir=jdir,
                            possible=possible, fos=fos, note="",
                            steps=steps, checks=checks))

    with tab_res:
        for e in all_errors:
            st.error(e)
        if results:
            table = pd.DataFrame([{
                "Joint": r["name"], "Dip": r["dip"],
                "Dip direction": r["dip_dir"],
                "Planar failure possible": "Yes" if r["possible"] else "No",
                "Factor of safety": (round(r["fos"], 3)
                                     if r["fos"] is not None else None),
                "Note": r["note"]} for r in results])
            st.dataframe(table, use_container_width=True)
            buf = io.BytesIO()
            table.to_excel(buf, index=False)
            st.download_button("Download results (Excel)",
                               data=buf.getvalue(),
                               file_name="rock_results.xlsx")
        if HAS_STEREONET and results:
            fig = plt.figure(figsize=(5, 5))
            ax = fig.add_subplot(111, projection="stereonet")
            ax.plane(face_dir - 90, face_dip, "b-", label="Slope face")
            for r in results:
                ax.pole(r["dip_dir"] - 90, r["dip"], "ro")
                ax.plane(r["dip_dir"] - 90, r["dip"], "k-", alpha=0.4)
            ax.grid(True)
            ax.legend(loc="lower left")
            st.pyplot(fig)
            st.caption("Great circles are the joint planes, red dots are "
                       "their poles. The blue curve is the slope face.")
        elif not HAS_STEREONET:
            st.warning("Install mplstereonet to see the stereonet.")

    with tab_steps:
        for r in results:
            with st.expander(f"{r['name']}: kinematic check and steps"):
                for label, ok, detail in r["checks"]:
                    st.write(("PASS " if ok else "FAIL ") + label
                             + f" ({detail})")
                if r["steps"]:
                    st.table(pd.DataFrame(r["steps"],
                                          columns=["Step", "Formula",
                                                   "Value"]))
                else:
                    st.error(r["note"])

    with tab_sens:
        ok_rows = [r for r in results if r["fos"] is not None]
        if ok_rows:
            pick = st.selectbox("Joint", [r["name"] for r in ok_rows])
            jr = next(r for r in ok_rows if r["name"] == pick)
            phis = np.arange(5, 61, 5)
            fos_phi = [rock_planar_fos(height, face_dip, jr["dip"], gamma,
                                       cohesion, p, water_ratio)[0]
                       for p in phis]
            ratios = np.linspace(0, 1, 11)
            fos_w = [rock_planar_fos(height, face_dip, jr["dip"], gamma,
                                     cohesion, phi, w)[0] for w in ratios]
            c1, c2 = st.columns(2)
            f1, a1 = plt.subplots()
            a1.plot(phis, fos_phi)
            a1.axhline(1, color="r", ls="--")
            a1.set_xlabel("Friction angle (deg)")
            a1.set_ylabel("Factor of safety")
            c1.pyplot(f1)
            f2, a2 = plt.subplots()
            a2.plot(ratios, fos_w)
            a2.axhline(1, color="r", ls="--")
            a2.set_xlabel("Water depth ratio in crack")
            a2.set_ylabel("Factor of safety")
            c2.pyplot(f2)
            st.subheader("Probability of failure (Monte Carlo)")
            c_sd = st.number_input("Cohesion standard deviation (kPa)",
                                   0.0, 500.0, max(cohesion * 0.2, 0.0))
            p_sd = st.number_input("Friction angle standard deviation "
                                   "(deg)", 0.0, 30.0, 3.0)
            if st.button("Run Monte Carlo", key="rock_mc"):
                dist, pf = rock_monte_carlo(height, face_dip, jr["dip"],
                                            gamma, cohesion, c_sd, phi,
                                            p_sd, water_ratio)
                st.metric("Probability of failure", f"{pf * 100:.1f} %")
                f3, a3 = plt.subplots()
                a3.hist(np.clip(dist, 0, 5), bins=40)
                a3.axvline(1, color="r", ls="--")
                a3.set_xlabel("Factor of safety")
                st.pyplot(f3)

    with tab_rep:
        lines = ["ROCK SLOPE REPORT", "",
                 f"Face dip {face_dip} deg, direction {face_dir} deg",
                 f"Height {height} m, unit weight {gamma} kN/m3",
                 f"Cohesion {cohesion} kPa, friction {phi} deg, "
                 f"water ratio {water_ratio}", ""]
        for r in results:
            lines.append(f"Joint {r['name']}: dip {r['dip']}, direction "
                         f"{r['dip_dir']}, planar possible: "
                         f"{'yes' if r['possible'] else 'no'}")
            if r["steps"]:
                for label, formula, val in r["steps"]:
                    lines.append(f"   {label}: {formula} = {val}")
            else:
                lines.append(f"   {r['note']}")
            lines.append("")
        text = "\n".join(lines)
        st.text(text)
        report_download("rock_report.txt", text)


# ===============================================================
# SOIL MODE
# ===============================================================
else:
    st.sidebar.header("Slope")
    height = st.sidebar.number_input("Slope height (m)", 0.5, 200.0, 10.0)
    slope_deg = st.sidebar.number_input("Slope angle (deg)", 5.0, 85.0, 35.0)
    use_water = st.sidebar.checkbox("Water table present", value=True)
    water_depth = (st.sidebar.number_input("Water table depth below crest "
                                           "(m)", 0.0, 200.0, 5.0)
                   if use_water else None)
    n_slices = st.sidebar.slider("Number of slices", 10, 40, 20)

    tab_in, tab_res, tab_steps, tab_sens, tab_rep = st.tabs(
        ["Layer worksheet", "Results and slip circle", "Calculation steps",
         "Sensitivity and probability", "Report"])

    with tab_in:
        st.subheader("Soil layer worksheet (top layer first)")
        st.write("Edit the table, add rows, or upload a CSV or Excel file "
                 "with columns thickness, unit_weight, cohesion and "
                 "phi. The last layer continues downward.")
        up = st.file_uploader("Upload layers", type=["csv", "xlsx"])
        if up is not None:
            layers = (pd.read_csv(up) if up.name.endswith(".csv")
                      else pd.read_excel(up))
        else:
            layers = pd.DataFrame({"thickness": [4.0, 20.0],
                                   "unit_weight": [18.0, 19.0],
                                   "cohesion": [8.0, 15.0],
                                   "phi": [25.0, 30.0]})
        layers = st.data_editor(layers, num_rows="dynamic",
                                use_container_width=True)

    errors = []
    best = None
    try:
        layers = layers.astype(float)
        errors = soil_validate(layers, height, slope_deg, water_depth)
    except Exception:
        errors = ["Layer table must contain numbers only."]
    if not errors:
        with st.spinner("Searching slip circles..."):
            best = soil_search(layers, height, slope_deg, water_depth,
                               n_slices)

    with tab_res:
        for e in errors:
            st.error(e)
        if not errors and best is None:
            st.warning("No valid slip circle found. Check the geometry.")
        if best is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Bishop FoS", f"{best['fos_bishop']:.3f}")
            c2.metric("Fellenius FoS", f"{best['fos_fellenius']:.3f}")
            c3.metric("Status", "Stable" if best["fos_bishop"] >= 1.0
                      else "Unstable")
            run = height / np.tan(np.radians(slope_deg))
            fig, ax = plt.subplots(figsize=(8, 5))
            gx = np.array([-0.5 * height, 0, run, run + 1.5 * height])
            gy = np.array([0, 0, height, height])
            ax.plot(gx, gy, "k-", lw=2)
            depth = 0.0
            for _, row in layers.iterrows():
                depth += row["thickness"]
                ax.plot([gx[0], gx[-1]], [height - depth] * 2, "--",
                        color="gray", lw=0.8)
            if water_depth is not None:
                ax.plot([gx[0], gx[-1]], [height - water_depth] * 2,
                        "b-", lw=1.2, label="Water table")
            th = np.linspace(0, 2 * np.pi, 400)
            cx = best["xc"] + best["radius"] * np.cos(th)
            cy = best["yc"] + best["radius"] * np.sin(th)
            gyc = np.array([ground_y(x, height, slope_deg) for x in cx])
            mask = (cy < gyc) & (cy < best["yc"])
            ax.plot(cx[mask], cy[mask], "r-", lw=2, label="Critical circle")
            ax.plot(best["xc"], best["yc"], "r+")
            ax.set_aspect("equal")
            ax.set_ylim(-0.6 * height, 2.2 * height)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("Elevation (m)")
            ax.legend()
            st.pyplot(fig)

    with tab_steps:
        if best is None:
            st.info("Run a valid analysis first.")
        else:
            df, formulas = soil_steps(best)
            st.write(f"Critical circle: centre ({best['xc']:.2f}, "
                     f"{best['yc']:.2f}) m, radius {best['radius']:.2f} m.")
            st.dataframe(df, use_container_width=True)
            st.table(pd.DataFrame(formulas,
                                  columns=["Method", "Formula", "FoS"]))

    with tab_sens:
        if best is None:
            st.info("Run a valid analysis first.")
        else:
            def fos_with(layers_mod, wd):
                sl = make_slices(layers_mod, height, slope_deg, best["xc"],
                                 best["yc"], best["radius"], wd, n_slices)
                return bishop_fos(sl) if sl else np.nan

            scales = np.linspace(0.5, 1.5, 11)
            f_phi = []
            f_c = []
            for s in scales:
                lp = layers.copy()
                lp["phi"] = np.degrees(np.arctan(np.tan(np.radians(
                    lp["phi"])) * s))
                f_phi.append(fos_with(lp, water_depth))
                lc = layers.copy()
                lc["cohesion"] = lc["cohesion"] * s
                f_c.append(fos_with(lc, water_depth))
            c1, c2 = st.columns(2)
            a, ax1 = plt.subplots()
            ax1.plot(scales, f_phi, label="tan(phi) scaled")
            ax1.plot(scales, f_c, label="cohesion scaled")
            ax1.axhline(1, color="r", ls="--")
            ax1.set_xlabel("Strength multiplier")
            ax1.set_ylabel("Bishop FoS")
            ax1.legend()
            c1.pyplot(a)
            depths = np.linspace(0, height * 2, 11)
            f_w = [fos_with(layers, d) for d in depths]
            b, ax2 = plt.subplots()
            ax2.plot(depths, f_w)
            ax2.axhline(1, color="r", ls="--")
            ax2.set_xlabel("Water table depth below crest (m)")
            ax2.set_ylabel("Bishop FoS")
            c2.pyplot(b)
            st.subheader("Probability of failure (Monte Carlo)")
            cv = st.slider("Coefficient of variation of c and phi", 0.05,
                           0.5, 0.2, 0.05)
            if st.button("Run Monte Carlo", key="soil_mc"):
                dist, pf = soil_monte_carlo(layers, height, slope_deg,
                                            water_depth, best, cv)
                st.metric("Probability of failure", f"{pf * 100:.1f} %")
                f3, a3 = plt.subplots()
                a3.hist(np.clip(dist, 0, 5), bins=40)
                a3.axvline(1, color="r", ls="--")
                a3.set_xlabel("Bishop FoS")
                st.pyplot(f3)

    with tab_rep:
        if best is None:
            st.info("Run a valid analysis first.")
        else:
            df, formulas = soil_steps(best)
            lines = ["SOIL SLOPE REPORT", "",
                     f"Height {height} m, slope angle {slope_deg} deg",
                     f"Water table depth: {water_depth}",
                     f"Slices: {n_slices}", "", "Layers:",
                     layers.to_string(index=False), "",
                     f"Critical circle: centre ({best['xc']:.2f}, "
                     f"{best['yc']:.2f}), radius {best['radius']:.2f} m",
                     ""]
            for m, f, v in formulas:
                lines.append(f"{m}: {f} = {v}")
            lines += ["", "Slice table:", df.to_string(index=False)]
            text = "\n".join(lines)
            st.text(text)
            report_download("soil_report.txt", text)
# ===============================================================
# 3D VIEW AND SITE MAP
# ===============================================================
from extras import rock_3d, soil_3d, site_map

st.divider()
tab_3d, tab_map = st.tabs(["3D view", "Site map"])
with tab_3d:
    if mode.startswith("Rock"):
        rock_3d(face_dip, height, results)
    elif best is not None:
        soil_3d(layers, height, slope_deg, water_depth, best)
    else:
        st.info("Run a valid soil analysis first.")
with tab_map:
    if mode.startswith("Rock"):
        ok = [r["fos"] for r in results if r["fos"] is not None]
        fos_now = min(ok) if ok else None
    else:
        fos_now = best["fos_bishop"] if best is not None else None
    site_map(mode, fos_now)
