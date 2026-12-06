"""Patch kernels/pathtrace.wgsl into a root-count probe. run.sh calls this and restores the kernel
afterwards; by hand, undo with `git checkout -- crates/glint-shaders/wgsl/kernels/pathtrace.wgsl`.

Each pixel q < N_FLOOR · N_LIGHT starts its path on floor point f = q / N_LIGHT, pointing down, so
the first vertex is that floor point and the MNEE block runs there. Before the block's own random
light sample is used, the probe solves for its fixed light point l = q % N_LIGHT and writes:
  R = number of solver roots (mnee_solve(...).n),
  G = number of those chains MNEE would use: upward start direction, chain valid, reaching the
      light from below, and mnee_in_domain(jacobian) (visibility is not tested: the sphere is the
      only occluder and the chain's own segments are what the solver traced),
  B = 1 (marks a probed pixel; unprobed pixels stay 0).
With RC_MODE=phi it writes the first two root angles (9 if absent) and the arc limit phi_max
instead, to locate roots relative to the edge of the solver's arc.
The radiance of the path is replaced by this vector, so a 1-spp render returns it per pixel.
"""

import os
import sys

from points import N_LIGHT, floor_points, light_points, wgsl_array

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../crates/glint-shaders/wgsl/kernels/pathtrace.wgsl")


def main():
    phi_mode = "true" if os.environ.get("RC_MODE") == "phi" else "false"
    s = open(P).read()
    floor, light = floor_points(), light_points()

    def rep(a, b):
        nonlocal s
        if s.count(a) != 1:
            sys.exit(f"anchor not found exactly once: {a!r}")
        s = s.replace(a, b)

    arrays = wgsl_array("RC_FLOOR", floor) + wgsl_array("RC_LIGHT", light)
    rep("fn mis_power(", arrays + "\nfn mis_power(")
    rep(
        "    var org = camera.origin;\n",
        f"""    var org = camera.origin;
    let rc_q = pixel;
    let rc_on = rc_q < {len(floor)}u * {N_LIGHT}u;
    var rc_out = vec3<f32>(0.0);
    if (rc_on) {{
        let rc_f = RC_FLOOR[rc_q / {N_LIGHT}u];
        org = vec3<f32>(rc_f.x, 0.001, rc_f.y);
        dir = vec3<f32>(0.0, -1.0, 0.0);
    }}
""",
    )
    rep(
        "                let pl = mnee_plane(p, y, sc.xyz, sc.w);\n",
        f"""                if (rc_on && bounce == 0u) {{
                    let rc_l = RC_LIGHT[rc_q % {N_LIGHT}u];
                    let rc_y = vec3<f32>(rc_l.x, 2.0, rc_l.y);
                    let rc_x1 = vec3<f32>(RC_FLOOR[rc_q / {N_LIGHT}u].x, 0.0, RC_FLOOR[rc_q / {N_LIGHT}u].y);
                    let rc_pl = mnee_plane(rc_x1, rc_y, sc.xyz, sc.w);
                    var rc_n = 0u;
                    var rc_d = 0u;
                    if (rc_pl.ok) {{
                        let rc_r = mnee_solve(rc_x1, rc_y, sc.xyz, sc.w, smat.ior, rc_pl);
                        rc_n = rc_r.n;
                        for (var k = 0u; k < rc_r.n; k++) {{
                            let w1 = mnee_dir(rc_pl, rc_r.phi[k]);
                            if (w1.y <= 0.0) {{ continue; }}
                            let ch = mnee_trace(rc_x1, w1, sc.xyz, sc.w, smat.ior);
                            if (!ch.ok) {{ continue; }}
                            if (dot(nl, -normalize(rc_y - ch.x3)) <= 0.0) {{ continue; }}
                            let jac = mnee_jacobian(rc_x1, w1, sc.xyz, sc.w, smat.ior, rc_y, nl);
                            if (mnee_in_domain(jac)) {{ rc_d += 1u; }}
                        }}
                    }}
                    rc_out = vec3<f32>(f32(rc_n), f32(rc_d), 1.0);
                    if ({phi_mode}) {{
                        var rc_p0 = 9.0;
                        var rc_p1 = 9.0;
                        var rc_pm = -1.0;
                        if (rc_pl.ok) {{
                            let rc_r2 = mnee_solve(rc_x1, rc_y, sc.xyz, sc.w, smat.ior, rc_pl);
                            if (rc_r2.n > 0u) {{ rc_p0 = rc_r2.phi[0]; }}
                            if (rc_r2.n > 1u) {{ rc_p1 = rc_r2.phi[1]; }}
                            rc_pm = rc_pl.phi_max;
                        }}
                        rc_out = vec3<f32>(rc_p0, rc_p1, rc_pm);
                    }}
                }}
                let pl = mnee_plane(p, y, sc.xyz, sc.w);
""",
    )
    rep("    if (spectral) {\n        // Hero", "    if (rc_on) {\n        radiance = rc_out;\n    }\n    if (spectral) {\n        // Hero")
    open(P, "w").write(s)
    print(f"patched {P}: {len(floor)} floor points x {N_LIGHT} light points")


if __name__ == "__main__":
    main()
