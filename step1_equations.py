"""
Step 1: derive the flat FLRW equations of the nonminimal model and check them.

Action (signature -+++):
    S = int sqrt(-g) [ F(phi) R / (2 kappa^2) - (d phi)^2 / 2 - V(phi) ] + S_matter[g]

Nothing is solved numerically here. Each check computes "left side - right side"
with sympy, which must simplify to exactly 0.
F and V stay GENERAL functions, so the checks hold for any choice of them.
"""
import sympy as sp

# ----------------------------------------------------------------------
# 1. Symbols and functions
# ----------------------------------------------------------------------
t, x, y_, z = sp.symbols("t x y z")
coords = [t, x, y_, z]
kappa = sp.symbols("kappa", positive=True)

a = sp.Function("a", positive=True)(t)   # scale factor
phi = sp.Function("phi")(t)              # scalar field (homogeneous)
rho_m = sp.Function("rho_m")(t)          # matter density (p = 0)
rho_r = sp.Function("rho_r")(t)          # radiation density (p = rho/3)

f = sp.symbols("f")                      # dummy argument to differentiate F and V
F_of = sp.Function("F")(f)
V_of = sp.Function("V")(f)


def of_phi(expr):
    """Evaluate a function of the dummy f at f = phi(t)."""
    return expr.subs(f, phi).doit()


F, Fp, Fpp = of_phi(F_of), of_phi(F_of.diff(f)), of_phi(F_of.diff(f, 2))
V, Vp = of_phi(V_of), of_phi(V_of.diff(f))

# ----------------------------------------------------------------------
# 2. Geometry of the metric ds^2 = -dt^2 + a(t)^2 (dx^2 + dy^2 + dz^2)
# ----------------------------------------------------------------------
g = sp.diag(-1, a**2, a**2, a**2)
ginv = g.inv()
idx = range(4)

# Christoffel symbols, Gamma[l][m][n] = Gamma^l_{mn}
Gamma = [[[sp.simplify(sum(ginv[l, s] * (g[s, m].diff(coords[n])
                                         + g[s, n].diff(coords[m])
                                         - g[m, n].diff(coords[s]))
                           for s in idx) / 2)
           for n in idx] for m in idx] for l in idx]


def ricci(m, n):
    """Ricci tensor R_mn built from the Christoffel symbols."""
    return sp.simplify(sum(
        Gamma[l][m][n].diff(coords[l]) - Gamma[l][m][l].diff(coords[n])
        + sum(Gamma[l][l][s] * Gamma[s][m][n] - Gamma[l][n][s] * Gamma[s][m][l]
              for s in idx)
        for l in idx))


Ric = sp.Matrix(4, 4, ricci)
R = sp.simplify(sum(ginv[m, n] * Ric[m, n] for m in idx for n in idx))
G = Ric - g * R / 2                      # Einstein tensor


def nabla_nabla(s):
    """Second covariant derivative of a scalar: d_m d_n s - Gamma^l_mn d_l s."""
    return sp.Matrix(4, 4, lambda m, n: s.diff(coords[m], coords[n])
                     - sum(Gamma[l][m][n] * s.diff(coords[l]) for l in idx))


def box(s):
    """d'Alembertian: g^mn nabla_m nabla_n s."""
    H_s = nabla_nabla(s)
    return sum(ginv[m, n] * H_s[m, n] for m in idx for n in idx)


# ----------------------------------------------------------------------
# 3. Covariant equations
# ----------------------------------------------------------------------
dphi = [phi.diff(c) for c in coords]
dphi_sq = sum(ginv[m, n] * dphi[m] * dphi[n] for m in idx for n in idx)  # = -phidot^2

u = [-1, 0, 0, 0]                        # fluid 4-velocity u_mu (at rest)
p_r = rho_r / 3
T_matter = sp.Matrix(4, 4, lambda m, n:
                     (rho_m + rho_r + p_r) * u[m] * u[n] + p_r * g[m, n])
T_phi = sp.Matrix(4, 4, lambda m, n:
                  dphi[m] * dphi[n] - g[m, n] * (dphi_sq / 2 + V))

# Metric equation written as E_mn = 0
E = (F * G - kappa**2 * (T_matter + T_phi)
     - nabla_nabla(F) + g * box(F))

# Klein-Gordon equation, "R-form" (contains the Ricci scalar)
KG_R = box(phi) + Fp * R / (2 * kappa**2) - Vp

# Klein-Gordon equation, "Z-form" (R eliminated using the trace of E_mn)
Z = 1 + 3 * Fp**2 / (2 * kappa**2 * F)
K = Fp * (3 * Fpp + kappa**2) / (2 * kappa**2 * F)
Veff_p = Vp - Fp * (rho_m + 4 * V) / (2 * F)
KG_Z = Z * box(phi) + K * dphi_sq - Veff_p


# ----------------------------------------------------------------------
# 4. Checks
# ----------------------------------------------------------------------
def check(name, expr):
    """Print PASS if expr simplifies to zero, otherwise show what is left."""
    res = sp.simplify(sp.together(expr.doit()))
    print(f"[{'PASS' if res == 0 else 'FAIL'}] {name}")
    if res != 0:
        print("       leftover:", res)


H = a.diff(t) / a
pd, pdd = phi.diff(t), phi.diff(t, 2)

print("Ricci scalar R =", R)
check("(0) R = 6 (Hdot + 2 H^2)", R - 6 * (H.diff(t) + 2 * H**2))

# FLRW equations written by hand; compare with the components of E_mn
friedmann = (3 * F * H**2 + 3 * H * Fp * pd
             - kappa**2 * (rho_m + rho_r + pd**2 / 2 + V))
check("Friedmann eq. = E_00", E[0, 0] - friedmann)

accel = (-2 * F * H.diff(t) - 3 * F * H**2
         - kappa**2 * (p_r + pd**2 / 2 - V)
         - (Fp * pdd + Fpp * pd**2) - 2 * H * Fp * pd)
check("acceleration eq. = E_11 / a^2", E[1, 1] / a**2 - accel)

# (a) Z-form = R-form + F'/(2 kappa^2 F) * trace(E)
trace_E = sum(ginv[m, n] * E[m, n] for m in idx for n in idx)
check("(a) KG Z-form = KG R-form + trace",
      KG_Z - (KG_R + Fp / (2 * kappa**2 * F) * trace_E))


# (b) Bianchi identity: divergence of E_mn, component n = 0
def nabla_E(l, m, n):
    """Covariant derivative nabla_l E_mn."""
    return (E[m, n].diff(coords[l])
            - sum(Gamma[s][l][m] * E[s, n] + Gamma[s][l][n] * E[m, s] for s in idx))


div_E0 = sum(ginv[l, m] * nabla_E(l, m, 0) for l in idx for m in idx)
conservation = (rho_m.diff(t) + 3 * H * rho_m
                + rho_r.diff(t) + 3 * H * (rho_r + p_r))
check("(b) Bianchi identity",
      div_E0 - (-kappa**2 * pd * KG_R + kappa**2 * conservation))

# ----------------------------------------------------------------------
# 5. The first-order system in N = ln a (kappa = 1), used in step 2
# ----------------------------------------------------------------------
N = sp.symbols("N")
ph, yv = sp.symbols("phi y")             # y = dphi/dN, so phidot = H*y
rm0, rr0 = sp.symbols("rho_m0 rho_r0", positive=True)

rm = rm0 * sp.exp(-3 * N)                # conservation already solved
rr = rr0 * sp.exp(-4 * N)
Fn = sp.Function("F")(ph)
Vn = sp.Function("V")(ph)
F1, F2, V1 = Fn.diff(ph), Fn.diff(ph, 2), Vn.diff(ph)

D = 3 * Fn + 3 * F1 * yv - yv**2 / 2
H2 = (rm + rr + Vn) / D                  # Friedmann solved for H^2
Hn = sp.sqrt(H2)
phidot = Hn * yv

Zn = 1 + 3 * F1**2 / (2 * Fn)
Kn = F1 * (3 * F2 + 1) / (2 * Fn)
Veff_n = V1 - F1 * (rm + 4 * Vn) / (2 * Fn)

# On FLRW: box(phi) = -(phiddot + 3 H phidot) and (d phi)^2 = -phidot^2
phiddot = -3 * Hn * phidot - (Kn * phidot**2 + Veff_n) / Zn
Hdot = (Vn - rr / 3 - phidot**2 / 2 - 3 * Fn * H2
        - F1 * phiddot - F2 * phidot**2 - 2 * Hn * F1 * phidot) / (2 * Fn)

dphi_dN = yv
dy_dN = (phiddot - Hdot * yv) / H2

# (c) d(H^2)/dN from the constraint must equal 2 Hdot from the acceleration eq.
dH2_dN = H2.diff(N) + H2.diff(ph) * dphi_dN + H2.diff(yv) * dy_dN
check("(c) N-system conserves the Friedmann constraint", dH2_dN - 2 * Hdot)

# (d) LambdaCDM limit: F = 1, V = V0 (constant), field at rest
V0 = sp.symbols("V0", positive=True)


def lcdm(expr):
    return expr.subs({Fn: 1, Vn: V0}).doit().subs(yv, 0)


check("(d) LCDM: field stays at rest (dy/dN = 0)", lcdm(dy_dN))
check("(d) LCDM: H^2 = (rho_m + rho_r + V0)/3", lcdm(H2) - (rm + rr + V0) / 3)