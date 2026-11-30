"""11.25: 11.20 forecasts with N_eff = 3.046 neutrinos and the CMB f_NL convention.

Changes relative to forecast_1120.py (everything else is identical):
1. CLASS uses N_ur = 2.0328 with the 0.06 eV massive state, so N_eff = 3.046 as in
   CAMB (2.046 massless + 1 massive). 11.20 kept the default massless species
   (N_eff = 4.057, sigma8 = 0.754).
2. The f_NL derivative uses D_md = g0 D_0 (D_md = a in matter domination), i.e. the
   CMB convention of the Planck prior. 11.20 used D_0(0) = 1 (LSS convention).
Both are Config switches: class_n_ur=None and fnl_convention="LSS" restore 11.20.

Execution settings change only the speed, never the forecasts:
- BLAS/OpenMP threads are limited to Config.blas_threads; idle MKL threads would
  otherwise spin on every core after each Fisher product.
- Gauss-Legendre nodes are cached instead of recomputed for every segment.
- run_fisher_only evaluates both analytic denominators, P_HI**2 and (P_HI + P_N)**2, on
  the same modes and derivatives in one pass and saves the denominator comparison, so
  compare_fisher_denominators reads it instead of integrating everything again.
- Redshift nodes run in Config.n_workers spawned processes (1 = serial); every sum keeps
  the serial order.

The notebook is the user-facing entry point.  This module keeps the numerical
implementation importable for verification and avoids rerunning CLASS for every
redshift bin.  All wavenumbers here are comoving Mpc^-1; temperatures are mK.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import contextlib
import copy
from dataclasses import asdict, dataclass, replace
import functools
import hashlib
import io
import inspect
import json
import multiprocessing
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace
import warnings

import joblib
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator, RectBivariateSpline, interp1d
from classy import Class
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RESEARCH_ROOT = ROOT.parent
BAO_ROOT = RESEARCH_ROOT.parent / "bao21cm-master/bao21cm-master"
NOISE_ROOT = Path("/mnt/xiaodong/luantch/LSS21cm_freeloadXD/PosiRestore/FisherMess/noise_hkl")
if str(BAO_ROOT) not in sys.path:
    sys.path.insert(0, str(BAO_ROOT))
from radiofisher import baofisher_k as bf, experiments as ex

SURVEYS = ["ska_mid1_interferom", "chime_icyl", "hirax_interferom",
           "tianlai_icyl", "meerkat_b1_interferom"]
PARAMETERS = ["lnA", "Omega_m", "omega_b", "omega_cdm", "n_s", "w0", "f_NL"]
FIDUCIAL = dict(lnA=float(np.log(2.1e-9)), Omega_m=.3153, omega_b=.02237,
                omega_cdm=.1200, n_s=.9649, w0=-1., f_NL=0.)
ANALYTIC_DENOMINATOR = "P_HI**2"
TOTAL_DENOMINATOR = "P_HI**2 + P_HI**2 * A_noise_conditional"


@dataclass(frozen=True)
class Config:
    delta_z: float = .01
    kmax: float = .363                 # Total-k cutoff; no separate radial cutoff.
    t_obs_hours: float = 100000.
    boxsize_mpc_h: float = 3000.
    grid_size: int = 512               # Defines voxel averaging width, not a k cutoff.
    h_mock: float = .6766
    n_perp: int = 96
    n_parallel: int = 64
    n_z: int = 2                       # Gauss nodes per observed redshift interval.
    pk_nodes: int = 900
    run_fisher: bool = True
    noise_file: str = str(NOISE_ROOT / "data/noise_hkl_N200.h5")
    noise_wedge: bool = True
    noise_fisher_only: bool = False   # Full valid 200x200 grid; True selects the 39-bin subset.
    class_n_ur: float | None = 2.0328  # With one massive nu: N_eff = 3.046. None = CLASS default (11.20).
    fnl_convention: str = "CMB"        # "CMB": Phi in matter era (Planck); "LSS": D(0)=1 (11.20).
    output_dir: str = str(ROOT / "outputs_1125")
    # Execution only (EXECUTION_FIELDS): results and caches do not depend on these two.
    n_workers: int = 16                # Processes for redshift nodes; 1 = serial in this process.
    blas_threads: int = 1              # BLAS/OpenMP threads per process.

    def __post_init__(self):
        if min(self.delta_z, self.kmax, self.t_obs_hours, self.h_mock) <= 0:
            raise ValueError("Bin width, kmax, time and h_mock must be positive.")
        if min(self.n_perp, self.n_parallel, self.n_z, self.pk_nodes) < 1:
            raise ValueError("Quadrature sizes must be positive.")
        if self.fnl_convention not in {"CMB", "LSS"}:
            raise ValueError("fnl_convention must be 'CMB' or 'LSS'.")
        if min(self.n_workers, self.blas_threads) < 1:
            raise ValueError("n_workers and blas_threads must be at least 1.")


EXECUTION_FIELDS = ("n_workers", "blas_threads")


def _science_config(config):
    """Config values that define results (Config or saved dict), without execution fields."""
    values = config if isinstance(config, dict) else asdict(config)
    return {key: value for key, value in values.items() if key not in EXECUTION_FIELDS}


NEFF_EXPECTED = 3.046  # Planck 2018 baseline; CAMB here uses 2.046 massless + 1 massive.


def growth_md_today(omega_m):
    """g0 = D_md(z=0) for flat LCDM, with D_md = a deep in matter domination.

    Radiation is neglected, as in the matter-era normalisation of Phi used by
    Dalal et al. (2008) and Slosar et al. (2008). Then f_NL^CMB = g0 f_NL^LSS.
    """
    e = lambda a: np.sqrt(omega_m / a**3 + 1. - omega_m)
    integral = quad(lambda a: 1. / (a * e(a))**3, 0., 1., limit=200)[0]
    return 2.5 * omega_m * e(1.) * integral


def experiment(name, cfg):
    definitions = {
        "ska_mid1_interferom": (ex.SKA1MIDbase1, "interferom", {}),
        "chime_icyl": (ex.CHIME, "icyl", {}),
        "hirax_interferom": (ex.HIRAX, "interferom", {"Dmin": 6., "Dmax": 200.}),
        "tianlai_icyl": (ex.TIANLAI, "icyl", {"Ncyl": 8, "cyl_area": 1500.}),
        "meerkat_b1_interferom": (ex.MeerKATb1, "interferom", {}),
    }
    original, mode, extra = definitions[name]
    e = copy.deepcopy(original)
    e.update(extra)
    e.update(mode=mode, ttot=cfg.t_obs_hours * 3600. * 1e6, kmax=cfg.kmax)
    path = BAO_ROOT / e["n(x)"]
    if path.is_file():
        e["n(x)"] = bf.load_interferom_file(str(path))
        e["baseline_source"] = str(path)
        density = np.asarray(e["n(x)"].y)
        e["baseline_has_zero_transitions"] = bool(np.any(
            (density[:-1] == 0) != (density[1:] == 0)))
    else:
        e.pop("n(x)")
        e["baseline_source"] = "uniform; assumed Dmin=6 m, Dmax=200 m"
        e["baseline_has_zero_transitions"] = False
        warnings.warn(f"{name}: baseline file missing; {e['baseline_source']}")
    return e


def redshift_bounds(e):
    lo = e["nu_line"] / e["survey_numax"] - 1.
    hi = e["nu_line"] / (e["survey_numax"] - e["survey_dnutot"]) - 1.
    return (lo - .1028, hi + .1917), (lo, hi)


def bin_edges(lo, hi, width):
    """Fixed width, with a short final bin; merge numerical endpoint slivers."""
    edges = lo + width * np.arange(int(np.floor((hi - lo) / width)) + 1)
    if hi - edges[-1] < 1e-4:
        edges[-1] = hi
    else:
        edges = np.r_[edges, hi]
    return edges


@functools.lru_cache(maxsize=None)
def _legendre(n):
    """Gauss-Legendre nodes on [-1, 1], cached read-only; identical to leggauss(n)."""
    x, w = leggauss(n)
    x.flags.writeable = False
    w.flags.writeable = False
    return x, w


def gauss_interval(lo, hi, n):
    x, w = _legendre(n)
    return (lo + hi) / 2 + (hi - lo) * x / 2, w * (hi - lo) / 2


class Cosmology:
    """Existing notebook signal model, evaluated on elementwise k and mu grids."""
    def __init__(self, cfg, params=None):
        self.cfg = cfg
        self.params = FIDUCIAL | (params or {})
        p = self.params
        # Omega_m includes massive neutrinos; use the standard thermal estimate.
        sum_mnu = .06  # eV, unchanged from the original forecast.
        self.omega_nu = omega_nu = sum_mnu / 93.14  # Used for h and CAMB omnuh2.
        self.h = np.sqrt((p["omega_b"] + p["omega_cdm"] + omega_nu) / p["Omega_m"])
        self.classy = Class()
        # Leave Omega_fld unspecified: CLASS obtains it from flatness, including
        # matter and radiation. The entire dark-energy density then follows w0.
        settings = {"output": "mPk", "P_k_max_h/Mpc": 5.,
                    "non linear": "halofit", "z_max_pk": 3.8,
                    "h": self.h, "omega_b": p["omega_b"],
                    "omega_cdm": p["omega_cdm"],
                    "Omega_Lambda": 0., "Omega_k": 0.,
                    "A_s": np.exp(p["lnA"]), "n_s": p["n_s"],
                    "w0_fld": p["w0"], "wa_fld": 0., "use_ppf": "yes",
                    "m_ncdm": str(sum_mnu), "N_ncdm": 1}
        if cfg.class_n_ur is not None:
            # One 0.06 eV massive state plus 2.0328 massless species: N_eff = 3.046,
            # matching CAMB (massless_neutrinos=2.046). The CLASS default would keep
            # all 3.044 massless species in addition (N_eff = 4.057).
            settings["N_ur"] = cfg.class_n_ur
        self.classy.set(settings)
        self.classy.compute()
        derived = self.classy.get_current_derived_parameters(["Neff", "sigma8"])
        self.neff, self.sigma8 = float(derived["Neff"]), float(derived["sigma8"])
        if cfg.class_n_ur is not None and abs(self.neff - NEFF_EXPECTED) > .005:
            raise ValueError(f"CLASS N_eff = {self.neff:.4f}, expected {NEFF_EXPECTED}; "
                             "check N_ur and the massive-neutrino settings.")
        self._transfer = None
        self._g0 = None

    @property
    def fnl_growth_normalization(self):
        """g0 with D_md = g0 D_0 (CMB convention); 1 for the 11.20 LSS convention."""
        if self.cfg.fnl_convention == "LSS":
            return 1.
        if self._g0 is None:
            if self.params["w0"] != -1.:
                raise ValueError("The f_NL derivative is evaluated at the fiducial w0 = -1 only.")
            self._g0 = growth_md_today(self.params["Omega_m"])
        return self._g0

    def geometry(self, z):
        c = self.classy
        return dict(z=float(z), aperp=1., apar=1., r=c.comoving_distance(z),
                    rnu=(1+z)**2 / c.Hubble(z), ns=self.params["n_s"])

    def volume(self, lo, hi, e):
        return e["Sarea"] * (self.classy.comoving_distance(hi)**3
                             - self.classy.comoving_distance(lo)**3) / 3.

    def volume_element(self, z, e):
        return e["Sarea"] * self.classy.comoving_distance(z)**2 / self.classy.Hubble(z)

    def inverse_transfer(self, k):
        """Return CAMB 1/(T_m(k) k^2), with T_m(k -> 0) = 1.

        CAMB receives omega_cdm as CDM and omega_nu as one massive eigenstate
        (plus 2.046 massless species);
        bf.convert_to_camb alone would count omega_nu as CDM. The cache name is
        keyed by every CAMB input, so the shared 9.16 cache (old h) is neither
        reused nor overwritten.
        """
        if self._transfer is None:
            p = self.params
            cosm = dict(h=self.h, omega_M_0=p["Omega_m"],
                        omega_b_0=p["omega_b"]/self.h**2,
                        omega_lambda_0=1-p["Omega_m"], ns=p["n_s"],
                        w0=p["w0"], wa=0.)
            camb_inputs = bf.convert_to_camb(cosm)
            camb_inputs.update(
                omch2=p["omega_cdm"], omnuh2=self.omega_nu,
                massless_neutrinos=2.046, massive_neutrinos=1,
                nu_mass_eigenstates=1, nu_mass_fractions=1,
                transfer_kmax=bf.CAMB_KMAX, transfer_high_precision="T",
                transfer_k_per_logint=1000)
            tag = hashlib.sha256(json.dumps(camb_inputs, sort_keys=True).encode()).hexdigest()[:12]
            cache = RESEARCH_ROOT / f"transfer_bf_cache_{tag}.dat"
            log = io.StringIO()
            try:
                # CAMB writes its .ini under ./paramfiles; keep that in the research root.
                with contextlib.redirect_stdout(log), contextlib.chdir(RESEARCH_ROOT):
                    data = bf.cached_camb_output(camb_inputs, str(cache), mode="transfer")
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                raise RuntimeError(
                    f"CAMB transfer function failed ({cache}):\n{log.getvalue()}") from error
            k_camb, tk = data[0], data[6]          # k in Mpc^-1; total-matter T(k).
            # CAMB's Delta_m/k^2 approaches a constant as k -> 0. Normalize
            # on this plateau, not at a finite k where suppression has begun.
            t0 = tk[0]
            if (not np.isfinite(t0) or t0 <= 0
                    or not np.allclose(tk[:8], t0, rtol=1e-4, atol=0.)):
                raise ValueError("CAMB transfer table has no stable positive low-k plateau.")
            tk = tk / t0
            self._transfer = interp1d(k_camb, 1./(tk*k_camb**2), kind="linear",
                                      bounds_error=False, fill_value=0.)
        return self._transfer(k)

    def signal(self, p, ell, z, fnl_derivative=False):
        k = np.hypot(p, ell)
        mu2 = (ell / k)**2
        # A smooth one-dimensional CLASS interpolation avoids one CLASS call
        # per two-dimensional quadrature node. Validate its accuracy separately.
        kg = np.geomspace(max(float(k.min())*.999, 1e-6), float(k.max())*1.001,
                          self.cfg.pk_nodes)
        pk = PchipInterpolator(np.log(kg), np.log(
            [self.classy.pk(float(q), float(z)) for q in kg]))
        matter = np.exp(pk(np.log(k)))
        tb = .055919 + .23242*z - .024136*z*z
        bias = bf.bias_HI(z, {"bHI0": ex.cosmo.get("bHI0", .677)})
        growth = self.classy.scale_independent_growth_factor_f(z)
        response = bias + growth*mu2
        base = tb**2 * matter * np.exp(-49.*ell**2)
        if fnl_derivative:
            # D_md = g0 D_0: Phi normalised in the matter era, as in the Planck prior.
            d_md = self.fnl_growth_normalization * self.classy.scale_independent_growth_factor(z)
            alpha = ((100*self.h/299792.458)**2 * self.params["Omega_m"] * 1.686
                     * self.inverse_transfer(k) / d_md)
            return 2*base*response*3*(bias-1)*alpha
        return base*response**2

    def close(self):
        self.classy.struct_cleanup()
        self.classy.empty()


class SignalModels:
    """Cache CLASS models; ln(A_s) uses a small absolute central-difference step."""
    def __init__(self, cfg):
        self.fid = Cosmology(cfg)
        self.variations = {}
        if cfg.run_fisher:
            for par in PARAMETERS[:-1]:
                # ln(A_s) is about -20: a relative step in its logarithm is too
                # large. Delta ln(A_s)=0.01 changes A_s by approximately 1%.
                step = .01 if par == "lnA" else (.025*abs(FIDUCIAL[par]) or 1e-6)
                self.variations[par] = (
                    Cosmology(cfg, {par: FIDUCIAL[par]+step}),
                    Cosmology(cfg, {par: FIDUCIAL[par]-step}), step)

    def power_and_derivatives(self, p, ell, z):
        power = self.fid.signal(p, ell, z)
        derivs = [(up.signal(p, ell, z)-dn.signal(p, ell, z))/(2*step)
                  for up, dn, step in self.variations.values()]
        derivs.append(self.fid.signal(p, ell, z, fnl_derivative=True))
        return power, np.asarray(derivs)

    def close(self):
        self.fid.close()
        for up, dn, _ in self.variations.values():
            up.close()
            dn.close()


class NoiseCalibration:
    """Thin adapter to the existing HKL reader; Fisher coordinates are Mpc^-1.

    The reader forms A = N_cal * tf_var / (2 * tf_mean**2) at native bins,
    then interpolates A. Never repeat that mode-count conversion here.
    """

    def __init__(self, cfg):
        # Keep the calibration package read-only and reuse its validated reader.
        if str(NOISE_ROOT) not in sys.path:
            sys.path.insert(0, str(NOISE_ROOT))
        from noise_hkl import NoiseHKLTable

        self.table = NoiseHKLTable(cfg.noise_file)
        self.h = cfg.h_mock
        self.wedge = cfg.noise_wedge
        self.fisher_only = cfg.noise_fisher_only
        self.z = self.table.z
        mask = self.table.fisher_mask if self.fisher_only else self.table.N_cal > 0
        ip, il = np.where(mask)
        self.p = self.table.k_perp[np.unique(ip)] * self.h
        self.ell = self.table.k_para[np.unique(il)] * self.h

    def supports(self, z, sigma_mK):
        """Check the actual (z, log sigma) convex hull, without extrapolation."""
        try:
            self.table.node_weights(z, sigma_mK)
        except ValueError:
            return False
        return True

    def _native_k(self, p, ell):
        """Convert Mpc^-1 to h/Mpc; snap only endpoint round-trip roundoff."""
        kp = np.asarray(np.asarray(p, dtype=float)/self.h)
        ka = np.asarray(np.abs(np.asarray(ell, dtype=float))/self.h)
        tolerance = 8*np.finfo(float).eps
        for values, axis in [(kp, self.table.k_perp), (ka, self.table.k_para)]:
            for edge in axis[[0, -1]]:
                values[np.abs(values-edge) <= tolerance*abs(edge)] = edge
        return kp, ka

    def evaluate(self, p, ell, z, sigma_mK, *, bounds_error=False):
        kp, ka = self._native_k(p, ell)
        return self.table.evaluate(
            z, sigma_mK, kp, ka,
            wedge=self.wedge, fisher_only=self.fisher_only,
            bounds_error=bounds_error,
        )

    def evaluate_amplitude(self, p, ell, z, sigma_mK, *, bounds_error=False,
                           method="linear"):
        """Fisher-only A query at one (z, sigma), with the reader's exact rules.

        Both interpolation steps are linear, so first combine native k planes
        at this (z, sigma), then interpolate in k. This avoids repeating the
        same redshift interpolation for hundreds of thousands of modes.
        Every positive-weight node and corner must still be valid. ``both``
        also evaluates a cubic spline on the same normalized A plane. Cubic
        values that are negative/nonfinite explicitly fall back to linear;
        they never remove modes or silently enter a Fisher denominator.
        """
        if method not in {"linear", "spline", "both"}:
            raise ValueError("Noise interpolation must be linear, spline, or both.")
        if method != "linear" and self.fisher_only:
            raise ValueError("Cubic comparison requires the full Noise table (fisher_only=False).")
        p, ell = np.broadcast_arrays(p, ell)
        try:
            node = self.table.node_weights(z, sigma_mK)
        except ValueError:
            if bounds_error:
                raise
            missing = {"A_noise_conditional": np.full(p.shape, np.nan),
                       "valid": np.zeros(p.shape, dtype=bool)}
            if method != "linear":
                missing.update(A_noise_spline=np.full(p.shape, np.nan),
                               spline_fallback=np.zeros(p.shape, dtype=bool))
            return missing
        amplitude = np.zeros_like(self.table.N_cal)
        supported = (self.table.fisher_mask.copy() if self.fisher_only
                     else np.ones_like(amplitude, dtype=bool))
        for (iz, isig), weight in zip(node["indices"], node["weights"]):
            plane = self.table.at_node(int(iz), int(isig), wedge=self.wedge)
            supported &= plane["valid"]
            amplitude += weight * np.where(plane["valid"], plane["A_noise_conditional"], 0.)

        kp, ka = self._native_k(p.ravel(), ell.ravel())
        axes = (self.table.k_perp, self.table.k_para)
        valid = (np.isfinite(kp) & np.isfinite(ka)
                 & (kp >= axes[0][0]) & (kp <= axes[0][-1])
                 & (ka >= axes[1][0]) & (ka <= axes[1][-1]))
        indices, fractions = [], []
        for axis, values in zip(axes, (kp, ka)):
            values = np.where(valid, values, axis[0])
            index = np.clip(np.searchsorted(axis, values, side="right")-1, 0, len(axis)-2)
            fraction = (values-axis[index])/(axis[index+1]-axis[index])
            fraction[np.abs(fraction) < 1e-12] = 0.
            fraction[np.abs(fraction-1) < 1e-12] = 1.
            indices.append(index)
            fractions.append(fraction)
        ix, iy = indices
        fx, fy = fractions
        result = np.zeros_like(kp)
        for dx, dy, weight in [(0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)),
                               (0, 1, (1-fx)*fy), (1, 1, fx*fy)]:
            corner_valid = supported[ix+dx, iy+dy]
            valid &= corner_valid | (weight == 0)
            result += weight * np.where(corner_valid, amplitude[ix+dx, iy+dy], 0.)
        cubic, fallback = None, None
        if method != "linear":
            # The current full 200x200 calibration is a complete rectangle.
            # Do not fill masked holes to make another dataset fit a spline.
            if (not supported.all() or not np.isfinite(amplitude).all()
                    or np.any(amplitude < 0)):
                raise ValueError("Spline needs a complete, finite, nonnegative calibration plane.")
            cubic = np.full_like(result, np.nan)
            if valid.any():
                spline = RectBivariateSpline(*axes, amplitude, kx=3, ky=3, s=0)
                cubic[valid] = spline.ev(kp[valid], ka[valid])
            fallback = valid & (~np.isfinite(cubic) | (cubic < 0))
            cubic[fallback] = result[fallback]
        if bounds_error and not valid.all():
            raise ValueError("Noise query outside valid calibration support.")
        result[~valid] = np.nan
        answer = {"A_noise_conditional": result.reshape(p.shape),
                  "valid": valid.reshape(p.shape)}
        if cubic is not None:
            answer.update(A_noise_spline=cubic.reshape(p.shape),
                          spline_fallback=fallback.reshape(p.shape))
            if method == "spline":
                answer["A_noise_conditional"] = answer["A_noise_spline"]
        return answer

    def close(self):
        self.table.close()


def transverse_bounds(e, geom):
    """Original file/uniform/FoV envelope; zero-density holes use the exact mask."""
    nu = e["nu_line"]/(1+geom["z"])
    wavelength = 300./nu
    if callable(e.get("n(x)")):
        umin, umax = np.asarray(e["n(x)"].x)[[0, -1]]*nu
    else:
        umin, umax = e["Dmin"]/wavelength, e["Dmax"]/wavelength
    if "cyl" not in e["mode"]:
        umin = max(umin, e["Ddish"]/wavelength)
    return 2*np.pi*np.array([umin, umax])/geom["r"]


def cylindrical_grid(e, geom, cfg, noise=None):
    """Gauss quadrature in p and positive ell, with exact spherical upper edge."""
    ellmin, cap = bf.noise_k_limits(geom, e)
    pmin, pmax = transverse_bounds(e, geom)
    ellcap = cap
    if noise is not None:
        pmin, pmax = max(pmin, noise.p[0]), min(pmax, noise.p[-1])
        ellmin, ellcap = max(ellmin, noise.ell[0]), min(ellcap, noise.ell[-1])
    pmax = min(pmax, np.sqrt(max(0., cap**2-ellmin**2)))
    if pmax <= pmin or ellcap <= ellmin:
        return None
    # Split at every baseline interpolation knot. A single global rule can
    # miss the cylinder's zero-density edge even with hundreds of nodes.
    # The physical measure stays p dp = p^2 d(log p).
    edges = np.geomspace(pmin,pmax,max(8,cfg.n_perp//8)+1)
    if callable(e.get("n(x)")):
        nu = e["nu_line"]/(1+geom["z"])
        knots = np.asarray(e["n(x)"].x)*2*np.pi*nu/geom["r"]
        edges = np.unique(np.r_[edges,knots[(knots>pmin)&(knots<pmax)]])
    if noise is not None:
        # Calibration masks change at bin centres; align quadrature segments.
        edges = np.unique(np.r_[edges, noise.p[(noise.p > pmin) & (noise.p < pmax)]])
    nodes, node_weights = [], []
    order = max(4,int(np.ceil(cfg.n_perp/24)))
    for left,right in zip(edges[:-1],edges[1:]):
        if callable(e.get("n(x)")):
            midx = np.sqrt(left*right)*geom["r"]/(2*np.pi*nu)
            if float(e["n(x)"](midx)) <= 1/bf.INF_NOISE:
                continue
        xpart,wpart = gauss_interval(np.log(left),np.log(right),order)
        nodes.append(xpart)
        node_weights.append(wpart)
    if not nodes:
        return None
    logp, wp = np.concatenate(nodes),np.concatenate(node_weights)
    p = np.exp(logp)
    upper = np.minimum(np.sqrt(np.maximum(0., cap**2-p*p)), ellcap)
    parallel_edges = np.array([ellmin, ellcap])
    if noise is not None:
        parallel_edges = np.unique(np.r_[parallel_edges,
            noise.ell[(noise.ell > ellmin) & (noise.ell < ellcap)]])
    order_parallel = max(4, int(np.ceil(cfg.n_parallel / (len(parallel_edges)-1))))
    x, w = _legendre(order_parallel)
    parallel_nodes, parallel_weights = [], []
    for left, right in zip(parallel_edges[:-1], parallel_edges[1:]):
        width = np.maximum(0., np.minimum(upper, right)-left)
        parallel_nodes.append(left + width[:, None]*(x[None, :]+1)/2)
        parallel_weights.append((wp*p*p)[:, None]*width[:, None]*w[None, :]/2)
    ell = np.concatenate(parallel_nodes, axis=1)
    weight = np.concatenate(parallel_weights, axis=1)
    p = np.broadcast_to(p[:, None], ell.shape)
    valid = bf.interferometer_mode_mask(geom["r"]*p, geom["rnu"]*ell, geom, e)
    return p, ell, np.where(valid, weight, 0.), valid


def noise_power(p, ell, geom, e):
    valid = bf.interferometer_mode_mask(geom["r"]*p, geom["rnu"]*ell, geom, e)
    power = np.full(np.broadcast_shapes(np.shape(p), np.shape(ell)), np.nan)
    p, ell = np.broadcast_arrays(p, ell)
    if np.any(valid):
        with contextlib.redirect_stdout(io.StringIO()):
            cn = bf.Cnoise(geom["r"]*p[valid], geom["rnu"]*ell[valid], geom, e)
        values = cn*geom["r"]**2*geom["rnu"]
        if not np.all(np.isfinite(values) & (values > 0)):
            raise FloatingPointError("Non-finite thermal power inside explicit valid domain.")
        power[valid] = values
    return power, valid


def voxel_variance(integrator, e, geom):
    # Keep the voxel cutoff independent of the Fisher experiment settings.
    e = dict(e, kmax=integrator.kmax)
    kfg, _ = bf.noise_k_limits(geom, e)
    p = integrator.k_perp
    # Evaluate on the first retained lattice plane, away from a roundoff-prone
    # foreground boundary. Undo only its separable channel response below.
    reference = np.ceil(kfg/integrator.fundamental_k)*integrator.fundamental_k
    ellref = np.full_like(p, reference)
    power, valid = noise_power(p, ellref, geom, e)
    sig = np.sqrt(16*np.log(2))*e["nu_line"]/(e["dnu"]*geom["rnu"])
    amplitude = np.zeros_like(p)
    amplitude[valid] = power[valid]*np.exp(-(reference/sig)**2)
    return integrator.integrate(amplitude, sig, kfg, valid_perp=valid)


def _fisher_at_z_variants(models, e, z, cfg, noise=None, sigma_mK=None, *, compare_spline=False,
                          thermal=(False,)):
    """Compute every requested denominator on one grid and one set of derivatives.

    Each flag in ``thermal`` selects the analytic denominator: False gives P_HI**2,
    True (P_HI + P_N)**2. Modes, Noise queries and the 14 signal spectra are shared,
    so each variant equals a separate single-denominator call bit for bit.
    Returns {flag: (matrices, coverage)}.
    """
    thermal = tuple(dict.fromkeys(bool(flag) for flag in thermal))
    if noise is not None and (sigma_mK is None or not np.isfinite(sigma_mK) or sigma_mK <= 0):
        raise ValueError("A finite positive voxel RMS is required for Noise calibration.")
    geom = models.fid.geometry(z)
    zeros = np.zeros((len(PARAMETERS), len(PARAMETERS)))
    keys = ["analytic_common", "analytic_noise"]
    if compare_spline:
        if noise is None:
            raise ValueError("Spline comparison requires Noise calibration.")
        keys.append("analytic_noise_spline")
    full_grid = cylindrical_grid(e, geom, cfg)
    coverage = dict(status="no_instrument_modes", sigma_mK=sigma_mK,
                    instrument_mode_weight=0., supported_mode_weight=0.,
                    supported_fraction=0., candidate_nodes=0, supported_nodes=0)

    def unsupported():
        return {flag: ({key: zeros.copy() for key in keys}, dict(coverage)) for flag in thermal}

    if full_grid is None:
        return unsupported()
    coverage["instrument_mode_weight"] = float(full_grid[2].sum())
    if noise is not None and not noise.supports(z, sigma_mK):
        coverage["status"] = "outside_z_sigma_support"
        return unsupported()
    grid = full_grid if noise is None else cylindrical_grid(e, geom, cfg, noise)
    if grid is None:
        coverage["status"] = "no_k_overlap"
        return unsupported()
    p, ell, weights, valid = grid
    valid = valid & (weights > 0)
    coverage["candidate_nodes"] = int(valid.sum())
    if noise is not None:
        query = noise.evaluate_amplitude(p, ell, z, sigma_mK,
                                         method="both" if compare_spline else "linear")
        a_noise = np.asarray(query["A_noise_conditional"])
        valid &= query["valid"] & np.isfinite(a_noise) & (a_noise >= 0)
    if not np.any(valid):
        coverage["status"] = "no_valid_noise_modes"
        return unsupported()
    coverage.update(status="ok", supported_nodes=int(valid.sum()),
                    supported_mode_weight=float(weights[valid].sum()))
    coverage["supported_fraction"] = (
        coverage["supported_mode_weight"] / coverage["instrument_mode_weight"])
    # Evaluate only supported modes; NaNs from missing calibration never enter F.
    p_hi, derivatives = models.power_and_derivatives(p[valid], ell[valid], z)
    if not np.all(np.isfinite(p_hi) & (p_hi > 0)):
        raise FloatingPointError("Signal-only Fisher requires finite positive HI power.")
    # The Gaussian thermal power is computed once, only if a variant restores it.
    p_noise = noise_power(p[valid], ell[valid], geom, e)[0] if True in thermal else None
    w = weights[valid]/(4*np.pi**2)
    spline = {}
    if compare_spline:
        a_spline = query["A_noise_spline"][valid]
        fallback = query["spline_fallback"][valid]
        relative = np.divide(a_spline-a_noise[valid], a_noise[valid],
                             out=np.zeros_like(a_spline), where=a_noise[valid] > 0)
        spline = dict(
            spline_fallback_quadrature_nodes=int(fallback.sum()),
            spline_fallback_mode_weight=float(weights[valid][fallback].sum()),
            spline_max_abs_relative_A_change=float(np.max(np.abs(relative))),
            A_spline_min=float(a_spline.min()), A_spline_max=float(a_spline.max()))
    variants = {}
    for flag in thermal:
        matrices, local = {key: zeros.copy() for key in keys}, dict(coverage)
        # P_HI**2 is the default CV-only model; True restores the Gaussian thermal term.
        denom_ana = (p_hi + p_noise)**2 if flag else p_hi**2
        analytic = (derivatives*(w/denom_ana)) @ derivatives.T
        combined = analytic.copy()
        if noise is not None:
            # The calibrated conditional Noise supplies the additional variance.
            denom_noise = p_hi**2 * a_noise[valid]
            denom_total = denom_ana + denom_noise
            combined = (derivatives*(w/denom_total)) @ derivatives.T
            ratio = denom_noise/denom_ana
            local.update(A_noise_min=float(a_noise[valid].min()),
                         A_noise_max=float(a_noise[valid].max()),
                         noise_to_analytic_median=float(np.median(ratio)),
                         noise_to_analytic_p90=float(np.quantile(ratio, .9)))
        matrices.update(analytic_common=analytic, analytic_noise=combined)
        if compare_spline:
            denominator = denom_ana + p_hi**2 * a_spline
            matrices["analytic_noise_spline"] = (derivatives*(w/denominator)) @ derivatives.T
            local.update(spline)
        variants[flag] = (matrices, local)
    return variants


def _fisher_at_z(models, e, z, cfg, noise=None, sigma_mK=None, *, compare_spline=False,
                 include_thermal_noise=False):
    """Compute all requested denominators on one grid and one set of derivatives."""
    flag = bool(include_thermal_noise)
    return _fisher_at_z_variants(models, e, z, cfg, noise, sigma_mK, compare_spline=compare_spline,
                                 thermal=(flag,))[flag]


def fisher_at_z(models, e, z, cfg, noise=None, sigma_mK=None, *, include_thermal_noise=False):
    """Original linear-interpolation API; preserve existing callers and results."""
    matrices, coverage = _fisher_at_z(models, e, z, cfg, noise, sigma_mK,
                                    include_thermal_noise=include_thermal_noise)
    return matrices["analytic_common"], matrices["analytic_noise"], coverage


def sigma_from_fisher(matrix):
    """Invert a diagonally scaled positive Fisher matrix; do not hide null modes."""
    diag = np.diag(matrix)
    if not np.all(np.isfinite(matrix)) or np.any(diag <= 0):
        return np.full(len(diag), np.nan)
    scale = np.sqrt(diag)
    corr = matrix/scale[:, None]/scale[None, :]
    corr = (corr+corr.T)/2
    eig = np.linalg.eigvalsh(corr)
    if eig.min() <= 1e-12:
        warnings.warn("Fisher is singular/indefinite; marginalized errors are undefined.")
        return np.full(len(diag), np.nan)
    covariance = np.linalg.inv(corr)/scale[:, None]/scale[None, :]
    return np.sqrt(np.diag(covariance))


def planck_fisher():
    # The existing notebook's prior, in PARAMETERS order.
    return np.array([
        [1.3814e4,-3.2729e1,1.8767e5,4.9029e2,6.7237e3,-9.1151e3,0],
        [-3.2729e1,1.1054e8,4.1059e7,-2.3063e8,-1.4401e6,-9.1987e6,0],
        [1.8767e5,4.1059e7,1.3256e9,-2.5375e8,1.7445e7,-2.1510e7,0],
        [4.9029e2,-2.3063e8,-2.5375e8,5.0301e8,8.3734e5,2.1457e7,0],
        [6.7237e3,-1.4401e6,1.7445e7,8.3734e5,5.7721e5,-1.6066e5,0],
        [-9.1151e3,-9.1987e6,-2.1510e7,2.1457e7,-1.6066e5,1.0292e6,0],
        [0,0,0,0,0,0,3.8447e-2]])


def _blas_limit(cfg):
    """Limit BLAS/OpenMP threads; idle MKL threads otherwise spin on every core."""
    return threadpool_limits(limits=cfg.blas_threads)


_WORKER_STATE = {}  # Filled only inside worker processes, by _init_node_worker.


def _init_node_worker(config, surveys):
    """Build one worker's CLASS models, Noise table and experiments, once.

    CLASS objects cannot be pickled, and the notebook reloads this module after
    creating cfg, so workers receive plain values and rebuild Config here.
    Interrupts are left to the parent, which cancels the pending nodes. A failure
    is kept and raised by the first task, so its traceback reaches the parent.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        cfg = Config(**config)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # The parent already reported baseline warnings.
            experiments = {name: experiment(name, cfg) for name in surveys}
        _WORKER_STATE.update(blas=_blas_limit(cfg), cfg=cfg, models=SignalModels(cfg),
                             noise=NoiseCalibration(cfg), experiments=experiments)
    except Exception as error:  # Any failure: forwarded to the parent by _worker_state.
        _WORKER_STATE["error"] = error


def _worker_state():
    """This worker's models; an initialisation failure is raised inside the task."""
    if "error" in _WORKER_STATE:
        raise RuntimeError("Worker initialisation failed.") from _WORKER_STATE["error"]
    return _WORKER_STATE


def _fisher_node_task(task):
    """Worker side of _noise_fisher_variants: every denominator at one redshift node."""
    name, dnutot, z, sigma_mK, compare_spline, thermal = task
    state = _worker_state()
    local = dict(state["experiments"][name], dnutot=dnutot)
    return _fisher_at_z_variants(state["models"], local, z, state["cfg"], state["noise"], sigma_mK,
                                 compare_spline=compare_spline, thermal=thermal)


def _strip_node_task(task):
    """Worker side of _foreground_removed_fisher: one removed-strip node."""
    name, dnutot, z, sigma_mK, kpar_min = task
    state = _worker_state()
    local = dict(state["experiments"][name], dnutot=dnutot)
    return _foreground_strip_fisher(state["models"], local, z, state["cfg"], state["noise"],
                                    sigma_mK, kpar_min)


@contextlib.contextmanager
def _node_pool(cfg, surveys):
    """Worker processes for redshift nodes; yield None (serial) when n_workers == 1.

    Spawned workers start clean, without inherited MKL threads or HDF5 handles.
    Scripts that use n_workers > 1 need an ``if __name__ == "__main__":`` guard.
    """
    if cfg.n_workers == 1:
        yield None
        return
    pool = ProcessPoolExecutor(
        max_workers=cfg.n_workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_node_worker, initargs=(asdict(cfg), tuple(surveys)))
    try:
        yield pool
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _parent_models(cfg, pool):
    """All CLASS models when serial; with workers the parent needs only the fiducial.

    With workers, the parent also creates the CAMB transfer cache before any task,
    so the workers only read it; their first calls would otherwise race to write it.
    """
    if pool is None:
        return SignalModels(cfg)
    models = SignalModels(replace(cfg, run_fisher=False))
    try:
        models.fid.inverse_transfer(np.array([1e-3]))
    except BaseException:
        models.close()
        raise
    return models


def _noise_fisher_variants(models, e, frame, cfg, noise, *, compare_spline=False,
                           thermal=(False,), pool=None):
    """Use the supplied voxel-variance table to select physical noise levels.

    Interpolate variance versus z_mid, then take sqrt, matching the HKL
    production convention. Clip the integration interval to tabulated support;
    never use np.interp's endpoint extension as calibration data.

    ``thermal`` lists the analytic denominators (see _fisher_at_z_variants), which
    share modes and derivatives. With ``pool`` the redshift nodes run in worker
    processes that rebuild experiment(name, cfg), which is what every caller passes
    as ``e``. Sums keep the serial order. Returns {flag: (matrices, coverage, summary)}.
    """
    thermal = tuple(dict.fromkeys(bool(flag) for flag in thermal))
    keys = ["analytic_common", "analytic_noise"]
    if compare_spline:
        keys.append("analytic_noise_spline")
    matrices = {flag: {key: np.zeros((len(PARAMETERS), len(PARAMETERS))) for key in keys}
                for flag in thermal}
    good = np.isfinite(frame.var_noise_mK2) & (frame.var_noise_mK2 > 0)
    samples = frame.loc[good, ["z_mid", "var_noise_mK2"]].sort_values("z_mid")
    sample_z, sample_var = samples.to_numpy().T
    observed_volume = 0.
    rows = []  # (index, row, record, dnutot, [(z, weight, sigma_mK)]); no nodes = skipped row.
    for index, row in enumerate(frame.itertuples(index=False)):
        record = dict(telescope=row.telescope, z_low=row.z_low, z_high=row.z_high,
                      z=np.nan, sigma_mK=np.nan, volume_weight_Mpc3=0.,
                      instrument_mode_weight=0., supported_mode_weight=0.,
                      supported_fraction=0., candidate_nodes=0, supported_nodes=0)
        if row.status == "out_of_band":
            rows.append((index, row, record | {"status": "out_of_band"}, None, []))
            continue
        observed_volume += models.fid.volume(row.z_obs_low, row.z_obs_high, e)
        if not len(sample_z):
            rows.append((index, row, record | {"status": "no_voxel_noise_samples"}, None, []))
            continue
        lo = max(row.z_obs_low, noise.z[0], sample_z[0])
        hi = min(row.z_obs_high, noise.z[-1], sample_z[-1])
        if hi <= lo:
            rows.append((index, row, record | {"status": "outside_redshift_support"}, None, []))
            continue
        zs, wz = gauss_interval(lo, hi, cfg.n_z)
        nodes = [(z, weight, float(np.sqrt(np.interp(z, sample_z, sample_var))))
                 for z, weight in zip(zs, wz)]
        rows.append((index, row, record, e["nu_line"]/(1+lo)-e["nu_line"]/(1+hi), nodes))
    tasks = [(row.telescope, dnutot, z, sigma_mK)
             for _, row, _, dnutot, nodes in rows for z, _, sigma_mK in nodes]
    if pool is None:
        evaluated = (_fisher_at_z_variants(models, dict(e, dnutot=dnutot), z, cfg, noise, sigma_mK,
                                           compare_spline=compare_spline, thermal=thermal)
                     for _, dnutot, z, sigma_mK in tasks)
    else:
        evaluated = pool.map(_fisher_node_task, [task + (compare_spline, thermal) for task in tasks],
                             chunksize=1)
    records = {flag: [] for flag in thermal}
    for index, row, record, _, nodes in rows:
        if not nodes:
            for flag in thermal:
                records[flag].append(dict(record))
            continue
        for z, weight, _ in nodes:
            variants = next(evaluated)
            dv = weight * models.fid.volume_element(z, e)
            for flag in thermal:
                local_matrices, coverage = variants[flag]
                for key in matrices[flag]:
                    matrices[flag][key] += dv * local_matrices[key]
                records[flag].append(record | coverage | dict(z=float(z), volume_weight_Mpc3=float(dv)))
        if (index + 1) % 10 == 0 or index == len(frame) - 1:
            print(f"[{row.telescope}] Noise bin {index+1}/{len(frame)}", flush=True)
    result = {}
    for flag in thermal:
        coverage = pd.DataFrame(records[flag])
        result[flag] = (matrices[flag], coverage,
                        _coverage_summary(coverage, observed_volume, compare_spline))
    return result


def _coverage_summary(coverage, observed_volume, compare_spline):
    """Volume and mode coverage of one survey's redshift nodes."""
    queried_volume = float(coverage.volume_weight_Mpc3.sum())
    supported_volume = float(coverage.loc[coverage.status == "ok", "volume_weight_Mpc3"].sum())
    instrument_modes = float((coverage.volume_weight_Mpc3 * coverage.instrument_mode_weight).sum())
    supported_modes = float((coverage.volume_weight_Mpc3 * coverage.supported_mode_weight).sum())
    summary = dict(
        status="ok" if supported_modes > 0 else "no_supported_modes",
        observed_volume_Mpc3=float(observed_volume),
        queried_volume_Mpc3=queried_volume,
        supported_volume_fraction=supported_volume / observed_volume if observed_volume else 0.,
        supported_mode_fraction_queried_z=supported_modes / instrument_modes if instrument_modes else 0.,
        status_counts={str(k): int(v) for k, v in coverage.status.value_counts().items()},
    )
    if compare_spline:
        fallback_weight = float((coverage.volume_weight_Mpc3
                                 * coverage.get("spline_fallback_mode_weight", 0.)).sum())
        summary.update(
            spline_fallback_quadrature_nodes=int(
                coverage.get("spline_fallback_quadrature_nodes", pd.Series(dtype=float)).sum()),
            spline_fallback_mode_weight_fraction=(fallback_weight/supported_modes
                                                  if supported_modes else 0.),
            spline_max_abs_relative_A_change=float(
                coverage.get("spline_max_abs_relative_A_change", pd.Series([0.])).max()))
    return summary


def _noise_fisher(models, e, frame, cfg, noise, *, compare_spline=False,
                  include_thermal_noise=False, pool=None):
    """Single-denominator interface of _noise_fisher_variants."""
    flag = bool(include_thermal_noise)
    return _noise_fisher_variants(models, e, frame, cfg, noise, compare_spline=compare_spline,
                                  thermal=(flag,), pool=pool)[flag]


def noise_fisher(models, e, frame, cfg, noise):
    """Original linear-interpolation forecast; spline comparison is opt-in."""
    matrices, coverage, summary = _noise_fisher(models, e, frame, cfg, noise)
    return matrices["analytic_common"], matrices["analytic_noise"], coverage, summary


def run_survey(name, cfg, models, integrator, noise):
    e = experiment(name, cfg)
    requested, band = redshift_bounds(e)
    edges = bin_edges(*requested, cfg.delta_z)
    matrices = {key: np.zeros((7,7)) for key in ("analytic_common", "analytic_noise")}
    rows = []
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        obslo, obshi = max(lo, band[0]), min(hi, band[1])
        row = dict(telescope=name, z_low=lo, z_high=hi, z_mid=(lo+hi)/2,
                   z_obs_low=obslo if obshi>obslo else np.nan,
                   z_obs_high=obshi if obshi>obslo else np.nan,
                   z_effective=np.nan, coverage_fraction=0., var_noise_mK2=np.nan,
                   rms_noise_mK=np.nan, supported_mode_fraction=np.nan,
                   effective_mode_count=np.nan, status="out_of_band")
        if obshi > obslo:
            row["coverage_fraction"] = models.fid.volume(obslo,obshi,e)/models.fid.volume(lo,hi,e)
            row["status"] = "partial_band" if obslo>lo or obshi<hi else "ok"
            zs, wz = gauss_interval(obslo, obshi, cfg.n_z)
            numerator = volume = zeff = modes = fraction = 0.
            for z, weight in zip(zs, wz):
                geom = models.fid.geometry(z)
                local = dict(e, dnutot=e["nu_line"]/(1+obslo)-e["nu_line"]/(1+obshi))
                dv = weight*models.fid.volume_element(z,e)
                result = voxel_variance(integrator, local, geom)
                numerator += dv*result["variance_mK2"]
                modes += dv*result["mode_count"]
                fraction += dv*result["supported_mode_fraction"]
                volume += dv
                zeff += dv*z
            row.update(z_effective=zeff/volume, var_noise_mK2=numerator/volume,
                       rms_noise_mK=np.sqrt(numerator/volume),
                       effective_mode_count=modes/volume,
                       supported_mode_fraction=fraction/volume)
            representative = models.fid.geometry(row["z_effective"])
            lower, upper = transverse_bounds(e, representative)
            kfg, _ = bf.noise_k_limits(representative, e)
            row.update(kperp_min_envelope_Mpc_inv=lower,
                       kperp_max_envelope_Mpc_inv=min(upper,np.sqrt(max(0.,integrator.kmax**2-kfg**2))),
                       kpar_min_Mpc_inv=kfg,
                       kpar_min_lattice_Mpc_inv=np.ceil(kfg/integrator.fundamental_k)*integrator.fundamental_k)
        rows.append(row)
        if index % 10 == 0 or index == len(edges)-2:
            print(f"[{name}] bin {index+1}/{len(edges)-1}: {row['status']}", flush=True)
    frame = pd.DataFrame(rows)
    frame["k_max_Mpc_inv"] = integrator.kmax
    frame["voxel_side_Mpc"] = cfg.boxsize_mpc_h/cfg.grid_size/cfg.h_mock
    frame["t_obs_hours"] = cfg.t_obs_hours
    frame["baseline_source"] = e["baseline_source"]
    frame["variance_estimator"] = "periodic_box_mode_sum"
    noise_coverage = pd.DataFrame()
    coverage_summary = dict(status="fisher_disabled")
    if cfg.run_fisher:
        fa, fn, noise_coverage, coverage_summary = noise_fisher(models, e, frame, cfg, noise)
        matrices["analytic_common"] = fa
        matrices["analytic_noise"] = fn
    prior = planck_fisher()
    constraints = pd.DataFrame(index=PARAMETERS)
    if cfg.run_fisher:
        for label, key in [("sigma_ana_common","analytic_common"),
                           ("sigma_ana_noise","analytic_noise")]:
            constraints[label] = sigma_from_fisher(matrices[key])
            # Empty HI support must not masquerade as a successful CMB-only forecast.
            constraints[label+"_cmb"] = (
                sigma_from_fisher(matrices[key]+prior) if np.any(np.diag(matrices[key]) > 0)
                else np.full(len(PARAMETERS), np.nan))
        if coverage_summary["status"] == "ok" and not np.isfinite(constraints["sigma_ana_common"]).all():
            coverage_summary["status"] = "singular_fisher"
    metadata = dict(config=asdict(cfg), requested_z_bounds=requested, band_z_bounds=band,
                    baseline_source=e["baseline_source"],
                    baseline_has_zero_transitions=e["baseline_has_zero_transitions"],
                    variance_definition="Finite periodic-box mode sum; cube-averaged thermal field; original foreground/FoV/baseline masks; no Cfg.",
                    no_extra_nyquist_cut=True,
                    boxsize_Mpc=cfg.boxsize_mpc_h/cfg.h_mock,
                    fundamental_k_Mpc_inv=integrator.fundamental_k,
                    redshift_statistic="volume-weighted average of finite snapshots at configured Gauss nodes",
                    continuous_edge_integral_may_diverge=e["baseline_has_zero_transitions"],
                    noise_coverage=coverage_summary)
    if noise is not None:
        metadata.update(
            noise_source_file=str(Path(cfg.noise_file).resolve()),
            noise_fingerprint=noise.table.metadata["scientific_fingerprint"],
            noise_seed_count=int(noise.table.metadata["seed_count"]),
            noise_A_definition="N_cal * tf_var / (2 * tf_mean**2), at native bins before interpolation",
            noise_mode_normalization="Already in A; no further N_cal, N_obs or seed-count factor",
            noise_sigma_source="Saved voxel variance; linear in z_mid, then square root",
            noise_interpolation="Delaunay linear in (z, log sigma); bilinear in (k_perp, k_parallel)",
            fisher_analytic_denominator=ANALYTIC_DENOMINATOR,
            noise_total_denominator=TOTAL_DENOMINATOR,
            noise_outside_support="Excluded from all common-domain Fisher forecasts",
            noise_model_limitations=[
                "Analytic covariance is cosmic variance only; calibrated conditional Noise represents the added scatter",
                "Matching voxel RMS does not reproduce anisotropic instrumental noise power",
                "Mode-count transfer assumes approximate 1/N scaling and neglects inter-bin covariance",
                "Recovered f_NL response is approximated by the existing signal derivative",
            ],
        )
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out/f"voxel_noise_{name}.csv",index=False)
    joblib.dump(dict(metadata=metadata,rows=rows,variance_table=frame),out/f"voxel_noise_{name}.joblib")
    if cfg.run_fisher:
        constraints.index.name="param"
        constraints.to_csv(out/f"constraints_{name}.csv")
        joblib.dump(dict(parameters=PARAMETERS,matrices=matrices,metadata=metadata),
                    out/f"fisher_{name}.joblib")
        noise_coverage.to_csv(out/f"noise_coverage_{name}.csv", index=False)
        print(f"[{name}] Noise coverage: {coverage_summary['status']}; "
              f"mode fraction={coverage_summary['supported_mode_fraction_queried_z']:.3g}", flush=True)
    return dict(telescope=name,variance_table=frame,constraints=constraints,
                matrices=matrices,metadata=metadata,noise_coverage=noise_coverage)


def run_all(cfg=None, surveys=None):
    """Explicitly rebuild voxel calibration; the daily notebook does not call this."""
    from voxel_modes_916 import FiniteBoxVoxelIntegrator

    cfg = cfg or Config()
    surveys = SURVEYS if surveys is None else surveys
    integrator = FiniteBoxVoxelIntegrator(cfg.boxsize_mpc_h,cfg.grid_size,cfg.h_mock,cfg.kmax)
    noise = NoiseCalibration(cfg) if cfg.run_fisher else None
    models = None
    try:
        models = SignalModels(cfg)
        results = [run_survey(name,cfg,models,integrator,noise) for name in surveys]
    finally:
        if models is not None:
            models.close()
        if noise is not None:
            noise.close()
    out = Path(cfg.output_dir)
    pd.concat([r["variance_table"] for r in results],ignore_index=True).to_csv(
        out/"voxel_noise_all_surveys.csv",index=False)
    (out/"run_config.json").write_text(json.dumps(asdict(cfg),indent=2),encoding="utf-8")
    if cfg.run_fisher:
        pd.concat([r["noise_coverage"] for r in results], ignore_index=True).to_csv(
            out/"noise_coverage_all_surveys.csv", index=False)
        summary = {r["telescope"]: r["metadata"]["noise_coverage"] for r in results}
        (out/"noise_calibration_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return results


def _check_voxel_config(saved, cfg, name):
    """Validate the fixed temperature-noise input, independently of Fisher cuts."""
    # The saved table defines its own calibration range. Changing the Fisher
    # cutoff does not change the map RMS used to query the Noise calibration.
    fields = ("delta_z", "t_obs_hours", "boxsize_mpc_h", "grid_size", "h_mock")
    changed = [f"{key}: saved={saved.get(key)!r}, requested={getattr(cfg, key)!r}"
               for key in fields if saved.get(key) != getattr(cfg, key)]
    if changed:
        raise ValueError(
            f"{name}: saved voxel calibration differs ({'; '.join(changed)}). "
            "Keep its input settings when changing only the Fisher kmax.")


def load_results(cfg, surveys=None):
    """Read matching saved forecasts without recalculating voxel noise or CLASS."""
    surveys = SURVEYS if surveys is None else surveys
    out, results = Path(cfg.output_dir), []
    for name in surveys:
        voxel_path = out/f"voxel_noise_{name}.joblib"
        fisher_path = out/f"fisher_{name}.joblib"
        if not voxel_path.is_file() or (cfg.run_fisher and not fisher_path.is_file()):
            raise FileNotFoundError(f"Missing saved results for {name}; run the baseline forecast once.")
        voxel = joblib.load(voxel_path)
        saved = joblib.load(fisher_path) if cfg.run_fisher else {}
        metadata = saved.get("metadata", voxel["metadata"])
        _check_voxel_config(voxel["metadata"]["config"], cfg, name)
        if cfg.run_fisher and _science_config(metadata["config"]) != _science_config(cfg):
            raise ValueError("Saved Fisher configuration differs; call run_fisher_only(cfg, surveys).")
        if cfg.run_fisher and (metadata.get("fisher_analytic_denominator") != ANALYTIC_DENOMINATOR
                               or metadata.get("noise_total_denominator") != TOTAL_DENOMINATOR):
            raise ValueError("Saved Fisher denominator changed; call run_fisher_only(cfg, surveys).")
        results.append(dict(
            telescope=name, variance_table=voxel["variance_table"], metadata=metadata,
            matrices=saved.get("matrices", {}),
            constraints=(pd.read_csv(out/f"constraints_{name}.csv", index_col="param")
                         if cfg.run_fisher else pd.DataFrame()),
            noise_coverage=(pd.read_csv(out/f"noise_coverage_{name}.csv")
                            if cfg.run_fisher else pd.DataFrame())))
    return results


def _interpolation_result(name, matrices, summary, prior):
    """Build both interpolation forecasts from their shared-domain matrices."""
    constraints = pd.DataFrame(index=PARAMETERS)
    supported = bool(np.any(np.diag(matrices["analytic_common"]) > 0))
    for label, key in [("sigma_ana_common", "analytic_common"),
                       ("sigma_noise_linear", "analytic_noise"),
                       ("sigma_noise_spline", "analytic_noise_spline")]:
        constraints[label] = sigma_from_fisher(matrices[key])
        constraints[label+"_cmb"] = (sigma_from_fisher(matrices[key]+prior)
                                     if supported else np.full(len(PARAMETERS), np.nan))
    constraints.index.name = "param"
    fnl = constraints.loc["f_NL"].to_dict()
    fnl.update(
        telescope=name,
        relative_change_percent=100*(fnl["sigma_noise_spline"]/fnl["sigma_noise_linear"]-1),
        relative_change_cmb_percent=100*(fnl["sigma_noise_spline_cmb"]/fnl["sigma_noise_linear_cmb"]-1),
        spline_fallback_mode_fraction=summary["spline_fallback_mode_weight_fraction"])
    return constraints, fnl


def _save_interpolation_comparison(cfg, surveys, records, saved_surveys):
    """Write one current comparison after the matching baseline has been saved."""
    comparison = pd.DataFrame(records)
    comparison = comparison[["telescope"]+[key for key in comparison if key != "telescope"]]
    out = Path(cfg.output_dir)
    joblib.dump(dict(
        fingerprint=_comparison_fingerprint(cfg, surveys), parameters=PARAMETERS,
        comparison=comparison,
        methods=dict(linear="Delaunay linear in (z, log sigma); bilinear in k",
                     spline="Same (z, log sigma); RectBivariateSpline(kx=3, ky=3, s=0) on native A"),
        normalization="A=N_cal*tf_var/(2*tf_mean**2), before interpolation",
        spline_fallback="Negative/nonfinite cubic values use linear A; same mode mask; no extrapolation",
        denominator=TOTAL_DENOMINATOR, surveys=saved_surveys),
        out/"noise_interpolation_comparison.joblib")
    comparison.to_csv(out/"noise_interpolation_comparison.csv", index=False)
    return comparison


def run_fisher_only(cfg=None, surveys=None, *, reuse_saved=True):
    """Update Fisher and both interpolations; never calculate voxel variances.

    Saved voxel tables supply the calibration RMS. The same common-domain
    quadrature produces the analytic, linear and spline matrices together.
    Matching results are read directly on subsequent notebook executions.
    """
    cfg = cfg or Config()
    surveys = SURVEYS if surveys is None else surveys
    if not cfg.run_fisher or cfg.noise_fisher_only:
        raise ValueError("Fisher-only comparison requires run_fisher=True and the full Noise table.")
    out = Path(cfg.output_dir)
    if reuse_saved:
        try:
            previous = load_results(cfg, surveys)
            cached = joblib.load(out/"noise_interpolation_comparison.joblib")
            if cached.get("fingerprint") == _comparison_fingerprint(cfg, surveys):
                print("Using saved Fisher forecasts; voxel variances are reused.", flush=True)
                return previous
        except (FileNotFoundError, ValueError):
            pass
    voxels = {}
    for name in surveys:
        path = out/f"voxel_noise_{name}.joblib"
        voxel = joblib.load(path)
        _check_voxel_config(voxel["metadata"]["config"], cfg, name)
        voxels[name] = voxel
    print("Updating Fisher only: using saved voxel variances and the existing Noise table.", flush=True)
    noise, models = NoiseCalibration(cfg), None
    results, records, saved_surveys, thermal = [], [], {}, {}
    prior = planck_fisher()
    stack = contextlib.ExitStack()  # BLAS limit and worker pool; closed before the models.
    try:
        stack.enter_context(_blas_limit(cfg))
        pool = stack.enter_context(_node_pool(cfg, voxels))
        models = _parent_models(cfg, pool)
        for name, voxel in voxels.items():
            metadata = copy.deepcopy(voxel["metadata"])
            if metadata["noise_fingerprint"] != noise.table.metadata["scientific_fingerprint"]:
                raise ValueError("Noise calibration changed; verify the saved voxel-to-Noise matching first.")
            frame, e = voxel["variance_table"], experiment(name, cfg)
            # One pass gives both analytic denominators: P_HI**2 is this baseline,
            # (P_HI + P_N)**2 is saved below for compare_fisher_denominators.
            variants = _noise_fisher_variants(
                models, e, frame, cfg, noise, compare_spline=True, thermal=(False, True), pool=pool)
            matrices, coverage, summary = variants[False]
            thermal[name] = variants[True]
            compared, fnl = _interpolation_result(name, matrices, summary, prior)
            saved_surveys[name] = dict(
                matrices={key: value for key, value in matrices.items()},
                constraints=compared, coverage_summary=summary,
                baseline_max_scaled_difference=0.)
            constraints = pd.DataFrame(index=PARAMETERS)
            for label, key in [("sigma_ana_common", "analytic_common"),
                               ("sigma_ana_noise", "analytic_noise"),
                               ("sigma_ana_noise_spline", "analytic_noise_spline")]:
                constraints[label] = sigma_from_fisher(matrices[key])
                constraints[label+"_cmb"] = (
                    sigma_from_fisher(matrices[key]+prior) if np.any(np.diag(matrices[key]) > 0)
                    else np.full(len(PARAMETERS), np.nan))
            constraints.index.name = "param"
            metadata.update(
                config=asdict(cfg),
                voxel_source_config=copy.deepcopy(voxel["metadata"]["config"]),
                fisher_analytic_denominator=ANALYTIC_DENOMINATOR,
                png_transfer_normalization="T_m(k_min)=1; checked CAMB low-k plateau",
                class_neutrinos=dict(N_ur=cfg.class_n_ur, N_eff=models.fid.neff,
                                     sigma8=models.fid.sigma8),
                fnl_convention=("CMB (Phi in matter era, D_md = g0 D_0)"
                                if cfg.fnl_convention == "CMB" else "LSS (D_0(0) = 1)"),
                fnl_growth_normalization_g0=models.fid.fnl_growth_normalization,
                noise_total_denominator=TOTAL_DENOMINATOR, noise_coverage=summary,
                noise_outside_support="Excluded from all common-domain Fisher forecasts",
                voxel_variance_reused=True,
                voxel_source_sha256={str(out/f"voxel_noise_{name}.{suffix}"):
                    hashlib.sha256((out/f"voxel_noise_{name}.{suffix}").read_bytes()).hexdigest()
                    for suffix in ["csv", "joblib"]},
                noise_sigma_source="Saved voxel variance; linear in z_mid, then square root",
                noise_model_limitations=[
                    "Analytic covariance is cosmic variance only; conditional Noise represents the added scatter",
                    "Matching voxel RMS does not reproduce anisotropic instrumental noise power",
                    "Mode-count transfer assumes approximate 1/N scaling and neglects inter-bin covariance",
                    "Recovered f_NL response is approximated by the existing signal derivative"])
            results.append(dict(telescope=name, variance_table=frame, metadata=metadata,
                                matrices=matrices, constraints=constraints, noise_coverage=coverage))
            records.append(fnl)
            print(f"[{name}] f_NL: analytic={fnl['sigma_ana_common']:.6g}, "
                  f"linear={fnl['sigma_noise_linear']:.6g}, spline={fnl['sigma_noise_spline']:.6g}", flush=True)
    finally:
        try:
            stack.close()
        finally:
            if models is not None:
                models.close()
            noise.close()
    # Update Fisher outputs together. Voxel CSV/joblib files remain untouched.
    for result in results:
        name = result["telescope"]
        result["constraints"].to_csv(out/f"constraints_{name}.csv")
        joblib.dump(dict(parameters=PARAMETERS, matrices=result["matrices"],
                         metadata=result["metadata"]), out/f"fisher_{name}.joblib")
        result["noise_coverage"].to_csv(out/f"noise_coverage_{name}.csv", index=False)
    pd.concat([r["noise_coverage"] for r in results], ignore_index=True).to_csv(
        out/"noise_coverage_all_surveys.csv", index=False)
    (out/"noise_calibration_summary.json").write_text(json.dumps(
        {r["telescope"]: r["metadata"]["noise_coverage"] for r in results}, indent=2))
    (out/"run_config.json").write_text(json.dumps(asdict(cfg), indent=2)+"\n")
    _save_interpolation_comparison(cfg, surveys, records, saved_surveys)
    # The (P_HI + P_N)**2 denominator came from the same pass; caching it here lets
    # compare_fisher_denominators read it instead of repeating every integral.
    try:
        entries = {name: _thermal_entry(name, *variants, prior) for name, variants in thermal.items()}
    except FloatingPointError as error:
        # As before, undefined thermal errors are reported by compare_fisher_denominators.
        warnings.warn(f"Denominator comparison not cached: {error}")
    else:
        _save_denominator_comparison(cfg, surveys, entries)
    return results


def _comparison_fingerprint(cfg, surveys):
    """Invalidate comparison results when inputs or relevant calculation code change."""
    out = Path(cfg.output_dir)
    paths = [out/f"{kind}_{name}.joblib" for name in surveys
             for kind in ["fisher", "voxel_noise"]]
    paths += [NOISE_ROOT/"noise_hkl.py", Path(bf.__file__), Path(ex.__file__)]
    functions = [Cosmology, SignalModels, NoiseCalibration, experiment, _check_voxel_config, load_results,
                 _science_config, growth_md_today, _legendre, gauss_interval, cylindrical_grid,
                 noise_power, _fisher_at_z_variants, _fisher_at_z, _noise_fisher_variants,
                 _coverage_summary, _noise_fisher, _init_node_worker, _fisher_node_task,
                 sigma_from_fisher, planck_fisher,
                 _interpolation_result, _save_interpolation_comparison,
                 run_fisher_only, compare_noise_interpolations]
    source = "\n".join(inspect.getsource(function) for function in functions)
    stat = Path(cfg.noise_file).stat()
    return dict(
        schema=4, config=_science_config(cfg), surveys=list(surveys),
        analytic_denominator=ANALYTIC_DENOMINATOR, total_denominator=TOTAL_DENOMINATOR,
        code_sha256=hashlib.sha256(source.encode()).hexdigest(),
        inputs_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        noise_file_size=stat.st_size, noise_file_mtime_ns=stat.st_mtime_ns)


def compare_noise_interpolations(cfg, surveys=None, *, reuse_saved=True):
    """Compare linear and cubic A interpolation with shared modes and derivatives.

    Reuse saved voxel variances and the common-domain analytic forecast. Only the
    common-domain Fisher integration is evaluated, once for both methods.
    Cache results in two fixed files in the existing output directory.
    """
    if not cfg.run_fisher or cfg.noise_fisher_only:
        raise ValueError("Interpolation comparison requires run_fisher=True and the full Noise table.")
    surveys = SURVEYS if surveys is None else surveys
    baseline = load_results(cfg, surveys)
    fingerprint = _comparison_fingerprint(cfg, surveys)
    out = Path(cfg.output_dir)
    cache_path = out/"noise_interpolation_comparison.joblib"
    csv_path = out/"noise_interpolation_comparison.csv"
    if reuse_saved and cache_path.is_file():
        cached = joblib.load(cache_path)
        if cached.get("fingerprint") == fingerprint:
            cached["comparison"].to_csv(csv_path, index=False)
            print("Using saved linear/spline comparison; no Fisher recalculation.", flush=True)
            return cached["comparison"]

    records, saved_surveys = [], {}
    noise, models = NoiseCalibration(cfg), None
    prior = planck_fisher()
    stack = contextlib.ExitStack()  # BLAS limit and worker pool; closed before the models.
    try:
        stack.enter_context(_blas_limit(cfg))
        pool = stack.enter_context(_node_pool(cfg, surveys))
        models = _parent_models(cfg, pool)
        for previous in baseline:
            name = previous["telescope"]
            if previous["metadata"]["noise_fingerprint"] != noise.table.metadata["scientific_fingerprint"]:
                raise ValueError("Noise calibration changed; update the baseline forecast first.")
            e = experiment(name, cfg)
            matrices, _, summary = _noise_fisher(
                models, e, previous["variance_table"], cfg, noise, compare_spline=True, pool=pool)
            max_change = 0.
            for key in ["analytic_common", "analytic_noise"]:
                reference = previous["matrices"][key]
                scale = np.sqrt(np.maximum(np.diag(reference), np.finfo(float).tiny))
                change = float(np.max(np.abs(
                    (matrices[key]-reference)/scale[:, None]/scale[None, :])))
                max_change = max(max_change, change)
                if change > 1e-8:
                    raise ValueError(f"{name}: baseline changed; update it before comparing interpolation.")

            constraints, fnl = _interpolation_result(name, matrices, summary, prior)
            records.append(fnl)
            saved_surveys[name] = dict(
                matrices=matrices, constraints=constraints, coverage_summary=summary,
                baseline_max_scaled_difference=max_change)
            print(f"[{name}] f_NL: linear={fnl['sigma_noise_linear']:.6g}, "
                  f"spline={fnl['sigma_noise_spline']:.6g}; "
                  f"change={fnl['relative_change_percent']:+.3g}%", flush=True)
    finally:
        try:
            stack.close()
        finally:
            if models is not None:
                models.close()
            noise.close()

    return _save_interpolation_comparison(cfg, surveys, records, saved_surveys)


def _denominator_fingerprint(cfg, surveys):
    """Cache key of the denominator comparison, shared by its writers and readers."""
    functions = [compare_fisher_denominators, _thermal_entry, _save_denominator_comparison]
    return dict(
        baseline=_comparison_fingerprint(cfg, surveys),
        comparison_code=hashlib.sha256("\n".join(
            inspect.getsource(function) for function in functions).encode()).hexdigest())


def _thermal_entry(name, matrices, coverage, summary, prior):
    """Constraints with the analytic (P_HI + P_N)**2 denominator."""
    constraints = pd.DataFrame(index=PARAMETERS)
    for label, key in [("sigma_ana_common", "analytic_common"),
                       ("sigma_ana_noise", "analytic_noise"),
                       ("sigma_ana_noise_spline", "analytic_noise_spline")]:
        constraints[label] = sigma_from_fisher(matrices[key])
        constraints[label+"_cmb"] = sigma_from_fisher(matrices[key]+prior)
    constraints.index.name = "param"
    if not np.isfinite(constraints.to_numpy()).all():
        raise FloatingPointError(f"{name}: undefined parameter errors in thermal comparison.")
    row = constraints.loc["f_NL"]
    print(f"[{name}] with P_N: analytic={row['sigma_ana_common']:.6g}, "
          f"linear={row['sigma_ana_noise']:.6g}, spline={row['sigma_ana_noise_spline']:.6g}", flush=True)
    return dict(matrices=matrices, constraints=constraints, noise_coverage=coverage,
                coverage_summary=summary)


def _save_denominator_comparison(cfg, surveys, thermal):
    """Pair the saved P_HI**2 forecasts with (P_HI + P_N)**2 entries; cache and write both."""
    out = Path(cfg.output_dir)
    forecasts = {"signal_only": {}, "signal_plus_thermal": {}}
    for previous in load_results(cfg, surveys):
        name = previous["telescope"]
        forecasts["signal_only"][name] = dict(
            matrices=previous["matrices"], constraints=previous["constraints"],
            coverage_summary=previous["metadata"]["noise_coverage"])
        forecasts["signal_plus_thermal"][name] = thermal[name]
    tables = []
    for model, entries in forecasts.items():
        for name, item in entries.items():
            table = item["constraints"].reset_index()
            table.insert(0, "telescope", name)
            table.insert(0, "covariance_model", model)
            tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    saved = dict(
        fingerprint=_denominator_fingerprint(cfg, surveys), parameters=PARAMETERS,
        models=forecasts, constraints=combined,
        analytic_denominators=dict(signal_only=ANALYTIC_DENOMINATOR,
                                   signal_plus_thermal="(P_HI + P_N)**2"),
        added_noise_denominator="P_HI**2 * A_noise_conditional",
        voxel_variance_reused=True, signal_only_results_reused=True)
    joblib.dump(saved, out/"fisher_denominator_comparison.joblib")
    combined.to_csv(out/"fisher_denominator_comparison.csv", index=False)
    return saved


def compare_fisher_denominators(cfg, surveys=None, *, reuse_saved=True):
    """Compare analytic covariance with/without P_N, reusing the CV-only forecast.

    Only the missing thermal-covariance model is integrated. Both models use
    the same voxel RMS, Noise calibration, masks, parameters and CMB prior.
    run_fisher_only already saves this comparison from its single pass, so the
    cache is normally read; the integrals run only if it is missing or stale.
    """
    surveys = SURVEYS if surveys is None else surveys
    if not cfg.run_fisher or cfg.noise_fisher_only:
        raise ValueError("Denominator comparison requires the full Noise table and Fisher enabled.")
    cache_path = Path(cfg.output_dir)/"fisher_denominator_comparison.joblib"
    if reuse_saved and cache_path.is_file():
        saved = joblib.load(cache_path)
        if saved.get("fingerprint") == _denominator_fingerprint(cfg, surveys):
            print("Using saved Fisher results for both analytic denominators.", flush=True)
            return saved
    baseline = load_results(cfg, surveys)
    thermal = {}
    noise, models = NoiseCalibration(cfg), None
    prior = planck_fisher()
    stack = contextlib.ExitStack()  # BLAS limit and worker pool; closed before the models.
    try:
        stack.enter_context(_blas_limit(cfg))
        pool = stack.enter_context(_node_pool(cfg, surveys))
        models = _parent_models(cfg, pool)
        for previous in baseline:
            name = previous["telescope"]
            if previous["metadata"]["noise_fingerprint"] != noise.table.metadata["scientific_fingerprint"]:
                raise ValueError("Saved results and Noise calibration must match.")
            e, frame = experiment(name, cfg), previous["variance_table"]
            print(f"[{name}] Updating covariance with P_N; reusing voxel variance.", flush=True)
            thermal[name] = _thermal_entry(name, *_noise_fisher(
                models, e, frame, cfg, noise, compare_spline=True, include_thermal_noise=True,
                pool=pool), prior)
    finally:
        try:
            stack.close()
        finally:
            if models is not None:
                models.close()
            noise.close()
    return _save_denominator_comparison(cfg, surveys, thermal)


def _foreground_strip_grid(e, geom, cfg, noise, kpar_min):
    """Integrate the removed strip with an exact upper boundary, not a node mask."""
    upper = min(kpar_min, noise.ell[-1])
    if upper <= noise.ell[0]:
        return None
    parallel = np.r_[noise.ell[noise.ell < upper], upper]
    transverse = noise.p
    _, cap = bf.noise_k_limits(geom, e)
    # Split where the spherical boundary crosses the strip boundary.
    knee = np.sqrt(max(0., cap**2-upper**2))
    if transverse[0] < knee < transverse[-1]:
        transverse = np.unique(np.r_[transverse, knee])
    domain = SimpleNamespace(p=transverse, ell=parallel)
    return cylindrical_grid(e, geom, cfg, domain)


def _foreground_strip_fisher(models, e, z, cfg, noise, sigma_mK, kpar_min):
    """Analytic information lost below kpar_min, for both denominators at once."""
    matrices = {key: np.zeros((len(PARAMETERS), len(PARAMETERS)))
                for key in ("signal_only", "signal_plus_thermal")}
    record = dict(removed_nodes=0, removed_mode_weight=0.,
                  removed_kpar_min=np.nan, removed_kpar_max=np.nan)
    geom = models.fid.geometry(z)
    grid = _foreground_strip_grid(e, geom, cfg, noise, kpar_min)
    if grid is None:
        return matrices, record
    p, ell, weights, valid = grid
    # Noise supplies the existing common-domain mask only. Its variance never
    # enters either denominator of this traditional-foreground comparison.
    query = noise.evaluate_amplitude(p, ell, z, sigma_mK)
    amplitude = query["A_noise_conditional"]
    valid &= (weights > 0) & query["valid"] & np.isfinite(amplitude) & (amplitude >= 0)
    if not valid.any():
        return matrices, record
    power, derivatives = models.power_and_derivatives(p[valid], ell[valid], z)
    if not np.all(np.isfinite(power) & (power > 0)):
        raise FloatingPointError("Traditional Fisher requires finite positive HI power.")
    thermal, _ = noise_power(p[valid], ell[valid], geom, e)
    logarithmic = derivatives/power
    w = weights[valid]/(4*np.pi**2)
    matrices["signal_only"] = (logarithmic*w) @ logarithmic.T
    matrices["signal_plus_thermal"] = (
        logarithmic*(w/(1+thermal/power)**2)) @ logarithmic.T
    record.update(removed_nodes=int(valid.sum()),
                  removed_mode_weight=float(weights[valid].sum()),
                  removed_kpar_min=float(ell[valid].min()),
                  removed_kpar_max=float(ell[valid].max()))
    return matrices, record


def _foreground_removed_fisher(models, e, frame, cfg, noise, coverage, kpar_min, *, pool=None):
    """Reuse the saved common-domain redshift nodes, RMS and volume weights.

    With ``pool`` the strip nodes run in worker processes that rebuild
    experiment(name, cfg), as in _noise_fisher_variants; sums keep the serial order.
    """
    matrices = {key: np.zeros((len(PARAMETERS), len(PARAMETERS)))
                for key in ("signal_only", "signal_plus_thermal")}
    samples = frame.loc[np.isfinite(frame.var_noise_mK2) & (frame.var_noise_mK2 > 0),
                        "z_mid"].sort_values().to_numpy()
    if not len(samples):
        raise ValueError("Traditional comparison requires the saved common-domain RMS samples.")
    rows, nodes, records = list(frame.itertuples(index=False)), [], []
    for index, node in enumerate(coverage.itertuples(index=False)):
        if node.status != "ok":
            continue
        row = rows[int(np.searchsorted(frame.z_high.to_numpy(), node.z, side="right"))]
        lo = max(row.z_obs_low, noise.z[0], samples[0])
        hi = min(row.z_obs_high, noise.z[-1], samples[-1])
        nodes.append((index, row, node, e["nu_line"]/(1+lo)-e["nu_line"]/(1+hi)))
    if pool is None:
        evaluated = (_foreground_strip_fisher(models, dict(e, dnutot=dnutot), node.z, cfg, noise,
                                              node.sigma_mK, kpar_min)
                     for _, _, node, dnutot in nodes)
    else:
        evaluated = pool.map(_strip_node_task, [
            (row.telescope, dnutot, node.z, node.sigma_mK, kpar_min)
            for _, row, node, dnutot in nodes], chunksize=1)
    for (index, row, node, _), (lost, record) in zip(nodes, evaluated):
        for key in matrices:
            matrices[key] += node.volume_weight_Mpc3*lost[key]
        records.append(record | dict(z=node.z, sigma_mK=node.sigma_mK,
                                     volume_weight_Mpc3=node.volume_weight_Mpc3))
        if (index+1) % 100 == 0:
            print(f"[{row.telescope}] Foreground strip node {index+1}/{len(coverage)}", flush=True)
    return matrices, pd.DataFrame(records)


def _traditional_fingerprint(comparison, cfg, surveys, kpar_min):
    functions = [_foreground_strip_grid, _foreground_strip_fisher,
                 _foreground_removed_fisher, _strip_node_task, _traditional_fingerprint,
                 _write_traditional_outputs, add_traditional_forecast]
    columns = [key for key in comparison["constraints"]
               if key.startswith("sigma_") and not key.startswith("sigma_ana_trad")]
    return dict(
        schema=1, baseline=comparison["fingerprint"], kpar_min_Mpc_inv=kpar_min,
        baseline_constraints_sha256=hashlib.sha256(np.ascontiguousarray(
            comparison["constraints"][columns].to_numpy()).tobytes()).hexdigest(),
        implementation_sha256=hashlib.sha256("\n".join(
            inspect.getsource(function) for function in functions).encode()).hexdigest(),
        common_matrices_sha256={f"{model}/{name}": hashlib.sha256(
            np.ascontiguousarray(entries[name]["matrices"]["analytic_common"]).tobytes()).hexdigest()
            for model, entries in comparison["models"].items() for name in surveys},
        coverage_sha256={name: hashlib.sha256(
            (Path(cfg.output_dir)/f"noise_coverage_{name}.csv").read_bytes()).hexdigest()
            for name in surveys})


def _write_traditional_outputs(comparison, out):
    """Append two columns while preserving the original six CSV cell strings."""
    columns = ["sigma_ana_trad", "sigma_ana_trad_cmb"]
    tables = [(out/"fisher_denominator_comparison.csv", comparison["constraints"],
               ["covariance_model", "telescope", "param"])]
    tables += [(out/f"constraints_{name}.csv", item["constraints"].reset_index(), ["param"])
               for name, item in comparison["models"]["signal_only"].items()]
    for path, values, keys in tables:
        original = pd.read_csv(path, dtype=str, keep_default_na=False).set_index(keys)
        extra = values.set_index(keys)[columns]
        if not original.index.equals(extra.index):
            raise ValueError(f"{path.name}: parameter rows differ from the saved baseline.")
        for column in columns:
            original[column] = extra[column].map(lambda value: repr(float(value)))
        content = original.to_csv()
        if content != path.read_text():
            path.write_text(content)
    joblib.dump(comparison, out/"fisher_denominator_comparison.joblib")


def add_traditional_forecast(comparison, cfg, surveys=None, *, kpar_min=.01, reuse_saved=True):
    """Append a traditional foreground cut without changing the six baseline columns.

    F_trad = F_common - F(k_parallel < kpar_min). Only the removed strip is
    calculated; both analytic denominators share its nodes and derivatives.
    The new cache lives inside the existing denominator-comparison joblib.
    """
    surveys = list(SURVEYS if surveys is None else surveys)
    if not np.isfinite(kpar_min) or kpar_min < 0:
        raise ValueError("Traditional k_parallel minimum must be finite and nonnegative.")
    if comparison["fingerprint"] != _denominator_fingerprint(cfg, surveys):
        raise ValueError("Traditional comparison requires a matching saved Fisher baseline.")
    fingerprint = _traditional_fingerprint(comparison, cfg, surveys, kpar_min)
    out = Path(cfg.output_dir)
    cached = comparison.get("traditional_foreground", {})
    if reuse_saved and cached.get("fingerprint") == fingerprint:
        print("Using saved traditional foreground comparison; baseline columns are unchanged.", flush=True)
        _write_traditional_outputs(comparison, out)
        return comparison
    result = copy.deepcopy(comparison)
    removed, records = {}, {}
    models, noise, pool = None, None, None
    stack = contextlib.ExitStack()  # BLAS limit and worker pool; closed before the models.
    try:
        if 0 < kpar_min < cfg.kmax:
            stack.enter_context(_blas_limit(cfg))
            pool = stack.enter_context(_node_pool(cfg, surveys))
            # With workers the parent keeps only the fiducial (it also fills the CAMB cache).
            noise, models = NoiseCalibration(cfg), _parent_models(cfg, pool)
        for name in surveys:
            common = {key: entries[name]["matrices"]["analytic_common"]
                      for key, entries in comparison["models"].items()}
            if kpar_min == 0:
                lost = {key: np.zeros_like(value) for key, value in common.items()}
                coverage = pd.DataFrame()
            elif kpar_min >= cfg.kmax:
                lost, coverage = common, pd.DataFrame()
            else:
                voxel = joblib.load(out/f"voxel_noise_{name}.joblib")
                _check_voxel_config(voxel["metadata"]["config"], cfg, name)
                reference = pd.read_csv(out/f"noise_coverage_{name}.csv", float_precision="round_trip")
                lost, coverage = _foreground_removed_fisher(
                    models, experiment(name, cfg), voxel["variance_table"], cfg,
                    noise, reference, kpar_min, pool=pool)
            removed[name], records[name] = lost, coverage
            for model, base in common.items():
                matrix = (base-lost[model])
                matrix = (matrix+matrix.T)/2
                scale = np.sqrt(np.maximum(np.diag(base), np.finfo(float).tiny))
                if np.linalg.eigvalsh(matrix/scale[:, None]/scale[None, :]).min() < -1e-8:
                    raise FloatingPointError(f"{name}: removed foreground information exceeds the baseline.")
                item = result["models"][model][name]
                item["matrices"]["analytic_trad"] = matrix
                item["constraints"]["sigma_ana_trad"] = sigma_from_fisher(matrix)
                item["constraints"]["sigma_ana_trad_cmb"] = (
                    sigma_from_fisher(matrix+planck_fisher()) if np.any(np.diag(matrix) > 0)
                    else np.full(len(PARAMETERS), np.nan))
            print(f"[{name}] Traditional foreground cut: |k_parallel| >= {kpar_min:g} Mpc^-1", flush=True)
    finally:
        try:
            stack.close()
        finally:
            if models is not None:
                models.close()
            if noise is not None:
                noise.close()
    tables = []
    for model, entries in result["models"].items():
        for name, item in entries.items():
            table = item["constraints"].reset_index()
            table.insert(0, "telescope", name)
            table.insert(0, "covariance_model", model)
            tables.append(table)
    result["constraints"] = pd.concat(tables, ignore_index=True)
    result["traditional_foreground"] = dict(
        fingerprint=fingerprint, kpar_min_Mpc_inv=kpar_min,
        method="F_trad = F_common - F_removed; exact strip boundary",
        added_noise_variance=False, removed_matrices=removed, coverage=records,
        baseline_matrices_reused=True, voxel_variances_reused=True)
    _write_traditional_outputs(result, out)
    return result


def plot_results(results, output_dir=None):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for result in results:
        d=result["variance_table"]
        good=d["status"]!="out_of_band"
        axes[0].semilogy(d.loc[good,"z_effective"],d.loc[good,"var_noise_mK2"],label=result["telescope"])
        axes[1].plot(d.loc[good,"z_effective"],d.loc[good,"supported_mode_fraction"],label=result["telescope"])
    axes[0].set(xlabel="z",ylabel=r"$\sigma_N^2$ [mK$^2$]")
    axes[1].set(xlabel="z",ylabel="Baseline coverage after radial cutoff",ylim=(0,1))
    for ax in axes:
        ax.grid(alpha=.3)
    axes[0].legend(fontsize=8)
    if output_dir:
        fig.savefig(Path(output_dir)/"voxel_noise_all_surveys.png",dpi=160)
    return fig
