"""HI, thermal and equivalent reconstruction-noise power, plus amplitude S/N.

All comparisons use the instrument/Noise common domain. The reconstruction
covariance is P_HI**2 + D_mock: the conditional mock already includes thermal
noise. Equivalent mock power is for display, not a measured residual spectrum.
Reuse saved voxel RMS inputs; never run voxel or parameter-Fisher forecasts.
Wavenumbers are comoving Mpc^-1 and temperatures are mK.

Configs with n_workers > 1 (forecast_1125) evaluate the redshift nodes in spawned
processes; every sum keeps the serial order, so the results do not change. Configs
without that field (forecast_916, forecast_1120) run serially as before.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import importlib
import inspect
import multiprocessing
from pathlib import Path
import signal
import warnings

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import forecast_916 as forecast


LABELS = {
    "ska_mid1_interferom": "SKA-MID", "chime_icyl": "CHIME",
    "hirax_interferom": "HIRAX", "tianlai_icyl": "Tianlai",
    "meerkat_b1_interferom": "MeerKAT",
}
DENOMINATORS = {
    "cv_limit": "P_HI**2",
    "thermal": "(P_HI + P_N)**2",
    "mock": "P_HI**2 + D_mock = P_HI**2 * (1 + A_noise_conditional)",
}
EXECUTION_FIELDS = ("n_workers", "blas_threads")  # forecast_1125 settings: speed only.
_WORKER = {}  # Filled only inside S/N worker processes, by _init_snr_worker.


def _equivalent_mock_power(power, amplitude):
    """P_eq = P_HI*(sqrt(1+A)-1), rationalized to avoid cancellation."""
    return power * (amplitude / (np.sqrt(1 + amplitude) + 1))


def _information(power, thermal, amplitude, weights):
    """Amplitude S/N squared per unit volume for the three denominators.

    weights integrates k_perp dk_perp dk_parallel on the positive radial half.
    The Gaussian factor is already in 1/(4*pi**2); no extra mode-count factor.
    Ratios avoid squaring large thermal-noise powers near baseline edges.
    """
    w = weights/(4*np.pi**2)
    return dict(cv_limit=float(np.sum(w)),
                thermal=float(np.sum(w/(1 + thermal/power)**2)),
                mock=float(np.sum(w/(1 + amplitude))))


def _rms_samples(frame):
    """Interpolate saved variance versus z_mid, then take sqrt, as in Fisher."""
    good = np.isfinite(frame.var_noise_mK2) & (frame.var_noise_mK2 > 0)
    return frame.loc[good, ["z_mid", "var_noise_mK2"]].sort_values("z_mid").to_numpy().T


def _sigma_at_z(sample_z, sample_var, noise, z):
    """No redshift or RMS endpoint extrapolation."""
    if (not len(sample_z) or not sample_z[0] <= z <= sample_z[-1]
            or not noise.z[0] <= z <= noise.z[-1]):
        return np.nan
    return float(np.sqrt(np.interp(z, sample_z, sample_var)))


def _power_slice(cosmology, instruments, frames, cfg, noise, z_ref, kpar_ref):
    """Compare thermal power and covariance-equivalent mock power at one slice."""
    pmax = np.sqrt(cfg.kmax**2-kpar_ref**2)
    p = np.geomspace(min(1e-4, pmax/1000), pmax, 1000)
    parallel = np.full_like(p, kpar_ref)
    geom = cosmology.geometry(z_ref)
    power = cosmology.signal(p, parallel, z_ref)
    rows = []
    for name, instrument in instruments.items():
        frame = frames[name]
        sample_z, sample_var = _rms_samples(frame)
        sigma = _sigma_at_z(sample_z, sample_var, noise, z_ref)
        thermal = np.full_like(power, np.nan)
        amplitude = np.full_like(power, np.nan)
        instrument_valid = np.zeros_like(p, dtype=bool)
        valid = np.zeros_like(p, dtype=bool)
        # Use the actual saved redshift bin containing this slice.
        containing = frame[(frame.z_obs_low <= z_ref) & (frame.z_obs_high > z_ref)]
        if len(containing) and np.isfinite(sigma) and noise.supports(z_ref, sigma):
            row = containing.iloc[0]
            lo = max(row.z_obs_low, noise.z[0], sample_z[0])
            hi = min(row.z_obs_high, noise.z[-1], sample_z[-1])
            local = dict(instrument, dnutot=instrument["nu_line"]/(1+lo)
                         - instrument["nu_line"]/(1+hi))
            thermal, instrument_valid = forecast.noise_power(p, parallel, geom, local)
            query = noise.evaluate_amplitude(p, parallel, z_ref, sigma)
            amplitude = query["A_noise_conditional"]
            valid = (instrument_valid & query["valid"] & np.isfinite(thermal)
                     & (thermal > 0) & np.isfinite(amplitude) & (amplitude >= 0))
        thermal = np.where(valid, thermal, np.nan)
        amplitude = np.where(valid, amplitude, np.nan)
        equivalent = _equivalent_mock_power(power, amplitude)
        # A=0 implies infinite power ratio, while S/N remains CV-limited.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_mock = power/equivalent
        rows.append(pd.DataFrame(dict(
            telescope=name, z=z_ref, k_Mpc_inv=np.hypot(p, parallel),
            k_perp_Mpc_inv=p, k_parallel_Mpc_inv=parallel, sigma_mK=sigma,
            p_hi_mK2_Mpc3=power, p_noise_mK2_Mpc3=thermal,
            A_noise_conditional=amplitude, D_mock_mK4_Mpc6=power**2*amplitude,
            p_mock_eq_mK2_Mpc3=equivalent, power_ratio=power/thermal,
            power_ratio_mock=ratio_mock, instrument_valid=instrument_valid, valid=valid)))
    return pd.concat(rows, ignore_index=True)


def _information_at_z(cosmology, instrument, geom, cfg, noise, sigma):
    """One shared mode mask for CV, traditional thermal and reconstructed S/N."""
    empty = {key: 0. for key in DENOMINATORS}
    if not np.isfinite(sigma) or not noise.supports(geom["z"], sigma):
        return empty, "outside_z_sigma_support"
    grid = forecast.cylindrical_grid(instrument, geom, cfg, noise)
    if grid is None:
        return empty, "no_k_overlap"
    p, parallel, weights, valid = grid
    query = noise.evaluate_amplitude(p, parallel, geom["z"], sigma)
    amplitude = query["A_noise_conditional"]
    valid = (valid & (weights > 0) & query["valid"]
             & np.isfinite(amplitude) & (amplitude >= 0))
    if not valid.any():
        return empty, "no_valid_noise_modes"
    power = cosmology.signal(p[valid], parallel[valid], geom["z"])
    thermal, measured = forecast.noise_power(p[valid], parallel[valid], geom, instrument)
    if not np.all(measured & np.isfinite(power) & (power > 0)
                  & np.isfinite(thermal) & (thermal >= 0)):
        raise FloatingPointError("Invalid HI or thermal power on common modes.")
    return _information(power, thermal, amplitude[valid], weights[valid]), "ok"


def _init_snr_worker(module, config, surveys):
    """Rebuild the forecast module, Config, fiducial model and Noise table in a worker.

    Notebooks point this module at forecast_1125 or forecast_1120, but a spawned
    worker would import forecast_916, so the parent passes the module name. A
    failure is kept and raised by the first task, so its traceback reaches the parent.
    """
    global forecast
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The parent handles interrupts.
    try:
        forecast = importlib.import_module(module)
        cfg = forecast.Config(**config)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # The parent already reported baseline warnings.
            instruments = {name: forecast.experiment(name, cfg) for name in surveys}
        _WORKER.update(blas=threadpool_limits(limits=getattr(cfg, "blas_threads", 1)), cfg=cfg,
                       cosmology=forecast.Cosmology(cfg), noise=forecast.NoiseCalibration(cfg),
                       instruments=instruments)
    except Exception as error:  # Any failure: re-raised by _snr_node_task.
        _WORKER["error"] = error


def _snr_node_task(task):
    """Worker side of _redshift_snr: the information at one redshift node."""
    if "error" in _WORKER:
        raise RuntimeError("S/N worker initialisation failed.") from _WORKER["error"]
    name, dnutot, z, sigma = task
    cosmology = _WORKER["cosmology"]
    local = dict(_WORKER["instruments"][name], dnutot=dnutot)
    return _information_at_z(cosmology, local, cosmology.geometry(z), _WORKER["cfg"],
                             _WORKER["noise"], sigma)


def _redshift_snr(cosmology, name, instrument, frame, cfg, noise, pool=None):
    """Match the saved Noise Fisher redshift intervals and calibration RMS.

    With ``pool`` the redshift nodes run in worker processes; sums keep the serial order.
    """
    sample_z, sample_var = _rms_samples(frame)
    cumulative = {key: 0. for key in DENOMINATORS}
    plan = []  # (index, record, dnutot, [(z, weight, sigma)]); no nodes = skipped row.
    for index, row in enumerate(frame.itertuples(index=False)):
        record = dict(telescope=name, z_low=row.z_low, z_high=row.z_high,
                      z_effective=np.nan, status="out_of_band", volume_Mpc3=0.,
                      queried_volume_Mpc3=0., gaussian_mode_count=np.nan)
        for key in DENOMINATORS:
            record[f"snr_{key}"] = np.nan
            record[f"snr_cumulative_{key}"] = np.nan
        if row.status == "out_of_band":
            plan.append((index, record, None, []))
            continue
        if not len(sample_z):
            plan.append((index, record | {"status": "no_voxel_noise_samples"}, None, []))
            continue
        lo = max(row.z_obs_low, noise.z[0], sample_z[0])
        hi = min(row.z_obs_high, noise.z[-1], sample_z[-1])
        if hi <= lo:
            plan.append((index, record | {"status": "outside_redshift_support"}, None, []))
            continue
        dnutot = instrument["nu_line"]/(1+lo) - instrument["nu_line"]/(1+hi)
        zs, wz = forecast.gauss_interval(lo, hi, cfg.n_z)
        plan.append((index, record, dnutot, [(z, weight, _sigma_at_z(sample_z, sample_var, noise, z))
                                             for z, weight in zip(zs, wz)]))
    tasks = [(name, dnutot, z, sigma) for _, _, dnutot, nodes in plan for z, _, sigma in nodes]
    if pool is None:
        evaluated = (_information_at_z(cosmology, dict(instrument, dnutot=dnutot),
                                       cosmology.geometry(z), cfg, noise, sigma)
                     for _, dnutot, z, sigma in tasks)
    else:
        evaluated = pool.map(_snr_node_task, tasks, chunksize=1)
    rows = []
    for index, record, _, nodes in plan:
        if not nodes:
            rows.append(record)
            continue
        information = {key: 0. for key in DENOMINATORS}
        volume = supported_volume = weighted_z = 0.
        states = []
        for z, weight, _ in nodes:
            values, status = next(evaluated)
            dv = weight*cosmology.volume_element(z, instrument)
            volume += dv
            weighted_z += dv*z
            states.append(status)
            if status == "ok":
                supported_volume += dv
                for key in information:
                    information[key] += dv*values[key]
        record.update(z_effective=weighted_z/volume, volume_Mpc3=supported_volume,
                      queried_volume_Mpc3=volume)
        if supported_volume > 0:
            record["status"] = "ok" if all(s == "ok" for s in states) else "partial_noise_support"
            for key, value in information.items():
                cumulative[key] += value
                record[f"snr_{key}"] = np.sqrt(value)
                record[f"snr_cumulative_{key}"] = np.sqrt(cumulative[key])
            record["gaussian_mode_count"] = 2*information["cv_limit"]
        else:
            record["status"] = states[0] if len(set(states)) == 1 else "no_supported_modes"
        rows.append(record)
        if (index+1) % 50 == 0:
            print(f"S/N: {name}, bin {index+1}/{len(frame)}.", flush=True)
    return pd.DataFrame(rows)


def compute_snr(cfg, surveys=None, *, z_ref=1., kpar_ref=None, reuse_saved=True):
    """Read matching diagnostics or compute only the two original figures' data."""
    surveys = list(forecast.SURVEYS if surveys is None else surveys)
    kpar_ref = min(.005, cfg.kmax/2) if kpar_ref is None else float(kpar_ref)
    if not surveys or not np.isfinite(z_ref) or z_ref <= 0:
        raise ValueError("Choose at least one survey and a finite positive z_ref.")
    if not np.isfinite(kpar_ref) or not 0 < kpar_ref < cfg.kmax:
        raise ValueError("kpar_ref must be positive and below the total-k ceiling.")
    out = Path(cfg.output_dir)
    instruments = {name: forecast.experiment(name, cfg) for name in surveys}
    frames, calibration_ids = {}, set()
    paths = [Path(forecast.__file__), Path(forecast.bf.__file__),
             Path(forecast.ex.__file__), forecast.NOISE_ROOT/"noise_hkl.py"]
    for name in surveys:
        path = out/f"voxel_noise_{name}.joblib"
        voxel = joblib.load(path)
        forecast._check_voxel_config(voxel["metadata"]["config"], cfg, name)
        frames[name] = voxel["variance_table"]
        calibration_ids.add(voxel["metadata"]["noise_fingerprint"])
        paths.append(path)
    paths.extend(Path(e["baseline_source"]) for e in instruments.values()
                 if Path(e["baseline_source"]).is_file())
    functions = [_equivalent_mock_power, _information, _rms_samples, _sigma_at_z,
                 _power_slice, _information_at_z, _init_snr_worker, _snr_node_task,
                 _redshift_snr, compute_snr]
    stat = Path(cfg.noise_file).stat()
    fingerprint = dict(
        schema=2, surveys=surveys,
        config={key: value for key, value in asdict(cfg).items() if key not in EXECUTION_FIELDS}, z_ref=z_ref, kpar_ref=kpar_ref,
        denominators=DENOMINATORS, domain="instrument/Noise common support",
        calculation_sha256=hashlib.sha256("\n".join(inspect.getsource(f) for f in functions).encode()).hexdigest(),
        sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        noise_file_size=stat.st_size, noise_file_mtime_ns=stat.st_mtime_ns)
    cache_path = out/"snr_diagnostics.joblib"
    if reuse_saved and cache_path.is_file():
        saved = joblib.load(cache_path)
        if saved.get("fingerprint") == fingerprint:
            print("S/N: read matching common-domain diagnostics; no integrals rerun.", flush=True)
            return saved
    noise, cosmology, pool = forecast.NoiseCalibration(cfg), None, None
    try:
        if calibration_ids != {noise.table.metadata["scientific_fingerprint"]}:
            raise ValueError("Noise calibration changed; verify the saved RMS matching first.")
        cosmology = forecast.Cosmology(cfg)  # One fiducial model; no parameter derivatives.
        curves = _power_slice(cosmology, instruments, frames, cfg, noise, z_ref, kpar_ref)
        workers = getattr(cfg, "n_workers", 1)  # Configs without the field stay serial.
        if workers > 1:
            pool = ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_snr_worker,
                initargs=(forecast.__name__, asdict(cfg), tuple(instruments)))
        bins = []
        for name, instrument in instruments.items():
            bins.append(_redshift_snr(cosmology, name, instrument, frames[name], cfg, noise, pool))
            print(f"S/N: {name} complete.", flush=True)
    finally:
        try:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
        finally:
            if cosmology is not None:
                cosmology.close()
            noise.close()
    result = dict(
        fingerprint=fingerprint, power_slice=curves, redshift=pd.concat(bins, ignore_index=True),
        denominators=DENOMINATORS, domain="instrument/Noise common support",
        mock_power_definition="P_mock_eq=P_HI*(sqrt(1+A)-1); covariance equivalent, not a residual-field PSD",
        normalization="Linear Noise interpolation of A=N_cal*tf_var/(2*tf_mean**2); no extra mode-count factors",
        interpretation="Unmarginalized HI power amplitude; not f_NL significance; no CMB",
        mock_includes_thermal=True, voxel_variance_reused=True)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, cache_path)
    result["redshift"].to_csv(out/"snr_by_redshift.csv", index=False)
    return result


def _plot_snr(data, cfg):
    """Keep the two original 1x2 figures; color=instrument, style=model."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = data["fingerprint"]["surveys"]
    curves, redshift = data["power_slice"], data["redshift"]
    out = Path(cfg.output_dir)
    colors = plt.get_cmap("tab10").colors
    figure_power, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    signal = curves[curves.telescope == names[0]]
    axes[0].loglog(signal.k_Mpc_inv, signal.p_hi_mK2_Mpc3, "k--", lw=2,
                   label=r"$P_{\rm HI}$")
    for i, name in enumerate(names):
        frame = curves[curves.telescope == name]
        color = colors[i % len(colors)]
        axes[0].loglog(frame.k_Mpc_inv, frame.p_noise_mK2_Mpc3,
                       color=color, label=LABELS.get(name, name))
        axes[0].loglog(frame.k_Mpc_inv, frame.p_mock_eq_mK2_Mpc3.where(
            frame.p_mock_eq_mK2_Mpc3 > 0), color=color, ls="--")
        axes[1].loglog(frame.k_Mpc_inv, frame.power_ratio, color=color)
        axes[1].loglog(frame.k_Mpc_inv, frame.power_ratio_mock.where(
            np.isfinite(frame.power_ratio_mock) & (frame.power_ratio_mock > 0)),
            color=color, ls="--")
    axes[0].set_ylabel(r"Power [mK$^2$ Mpc$^3$]")
    axes[0].set_title("HI, thermal and equivalent mock power")
    axes[1].set_ylabel("Power ratio")
    axes[1].set_title("Signal / thermal or equivalent mock power")
    axes[1].axhline(1, color="0.5", lw=1, ls=":")
    axes[0].legend(fontsize=8, ncol=2, loc="lower left")
    axes[1].legend(handles=[
        Line2D([], [], color="0.3", label=r"$P_{\rm HI}/P_N$ (thermal)"),
        Line2D([], [], color="0.3", ls="--", label=r"$P_{\rm HI}/P_{\rm mock,eq}$ (includes thermal)"),
    ], fontsize=8)
    for ax in axes:
        ax.set_xlabel(r"Total $k$ [Mpc$^{-1}$]")
        ax.set_xlim(signal.k_Mpc_inv.iloc[0], cfg.kmax)
        ax.grid(True, which="both", alpha=.2)
    figure_power.suptitle(
        rf"$z={data['fingerprint']['z_ref']:g}$, "
        rf"$k_\parallel={data['fingerprint']['kpar_ref']:g}$ Mpc$^{{-1}}$; "
        rf"$k\leq {cfg.kmax:g}$ Mpc$^{{-1}}$; common instrument/Noise domain")
    figure_power.savefig(out/"snr_power_ratio.png", dpi=180)

    figure_snr, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    styles = dict(thermal="-", cv_limit="--", mock="-.")
    summary = []
    for i, name in enumerate(names):
        frame = redshift[redshift.telescope == name]
        color = colors[i % len(colors)]
        for ax, prefix in [(axes[0], "snr_"), (axes[1], "snr_cumulative_")]:
            for key, style in styles.items():
                values = frame[prefix+key]
                ax.semilogy(frame.z_effective, values.where(values > 0), color=color,
                             ls=style, alpha=.6 if key == "cv_limit" else 1.,
                             label=LABELS.get(name, name) if key == "thermal" else None)
        valid = frame[frame.snr_cv_limit.notna()]
        last = valid.iloc[-1] if len(valid) else None
        summary.append(dict(telescope=name,
            snr_total=float(last.snr_cumulative_thermal) if last is not None else np.nan,
            snr_cv_limit_total=float(last.snr_cumulative_cv_limit) if last is not None else np.nan,
            snr_mock_total=float(last.snr_cumulative_mock) if last is not None else np.nan))
    for ax in axes:
        ax.set_xlabel("Redshift z")
        ax.set_ylabel("Power-spectrum detection S/N")
        ax.grid(True, which="both", alpha=.2)
    axes[0].set_title(rf"Per redshift bin ($\Delta z={cfg.delta_z:g}$)")
    axes[1].set_title("Cumulative over the common redshift domain")
    axes[0].legend(fontsize=8)
    axes[1].legend(handles=[
        Line2D([], [], color="0.3", label=r"Thermal: $(P_{\rm HI}+P_N)^2$"),
        Line2D([], [], color="0.5", ls="--", label=r"CV limit: $P_{\rm HI}^2$"),
        Line2D([], [], color="0.3", ls="-.", label=r"Mock: $P_{\rm HI}^2+D_{\rm mock}$ (includes thermal)"),
    ], title="Denominator", fontsize=8, title_fontsize=8)
    figure_snr.suptitle(
        rf"Common instrument/Noise domain: $k_{{\max}}={cfg.kmax:g}$ Mpc$^{{-1}}$; "
        "unmarginalized HI amplitude")
    figure_snr.savefig(out/"snr_by_redshift.png", dpi=180)
    return figure_power, figure_snr, pd.DataFrame(summary)


def plot_snr(cfg, surveys=None, *, z_ref=1., kpar_ref=None, reuse_saved=True):
    """Save the two original figures with added mock curves and return totals."""
    import matplotlib

    data = compute_snr(cfg, surveys, z_ref=z_ref, kpar_ref=kpar_ref, reuse_saved=reuse_saved)
    with matplotlib.rc_context({
        "text.usetex": False, "font.family": "DejaVu Sans", "font.size": 10,
        "font.weight": "normal", "axes.labelsize": 11, "axes.labelweight": "normal",
        "axes.titlesize": 12, "axes.titleweight": "normal", "figure.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "mathtext.default": "it",
    }):
        return _plot_snr(data, cfg)


if __name__ == "__main__":
    import json
    import matplotlib

    matplotlib.use("Agg")
    config = forecast.Config(**json.loads(
        (forecast.ROOT/"outputs_916/run_config.json").read_text()))
    _, _, totals = plot_snr(config)
    print(totals.to_string(index=False))
