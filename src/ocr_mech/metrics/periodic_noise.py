"""Test periodic interference separately from plain contrast and generic smoothing."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.fft import fft2, ifft2, fftfreq
from scipy.ndimage import gaussian_filter, maximum_filter


MAIN = "notch"
MODES = ("raw", "contrast", "notch_only", MAIN, "phase", "smooth")
MATCHED = (MAIN, "phase", "smooth")


def opposite(x):
    """The complex-conjugate bin of each unshifted FFT coordinate, including odd sizes."""
    return np.roll(x[::-1, ::-1], (1, 1), axis=(0, 1))


def radius(shape):
    h, w = shape
    return fftfreq(h)[:, None], fftfreq(w)[None, :]


@dataclass
class Detection:
    active: bool
    low: float
    high: float
    peak: float
    pairs: int
    peaks: np.ndarray

    def summary(self):
        return dict(active=self.active, low=self.low, high=self.high, peak=self.peak, pairs=self.pairs)


def find(image):
    """Use only luminance to decide whether to transform a paragraph."""
    y = np.asarray(image.convert("L"), dtype=np.float64)
    low, high = np.percentile(y, [1, 99]).tolist()
    if min(y.shape) < 64 or not 0 < high-low < 150:
        return Detection(False, low, high, 0., 0, np.zeros_like(y, dtype=bool))
    h, w = y.shape
    residual = (y-gaussian_filter(y, .85))*np.outer(np.hanning(h), np.hanning(w))
    power = abs(fft2(residual))**2
    power /= max(1.e-5, power.sum())
    u, v = radius(y.shape)
    r = np.maximum(abs(u), abs(v))
    power[(r < .12) | (r == .5)] = 0.
    peaks = (power >= .001) & (power == maximum_filter(power, 7, mode="wrap"))
    peaks |= opposite(peaks)
    peak = float(power.max())
    count = int(peaks.sum())
    if count % 2:
        raise ValueError("Unpaired frequency peaks")
    return Detection(peak > .005, low, high, peak, count//2, peaks)


def notch(peaks):
    """Gaussian notches around the detected peaks. Preserve DC and self-conjugate bins."""
    if peaks.ndim != 2 or peaks.dtype != bool or not np.array_equal(peaks, opposite(peaks)):
        raise ValueError("Need symmetric 2D peak mask")
    impulse = np.zeros((17, 17))
    impulse[8, 8] = 1.
    attenuation = gaussian_filter(peaks.astype(float), 2., mode="wrap")/gaussian_filter(impulse, 2.)[8, 8]
    attenuation = np.minimum(1., .5*(attenuation+opposite(attenuation)))
    bins = np.arange(peaks.size).reshape(peaks.shape)
    attenuation[bins == opposite(bins)] = 0.
    return attenuation


def controls(attenuation, power):
    """Match squared displacement of the RGB spectrum before clipping."""
    if (power.shape != attenuation.shape or power.ndim != 2 or power.min() < 0
            or not np.isfinite(power).all() or not np.isfinite(attenuation).all()
            or attenuation.min() < 0 or attenuation.max() > 1
            or not np.array_equal(attenuation, opposite(attenuation))):
        raise ValueError("Incompatible attenuation or power")
    bins = np.arange(attenuation.size).reshape(attenuation.shape)
    direction = np.sign(bins-opposite(bins))
    if np.any(attenuation[direction == 0]):
        raise ValueError("Cannot rotate a real self-conjugate bin")
    angle = 2*np.arcsin(attenuation/2)*direction
    phase = np.exp(1j*angle)
    u, v = radius(attenuation.shape)
    r2 = u*u+v*v
    r2[direction == 0] = 0.

    def energy(delta):
        return float((abs(delta)**2*power).sum())

    target = energy(attenuation)
    low, high = 0., 1.
    for _ in range(50):
        if energy(np.expm1(-high*r2)) >= target:
            break
        high *= 2
    for _ in range(50):
        mid = (low+high)/2
        if energy(np.expm1(-mid*r2)) < target:
            low = mid
        else:
            high = mid
    smooth = np.exp(-high*r2) if target else np.ones_like(r2)
    for delta in (phase-1, smooth-1):
        if not np.isclose(energy(delta), target, rtol=1e-8, atol=1e-6):
            raise ValueError("Unmatched spectral displacement")
    return phase, smooth


def pixels(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def render(image, modes=MODES):
    """Keep original pixels exactly when the detector is inactive. No text inputs."""
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or set(modes)-set(MODES):
        raise ValueError("Invalid image condition")
    rgb = image.convert("RGB")
    state = find(rgb)
    if not state.active:
        return {}, state.summary()
    raw = np.asarray(rgb, dtype=np.float64)
    factor = 255./(state.high-state.low)
    base = (raw-state.low)*factor
    spectrum = fft2(raw, axes=(0, 1))
    g = notch(state.peaks)
    gains = {MAIN: 1-g, "notch_only": 1-g}
    if "phase" in modes or "smooth" in modes:
        gains["phase"], gains["smooth"] = controls(g, (abs(spectrum)**2).sum(axis=2))
    outputs, log = {}, {}
    delta = None
    for name in modes:
        clean = name in MATCHED
        reference = base if clean or name == "contrast" else raw
        if name in ("raw", "contrast"):
            view = reference
        else:
            if name not in MATCHED or name == MAIN:
                if delta is None:
                    delta = ifft2(spectrum*(-g[..., None]), axes=(0, 1))
                diff = delta
            else:
                diff = ifft2(spectrum*(gains[name][..., None]-1), axes=(0, 1))
            if abs(diff.imag).max() > 1e-7:
                raise ValueError("Lost frequency symmetry")
            view = reference+diff.real*(factor if clean else 1.)
        actual = pixels(view)
        log[name] = dict(before=rms(view-reference), after=rms(actual.astype(float)-pixels(reference)),
                         clipped=float(np.mean((view < 0) | (view > 255))))
        outputs[name] = Image.fromarray(actual)
    return outputs, dict(state.summary(), transformations=log)
