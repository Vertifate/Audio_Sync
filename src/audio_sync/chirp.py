from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import io as scipy_io
from scipy import signal

from .config import ChirpConfig
from .models import DetectionPeak


@dataclass(frozen=True)
class DetectionResult:
    peaks: list[DetectionPeak]
    sample_rate: int
    audio_duration: float
    maximum_correlation: float

    def to_dict(self) -> dict:
        return {
            "peaks": [peak.to_dict() for peak in self.peaks],
            "sample_rate": self.sample_rate,
            "audio_duration": float(self.audio_duration),
            "maximum_correlation": float(self.maximum_correlation),
        }

    @classmethod
    def from_dict(cls, value: dict) -> DetectionResult:
        return cls(
            peaks=[DetectionPeak(**item) for item in value["peaks"]],
            sample_rate=int(value["sample_rate"]),
            audio_duration=float(value["audio_duration"]),
            maximum_correlation=float(value["maximum_correlation"]),
        )


def generate_chirp(config: ChirpConfig) -> np.ndarray:
    config.validate()
    count = max(1, int(round(config.duration * config.sample_rate)))
    times = np.arange(count, dtype=np.float64) / np.float64(config.sample_rate)
    waveform = signal.chirp(
        times,
        f0=config.start_frequency,
        f1=config.end_frequency,
        t1=config.duration,
        method="linear",
    )
    waveform = np.asarray(waveform, dtype=np.float64) * signal.windows.hann(count, sym=False)
    waveform -= np.mean(waveform, dtype=np.float64)
    maximum = np.max(np.abs(waveform))
    if maximum > 0:
        waveform /= np.float64(maximum)
    return np.asarray(waveform, dtype=np.float64)


def _pcm_to_float64(audio: np.ndarray) -> np.ndarray:
    values = np.asarray(audio)
    if np.issubdtype(values.dtype, np.floating):
        result = values.astype(np.float64)
    elif np.issubdtype(values.dtype, np.signedinteger):
        info = np.iinfo(values.dtype)
        result = values.astype(np.float64) / np.float64(max(abs(info.min), info.max))
    elif np.issubdtype(values.dtype, np.unsignedinteger):
        info = np.iinfo(values.dtype)
        midpoint = np.float64(info.max + 1) / np.float64(2.0)
        result = (values.astype(np.float64) - midpoint) / midpoint
    else:
        raise ValueError(f"Unsupported WAV sample type: {values.dtype}")
    if result.ndim == 2:
        result = np.mean(result, axis=1, dtype=np.float64)
    if result.ndim != 1 or result.size == 0:
        raise ValueError("Reference Chirp WAV must contain a non-empty mono or multichannel signal.")
    return np.asarray(result, dtype=np.float64)


def load_reference_chirp(path: str | Path, target_sample_rate: int) -> np.ndarray:
    source_rate, audio = scipy_io.wavfile.read(Path(path))
    values = _pcm_to_float64(audio)
    if int(source_rate) != int(target_sample_rate):
        divisor = math.gcd(int(source_rate), int(target_sample_rate))
        values = signal.resample_poly(
            values,
            int(target_sample_rate) // divisor,
            int(source_rate) // divisor,
        ).astype(np.float64)
    values -= np.mean(values, dtype=np.float64)
    peak = np.max(np.abs(values))
    if peak <= 0:
        raise ValueError("Reference Chirp WAV contains only silence.")
    return np.asarray(values / np.float64(peak), dtype=np.float64)


def chirp_template(config: ChirpConfig) -> np.ndarray:
    if config.reference_audio:
        return load_reference_chirp(config.reference_audio, config.sample_rate)
    return generate_chirp(config)


def write_chirp_wav(
    path: str | Path,
    config: ChirpConfig,
    *,
    silence_seconds: float = 10.0,
    repetitions: int = 1,
) -> Path:
    if silence_seconds < 0 or repetitions <= 0:
        raise ValueError("Silence duration must be non-negative and repetitions must be positive.")
    chirp = chirp_template(config)
    silence = np.zeros(int(round(silence_seconds * config.sample_rate)), dtype=np.float64)
    pattern = np.concatenate((chirp, silence))
    output = np.tile(pattern, repetitions)
    pcm = np.rint(np.clip(output, -1.0, 1.0) * np.float64(32767.0)).astype(np.int16)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    scipy_io.wavfile.write(target, config.sample_rate, pcm)
    return target


class ChirpDetector:
    def __init__(self, config: ChirpConfig):
        config.validate()
        self.config = config
        self.template = chirp_template(config)
        if self.template.size < 8:
            raise ValueError("Chirp template is too short for reliable detection.")
        low = max(20.0, config.start_frequency * 0.8)
        high = min(config.sample_rate * 0.49, config.end_frequency * 1.2)
        self.sos = signal.butter(
            6,
            [low, high],
            btype="bandpass",
            fs=config.sample_rate,
            output="sos",
        )
        self.filtered_template = signal.sosfilt(self.sos, self.template).astype(np.float64)
        self.filtered_template -= np.mean(self.filtered_template, dtype=np.float64)
        self.template_norm = float(np.linalg.norm(self.filtered_template))
        if not math.isfinite(self.template_norm) or self.template_norm <= 0:
            raise ValueError("Chirp template has no energy in the configured frequency band.")

    def _correlation(self, audio: np.ndarray) -> np.ndarray:
        values = np.asarray(audio, dtype=np.float64)
        if values.size < self.filtered_template.size:
            return np.empty(0, dtype=np.float64)
        filtered = signal.sosfilt(self.sos, values).astype(np.float64)
        filtered -= np.mean(filtered, dtype=np.float64)
        numerator = signal.fftconvolve(
            filtered,
            self.filtered_template[::-1],
            mode="valid",
        ).astype(np.float64)
        squared = np.square(filtered, dtype=np.float64)
        size = self.filtered_template.size
        cumulative = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(squared, dtype=np.float64)))
        window_energy = cumulative[size:] - cumulative[:-size]
        maximum_energy = max(float(np.max(window_energy)), 1.0)
        energy_floor = np.finfo(np.float64).eps * np.float64(size) * np.float64(maximum_energy) * 16.0
        usable = window_energy > energy_floor
        normalized = np.zeros_like(numerator, dtype=np.float64)
        denominator = np.sqrt(window_energy[usable]) * np.float64(self.template_norm)
        normalized[usable] = np.abs(numerator[usable]) / denominator
        return np.asarray(np.clip(normalized, 0.0, 1.0), dtype=np.float64)

    def detect(
        self,
        audio: np.ndarray,
        *,
        chunk_seconds: float = 300.0,
    ) -> DetectionResult:
        values = np.asarray(audio, dtype=np.float64)
        if values.ndim != 1 or values.size == 0:
            raise ValueError("Audio must be a non-empty one-dimensional float64 signal.")
        sample_rate = self.config.sample_rate
        chunk_size = max(int(round(chunk_seconds * sample_rate)), self.template.size * 2)
        overlap = max(
            self.template.size,
            int(round(self.config.minimum_peak_distance * sample_rate)),
        )
        collected: list[DetectionPeak] = []
        maximum_correlation = 0.0
        step = max(chunk_size - overlap, 1)

        for chunk_start in range(0, values.size, step):
            chunk_end = min(values.size, chunk_start + chunk_size)
            chunk = values[chunk_start:chunk_end]
            correlation = self._correlation(chunk)
            if correlation.size:
                maximum_correlation = max(maximum_correlation, float(np.max(correlation)))
            distance = max(1, int(round(self.config.minimum_peak_distance * sample_rate)))
            indices, properties = signal.find_peaks(
                correlation,
                height=self.config.threshold,
                prominence=max(0.02, self.config.threshold * 0.1),
                distance=distance,
            )
            heights = properties.get("peak_heights", np.zeros(indices.size, dtype=np.float64))
            prominences = properties.get("prominences", np.zeros(indices.size, dtype=np.float64))
            for index, height, prominence in zip(indices, heights, prominences, strict=True):
                absolute_sample = chunk_start + int(index)
                # The preceding chunk owns every Chirp start it could evaluate fully.
                previous_valid_end = chunk_start + max(0, overlap - self.template.size)
                if chunk_start and absolute_sample <= previous_valid_end:
                    continue
                collected.append(
                    DetectionPeak(
                        time_seconds=np.float64(absolute_sample) / np.float64(sample_rate),
                        correlation=float(np.float64(height)),
                        prominence=float(np.float64(prominence)),
                    )
                )
            if chunk_end == values.size:
                break

        collected.sort(key=lambda peak: peak.time_seconds)
        deduplicated: list[DetectionPeak] = []
        for peak in collected:
            if (
                deduplicated
                and peak.time_seconds - deduplicated[-1].time_seconds < self.config.minimum_peak_distance
            ):
                if peak.correlation > deduplicated[-1].correlation:
                    deduplicated[-1] = peak
            else:
                deduplicated.append(peak)
        return DetectionResult(
            peaks=deduplicated,
            sample_rate=sample_rate,
            audio_duration=np.float64(values.size) / np.float64(sample_rate),
            maximum_correlation=maximum_correlation,
        )
