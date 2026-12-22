"""ASR preprocessor implementations in NumPy."""

from __future__ import annotations

from importlib.resources import as_file, files

import numpy as np
import numpy.typing as npt

import onnx_asr.preprocessors
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import ModelNotSupportedError


class _NumpyPreprocessor:
    def __init__(self, name: str):
        """Create preprocessor.

        Args:
            name: Preprocessor name.

        """
        with (
            as_file(files(onnx_asr.preprocessors).joinpath("data").joinpath("fbanks.npz")) as file,
            np.load(file) as data,
        ):
            self._melscale_fbanks = data[name]


class GigaamPreprocessorNumpy(_NumpyPreprocessor):
    """GigaAM preprocessor implementation in NumPy."""

    _sample_rate = 16_000
    _hop_length = _sample_rate // 100
    _clamp_min = 1e-9
    _clamp_max = 1e9

    def __init__(self, name: str):  # noqa: D107
        assert name in ("gigaam_v2", "gigaam_v4")
        super().__init__(name)
        self._v2 = name == "gigaam_v2"
        self._n_fft = self._sample_rate // (40 if self._v2 else 50)
        self._window = np.hanning(self._n_fft + 1)[:-1].astype(np.float32)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if self._v2:
            waveforms = np.pad(waveforms, ((0, 0), (self._n_fft // 2, self._n_fft // 2)), mode="reflect")

        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._n_fft, axis=1)[:, :: self._hop_length]
        strided_input = strided_input * self._window
        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)).astype(np.float32) ** 2

        mel_energies = np.matmul(spectrum, self._melscale_fbanks)

        return np.log(np.clip(mel_energies, self._clamp_min, self._clamp_max)).transpose(0, 2, 1), (
            waveforms_lens - (0 if self._v2 else self._n_fft)
        ) // self._hop_length + 1


class KaldiPreprocessorNumpy(_NumpyPreprocessor):
    """Kaldi preprocessor implementation with NumPy."""

    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _dither = 0.0
    _remove_dc_offset = True
    _preemphasis_coefficient = 0.97
    _float_eps = float(np.finfo(np.float32).eps)

    def __init__(self, name: str):  # noqa: D107
        assert name in ("kaldi_vosk", "kaldi_hamming", "kaldi_povey")
        super().__init__("kaldi_vosk" if name == "kaldi_vosk" else "kaldi_full_band")
        self._snip_edges = name != "kaldi_vosk"
        self._window = (
            np.hamming(self._win_length).astype(np.float32)
            if name == "kaldi_hamming"
            else np.hanning(self._win_length).astype(np.float32) ** 0.85
        )

    def _symmetric_pad(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.float32]:
        pad_left = self._win_length // 2 - self._hop_length // 2
        pad_right = self._win_length // 2
        res = np.pad(waveforms, ((0, 0), (pad_left, pad_right)), mode="symmetric")
        if waveforms.shape[0] == 1:
            return res

        for i in range(waveforms.shape[0]):
            tail = res[i, pad_left + waveforms_lens[i] :]
            tail[:pad_right] = waveforms[i, waveforms_lens[i] - pad_right : waveforms_lens[i]][::-1]
            tail[pad_right:] = 0
        return res

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if not self._snip_edges:
            waveforms = self._symmetric_pad(waveforms, waveforms_lens)
            features_lens = (waveforms_lens + self._hop_length // 2) // self._hop_length
        else:
            features_lens = 1 + (waveforms_lens - self._win_length) // self._hop_length

        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[
            :, :: self._hop_length
        ]

        if self._dither != 0.0:
            rng = np.random.default_rng()
            strided_input = strided_input + self._dither * rng.standard_normal(strided_input.shape).astype(np.float32)

        if self._remove_dc_offset:
            strided_input = strided_input - np.mean(strided_input, axis=-1, keepdims=True)

        if self._preemphasis_coefficient != 0.0:
            offset_strided_input = np.pad(strided_input, ((0, 0), (0, 0), (1, 0)), mode="edge")
            strided_input = strided_input - self._preemphasis_coefficient * offset_strided_input[..., :-1]

        strided_input = strided_input * self._window
        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)).astype(np.float32) ** 2
        mel_energies = np.matmul(spectrum, self._melscale_fbanks)

        features = np.log(np.maximum(mel_energies, np.finfo(np.float32).eps))
        if features.shape[0] > 0:
            features[np.arange(features.shape[1]) >= features_lens[:, None]] = 0

        return features, features_lens


class NemoPreprocessorNumpy(_NumpyPreprocessor):
    """Nemo preprocessor implementation with NumPy."""

    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _preemph = 0.97
    _log_zero_guard_value = float(2**-24)

    def __init__(self, name: str):  # noqa: D107
        assert name.startswith("nemo")
        super().__init__(name.removesuffix("_vad"))
        self._normalize = not name.endswith("_vad")
        if name == "nemo64":
            self._win_length = 320

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        if self._preemph != 0.0:
            waveforms = waveforms - self._preemph * np.pad(waveforms, ((0, 0), (1, 0)))[:, :-1]
            waveforms[np.arange(waveforms.shape[-1]) >= waveforms_lens[:, None]] = 0

        waveforms = np.pad(waveforms, ((0, 0), (self._n_fft // 2, self._n_fft // 2)))
        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._n_fft, axis=1)[:, :: self._hop_length]
        strided_input = strided_input * np.pad(
            np.hanning(self._win_length), ((self._n_fft - self._win_length) // 2, (self._n_fft - self._win_length) // 2)
        )
        spectrogram = np.abs(np.fft.rfft(strided_input, self._n_fft)).astype(np.float32) ** 2
        mel_spectrogram = np.matmul(spectrogram, self._melscale_fbanks)
        log_mel_spectrogram = np.log(mel_spectrogram + self._log_zero_guard_value)

        features_lens = waveforms_lens // self._hop_length
        mask = np.arange(log_mel_spectrogram.shape[1])[None, :, None] < features_lens[:, None, None]
        if not self._normalize:
            features = np.where(mask, log_mel_spectrogram, 0.0)
            features = np.pad(features, ((0, 0), (0, features.shape[1] % 2), (0, 0)))
            return features.transpose(0, 2, 1), features_lens
        mean = np.divide(
            np.where(mask, log_mel_spectrogram, 0.0).sum(axis=1, keepdims=True),
            features_lens[:, None, None],
            dtype=np.float32,
        )
        var = np.divide(
            np.where(mask, (log_mel_spectrogram - mean) ** 2, 0.0).sum(axis=1, keepdims=True),
            features_lens[:, None, None] - 1,
            dtype=np.float32,
        )
        features = np.where(mask, (log_mel_spectrogram - mean) / (np.sqrt(var) + 1e-5), 0.0)
        return features.transpose(0, 2, 1), features_lens


class TenPreprocessorNumpy(_NumpyPreprocessor):
    """Causal TEN VAD log-Mel features without model-specific normalization."""

    _n_fft = 1024
    _win_length = 768
    _hop_length = 256
    _preemph = np.float32(0.97)
    _log_zero_guard_value = 1e-20

    def __init__(self, name: str):  # noqa: D107
        assert name == "ten"
        super().__init__(name)
        self._window = np.hanning(self._win_length + 1)[:-1].astype(np.float32)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to causal features, padding the last partial hop."""
        waveforms = np.where(np.arange(waveforms.shape[1]) < waveforms_lens[:, None], waveforms, 0.0)
        tail = (-waveforms.shape[1]) % self._hop_length
        waveforms = np.pad(waveforms, ((0, 0), (0, tail)))
        waveforms = waveforms - self._preemph * np.pad(waveforms, ((0, 0), (1, 0)))[:, :-1]
        waveforms = np.pad(waveforms, ((0, 0), (self._win_length - self._hop_length, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[:, :: self._hop_length]
        spectrum = np.abs(np.fft.rfft(frames * self._window, self._n_fft)).astype(np.float32) ** 2
        log_mel_spectrogram = np.log(np.matmul(spectrum, self._melscale_fbanks) + self._log_zero_guard_value)
        features_lens = (waveforms_lens + self._hop_length - 1) // self._hop_length
        mask = np.arange(log_mel_spectrogram.shape[1]) < features_lens[:, None]
        return np.where(mask[:, :, None], log_mel_spectrogram, 0.0).transpose(0, 2, 1), features_lens


class WhisperPreprocessorNumpy(_NumpyPreprocessor):
    """Whisper preprocessor implementation with NumPy."""

    _sample_rate = 16_000
    _chunk_length = 30
    _n_fft = 400
    _win_length = 400
    _hop_length = 160
    _clamp_min = 1e-10

    def __init__(self, name: str):  # noqa: D107
        assert name.startswith("whisper")
        super().__init__(name)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        waveforms = waveforms[:, : self._chunk_length * self._sample_rate]
        waveforms = np.pad(waveforms, ((0, 0), (0, self._chunk_length * self._sample_rate - waveforms.shape[-1])))
        waveforms = np.pad(waveforms, ((0, 0), (self._n_fft // 2, self._n_fft // 2)), mode="reflect")

        strided_input = np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[
            :, :: self._hop_length
        ]
        strided_input = strided_input * np.hanning(self._win_length + 1)[:-1].astype(np.float32)
        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)[:, :-1]).astype(np.float32) ** 2

        mel_spectrogram = np.matmul(spectrum, self._melscale_fbanks)
        log_mel_spectrogram = np.log10(np.maximum(mel_spectrogram, self._clamp_min))
        peak = log_mel_spectrogram.max(axis=(1, 2), keepdims=True)
        features = (np.maximum(log_mel_spectrogram, peak - 8.0) + 4.0) / 4.0
        return features.transpose(0, 2, 1), np.full_like(
            waveforms_lens, self._chunk_length * self._sample_rate // self._hop_length
        )


class SeamlessPreprocessorNumpy(_NumpyPreprocessor):
    """SeamlessM4T (w2v-BERT 2.0) fbank preprocessor in NumPy.

    Mirrors ``transformers.SeamlessM4TFeatureExtractor`` operation for operation,
    so an int8 w2v-BERT graph decodes the same text as the PyTorch pipeline:
    float64 up to the log, the spectrum rounded to complex64 before the power,
    the log mel cast to float32, then per-bin normalisation with the sample
    variance and pairs of frames stacked into 160 values.
    """

    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _stride = 2
    _preemphasis_coefficient = 0.97
    _mel_floor = 1.192092955078125e-07
    _norm_eps = 1e-7

    def __init__(self, name: str):  # noqa: D107
        assert name == "seamless"
        super().__init__(name)
        self._window = np.hanning(self._win_length) ** 0.85

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        features_lens = 1 + (waveforms_lens - self._win_length) // self._hop_length
        num_frames = int(features_lens.max()) if features_lens.size else 0
        # the reference pads an odd frame count to a multiple of the stride and
        # masks the padded frame, so a trailing frame is kept, not dropped
        num_frames += num_frames % self._stride
        batch = np.zeros((waveforms.shape[0], num_frames, self._melscale_fbanks.shape[1]), dtype=np.float32)
        for b in range(waveforms.shape[0]):
            waveform = waveforms[b, : waveforms_lens[b]].astype(np.float64) * (2**15)
            n = int(features_lens[b])
            if n <= 0:
                continue
            frames = np.lib.stride_tricks.sliding_window_view(waveform, self._win_length)[:: self._hop_length][:n]
            frames = frames - frames.mean(axis=-1, keepdims=True)
            frames = np.concatenate(
                [
                    frames[:, :1] * (1 - self._preemphasis_coefficient),
                    frames[:, 1:] - self._preemphasis_coefficient * frames[:, :-1],
                ],
                axis=-1,
            )
            frames = frames * self._window
            spectrum = np.fft.rfft(frames, self._n_fft).astype(np.complex64)
            power = np.abs(spectrum, dtype=np.float64) ** 2
            mel = np.maximum(self._mel_floor, np.dot(power, self._melscale_fbanks))
            # Fortran order, as the reference transposes a (bins, frames) array:
            # the axis-0 mean and variance then sum pairwise along memory, and
            # a C-ordered array gives a different last bit.
            log_mel = np.asfortranarray(np.log(mel).astype(np.float32))
            log_mel = (log_mel - np.expand_dims(log_mel.mean(0), 0)) / np.sqrt(
                np.expand_dims(log_mel.var(0, ddof=1), 0) + self._norm_eps
            )
            batch[b, :n] = log_mel

        features = batch.reshape(batch.shape[0], num_frames // self._stride, -1)
        # the reference masks a stacked frame by its second half, so a pair
        # completed by the padded frame is not counted
        return features, features_lens // self._stride


class W2vBertPreprocessorNumpy(_NumpyPreprocessor):
    """w2v-BERT 2.0 preprocessor implementation with NumPy.

    Reproduces `transformers.SeamlessM4TFeatureExtractor` (the feature extractor of
    `facebook/w2v-bert-2.0`): Kaldi log mel filterbanks with a Povey window, per mel bin
    mean-variance normalization over the valid frames of each utterance, and 2 frame
    stacking into 160 dimensional features.
    """

    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _preemphasis_coefficient = 0.97
    _waveform_scale = float(2**15)
    _mel_floor = 1.192092955078125e-07
    _norm_eps = 1e-7
    _stride = 2

    def __init__(self, name: str):  # noqa: D107
        assert name == "w2vbert"
        super().__init__(name)
        self._window = (np.hanning(self._win_length) ** 0.85).astype(np.float32)

    def __call__(
        self, waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Convert waveforms to model features."""
        features_lens = 1 + (waveforms_lens - self._win_length) // self._hop_length

        # The reference feature extractor works in float64 on 16 bit scaled samples.
        strided_input = (
            np.lib.stride_tricks.sliding_window_view(waveforms, self._win_length, axis=1)[
                :, :: self._hop_length
            ].astype(np.float64)
            * self._waveform_scale
        )
        strided_input = strided_input - np.mean(strided_input, axis=-1, keepdims=True)
        offset_strided_input = np.pad(strided_input, ((0, 0), (0, 0), (1, 0)), mode="edge")
        strided_input = strided_input - self._preemphasis_coefficient * offset_strided_input[..., :-1]
        strided_input = strided_input * self._window

        spectrum = np.abs(np.fft.rfft(strided_input, self._n_fft)) ** 2
        mel_energies = np.matmul(spectrum, self._melscale_fbanks.astype(np.float64))
        features = np.log(np.maximum(mel_energies, self._mel_floor))

        mask = np.arange(features.shape[1])[None, :, None] < features_lens[:, None, None]
        counts = features_lens[:, None, None]
        mean = np.divide(np.where(mask, features, 0.0).sum(axis=1, keepdims=True), counts)
        var = np.divide(np.where(mask, (features - mean) ** 2, 0.0).sum(axis=1, keepdims=True), counts - 1)
        features = np.where(mask, (features - mean) / np.sqrt(var + self._norm_eps), 0.0).astype(np.float32)

        if features.shape[1] % self._stride != 0:
            features = np.pad(features, ((0, 0), (0, self._stride - features.shape[1] % self._stride), (0, 0)))

        features = features.reshape(features.shape[0], features.shape[1] // self._stride, -1)
        features_lens = features_lens // self._stride
        # Stacking an odd frame count leaves one trailing half-padded frame, which the
        # reference feature extractor also masks out. Drop it so that the frame count is
        # exactly max(features_lens): ESPnet builds its attention masks with that length,
        # and a longer tensor would put the subsampled mask out of step with the encoder.
        return features[:, : features_lens.max() if features_lens.size else 0], features_lens


def create_numpy_preprocessor(name: str) -> Preprocessor:
    """Create a NumPy feature extractor by model family."""
    match name:
        case _ if name.startswith("gigaam"):
            return GigaamPreprocessorNumpy(name)
        case _ if name.startswith("kaldi"):
            return KaldiPreprocessorNumpy(name)
        case _ if name.startswith("nemo"):
            return NemoPreprocessorNumpy(name)
        case "w2vbert":
            return W2vBertPreprocessorNumpy(name)
        case "seamless":
            return SeamlessPreprocessorNumpy(name)
        case "ten":
            return TenPreprocessorNumpy(name)
        case _ if name.startswith("whisper"):
            return WhisperPreprocessorNumpy(name)
        case _:
            raise ModelNotSupportedError(name)
