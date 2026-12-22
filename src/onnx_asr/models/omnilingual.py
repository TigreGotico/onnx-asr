"""Omnilingual ASR CTC model (Meta, 1600+ languages).

The graph is a wav2vec2 encoder with a CTC head. It takes the raw 16 kHz waveform,
so there is no separate feature frontend: the convolutional feature extractor is
part of the graph. One shared vocabulary covers every language, and nothing selects
a language, so the model transcribes whatever it hears.

Reference: https://github.com/facebookresearch/omnilingual-asr (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import numpy.typing as npt

from onnx_asr.asr import TimestampedResult, _AsrWithCtcDecoding
from onnx_asr.onnx import OnnxSessionOptions, create_onnx_session
from onnx_asr.preprocessors.preprocessor import Preprocessor
from onnx_asr.utils import is_float32_array, is_int64_array

BLANK_IDX = 0
"""Index of the CTC blank. The exported vocabulary puts `<s>` there."""

SUBSAMPLING_FACTOR = 320
"""The wav2vec2 feature extractor emits one frame per 320 input samples (20 ms)."""


class OmnilingualCtc(_AsrWithCtcDecoding):
    """Omnilingual ASR CTC model with a single vocabulary for 1600+ languages."""

    def __init__(  # noqa: D107
        self,
        model_files: dict[str, Path],
        preprocessor_factory: Callable[[str], Preprocessor],
        onnx_options: OnnxSessionOptions,
        decoder_config: OnnxSessionOptions | None = None,
    ):
        super().__init__(model_files, preprocessor_factory, onnx_options, decoder_config)
        self._vocab = self._read_tokens(model_files["tokens"])
        self._vocab_size = len(self._vocab)
        self._blank_idx = BLANK_IDX
        self._model = create_onnx_session(model_files["model"], onnx_options)

    @staticmethod
    def _read_tokens(path: Path) -> dict[int, str]:
        """Read a `token id` file where the token may itself be a space."""
        vocab = {}
        with Path(path).open("rt", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                token, index = line.rsplit(" ", 1)
                vocab[int(index)] = token
        return vocab

    @property
    def _preprocessor_name(self) -> str:
        return "identity"

    @property
    def _subsampling_factor(self) -> int:
        return int(self.config.get("subsampling_factor", SUBSAMPLING_FACTOR))

    def _decode_tokens(
        self,
        ids: Iterable[int],
        indices: Iterable[int] | None,
        logprobs: Iterable[float] | None,
        end_indices: Iterable[int] | None,
        *,
        metadata: dict[str, str] | None = None,
    ) -> TimestampedResult:
        """Join the tokens as they are.

        The vocabulary already holds real spaces, so the word separator needs no
        substitution. Only the leading and trailing spaces of a segment go away.
        """
        tokens = [self._vocab[i] for i in ids]
        timestamps = (
            None if indices is None else (self.window_step * self._subsampling_factor * np.asarray(indices)).tolist()
        )
        end_timestamps = (
            None
            if end_indices is None
            else (self.window_step * self._subsampling_factor * np.asarray(end_indices)).tolist()
        )
        return TimestampedResult(
            "".join(tokens).strip(),
            timestamps,
            tokens,
            None if logprobs is None else np.asarray(logprobs).tolist(),
            end_timestamps,
            metadata,
        )

    def _encode(
        self, waveforms: npt.NDArray[np.float32], waveforms_len: npt.NDArray[np.int64], /, **kwargs: object | None
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        (logits,) = self._model.run(["logits"], {"x": waveforms})
        assert is_float32_array(logits)

        logprobs = logits - logits.max(axis=-1, keepdims=True)
        logprobs -= np.log(np.exp(logprobs).sum(axis=-1, keepdims=True))
        assert is_float32_array(logprobs)

        out_lens = waveforms_len // self._subsampling_factor
        out_lens = np.minimum(out_lens, logprobs.shape[1]).astype(np.int64)
        assert is_int64_array(out_lens)
        return logprobs, out_lens
