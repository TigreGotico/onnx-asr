import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from onnx_asr.models.wav2vec2 import Wav2Vec2CtcLogits
from onnx_asr.preprocessors.preprocessor import Preprocessor

VOCAB_SIZE = 4


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, payload: bytes | str | int) -> bytes:
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    data = payload.encode() if isinstance(payload, str) else payload
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _value_info(name: str, dims: list[str]) -> bytes:
    shape = b"".join(_field(1, _field(2, dim)) for dim in dims)
    tensor_type = _field(1, 1) + _field(2, shape)  # elem_type FLOAT
    return _field(1, name) + _field(2, _field(1, tensor_type))


def _reshape_model() -> bytes:
    """ONNX graph `logits = Reshape(x, [0, -1, VOCAB_SIZE])`, encoded by hand.

    onnxruntime ships no ONNX builder and `onnx` is not a test dependency, so the
    ModelProto is written field by field after onnx/onnx.proto.
    """
    shape = np.array([0, -1, VOCAB_SIZE], dtype="<i8")
    initializer = _field(1, 3) + _field(2, 7) + _field(8, "shape") + _field(9, shape.tobytes())
    node = _field(1, "x") + _field(1, "shape") + _field(2, "logits") + _field(4, "Reshape")
    graph = (
        _field(1, node)
        + _field(2, "reshape")
        + _field(5, initializer)
        + _field(11, _value_info("x", ["B", "N"]))
        + _field(12, _value_info("logits", ["B", "T", "V"]))
    )
    opset = _field(1, "") + _field(2, 13)
    return _field(1, 8) + _field(8, opset) + _field(7, graph)


def _identity(_name: str) -> Preprocessor:
    def preprocessor(
        waveforms: npt.NDArray[np.float32], waveforms_lens: npt.NDArray[np.int64]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        return waveforms, waveforms_lens

    return preprocessor


def _load(tmp_path: Path, tokens: list[str], config: dict[str, object] | None = None) -> Wav2Vec2CtcLogits:
    files = {"model": tmp_path / "model.onnx", "vocab": tmp_path / "tokens.txt"}
    files["model"].write_bytes(_reshape_model())
    files["vocab"].write_text("".join(f"{line}\n" for line in tokens), encoding="utf-8")
    if config is not None:
        files["config"] = tmp_path / "config.json"
        files["config"].write_text(json.dumps(config), encoding="utf-8")
    return Wav2Vec2CtcLogits(files, _identity, {})


TOKENS = ["<s> 0", "<pad> 1", "a 2", "b 3"]


def test_selects_pad_as_blank(tmp_path: Path) -> None:
    assert _load(tmp_path, TOKENS)._blank_idx == 1


def test_unknown_blank_token_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="<blank>"):
        _load(tmp_path, TOKENS, {"blank_token": "<blank>"})


def test_encode_returns_normalised_log_probs(tmp_path: Path) -> None:
    model = _load(tmp_path, TOKENS, {"subsampling_factor": 4})
    rng = np.random.default_rng(0)
    waveforms = (rng.standard_normal((2, 16)) * 3 + 5).astype(np.float32)
    lens = np.array([16, 8], dtype=np.int64)
    waveforms[1, 8:] = 0.0

    logprobs, out_lens = model._encode(waveforms, lens)

    assert logprobs.shape == (2, 4, VOCAB_SIZE)
    np.testing.assert_allclose(np.exp(logprobs).sum(axis=-1), 1.0, rtol=1e-5)
    # 16 // 4 + 1 = 5 exceeds the 4 frames, so it is clipped; 8 // 4 + 1 = 3 is not
    assert out_lens.tolist() == [4, 3]

    # Expected values from an independent float64 computation
    expected = []
    for wave, n in zip(waveforms.astype(np.float64), lens, strict=True):
        valid = wave[:n]
        normed = wave.copy()
        normed[:n] = (valid - valid.mean()) / np.sqrt(valid.var() + 1e-7)
        logits = normed.reshape(4, VOCAB_SIZE)
        expected.append(logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True)))
    np.testing.assert_allclose(logprobs, np.array(expected), atol=1e-5)


def test_normalisation_can_be_turned_off(tmp_path: Path) -> None:
    model = _load(tmp_path, TOKENS, {"normalize_audio": False})
    waveforms = np.arange(8, dtype=np.float32)[None, :]
    logprobs, _ = model._encode(waveforms, np.array([8], dtype=np.int64))
    logits = np.arange(8, dtype=np.float64).reshape(2, VOCAB_SIZE)
    expected = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    np.testing.assert_allclose(logprobs[0], expected, atol=1e-6)
