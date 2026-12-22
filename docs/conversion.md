# Convert a Model to ONNX

Follow the instructions for your model below. If the exporter does not create
`config.json`, add it to the output directory. The following example is for
Parakeet TDT 0.6B v3.

```json
{
    "model_type": "nemo-conformer-tdt",
    "max_audio_samples": 6399999,
    "features_size": 128,
    "subsampling_factor": 8,
    "max_tokens_per_step": 10,
    "encoder_hidden_size": 1024,
    "decoder_hidden_size": 640,
    "decoder_layers": 2
}
```

Choose `model_type` from the
[supported model types](supported-models.md#supported-model-types). Set `features_size` and
`subsampling_factor` to match the exported encoder. NeMo preprocessors support
64, 80, or 128 mel features. Common subsampling factors are 2, 4, and 8.
`max_tokens_per_step` limits tokens emitted at one encoder position during greedy
RNN-T/TDT decoding.

`max_audio_samples` is the maximum input length in samples at the model sample rate.
The NeMo and GigaAM ASR wrappers calculate it from the encoder and preprocessor.

For automatic [TensorRT decoder profiles](inference-configuration.md#shape-profiles),
the GigaAM RNN-T and NeMo RNN-T/TDT wrappers save `encoder_hidden_size`,
`decoder_hidden_size` and `decoder_layers` in `config.json`. Older exports still
work without these fields. Canary uses `decoder_hidden_size`, `decoder_layers`
and `max_sequence_length`. Cohere also saves `decoder_kv_size` for its attention cache.

If the exporter saves weights in separate `.onnx.data` files, keep each file in
the same directory as its corresponding `.onnx` file.

You can upload the exported model to the Hugging Face Hub and download it with `load_model`.

Optionally, simplify and optimize the exported ONNX graphs with [OnnxSlim](https://github.com/inisis/OnnxSlim). Check recognition results after optimization.

## INT8 and mixed FP16

For NeMo Conformer, Canary, Cohere Transcribe 2, GigaAM v4, GigaAM Multilingual v2 and SenseVoice, run either
command from the repository root. For [Whisper ORT](#openai-whisper-with-onnxruntime-export),
only FP16 uses this converter. Replace
`model-dir` with the directory containing the FP32 graphs and `config.json`.

```sh
python -m wrappers.convert model-dir int8
python -m wrappers.convert model-dir fp16
```

The converter saves `.int8.onnx` or `.fp16.onnx` files alongside the originals.
Keep all graphs from the same variant together.

## NVIDIA NeMo Conformer/FastConformer/Parakeet

From the repository root, install the export dependencies:

```sh
pip install -e ".[cpu]" "nemo_toolkit[asr]" onnx onnxscript
```

Pass a Hugging Face model ID or the path to a local `.nemo` checkpoint:

```py
from wrappers.nemo import NemoASR

NemoASR("nvidia/parakeet-tdt-0.6b-v3").export("nemo-onnx")
```

The wrapper writes the FP32 graphs, `config.json` and `vocab.txt`.
For hybrid checkpoints such as `nvidia/stt_ru_fastconformer_hybrid_large_pc`,
it exports both CTC and RNN-T. Pass `decoder_type="ctc"` or `decoder_type="rnnt"`
to `NemoASR` to export one head. Use a separate directory for each export.

## NVIDIA NeMo Canary

From the [onnx-asr](https://github.com/istupakov/onnx-asr) repository root, install the dependencies:

```sh
pip install -e ".[cpu]" "nemo_toolkit[asr]" onnx onnxscript
```

Export the model:

```py
from wrappers.nemo import NemoASR

NemoASR("nvidia/canary-1b-v2").export("canary-onnx")
```

For Flash models, replace `nvidia/canary-1b-v2` with `nvidia/canary-1b-flash` or
`nvidia/canary-180m-flash`.

The wrapper exports `encoder-model.onnx` and `decoder-model.onnx` in FP32 and saves
`vocab.txt` and `config.json` with `model_type` set to `nemo-conformer-aed`.

## GigaChat GigaAM v2/v3/v4 and Multilingual v1/v2

For v2, v3, and Multilingual v1, use the [official GigaAM ONNX exporter](https://github.com/salute-developers/GigaAM#onnx-export-and-inference).

For v4 and Multilingual v2, use the `GigaamASR` wrapper as shown below.

From the [onnx-asr](https://github.com/istupakov/onnx-asr) repository root, install the dependencies:

```sh
git clone https://github.com/salute-developers/GigaAM.git
pip install "torch>=2.6" "torchaudio>=2.6" --index-url https://download.pytorch.org/whl/cpu
pip install ./GigaAM -e ".[cpu]" onnx onnxscript "onnx-ir>=1.2.0"
```

Export the model:

```py
from wrappers.gigaam import GigaamASR

GigaamASR("v4_ctc").export("gigaam-onnx")
```

For other checkpoints, replace `v4_ctc` with `v4_rnnt` or `multilingual_v2_rnnt`.
Use a separate output directory for each checkpoint.

The wrapper exports both raw and E2E heads in FP32 and saves the vocabularies and `config.json`.

## Cohere Transcribe 2.0 Nano

From the repository root, install the export dependencies.

```sh
pip install -e ".[cpu,hub]" torch "transformers>=5.27.1" onnx onnxscript
```

Pass the Hugging Face model ID or a local checkpoint directory.

```py
from wrappers.cohere import CohereASR

CohereASR("CohereLabs/cohere-transcribe-2.0-nano").export("cohere-transcribe-2.0-nano-onnx")
```

The wrapper saves `encoder-model.onnx` and `decoder-model.onnx` in FP32.
Keep `config.json`, `vocab.txt` and `alignment.json` in the same directory for all
variants. The encoder provides both outputs needed for word timestamps.

Use the [precision converter](#int8-and-mixed-fp16) for INT8 on CPU or mixed
FP16 on CUDA and TensorRT.

## SenseVoiceSmall

From the repository root, install the export dependencies.

```sh
pip install -e ".[cpu]" funasr torch torchaudio onnx onnxscript
```

Pass a Hugging Face model ID or a local checkpoint directory.

```py
from wrappers.sensevoice import SenseVoiceASR

SenseVoiceASR("FunAudioLLM/SenseVoiceSmall").export("sensevoice-onnx")
```

The wrapper saves `model.onnx` (FP32), `config.json` and `vocab.txt`.

## OpenAI Whisper (with `onnxruntime` export)

Export FP32 or INT8 from a local Whisper checkpoint using `transformers==4.46.3`.
For FP16, convert the FP32 export.

```sh
hf download openai/whisper-base --local-dir ./whisper-base --include '*.json' merges.txt model.safetensors
python -m wrappers.whisper_onnx ./whisper-base ./whisper-onnx
python -m wrappers.whisper_onnx ./whisper-base ./whisper-onnx --int8
python -m wrappers.convert ./whisper-onnx fp16
```

## OpenAI Whisper (with `optimum` export)

Use [Convert to ONNX](https://huggingface.co/spaces/onnx-community/convert-to-onnx)
to export Whisper, Lite Whisper, or CrisperWhisper for use with onnx-asr.
For manual exports, you may need to adjust `config.json` and `generation_config.json`.

Export the model with the Hugging Face Optimum CLI:

```sh
optimum-cli export onnx --model openai/whisper-base ./whisper-onnx
```

## Hugging Face Wav2Vec2 CTC

> [!NOTE]
> These conversion instructions were contributed by [JarbasAI](https://github.com/JarbasAl).
> The project maintainer has not personally tested this conversion procedure.

Install **Transformers** and **PyTorch**:

```sh
pip install transformers torch
```

Include feature normalization (`do_normalize`) in the exported graph. This lets
the model use the `"identity"` preprocessor and accept raw waveforms without a
separate feature extractor.

```py
import json
from pathlib import Path

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

hf_model_id = "proxectonos/Nos_ASR-wav2vec2-xls-r-300m-gl"
onnx_dir = Path("wav2vec2-onnx")
onnx_dir.mkdir(exist_ok=True)

model = Wav2Vec2ForCTC.from_pretrained(hf_model_id).eval()
processor = Wav2Vec2Processor.from_pretrained(hf_model_id)
do_normalize = bool(processor.feature_extractor.do_normalize)


class NormalizedWav2Vec2(torch.nn.Module):
    def forward(self, input_values, input_lengths):
        if do_normalize:
            mask = torch.arange(input_values.shape[1])[None, :] < input_lengths[:, None]
            count = input_lengths.to(input_values.dtype).clamp(min=1)[:, None]
            mean = (input_values * mask).sum(dim=1, keepdim=True) / count
            var = (((input_values - mean) * mask) ** 2).sum(dim=1, keepdim=True) / count
            input_values = torch.where(mask, (input_values - mean) / torch.sqrt(var + 1e-5), input_values)
        logits = model(input_values).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)


torch.onnx.export(
    NormalizedWav2Vec2(),
    (torch.randn(1, 16000), torch.tensor([16000], dtype=torch.int64)),
    str(onnx_dir / "model.onnx"),
    input_names=["input_values", "input_lengths"],
    output_names=["logprobs"],
    dynamic_axes={
        "input_values": {0: "batch", 1: "time"},
        "input_lengths": {0: "batch"},
        "logprobs": {0: "batch", 1: "frames"},
    },
    opset_version=18,
)

vocab = processor.tokenizer.get_vocab()
pad_token = processor.tokenizer.pad_token
word_delimiter = processor.tokenizer.word_delimiter_token

with (onnx_dir / "vocab.txt").open("wt") as f:
    for token, idx in sorted(vocab.items(), key=lambda kv: kv[1]):
        token = "<blk>" if token == pad_token else "▁" if token == word_delimiter else token
        f.write(f"{token} {idx}\n")

subsampling_factor = 1
for layer in model.wav2vec2.feature_extractor.conv_layers:
    stride = layer.conv.stride
    subsampling_factor *= stride[0] if isinstance(stride, tuple) else stride

with (onnx_dir / "config.json").open("wt") as f:
    json.dump({"model_type": "wav2vec2-ctc", "subsampling_factor": subsampling_factor}, f, indent=2)
```

The pad token becomes `<blk>` (CTC blank, auto-detected by the vocab loader) and the
word-delimiter token (`|`) becomes `▁`, which onnx-asr converts to a literal space
when decoding. `subsampling_factor` is the product of the feature-encoder conv strides
(320 for the standard wav2vec2/XLS-R conv stack). It is used to estimate valid output
lengths and scale token timestamps.

## HuggingFace w2v-BERT 2.0 CTC (pre-built graphs)

A `Wav2Vec2BertForCTC` fine-tune exported from PyTorch takes raw audio only if the
feature extraction was traced into the graph. A graph exported the other way, with
`input_features` of 160 values per step and an `attention_mask`, keeps the
`SeamlessM4TFeatureExtractor` outside. onnx-asr runs such a graph as `w2v-bert-ctc`
and computes the features itself with the `seamless` preprocessor, which reproduces
the HuggingFace extractor: 80 Kaldi-style log mel bins per 10 ms, per-bin
normalisation over the utterance with the sample variance, pairs of frames stacked.
On the CPU (NumPy) path the features are identical to the HuggingFace extractor bit
for bit, which is what makes an int8 graph decode the same text as the pipeline it
was quantised from.

Lay the model out as:

```
model.int8.onnx   # or model.onnx; inputs input_features, attention_mask; output logits
vocab.txt         # "<token> <id>" per line, from vocab.json, with the pad token as <blk> and | as ▁
config.json       # {"model_type": "w2v-bert-ctc", "subsampling_factor": 640}
```

`subsampling_factor` is 640: 10 ms frames, stacked in pairs, then the adapter's
stride of 2. It scales token timestamps and nothing else. Load with
`onnx_asr.load_model("w2v-bert-ctc", path, quantization="int8")`.

## NVIDIA NeMo QuartzNet/Jasper

> [!NOTE]
> These conversion instructions were contributed by [JarbasAI](https://github.com/JarbasAl).
> The project maintainer has not personally tested this conversion procedure.

Install **NeMo Toolkit**:

```sh
pip install "nemo_toolkit[asr]"
```

QuartzNet and Jasper are convolutional character CTC models. They take 64 log-mel
features, not 80, and `ConvASREncoder._prepare_for_export` turns off every
`MaskedConv1d` before the trace, so the exported graph has no time mask and the
exporter drops the unused `length` input. onnx-asr feeds `length` only when the graph
declares it, so the length-free export loads as `nemo-conformer-ctc`:

```py
import json
from pathlib import Path

import nemo.collections.asr as nemo_asr

model = nemo_asr.models.ASRModel.from_pretrained("stt_en_jasper10x5dr")
# QuartzNet checkpoints are on the NGC catalog as `stt_<lang>_quartznet15x5`. Names
# that NeMo does not list are loaded from the downloaded file instead:
# model = nemo_asr.models.ASRModel.restore_from("stt_en_quartznet15x5.nemo")

onnx_dir = Path("quartznet-onnx")
onnx_dir.mkdir(exist_ok=True)
model.export(str(onnx_dir / "model.onnx"))

# Character models have a vocabulary, not a tokenizer. onnx-asr renders the space
# token as U+2581 and the CTC blank, which NeMo keeps implicit, as the last id.
with Path(onnx_dir, "vocab.txt").open("wt") as f:
    for i, token in enumerate([*model.decoder.vocabulary, "<blk>"]):
        f.write(f"{'▁' if token == ' ' else token} {i}\n")

with Path(onnx_dir, "config.json").open("wt") as f:
    json.dump(
        {
            "model_type": "nemo-conformer-ctc",
            "features_size": model.cfg.preprocessor.features,
            "subsampling_factor": 2,
        },
        f,
        indent=2,
    )
```

`features_size` is 64 for QuartzNet15x5 and Jasper10x5. onnx-asr uses the `nemo64`
preprocessor with a 20 ms Hann window, a 10 ms frame step, a 512-point FFT, and
per-feature normalization. NeMo models with 80 or 128 mel features use a 25 ms window.
`subsampling_factor` is 2, the stride of the first convolution; it determines valid
output lengths for CTC decoding and scales token timestamps.

With convolution masks disabled in the exported graph, padding can affect valid
output frames when recordings of different lengths are processed in a batch. A
recording may therefore produce different results alone and in a batch. Process
recordings individually when results must not depend on other recordings in a batch.

Avoid dynamic quantization for QuartzNet and Jasper. It produces `ConvInteger`
nodes that the ONNX Runtime CPU execution provider cannot run. For these models,
use static QDQ quantization with calibration data.

## ESPnet E-Branchformer (CTC and attention decoder)

Install **ESPnet**, **transformers** and **torch**:

```sh
pip install espnet espnet_model_zoo transformers torch
```

ESPnet models with an s3prl frontend keep the upstream (here `hf_w2v2_bert2`, which wraps
`facebook/w2v-bert-2.0`) outside the ONNX graph in ESPnet, so the export rebuilds the
model without the s3prl frontend and puts the HuggingFace upstream back in front of it.
The graph input is the w2v-BERT feature (80 mel bins, 2 frame stacking, 160 values per
frame), which onnx-asr computes with the `"w2vbert"` preprocessor.

```py
import argparse
import json
from pathlib import Path

import torch
import yaml
from espnet2.tasks.asr import ASRTask
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2BertModel

repo_id = "inesc-id/EBranch-w2vBERT2-EP"
exp = "exp/asr_train_set_425_NEW_SEAMLESS"
onnx_dir = Path("espnet-onnx")
onnx_dir.mkdir(exist_ok=True)

config = hf_hub_download(repo_id, f"{exp}/config.yaml")
stats = hf_hub_download(repo_id, "exp/asr_stats_raw_pt_bpe5000_sp/train/feats_stats.npz")
checkpoint = hf_hub_download(repo_id, f"{exp}/valid.acc.ave_10best.pth")

with open(config) as f:
    cfg = yaml.safe_load(f)

token_list = list(cfg["token_list"])
cfg |= {
    "frontend": None,
    "frontend_conf": {},
    "input_size": 1024,  # output size of the s3prl frontend
    "specaug": None,
    "specaug_conf": {},
    "normalize_conf": {"stats_file": stats},
    "bpemodel": None,
}

model = ASRTask.build_model(argparse.Namespace(**cfg)).eval()
state_dict = torch.load(checkpoint, map_location="cpu", weights_only=False)
model.load_state_dict({k: v for k, v in state_dict.items() if not k.startswith("frontend.")}, strict=False)

upstream = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0").eval()
layer_weights = state_dict["frontend.featurizer.weights"]


class EspnetEncoderCtc(torch.nn.Module):
    def encode(self, features, features_lens):
        mask = torch.arange(features.shape[1])[None, :] < features_lens[:, None]
        hidden_states = upstream(
            input_features=features, attention_mask=mask.long(), output_hidden_states=True
        ).hidden_states
        weights = torch.softmax(layer_weights, dim=0)
        feats = (torch.stack(hidden_states, dim=0) * weights[:, None, None, None]).sum(dim=0)
        feats_lens = torch.minimum(torch.full_like(features_lens, feats.shape[1]), features_lens)
        feats, feats_lens = model.normalize(feats, feats_lens)
        feats, feats_lens = model.preencoder(feats, feats_lens)
        encoder_out, encoder_out_lens, _ = model.encoder(feats, feats_lens)
        return encoder_out, encoder_out_lens

    def forward(self, features, features_lens):
        encoder_out, encoder_out_lens = self.encode(features, features_lens)
        return model.ctc.log_softmax(encoder_out), encoder_out_lens


class EspnetDecoder(torch.nn.Module):
    def forward(self, tokens, encoder_out, encoder_out_lens):
        tokens_lens = torch.full((tokens.shape[0],), tokens.shape[1], dtype=torch.long)
        logits, _ = model.decoder(encoder_out, encoder_out_lens, tokens, tokens_lens)
        return torch.log_softmax(logits, dim=-1)


features = torch.randn(1, 200, 160)
features_lens = torch.tensor([200])

torch.onnx.export(
    EspnetEncoderCtc().eval(),
    (features, features_lens),
    str(onnx_dir / "model.onnx"),
    input_names=["features", "features_lens"],
    output_names=["logprobs", "logprobs_lens"],
    dynamic_axes={
        "features": {0: "batch", 1: "frames"},
        "features_lens": {0: "batch"},
        "logprobs": {0: "batch", 1: "frames_out"},
        "logprobs_lens": {0: "batch"},
    },
    opset_version=17,
)

with (onnx_dir / "vocab.txt").open("wt") as f:
    for i, token in enumerate(token_list):
        f.write(f"{'<blk>' if token == '<blank>' else token} {i}\n")

with (onnx_dir / "config.json").open("wt") as f:
    json.dump({"model_type": "espnet-ctc", "subsampling_factor": 8}, f, indent=2)
```

ESPnet puts the CTC blank at index 0 and names it `<blank>`; rename it to `<blk>` so the
vocab loader finds it. The SentencePiece `▁` prefix is kept, onnx-asr converts it to a
space when decoding. `subsampling_factor` scales token timestamps: the w2v-BERT frames
are 20 ms long and the E-Branchformer `conv2d` input layer subsamples them by 4, so one
output frame is 80 ms and the factor is 8.

For attention decoding, export `EspnetEncoderCtc.encode` as `encoder.onnx` (outputs
`encoder_out` and `encoder_out_lens`) and `EspnetDecoder` as `decoder.onnx` (inputs
`tokens`, `encoder_out` and `encoder_out_lens`, output `logprobs`), and set `model_type`
to `espnet-aed`. The decoder graph has no key-value cache, onnx-asr recomputes it over
the whole prefix at every step.

### Notes

Use the `torch.export` based exporter (`dynamo=True`). With the older TorchScript
exporter the branch-merge `torch.cat` of the E-Branchformer layer fails to convert
(`All tensors must have the same rank`), because the rank of the attention output is not
known statically after its reshape.

The frontend makes the graph larger than the 2 GB protobuf limit, so the weights go into
a sidecar file next to the graph. The exporter writes `<name>.onnx.data`. Keep the
sidecar in the same directory as the graph, and upload it with the model: the download
pattern of onnx-asr is `<name>.onnx?data`, which matches `<name>.onnx.data` and
`<name>.onnx_data`.

Trim the features to `features_lens.max()` before the encoder. ESPnet builds its masks
with length `max(ilens)`, and the 2 frame stacking of the preprocessor can leave one
extra half-padded frame, which would put the subsampled mask out of step with the
convolution output.

Some published ESPnet checkpoints are trained with recipe code that is not in any ESPnet
release. `inesc-id/EBranch-w2vBERT2-EP`, for example, sets `use_rope: true` and
`pos_enc_layer_type: ''`, which no public ESPnet accepts. Check that the checkpoint loads
with `strict=True` before you export; if keys such as `attn.use_rope.freqs` are reported
as unexpected, the model needs code that the release does not have.

### Prompted decoding (OWSM style)

By default `espnet-aed` starts decoding from `<sos/eos>` and stops at `<sos/eos>`. Models
of the OWSM family, such as `DataoceanAI/dolphin-small`, start from `<sos>`, stop at
`<eos>` and put a task prompt in between. Four keys in `config.json` describe that:

```json
{
    "sos_token": "<sos>",
    "eos_token": "<eos>",
    "prompt_tokens": ["{language}", "{region}", "<asr>", "<notimestamp>"],
    "languages": ["zh-CN", "zh-TW", "ja-JP"],
    "language_aliases": { "zh": "zh-CN", "ja": "ja-JP" },
    "default_language": "zh-CN"
}
```

`prompt_tokens` holds one entry per decode step after the start token. An entry is a
vocabulary token, which the runtime forces, or one of the placeholders `{language}` and
`{region}`, which `recognize(..., language=...)` fills in. `language` accepts a full tag
(`zh-CN`), the same tag with an underscore (`zh_CN`) or a bare language (`zh`), which
`language_aliases` maps to a full tag. A placeholder with nothing to fill it in stays
free and the model predicts that slot itself, the same way the Dolphin code predicts the
language and the region when the caller gives neither. The prompt tokens never reach the
transcript.

Leave all four keys out and the model decodes `<sos/eos>` to `<sos/eos>` as before.

### ESPnet `default` frontend in the graph

`DataoceanAI/dolphin-small` uses the ESPnet `default` frontend (STFT 512/400/160 plus 80
log-mel) and `global_mvn`, which no onnx-asr preprocessor computes. Put the frontend in
the encoder graph, take the waveform as `features` and declare
`"preprocessor": "identity"`.

`torch.stft` does not convert, so build the STFT as a strided `conv1d` over a DFT basis
windowed by the same padded Hann window that `torch.stft` builds internally: pad the
waveform by `n_fft // 2` on both sides in `reflect` mode, then convolve with a
`(2 * (n_fft // 2 + 1), 1, n_fft)` kernel of windowed cosines and negated sines, stride
`hop_length`. The power spectrum is the sum of the squares of the two halves. The rest
(librosa mel matrix, `clamp(1e-10)`, `log`, masking of the padded frames) converts as
written. Against the native frontend the largest difference is 2.5e-4 on a log-mel value
of -21, which is float32 DFT-against-FFT noise in near-silent bins; the largest relative
difference on the same clip is 1.2e-5.

Do **not** trim the waveform to `features_lens.max()` here. The frame count comes from
the sample count, and an unbacked symbolic length makes `torch.export` fail on the
`max_len > 0` guard inside `make_pad_mask`.

Quantize with `op_types_to_quantize=["MatMul"]` and exclude the mel projection of the
frontend (`nodes_to_exclude=["node_matmul"]`). The STFT `Conv` and the mel `MatMul` run
over a power spectrum that spans ten orders of magnitude, and int8 weights there destroy
the features: the model then transcribes every clip as the same short phrase.

An export of `DataoceanAI/dolphin-small` is at
[OpenVoiceOS/dolphin-small-onnx](https://huggingface.co/OpenVoiceOS/dolphin-small-onnx).
