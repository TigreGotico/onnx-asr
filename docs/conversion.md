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

## HuggingFace Wav2Vec2 with per-language adapters

`facebook/mms-1b-all` is one 1B-parameter base with a small attention adapter and a
CTC head per language, for more than a thousand languages. A merged export per
language costs 3.6 GB every time. The `wav2vec2-adapters` model type keeps the base
shared: the adapter layers and the CTC head are **graph inputs**, not initializers,
so one session serves every language and a language costs only its pack.

### Model layout

```text
model.onnx            shared base, language tensors exposed as inputs
config.json           {"model_type": "wav2vec2-adapters", ...}
adapters/<iso>.npz    one array per language-dependent graph input, plus vocab_size
vocabs/<iso>.txt      onnx-asr vocabulary for that language
```

### Graph contract

| Input | Shape | Note |
| --- | --- | --- |
| `input_values` | `[batch, time]` | raw waveform, 16 kHz |
| `input_lengths` | `[batch]` | sample count per item |
| `wav2vec2.encoder.layers.<i>.adapter_layer.norm.weight` | `[hidden]` | one set per encoder layer |
| `wav2vec2.encoder.layers.<i>.adapter_layer.norm.bias` | `[hidden]` | |
| `wav2vec2.encoder.layers.<i>.adapter_layer.linear_1.weight` | `[adapter_dim, hidden]` | |
| `wav2vec2.encoder.layers.<i>.adapter_layer.linear_1.bias` | `[adapter_dim]` | |
| `wav2vec2.encoder.layers.<i>.adapter_layer.linear_2.weight` | `[hidden, adapter_dim]` | |
| `wav2vec2.encoder.layers.<i>.adapter_layer.linear_2.bias` | `[hidden]` | |
| `lm_head.weight` | `[vocab, hidden]` | `vocab` is a dynamic dimension |
| `lm_head.bias` | `[vocab]` | |

The only output is `logprobs` with shape `[batch, frames, vocab]`.

The `.npz` key names must match the graph input names. `vocab_size` is an extra key
that holds the true vocabulary size; onnx-asr trims the logits to it, so a base graph
with a padded head still decodes correctly.

### Export

Detach the language-dependent parameters from the modules and set them from the
forward arguments, so the tracer sees them as graph inputs. The stateless API
(`torch.func.functional_call`) does not work here, because the exporter traces the
module:

```py
import torch
from transformers import Wav2Vec2ForCTC

model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="eng", ignore_mismatched_sizes=True).eval()
keys = sorted(n for n, _ in model.named_parameters() if ".adapter_layer." in n)
keys += ["lm_head.weight", "lm_head.bias"]


state = {k: v.detach().clone() for k, v in model.state_dict().items()}
model.requires_grad_(False)

slots = []
for key in keys:
    parent = model.get_submodule(key.rsplit(".", 1)[0])
    leaf = key.rsplit(".", 1)[1]
    del parent._parameters[leaf]
    setattr(parent, leaf, None)
    slots.append((parent, leaf))


class AdapterFed(torch.nn.Module):
    def forward(self, input_values, input_lengths, *tensors):
        for (parent, leaf), value in zip(slots, tensors, strict=True):
            setattr(parent, leaf, value)
        logits = model(input_values).logits
        return torch.nn.functional.log_softmax(logits, dim=-1)


tensors = tuple(state[k] for k in keys)
torch.onnx.export(
    AdapterFed(),
    (torch.randn(1, 16000), torch.tensor([16000], dtype=torch.int64), *tensors),
    "model.onnx",
    input_names=["input_values", "input_lengths", *keys],
    output_names=["logprobs"],
    dynamic_axes={
        "input_values": {0: "batch", 1: "time"},
        "input_lengths": {0: "batch"},
        "logprobs": {0: "batch", 1: "frames", 2: "vocab"},
        "lm_head.weight": {0: "vocab"},
        "lm_head.bias": {0: "vocab"},
    },
    opset_version=18,
)
```

Then, for each language, `model.load_adapter(iso)` and save the same keys to
`adapters/<iso>.npz` with the language's `vocab_size`, and write `vocabs/<iso>.txt`
in the format described in [Wav2Vec2 CTC](#huggingface-wav2vec2-ctc).

### Usage

```py
import onnx_asr

model = onnx_asr.load_model("wav2vec2-adapters", "mms-1b-all-onnx")
print(model.asr.languages)
print(model.recognize("test.wav", language="lg"))
```

`language` takes the pack name (`lug`), a BCP-47 tag whose primary subtag is a pack
name (`lg-UG`), or an alias from `language_aliases` in `config.json`. Without
`language`, the model uses `default_language`. An unknown language raises an error
that lists the languages the model has.

Feature normalization is baked into the graph, so the model uses the `identity`
preprocessor.

### Downloads: one language at a time

A repository with more than a thousand packs is about 10 GB, so `adapters/` and
`vocabs/` are **not** downloaded as a whole. From the Hub, `load_model` gets the base
graph, `config.json` and the pack of `default_language`. Every other pack arrives the
first time its language is used, and stays in the local cache.

| Config key | Effect |
| --- | --- |
| `languages` | Names every pack in the repository, so `model.asr.languages` and the language check work before anything is downloaded. |
| `default_language` | Fetched and loaded when the model is created. |
| `preload_languages` | Also fetched when the model is created. |

To pay the download cost up front for a known set of languages:

```py
model = onnx_asr.load_model("OpenVoiceOS/mms-1b-all-onnx")  # model type from config.json
model.asr.preload("swh", "yor", "pt")
```

A full local directory keeps working exactly as before: the packs on disk are used and
nothing is downloaded.
