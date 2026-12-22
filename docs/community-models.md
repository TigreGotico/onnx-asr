# Community Models

This curated list covers public community ONNX exports, including language
fine-tunes and optimized variants. See also the
[supported model catalog](supported-models.md#supported-model-names) and
[models tagged `onnx-asr` on Hugging Face](https://huggingface.co/models?other=onnx-asr&sort=trending).

Pass the full Hugging Face repository ID to [`load_model()`][onnx_asr.load_model].
The **ONNX exports** column lists variants that do not require local file
preparation; any preparation needed is described in **Notes**.

The review covers model cards, configs, and file layouts only. Model loading
and inference were not tested, and recognition quality was not evaluated.
Check the export and upstream licenses before use. For loading issues, see
[Troubleshooting](troubleshooting.md).

## Language models and fine-tunes

These exports make additional languages or adapted source models available to onnx-asr.

| Model ID | Original model | Languages | ONNX exports | Notes |
|---|---|---|---|---|
| [`adalat-ai/koyal-hi-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-hi-120m-1.0) (NeMo TDT) | Hindi | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`adalat-ai/koyal-ml-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-ml-120m-1.0) (NeMo TDT) | Malayalam | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`adalat-ai/koyal-kn-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-kn-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-kn-120m-1.0) (NeMo TDT) | Kannada | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`adalat-ai/koyal-te-120m-1.0-onnx`](https://huggingface.co/adalat-ai/koyal-te-120m-1.0-onnx) | [Adalat AI Koyal 120M](https://huggingface.co/adalat-ai/koyal-te-120m-1.0) (NeMo TDT) | Telugu | **FP32** (default), `fp16`, `int8` | Punctuation and written numerals; CC BY 4.0. |
| [`amazake13/Haas-ja-v1.0-onnx`](https://huggingface.co/amazake13/Haas-ja-v1.0-onnx) | [Haas-ja v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) (NeMo TDT) | Japanese | **FP32** (default), `int8` | Unofficial ONNX export. |
| [`saya6k/stt_kr_conformer_ctc_medium-onnx-int8`](https://huggingface.co/saya6k/stt_kr_conformer_ctc_medium-onnx-int8) | [Korean Conformer CTC Medium](https://huggingface.co/SungBeom/stt_kr_conformer_ctc_medium) (NeMo CTC) | Korean | **INT8** (default) | — |
| [`xezpeleta/parakeet-tdt-0.6b-v3-basque-onnx-asr`](https://huggingface.co/xezpeleta/parakeet-tdt-0.6b-v3-basque-onnx-asr) | [Basque Parakeet](https://huggingface.co/itzune/parakeet-tdt-0.6b-v3-basque) (NeMo TDT) | Basque | **FP32** (default) | To use the INT8 encoder, prepare a local export with the FP32 decoder. |
| [`alefiury/parakeet-tdt-0.6b-v3-ptBR-TAGARELA-onnx`](https://huggingface.co/alefiury/parakeet-tdt-0.6b-v3-ptBR-TAGARELA-onnx) | [TAGARELA](https://huggingface.co/alexandreacff/parakeet-tdt-0.6b-v3-ptBR-plus) (NeMo TDT) | Brazilian Portuguese | **FP32** (default), `int8` | — |
| [`alefiury/parakeet-tdt-tagarela-v2-onnx`](https://huggingface.co/alefiury/parakeet-tdt-tagarela-v2-onnx) | [TAGARELA v2](https://huggingface.co/alexandreacff/parakeet-tdt-tagarela-v2) (NeMo TDT) | Brazilian Portuguese | **FP32** (default), `int8` | — |
| [`Buttermilk03/parakeet-primeline-onnx`](https://huggingface.co/Buttermilk03/parakeet-primeline-onnx) | [Primeline Parakeet](https://huggingface.co/primeline/parakeet-primeline) (NeMo TDT) | German | **FP32** (default), `int8` | — |
| [`AlinClaudiu/SpeD-ParakeetRo-110M-onnx`](https://huggingface.co/AlinClaudiu/SpeD-ParakeetRo-110M-onnx) | [SpeD ParakeetRo 110M](https://huggingface.co/gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC) (NeMo CTC) | Romanian | **FP32** (default) | CTC branch of the hybrid TDT-CTC model. |
| [`AigizK/GigaAM-Bashkir-CV25-ONNX`](https://huggingface.co/AigizK/GigaAM-Bashkir-CV25-ONNX) | [GigaAM Bashkir](https://huggingface.co/AigizK/GigaAM-Bashkir-CV25) (GigaAM Multilingual CTC) | Bashkir | **FP32** (default), `int8` | Common Voice fine-tune. |
| [`Vana-Labs/stt-fastconformer-armenian`](https://huggingface.co/Vana-Labs/stt-fastconformer-armenian) | [Armenian FastConformer](https://huggingface.co/nvidia/stt_hy_fastconformer_hybrid_large_pc) (NeMo RNN-T) | Armenian | **FP32** (default), `int8` | The publisher reports matching NeMo transcripts on three test clips. |
| [`RobertasTa/lt-ausys`](https://huggingface.co/RobertasTa/lt-ausys) | [Datolabs Upelis](https://huggingface.co/datolabs/upelis-0.6b-lt-v1) (NeMo RNN-T) | Lithuanian | **FP32** (default), `int8` | The Lithuanian prompt is built in; the `int8` export uses an FP32 decoder. |

## Optimized exports

These exports optimize existing models through reduced precision or changes to
the ONNX graphs.

| Model ID | Original model | Languages | ONNX exports | Notes |
|---|---|---|---|---|
| [`grikdotnet/parakeet-tdt-0.6b-fp16`](https://huggingface.co/grikdotnet/parakeet-tdt-0.6b-fp16) | [Parakeet TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | `fp16` | FP16 encoder and decoder. |
| [`Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx`](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-onnx) | [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | — | FP32, FP16, INT8, and W4A8 files are in separate directories and require local preparation. |
| [`gvij/parakeet-tdt-0.6b-v3-onnx-static-qdq-pc`](https://huggingface.co/gvij/parakeet-tdt-0.6b-v3-onnx-static-qdq-pc) | [Parakeet TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | `int8` | Static per-channel INT8 encoder (QDQ). |
| [`rhasspy/fluid-speech-pro-onnx-int8`](https://huggingface.co/rhasspy/fluid-speech-pro-onnx-int8) | [Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro) | [25 European languages](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3#description) | `int8` | Optimized CPU graphs with unchanged weights; requires ONNX Runtime 1.23 or newer. |

## Model collections

[OpenVoiceOS](https://huggingface.co/OpenVoiceOS) publishes an
[ONNX ASR collection](https://huggingface.co/collections/OpenVoiceOS/stt-asr-onnx).
The table links to subsets by model family. Not every model in the full
collection uses an architecture supported by onnx-asr.

| Family | Languages | Architecture | Notes |
|---|---|---|---|
| [QuartzNet](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&other=quartznet) / [Jasper](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&other=jasper) | QuartzNet: multiple languages; Jasper: English | NeMo CTC | 64-band preprocessing; requires onnx-asr with QuartzNet/Jasper support. |
| [AI4Bharat IndicConformer](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&search=indicconformer) | Indic languages | NeMo CTC | The Hindi export includes FP32 and INT8. |
| [IISc Vaani FastConformer](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&search=vaani) | Multilingual and individual Indic languages | NeMo TDT | The multilingual export includes FP32 and INT8. |
| [NeMo Conformer family](https://huggingface.co/collections/OpenVoiceOS/stt-asr-onnx-nemo-conformer) | Multiple languages | NeMo CTC/RNN-T/TDT/AED | Includes Conformer, FastConformer, Parakeet, and Canary. |
| [YuriyVNV's Parakeet fine-tunes](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&search=yuriyvnv-parakeet) | Polish, Estonian, Dutch, Slovenian, Portuguese | NeMo TDT | Language-specific Parakeet exports. |
| [Meta Omnilingual ASR CTC](https://huggingface.co/models?search=omnilingual-asr-ctc&filter=onnx-asr) | 1600+ languages, one shared vocabulary | Omnilingual CTC | FP32 and INT8; Apache-2.0. |
| [Wav2Vec2](https://huggingface.co/models?author=OpenVoiceOS&library=onnx-asr&other=wav2vec2-ctc) | Multiple languages | Wav2Vec2 CTC | Language-specific models from several upstream publishers. |

### One repository, one model per subfolder

[`OpenVoiceOS/onnx-asr-community-w2v-ctc`](https://huggingface.co/OpenVoiceOS/onnx-asr-community-w2v-ctc)
holds 47 Wav2Vec2-family CTC conversions as subfolders of one repository. Pass the
subfolder to [`load_model()`][onnx_asr.load_model] to load one of them:

```py
import onnx_asr

model = onnx_asr.load_model("OpenVoiceOS/onnx-asr-community-w2v-ctc", subfolder="lgris__bp500-xlsr")
print(model.recognize("test.wav"))
```

Each subfolder carries `config.json`, `model.onnx` (with `model.onnx.data` for the
1B models), `vocab.txt`, a card and the licence file. The card states the checks
made at export: transcript parity against the PyTorch model on a few clips, and a
word error rate only where an evaluation set could be named. Feature normalisation
is inside the graph; input is 16 kHz mono.

| Subfolder | Language | Architecture | Upstream model | License | WER at export |
|---|---|---|---|---|---|
| `ghananlpcommunity__w2v-bert-2.0_brazilian_portugese_alpha_farmerline` | Portuguese (Brazil) | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_brazilian_portugese_alpha_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_brazilian_portugese_alpha_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_dyula_farmerline` | Dyula | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_dyula_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_dyula_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_ewe_2_farmerline` | Ewe | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_ewe_2_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_ewe_2_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_igbo_v1_farmerline` | Igbo | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_igbo_v1_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_igbo_v1_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_kamba_farmerline` | Kamba | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_kamba_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_kamba_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_kikuyu_farmerline` | Kikuyu | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_kikuyu_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_kikuyu_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_krio_v3_farmerline` | Krio | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_krio_v3_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_krio_v3_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_luganda_farmerline` | Luganda | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_luganda_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_luganda_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_somali_alpha_farmerline` | Somali | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_somali_alpha_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_somali_alpha_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_swahili_alpha_farmerline` | Swahili | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_swahili_alpha_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_swahili_alpha_farmerline) | mit | not recorded |
| `ghananlpcommunity__w2v-bert-2.0_yoruba_v1_farmerline` | Yoruba | w2v-bert 2.0 CTC | [`ghananlpcommunity/w2v-bert-2.0_yoruba_v1_farmerline`](https://huggingface.co/ghananlpcommunity/w2v-bert-2.0_yoruba_v1_farmerline) | mit | not recorded |
| `lgris__WavLM-large-CORAA-pt` | Portuguese (Brazil) | WavLM CTC | [`lgris/WavLM-large-CORAA-pt`](https://huggingface.co/lgris/WavLM-large-CORAA-pt) | apache-2.0 | not recorded |
| `lgris__base_10k_8khz_pt` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/base_10k_8khz_pt`](https://huggingface.co/lgris/base_10k_8khz_pt) | apache-2.0 | 0.983 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-cetuc100-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-cetuc100-xlsr`](https://huggingface.co/lgris/bp-cetuc100-xlsr) | apache-2.0 | 0.886 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-commonvoice10-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-commonvoice10-xlsr`](https://huggingface.co/lgris/bp-commonvoice10-xlsr) | apache-2.0 | 0.206 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-commonvoice100-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-commonvoice100-xlsr`](https://huggingface.co/lgris/bp-commonvoice100-xlsr) | apache-2.0 | 0.169 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-lapsbm1-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-lapsbm1-xlsr`](https://huggingface.co/lgris/bp-lapsbm1-xlsr) | apache-2.0 | 0.282 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-mls100-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-mls100-xlsr`](https://huggingface.co/lgris/bp-mls100-xlsr) | apache-2.0 | 0.235 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-sid10-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-sid10-xlsr`](https://huggingface.co/lgris/bp-sid10-xlsr) | apache-2.0 | 0.340 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-tedx100-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-tedx100-xlsr`](https://huggingface.co/lgris/bp-tedx100-xlsr) | apache-2.0 | 0.203 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp-voxforge1-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp-voxforge1-xlsr`](https://huggingface.co/lgris/bp-voxforge1-xlsr) | apache-2.0 | 0.546 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp400-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp400-xlsr`](https://huggingface.co/lgris/bp400-xlsr) | apache-2.0 | 0.154 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp500-base100k_voxpopuli` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp500-base100k_voxpopuli`](https://huggingface.co/lgris/bp500-base100k_voxpopuli) | apache-2.0 | 0.214 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp500-base10k_voxpopuli` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp500-base10k_voxpopuli`](https://huggingface.co/lgris/bp500-base10k_voxpopuli) | apache-2.0 | 0.196 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp500-xlsr` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp500-xlsr`](https://huggingface.co/lgris/bp500-xlsr) | apache-2.0 | 0.151 (FLEURS pt_br test, first 50 clips) |
| `lgris__bp_400h_xlsr2_300M` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/bp_400h_xlsr2_300M`](https://huggingface.co/lgris/bp_400h_xlsr2_300M) | apache-2.0 | 0.123 (FLEURS pt_br test, first 50 clips) |
| `lgris__sew-tiny-portuguese-cv` | Portuguese (Brazil) | SEW CTC | [`lgris/sew-tiny-portuguese-cv`](https://huggingface.co/lgris/sew-tiny-portuguese-cv) | apache-2.0 | not recorded |
| `lgris__sew-tiny-portuguese-cv7` | Portuguese (Brazil) | SEW CTC | [`lgris/sew-tiny-portuguese-cv7`](https://huggingface.co/lgris/sew-tiny-portuguese-cv7) | apache-2.0 | 0.317 (FLEURS pt_br test, first 50 clips) |
| `lgris__sew-tiny-portuguese-cv8` | Portuguese (Brazil) | SEW CTC | [`lgris/sew-tiny-portuguese-cv8`](https://huggingface.co/lgris/sew-tiny-portuguese-cv8) | apache-2.0 | not recorded |
| `lgris__wav2vec2-large-xls-r-300m-pt-cv` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-large-xls-r-300m-pt-cv`](https://huggingface.co/lgris/wav2vec2-large-xls-r-300m-pt-cv) | apache-2.0 | 0.340 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-large-xlsr-coraa-portuguese-cv7` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-large-xlsr-coraa-portuguese-cv7`](https://huggingface.co/lgris/wav2vec2-large-xlsr-coraa-portuguese-cv7) | apache-2.0 | 0.197 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-large-xlsr-coraa-portuguese-cv8` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-large-xlsr-coraa-portuguese-cv8`](https://huggingface.co/lgris/wav2vec2-large-xlsr-coraa-portuguese-cv8) | apache-2.0 | 0.197 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-large-xlsr-open-brazilian-portuguese` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-large-xlsr-open-brazilian-portuguese`](https://huggingface.co/lgris/wav2vec2-large-xlsr-open-brazilian-portuguese) | apache-2.0 | 0.184 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-large-xlsr-open-brazilian-portuguese-v2` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-large-xlsr-open-brazilian-portuguese-v2`](https://huggingface.co/lgris/wav2vec2-large-xlsr-open-brazilian-portuguese-v2) | apache-2.0 | 0.156 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-podcasts-tagarela-combined` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-podcasts-tagarela-combined`](https://huggingface.co/lgris/wav2vec2-podcasts-tagarela-combined) | apache-2.0 | 0.162 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-podcasts-tagarela-v2` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-podcasts-tagarela-v2`](https://huggingface.co/lgris/wav2vec2-podcasts-tagarela-v2) | apache-2.0 | 0.152 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-xls-r-1b-cv8` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-1b-cv8`](https://huggingface.co/lgris/wav2vec2-xls-r-1b-cv8) | apache-2.0 | 0.272 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-xls-r-1b-portuguese-CORAA-3` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-1b-portuguese-CORAA-3`](https://huggingface.co/lgris/wav2vec2-xls-r-1b-portuguese-CORAA-3) | apache-2.0 | 0.524 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-xls-r-300m-gn-cv8` | Guarani | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-300m-gn-cv8`](https://huggingface.co/lgris/wav2vec2-xls-r-300m-gn-cv8) | apache-2.0 | not recorded |
| `lgris__wav2vec2-xls-r-300m-gn-cv8-3` | Guarani | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-300m-gn-cv8-3`](https://huggingface.co/lgris/wav2vec2-xls-r-300m-gn-cv8-3) | apache-2.0 | not recorded |
| `lgris__wav2vec2-xls-r-300m-gn-cv8-4` | Guarani | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-300m-gn-cv8-4`](https://huggingface.co/lgris/wav2vec2-xls-r-300m-gn-cv8-4) | apache-2.0 | not recorded |
| `lgris__wav2vec2-xls-r-300m-tagarela-combined` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-300m-tagarela-combined`](https://huggingface.co/lgris/wav2vec2-xls-r-300m-tagarela-combined) | apache-2.0 | 0.145 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-xls-r-300m-tagarela-v2` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-300m-tagarela-v2`](https://huggingface.co/lgris/wav2vec2-xls-r-300m-tagarela-v2) | apache-2.0 | 0.125 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2-xls-r-gn-cv7` | Guarani | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-gn-cv7`](https://huggingface.co/lgris/wav2vec2-xls-r-gn-cv7) | apache-2.0 | not recorded |
| `lgris__wav2vec2-xls-r-pt-cv7-from-bp400h` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2-xls-r-pt-cv7-from-bp400h`](https://huggingface.co/lgris/wav2vec2-xls-r-pt-cv7-from-bp400h) | apache-2.0 | 0.155 (FLEURS pt_br test, first 50 clips) |
| `lgris__wav2vec2_base_10k_8khz_pt_cv7_2` | Portuguese (Brazil) | Wav2Vec2 / XLS-R CTC | [`lgris/wav2vec2_base_10k_8khz_pt_cv7_2`](https://huggingface.co/lgris/wav2vec2_base_10k_8khz_pt_cv7_2) | apache-2.0 | 0.967 (FLEURS pt_br test, first 50 clips) |
| `lgris__wavlm-large-CORAA-pt-cv7` | Portuguese (Brazil) | WavLM CTC | [`lgris/wavlm-large-CORAA-pt-cv7`](https://huggingface.co/lgris/wavlm-large-CORAA-pt-cv7) | apache-2.0 | not recorded |
