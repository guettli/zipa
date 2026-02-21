"""
Run inference with the original (native PyTorch) ZIPA small CTC model,
without needing a GPU or the full icefall/k2 CUDA environment.

Usage:
    python run_native_inference.py [audio_file]
"""

import os
import sys
import types
import torch


# ---------------------------------------------------------------------------
# 1.  Mock k2  (only the bits needed at inference time)
# ---------------------------------------------------------------------------

def _swoosh_l_forward(x):
    zero = torch.zeros_like(x)
    return torch.logaddexp(zero, x - 4.0) - 0.08 * x - 0.035

def _swoosh_r_forward(x):
    zero = torch.zeros_like(x)
    return torch.logaddexp(zero, x - 1.0) - 0.08 * x - 0.313261687

k2_mock = types.ModuleType("k2")
k2_mock.swoosh_l_forward = _swoosh_l_forward
k2_mock.swoosh_r_forward = _swoosh_r_forward
k2_mock.swoosh_l = _swoosh_l_forward   # used when x.requires_grad
k2_mock.swoosh_r = _swoosh_r_forward

class _RaggedTensor:
    pass

k2_mock.RaggedTensor = _RaggedTensor
sys.modules["k2"] = k2_mock


# ---------------------------------------------------------------------------
# 2.  Mock icefall  (only the bits used during inference)
# ---------------------------------------------------------------------------

def _make_pad_mask(lengths, max_len=0, pad_left=False):
    if max_len == 0:
        max_len = int(lengths.max().item())
    batch = lengths.shape[0]
    mask = torch.arange(max_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
    return mask

def _ctc_greedy_search(ctc_output, encoder_out_lens, blank_id=0):
    batch = ctc_output.shape[0]
    index = ctc_output.argmax(dim=-1)
    hyps = [
        torch.unique_consecutive(index[i, : encoder_out_lens[i]])
        for i in range(batch)
    ]
    hyps = [h[h != blank_id].tolist() for h in hyps]
    return hyps

class _AttributeDict(dict):
    def __getattr__(self, key):
        if key in self:
            return self[key]
        raise AttributeError(f"No such attribute '{key}'")
    def __setattr__(self, key, value):
        self[key] = value

def _add_sos(ragged, sos_id):
    raise NotImplementedError("add_sos not needed for CTC inference")

def _str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("yes", "true", "1")

def _num_tokens(token_table):
    return len(token_table)

# build icefall package hierarchy
_icefall = types.ModuleType("icefall")
_icefall_utils = types.ModuleType("icefall.utils")
_icefall_utils.AttributeDict = _AttributeDict
_icefall_utils.make_pad_mask = _make_pad_mask
_icefall_utils.add_sos = _add_sos
_icefall_utils.add_eos = _add_sos
_icefall_utils.str2bool = _str2bool
_icefall_utils.num_tokens = _num_tokens
_icefall_utils.get_texts = lambda best_path: []
_icefall_utils.setup_logger = lambda *a, **kw: None
_icefall_utils.store_transcripts = lambda *a, **kw: None
_icefall_utils.write_error_stats = lambda *a, **kw: None
_icefall.utils = _icefall_utils

_icefall_decode = types.ModuleType("icefall.decode")
_icefall_decode.ctc_greedy_search = _ctc_greedy_search
_icefall.decode = _icefall_decode

# Stub out every other icefall submodule that gets imported at module level
for _sub in ["checkpoint", "dist", "env", "err", "hooks", "lexicon",
             "lm_wrapper", "profiler", "diagnostics"]:
    _m = types.ModuleType(f"icefall.{_sub}")
    setattr(_icefall, _sub, _m)
    sys.modules[f"icefall.{_sub}"] = _m

sys.modules["icefall"] = _icefall
sys.modules["icefall.utils"] = _icefall_utils
sys.modules["icefall.decode"] = _icefall_decode


# ---------------------------------------------------------------------------
# 3.  Now import the actual model components
# ---------------------------------------------------------------------------

import os
zipformer_path = os.path.abspath("./zipformer_crctc")
sys.path.insert(0, zipformer_path)

import torch.nn as nn
from zipformer_crctc.model import AsrModel
from zipformer_crctc.zipformer import Zipformer2
from zipformer_crctc.subsampling import Conv2dSubsampling
from zipformer_crctc.scaling import ScheduledFloat

import sentencepiece as spm
from lhotse.features.kaldi.extractors import Fbank


# ---------------------------------------------------------------------------
# 4.  Helper: replicate get_model logic for the small CTC model
# ---------------------------------------------------------------------------

def _to_int_tuple(s):
    if isinstance(s, int):
        return (s,)
    return tuple(int(x) for x in s.split(","))


def build_small_crctc_model():
    """Build the Zipa-Cr-Ns-small CTC model architecture."""

    # Small model hyperparameters (same as in zipa_ctc_inference.py)
    enc_dim     = "192,256,384,512,384,256"
    enc_dim_t   = _to_int_tuple(enc_dim)
    ff_dim      = "512,768,1024,1536,1024,768"
    num_heads   = "4,4,4,8,4,4"
    num_layers  = "2,2,3,4,3,2"
    ds_factor   = "1,2,4,8,4,2"
    enc_unmasked= "192, 192, 256, 256, 256, 192"
    cnn_kernel  = "31,31,15,15,15,31"
    vocab_size  = 127
    feature_dim = 80

    encoder_embed = Conv2dSubsampling(
        in_channels=feature_dim,
        out_channels=enc_dim_t[0],
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
    )

    encoder = Zipformer2(
        output_downsampling_factor=1,
        downsampling_factor=_to_int_tuple(ds_factor),
        num_encoder_layers=_to_int_tuple(num_layers),
        encoder_dim=enc_dim_t,
        encoder_unmasked_dim=_to_int_tuple(enc_unmasked),
        query_head_dim=_to_int_tuple("32"),
        pos_head_dim=_to_int_tuple("4"),
        value_head_dim=_to_int_tuple("12"),
        pos_dim=48,
        num_heads=_to_int_tuple(num_heads),
        feedforward_dim=_to_int_tuple(ff_dim),
        cnn_module_kernel=_to_int_tuple(cnn_kernel),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=False,
        chunk_size=_to_int_tuple("16,32,64,-1"),
        left_context_frames=_to_int_tuple("64,128,256,-1"),
    )

    model = AsrModel(
        encoder_embed=encoder_embed,
        encoder=encoder,
        decoder=None,
        joiner=None,
        attention_decoder=None,
        encoder_dim=max(enc_dim_t),
        decoder_dim=512,
        vocab_size=vocab_size,
        use_transducer=False,
        use_ctc=True,
        use_attention_decoder=False,
    )
    return model


# ---------------------------------------------------------------------------
# 5.  Main inference
# ---------------------------------------------------------------------------

def run_inference(audio_path, model_path, bpe_model_path):
    import torchaudio

    device = torch.device("cpu")  # no CUDA available
    print(f"Building model architecture ...")
    model = build_small_crctc_model()

    print(f"Loading weights from {model_path} ...")
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print("Model ready.")

    # Load BPE tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(bpe_model_path)

    # Load audio
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    audio = [waveform.squeeze(0)]

    # Extract Fbank features
    fbank = Fbank()
    features = fbank.extract_batch(audio, sampling_rate=16000)
    feature_lens = torch.tensor([len(f) for f in features])
    features = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)

    print("Running inference ...")
    with torch.no_grad():
        encoder_out, encoder_out_lens = model.forward_encoder(
            features.to(device), feature_lens.to(device)
        )
        ctc_output = model.ctc_output(encoder_out)  # (N, T, C)

    hyps = _ctc_greedy_search(ctc_output, encoder_out_lens)
    hyps = sp.decode(hyps)
    result = [s.split() for s in hyps]

    return result


if __name__ == "__main__":
    audio_file = sys.argv[1] if len(sys.argv) > 1 else "sample.wav"
    model_path = os.path.expanduser("~/.cache/zipa/zipformer_weights/zipa_small_crctc_extended_0.5_scale_700000_avg10.pth")
    bpe_model  = "ipa_simplified/unigram_127.model"

    result = run_inference(audio_file, model_path, bpe_model)
    print(f"\nInput:  {audio_file}")
    print(f"Output: {result}")
