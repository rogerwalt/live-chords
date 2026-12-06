# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "lv-chordia==1.1.0",
#   "torch>=2.0",
#   "onnx",
#   "onnxruntime",
#   "numpy",
# ]
# ///
"""
Export the lv-chordia ensemble (5 ChordNet models) to ONNX, plus the chord
vocabularies used by its HMM decoder, for in-browser inference.

    uv run tools/export_models.py            # writes public/models/*

Outputs
  public/models/chordnet_s{0..4}.onnx  input  cqt   float32 [1, T, 252]
                                       outputs triad[T,73] bass[T,13] sev[T,4]
                                               nin[T,4] ele[T,3] thi[T,3]
                                       (all already softmax-ed, like ChordNet.inference)
  public/models/vocab.json             per-dictionary chord list with the
                                       component indices XHMMDecoder uses
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lv_chordia.chord_recognition import MODEL_NAMES
from lv_chordia.chordnet_ismir_naive import ChordNet, SPEC_DIM
from lv_chordia.complex_chord import NUM_TO_ABS_SCALE
from lv_chordia.extractors.xhmm_ismir import XHMMDecoder
from lv_chordia.mir.common import CACHE_DATA_PATH

OUT = Path(__file__).resolve().parent.parent / "public" / "models"
OUTPUT_NAMES = ["triad", "bass", "sev", "nin", "ele", "thi"]
DICTS = ["submission", "ismir2017", "extended", "full"]


class Wrapped(torch.nn.Module):
    """ChordNet.forward + softmax, i.e. ChordNet.inference without the CQT slicing."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return tuple(F.softmax(t, dim=1) for t in self.net(x))


def export_models():
    import onnxruntime as ort

    dims = None
    for i, name in enumerate(MODEL_NAMES):
        path = os.path.join(CACHE_DATA_PATH, f"{name}.sdict")
        state = torch.load(path, map_location="cpu", weights_only=False)
        net = ChordNet(None)
        net.load_state_dict(state["net"])
        net.eval()
        model = Wrapped(net)
        out_path = OUT / f"chordnet_s{i}.onnx"
        torch.onnx.export(
            model,
            (torch.randn(1, 430, SPEC_DIM),),
            str(out_path),
            input_names=["cqt"],
            output_names=OUTPUT_NAMES,
            dynamic_axes={"cqt": {1: "T"}, **{n: {0: "T"} for n in OUTPUT_NAMES}},
            opset_version=17,
            dynamo=False,
        )
        # sanity check against PyTorch
        sess = ort.InferenceSession(str(out_path))
        x = torch.rand(1, 300, SPEC_DIM)
        got = sess.run(None, {"cqt": x.numpy()})
        with torch.no_grad():
            want = model(x)
        err = max(float(np.abs(g - w.numpy()).max()) for g, w in zip(got, want))
        dims = [g.shape[1] for g in got]
        print(f"{out_path.name}: max abs diff vs torch = {err:.2e}", file=sys.stderr)
        assert err < 1e-4
    return dims


def export_vocab(dims):
    """Mirror XHMMDecoder.get_chord_tag_obs: which component probabilities make up each chord."""
    import importlib.resources

    vocab = {}
    for d in DICTS:
        with importlib.resources.path("lv_chordia.data", f"{d}_chord_list.txt") as f:
            hmm = XHMMDecoder(template_file=str(f))
        chords = []
        for array, name in hmm.known_chord_array:
            if any(array[i] >= dims[i] for i in range(6)):
                continue  # same range filter as get_chord_tag_obs
            assert array[0] >= 0
            triad = int(array[0])
            bass = int(array[1]) + 1  # "bass adjust"; always >= 0 so always used
            suffix = [int(array[i + 2]) if array[i + 2] >= 0 else -1 for i in range(4)]
            root = -1 if triad == 0 else (triad - 1) % 12
            chords.append(
                {
                    "name": name,
                    "root": root,
                    "bass": int(array[1]),
                    "idx": [triad, bass, *suffix],
                }
            )
        vocab[d] = chords
        print(f"vocab {d}: {len(chords)} chords", file=sys.stderr)
    return {"noteNames": NUM_TO_ABS_SCALE, "dims": dims, "dicts": vocab}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dims = export_models()
    vocab = export_vocab(dims)
    (OUT / "vocab.json").write_text(json.dumps(vocab, separators=(",", ":")))
    # the weights and vocabularies are lv-chordia's (MIT): ship its license with them
    from importlib.metadata import distribution
    lic = next(f for f in distribution("lv-chordia").files if f.name == "LICENSE")
    (OUT / "LICENSE").write_text(
        "ChordNet weights (converted to ONNX) and chord vocabularies from lv-chordia,\n"
        "https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition\n\n"
        + lic.read_text())
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
