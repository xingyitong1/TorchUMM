# Local BAGEL source for reciprocal post-training

This is a physical copy of TorchUMM's BAGEL source snapshot, including its
original `modeling`, `data`, `train`, inference code, resources and license
notices. It is not a symlink or a runtime import from another backbone/method.
Changes for this method belong in this local copy.

`modeling/bagel/qwen2_navit.py` changes `PackedAttentionMoT.forward` and
`Qwen2MoTDecoderLayer.forward` to dispatch by the input form when explicitly
provided: `packed_sequence` selects the packed path, while
`packed_query_sequence` selects cached decoding. This permits joint denoising
with the model in eval mode and preserves native cached VQA inference. The
parameter names and checkpoint layout are unchanged.

`gen.py` forwards to the local reciprocal inference CLI rather than importing
TorchUMM's external BAGEL adapter. The legacy dataset registry uses
`BAGEL_EXAMPLE_DATA` (default: `data/bagel_example` inside this copy), replacing
the source snapshot's machine-specific paths to other projects.

The reciprocal trainer and additional heads are in the adjacent `../bagel/`
directory; shared method utilities are in `../`. All of them travel with the
enclosing `reciprocal/` directory. The original `train/` scripts remain upstream
reference implementations; use `../bagel/train.py` for G2U/U2G training.
