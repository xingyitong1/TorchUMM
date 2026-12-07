# Reciprocal changes in BAGEL source

The method is integrated directly into `Bagel` in
`modeling/bagel/bagel.py`: semantic denoising and masked prediction heads are
initialized there; `forward` dispatches generation, G2U, full-image VQA and
velocity prediction. The previous standalone `ReciprocalBagel(Bagel)` class
and parallel `reciprocal/bagel/` directory have been removed.

`Qwen2Model.forward_train` in `modeling/bagel/qwen2_navit.py` captures the
requested stopped VAE-token states inside its native layer loop. MoT layers
select packed versus cached computation from their input form, allowing packed
joint denoising in eval mode while retaining cached text decoding.

`train/pretrain_unified_navit.py` is now the reciprocal trainer, not an unused
original trainer. `train/fsdp_utils.py` owns the BAGEL block policy and uses
shared checkpoint utilities. `data/dataset_base.py` provides the paired image
and VQA data; native `data_utils.py` contains the sequence builder.

`inferencer.py` owns joint sampling and VQA, and `gen.py` is the inference CLI.
The active model, trainer and inferencer use package-relative imports, so another architecture's
`modeling` or `data` package cannot be picked up accidentally. No runtime source
resolver or external BAGEL dependency remains. Native parameter names, including
new reciprocal heads, are preserved for checkpoint compatibility.
