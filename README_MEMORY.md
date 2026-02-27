# TAPIS Memory Extension Summary

This document outlines the changes made to the original TAPIS project in order
to incorporate a SAM2‑style memory mechanism and frame-by-frame supervision.
The modifications are fully backward‑compatible and controlled via configuration
options.

## Architectural Changes

1. **Memory Bank**
   * New config field `MODEL.MEMORY_BANK_SIZE` (default 0).
   * When >0, `MViT` keeps a per-video FIFO queue of clip embeddings. After the
     transformer, the current clip representation queries its history via a
     simple attention and the resulting context is added to the token stream.
   * Memory is keyed by `image_names` passed from the dataloader. The model
     automatically updates and prunes the bank.
   * When the size is zero the mechanism is disabled and the model behaves as
     before.

2. **Frame‑wise Predictions**
   * New config flag `TASKS.FRAME_BY_FRAME` (default False). Automatically
     toggled on when a memory bank is active.
   * `TransformerBasicHead` supports a `per_frame` mode: projecting a `[B,T,C]`
     tensor to `[B,T,num_classes]` and computing the appropriate loss.
   * `MViT.forward` computes spatial averages per time step and routes those
     to the heads when required.

3. **Loss and Training Loop
   Modifications**
   * The training script inspects the shape of predictions and targets. If a
     prediction is temporal (`[B,T,C]`) and the label is `[B,T]`, the loss is
     applied to every frame. Constant clip‑level predictions are broadcast when
     only `[B,C]` outputs are available.
   * Image names are forwarded to the model so memory updates function during
     both training and evaluation.

4. **Dataset Changes**
   * Each surgical dataset builds a `self._frame_label_map` mapping frame
     numbers to annotations for rapid lookup.
   * `__getitem__` implementations now return numpy arrays containing the
     label(s) for every frame in the sampled clip. In the absence of a
     specific annotation the centre‑frame label is repeated.
   * The collate function already handles arrays correctly; no additional
     changes were needed.

## Configuration and Usage

A minimal configuration snippet enabling the memory mechanism:

```yaml
MODEL:
  ARCH: "mvit"
  MEMORY_BANK_SIZE: 5      # keep 5 previous clips per video

TASKS:
  FRAME_BY_FRAME: True     # supervise every frame
  TASKS: ["PHASES","STEPS"]
  NUM_CLASSES: [n_phases, n_steps]
  LOSS_WEIGHTS: [1.0, 1.0]
```

With these settings the model will process windows as before but will also
maintain past context and return a prediction for each frame in the window.
Loss values printed during training will correspond to average per-frame
errors.

## Data Requirements

No changes are required to the on-disk dataset format. The loader will
interpolate per-frame annotations where they are missing. The original
single‑label behaviour is preserved when `FRAME_BY_FRAME` is False.

## Practical Notes

* The memory bank is stateful. During evaluation make sure to reset the model
  (e.g. create a fresh instance or manually clear `model.video_memory`) between
  unrelated videos to avoid cross-video contamination.
* Batch training with mixed videos will mix memory banks; the simple
  implementation treats each `image_name` independently and should work with
  standard dataloaders.
* Performance may degrade slightly due to the extra attention and bookkeeping.
  The bank size should be kept modest (4–8) for most applications.

This extension allows TAPIS to leverage longer‑term temporal information while
remaining fully configurable and compatible with existing code.
