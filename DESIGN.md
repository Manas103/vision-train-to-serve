# Design notes

How the project is built, the decisions behind it, what broke along the way, and the full
measured results with the commands that produce them. The [README](README.md) is the
overview; [docs/HYPOTHESIS.md](docs/HYPOTHESIS.md) is the robustness protocol as it was
committed before any corrupted-set evaluation ran.

## Machine and toolchain

| | |
|---|---|
| GPU | 1x NVIDIA GeForce RTX 4070 SUPER, 12 GB, driver 610.88, shared with other work during every run (another project's job held 3 to 9 GB and much of the compute at times) |
| CPU | AMD Ryzen 7 7800X3D, 8 cores / 16 threads; 12 visible to WSL2 |
| OS | Windows 11, WSL2 Ubuntu 22.04, Python 3.10 |
| PyTorch side | torch 2.6.0+cu124, torchvision 0.21.0, cuDNN 9.1, onnx 1.23.2, onnxruntime 1.23.2 |
| TensorFlow side | tensorflow 2.18.1 (`[and-cuda]`), keras 3.12.4, CPU torch 2.6.0 to read checkpoints |
| Serving | python:3.11-slim, FastAPI 0.162, uvicorn 0.54, onnxruntime 1.23.2 |

Two Python environments, because onnx 1.23 requires protobuf 6 or newer and TensorFlow 2.18
requires protobuf older than 6. The TensorFlow environment has no onnx package; it runs
ONNX files with onnxruntime only, which does not need it.

Timing numbers are labeled as such everywhere: they come from a desktop shared with other
jobs, measured once unless stated. Deterministic numbers (dataset counts, corruption
hashes, export agreement counts for a given checkpoint) reproduce exactly.

## Architecture

```
imagenette2-320 JPEGs --scripts/prepare_data.py--> uint8 cache (144 px)  --> val split: 300-image labeled target pool | 3,625-image test set
                                                     |                                       |
                       vtts/train_torch.py (torchrun, DDP, fp16)                vtts/corruptions.py: 12 corruptions x 5 severities
                       vtts/train_keras.py (tf.function, fp16)                  (scripts/make_corruptions.py, SHA-256 manifest)
                                                     |                                       |
                               checkpoints (5 seeds x 2 recipes)  ---------->  scripts/run_robustness.py: none | bn | tent | fewshot
                                                     |                         scripts/summarize_robustness.py: means, t intervals, paired tests
                         scripts/export_models.py: ONNX fp32/INT8, Keras port -> TFLite fp32/INT8, parity on the full test set
                                                     |
                          serve/app.py (FastAPI + ONNX Runtime) -> Dockerfile (service | lambda) -> deploy/aws (Lambda, S3, ECR)
```

| module | what |
|---|---|
| `vtts/data.py` | class list, JPEG decode and resize, the uint8 cache, the target-pool / test split, the shared crop sampler |
| `vtts/torch_data.py` | PyTorch datasets (cache and JPEG), `EpochSampler`, batched prediction |
| `vtts/models_torch.py`, `vtts/models_keras.py` | the same ResNet-18 in both frameworks; PyTorch-to-Keras weight port |
| `vtts/train_torch.py`, `vtts/train_keras.py`, `vtts/schedule.py` | the two trainers, one schedule |
| `vtts/corruptions.py` | the corruption benchmark |
| `vtts/adapt.py`, `vtts/stats.py` | the four adaptation methods; confidence intervals and paired tests |
| `vtts/export.py` | ONNX and TFLite export, INT8 quantization, one runner per runtime |
| `serve/app.py` | the HTTP service |

## Data

Imagenette (fast.ai, `imagenette2-320.tgz`, SHA-256 `569b4497...e158c`) is 10 ImageNet
classes: 9,469 training and 3,925 validation JPEGs with the shorter side at 320 px.
`scripts/prepare_data.py` decodes every image once (shorter side to 144 px, antialiased
bilinear, center crop 144x144) into uint8 arrays; training crops 128 px out of those, and
evaluation uses the 128 px center crop. Raw output: `docs/data/prepare_data.txt`, with the
SHA-256 of both arrays.

The validation set is split once, by seed 0, into a labeled target pool of 30 images per
class (300) that only few-shot adaptation may use, and the 3,625-image test set that every
accuracy in this repository is measured on. Accuracies are therefore not directly
comparable with leaderboard numbers on the full 3,925-image validation set.

One caveat is specific to the pretrained arm: Imagenette's training images come from the
ImageNet-1k training set, which the torchvision weights were trained on, and its validation
images come from the ImageNet validation set. The pretrained backbone has never seen a test
image, but it has seen these classes, and these training images, before fine-tuning.

## Training

`vtts/models_torch.py` is ResNet-18 written out with torchvision's parameter names, so the
ImageNet weights load directly; `tests/test_models.py` checks it against torchvision's
implementation on the same weights. Normalization is the model's first operation, so every
exported format takes a [0, 1] image.

| recipe | epochs | optimizer | schedule | other |
|---|---|---|---|---|
| from scratch | 60 | SGD, Nesterov momentum 0.9, lr 0.1, L2 5e-4 | 2-epoch linear warmup, cosine to 0, per step | batch 128, label smoothing 0.1, random resized crop (scale 0.35 to 1) + flip, fp16 autocast + GradScaler, channels_last |
| ImageNet weights | 15 | same, lr 0.01, L2 1e-4 | 1-epoch warmup, cosine | same |

The recipes were fixed once, from one exploratory run each, and not tuned afterwards.

### DistributedDataParallel on one GPU, stated plainly

Every run goes through `torchrun`, `init_process_group`, `DistributedSampler` and
`DistributedDataParallel`, so the code is the same one a multi-GPU job would run. This
machine has one GPU, so a world size of 1 proves the distributed code path runs, not that it
scales: with one rank the gradient all-reduce is a no-op. NCCL also refuses two ranks on
one device. What shows the synchronization is correct is `tests/test_ddp.py`: two gloo
processes on CPU, each given its own half of a batch, must end with bit-identical gradients
that equal the full batch's gradient from a single process (to 1e-4 relative), and with
identical parameters after an SGD step. BatchNorm runs in eval mode in that test so the
half batches and the full batch compute the same function; with train-mode BatchNorm each
rank normalizes with its own half's statistics, which is expected DDP behavior, not a sync
error. CI also launches a real 2-process `torchrun` training on CPU (gloo).

### Keras: the same model family, measured against PyTorch

`vtts/models_keras.py` mirrors the PyTorch network layer for layer. Making it compute the
same function took three things that a naive port gets wrong, all checked by
`tests/test_keras_parity.py` (PyTorch weights loaded into Keras, logits equal within 1e-4):

- Keras `padding="same"` on a stride-2 convolution pads bottom and right only; PyTorch pads
  symmetrically. Every padded convolution and the max-pool use explicit `ZeroPadding2D`.
- BatchNorm epsilon is 1e-3 in Keras and 1e-5 in PyTorch; momentum conventions are
  mirrored (Keras 0.9 is PyTorch 0.1).
- Weight layout: convolution kernels transpose from (out, in, h, w) to (h, w, in, out).

`vtts/train_keras.py` reuses the crop sampler and schedule, adds L2 to the gradient the way
`torch.optim.SGD` does (Keras's own `weight_decay` is decoupled, a different regularizer),
and uses `mixed_float16` with a loss-scale optimizer. Differences that remain, and are part
of what the comparison measures: Keras's SGD folds the learning rate into the momentum
buffer (equivalent at a constant rate, not under a schedule), the resize kernel inside the
crop differs (`tf.image.resize` vs `F.interpolate`, both antialiased bilinear), the
shuffling order differs, and the input pipelines are different code (tf.data map vs
DataLoader workers).

#### Results: accuracy

| framework, from scratch, 60 epochs | seeds | test accuracy | training time per run |
|---|---|---|---|
| PyTorch | 5 | 86.99 +/- 0.39% | 142 s |
| Keras / TensorFlow | 3 | 85.72 +/- 0.82% | 816 s |

Keras is 1.27 points lower (Welch t-test p = 0.005; `docs/training/summary.txt`, logs
`docs/training/keras_scratch_s*.txt`). Restricted to PyTorch seeds 0 to 2 the gap is 1.06
points. The difference is small but real, and the list of remaining differences above is
where it comes from; which of them matters was not isolated (each would need its own
multi-seed ablation, about 45 minutes of GPU time per arm at Keras's speed).

#### Results: throughput, and why Keras is slower

Training time is a timing on a GPU that another project's job shared for the whole build,
so the controlled comparison is `scripts/bench_compute.py`: the same model and a
GPU-resident batch of 128, no input pipeline, the three configurations interleaved over
three rounds so contention hits all of them alike (`docs/perf/compute_rounds.txt`):

| configuration | median images/s per round |
|---|---|
| PyTorch eager, channels_last, fp16 autocast | 4,524 / 5,151 / 4,725 |
| Keras `tf.function`, `mixed_float16` | 576 / 732 / 595 |
| Keras `tf.function` + XLA (`jit_compile=True`) | 2,551 / 2,630 / 2,386 |

PyTorch is 7 to 8 times faster than Keras as trained here, and still about 1.8 times
faster than Keras compiled with XLA. Neither input pipeline is the limit: the tf.data
pipeline alone produces 3,658 images/s, five times what the Keras step consumes, and the
PyTorch DataLoader produces 4,971 images/s with 2 workers (`docs/perf/input_pipeline.txt`).

Where the Keras step goes (`docs/perf/keras_parts.txt`): the forward pass alone takes
56 ms per batch, twice PyTorch's whole training step (24 to 28 ms); forward plus backward
133 ms; the full step 183 ms. One cause is measured: Keras 3's `BatchNormalization` on the
TensorFlow backend no longer calls the fused cuDNN kernel. It casts to float32, computes
moments and normalizes with separate elementwise ops
(`keras/src/backend/tensorflow/nn.py`). On one fp16 layer, forward plus backward, it is 3.9
times slower than `tf.compat.v1.nn.fused_batch_norm` at the first stage's activation size
and 2.0 times at the third's; XLA fuses those ops and makes the same layer faster than
the fused kernel (0.31 vs 0.96 ms; `docs/perf/batchnorm.txt`). ResNet-18 has 20 BatchNorm
layers, so this explains a part of the gap and why XLA recovers 4 times; the rest was not
traced. One loose end, reported rather than explained: in both Keras benchmarks a minority
of repeats ran about 3 times faster than the others (a forward pass at 19.6 ms instead of
56; XLA repeats at 7,866 to 7,898 images/s instead of about 2,500), and PyTorch's repeats
never did. That pattern fits a graph of many small kernels being hurt more by
time-slicing with the other GPU job, but nothing here proves it; a quiet GPU would settle
whether Keras + XLA is in fact faster than PyTorch eager.

The training runs agree with the benchmark: PyTorch trained at 4,134 images/s (median, 5
runs) and Keras at 751 (3 runs). XLA was not used for the Keras training runs because
the comparison was set up as each framework's standard training path, and it was measured
afterwards.

### Input pipeline

Decoding JPEGs each step starved the GPU, which is why training reads a decoded uint8
cache (`docs/perf/dataloader.txt`; same model and step, only the input changes):

| input | images/s |
|---|---|
| batch already on the GPU (ceiling) | 5,300 |
| decode JPEG, 0 workers / 2 workers | 300 / 942 |
| uint8 cache, 0 workers / 2 workers | 1,545 / 3,507 |

The profiler table in the same file shows 79% of CPU time inside the DataLoader iterator
when decoding in the main process. The training runs used 4 workers on the cache.


## The corruption benchmark

`vtts/corruptions.py` implements 12 corruptions in the four ImageNet-C families, 5
severities each: noise (gaussian, shot, impulse), blur (defocus, motion, zoom), weather
(snow, fog, brightness) and digital (contrast, pixelate, JPEG). Parameters follow the
published ImageNet-C code where they do not depend on image size (noise levels, contrast
factors, JPEG qualities, fog weights) and are scaled by 128/224 where they are in pixels
(blur radii, motion length). Snow is a simplified procedural version (thresholded noise,
streaked by a line kernel, plus a whitening blend); frost, glass blur and elastic transform
are left out. It is a benchmark built the same way, not ImageNet-C: numbers here are not
comparable with published ImageNet-C results. `docs/corruptions/grid.png` shows one test
image under every corruption and severity.

Determinism is a design requirement, because every method must be compared on identical
images. Each image's random draws come from a generator seeded by (base seed, corruption,
severity, image id), where the id is the image's index in the validation set, so the
output does not depend on chunking, worker count or order. `tests/test_corruptions.py`
checks exactly that for all 12, plus that each corruption grows stronger with severity
(by mean absolute pixel change; snow and fog are exempt from strict monotonicity because,
as in ImageNet-C, their severity levels change several generator parameters at once). The
generated sets (60 corrupted versions each of the test set and the target pool, 11 GB) are
listed with SHA-256 in `docs/corruptions/manifest.txt`; regenerating two corruptions with 2
workers instead of 6 reproduced their 20 hashes exactly.

## Robustness results

Protocol: [docs/HYPOTHESIS.md](docs/HYPOTHESIS.md), committed before the first corrupted-set
evaluation. Raw output: `docs/robustness/main.jsonl` (2,440 lines, one per model, seed,
method, corruption and severity, each with its count of correct predictions out of 3,625)
and `docs/robustness/ablations.jsonl`; every table below is
`docs/robustness/summary.txt`, produced by `scripts/summarize_robustness.py`. Accuracy in
percent, mean over 5 seeds, +/- the 95% Student-t half-width (4 degrees of freedom).
Differences are paired by seed.

| model | method | clean | severity 5, mean of 12 | all 60 sets |
|---|---|---|---|---|
| scratch | none | 87.0 +/- 0.4 | 38.0 +/- 0.8 | 58.6 +/- 0.6 |
| scratch | bn | 86.3 +/- 0.6 | 68.2 +/- 0.3 | 77.8 +/- 0.1 |
| scratch | tent | 86.4 +/- 0.4 | **70.2 +/- 0.3** | **78.9 +/- 0.2** |
| scratch | fewshot (10 per class) | 84.5 +/- 0.8 | 66.0 +/- 0.4 | 75.4 +/- 0.4 |
| pretrained | none | 96.4 +/- 0.0 | 49.7 +/- 0.5 | 70.0 +/- 0.3 |
| pretrained | bn | 95.6 +/- 0.3 | 78.9 +/- 0.5 | 88.1 +/- 0.2 |
| pretrained | tent | 95.2 +/- 0.3 | **82.9 +/- 0.2** | **89.7 +/- 0.1** |
| pretrained | fewshot (10 per class) | 95.5 +/- 0.3 | 81.3 +/- 0.4 | 89.0 +/- 0.2 |

By family at severity 5:

| model | method | noise | blur | weather | digital |
|---|---|---|---|---|---|
| scratch | none | 17.2 +/- 2.5 | 56.7 +/- 1.0 | 30.8 +/- 0.5 | 47.4 +/- 1.7 |
| scratch | bn | 67.3 +/- 0.5 | 74.8 +/- 0.7 | 66.1 +/- 0.4 | 64.5 +/- 0.8 |
| scratch | tent | 70.1 +/- 0.3 | 76.5 +/- 0.8 | 68.8 +/- 0.2 | 65.1 +/- 0.9 |
| scratch | fewshot | 66.3 +/- 1.4 | 72.5 +/- 0.7 | 65.4 +/- 0.5 | 59.9 +/- 0.5 |
| pretrained | none | 12.3 +/- 2.4 | 75.0 +/- 0.9 | 60.8 +/- 1.2 | 50.7 +/- 1.0 |
| pretrained | bn | 65.0 +/- 0.5 | 86.1 +/- 0.6 | 81.0 +/- 0.6 | 83.6 +/- 0.8 |
| pretrained | tent | 72.5 +/- 0.4 | 88.4 +/- 0.5 | 84.3 +/- 0.5 | 86.6 +/- 0.4 |
| pretrained | fewshot | 73.6 +/- 1.2 | 86.1 +/- 1.2 | 83.3 +/- 0.4 | 82.2 +/- 1.4 |

Paired differences at severity 5 (percentage points; all 5 of 5 seeds agree in sign):

| | scratch | pretrained |
|---|---|---|
| bn minus none | +30.2 +/- 0.9 (p = 9e-8) | +29.3 +/- 0.8 (p = 5e-8) |
| tent minus bn | +2.0 +/- 0.2 (p = 5e-6) | +4.0 +/- 0.2 (p = 9e-7) |
| fewshot minus tent | -4.1 +/- 0.5 (p = 2e-5) | -1.6 +/- 0.5 (p = 6e-4) |

### The hypotheses, one by one

- **H1, degradation: partly supported, and the exception is the most interesting result.**
  The scratch model loses 49.0 points at severity 5 (87.0 to 38.0), well past the predicted
  30. The pretrained model is more accurate overall at severity 5 (49.7 vs 38.0) and on
  blur, weather and digital, but **not on noise** (nor on JPEG, 78.1 vs 81.7): without adaptation it falls to 12.3%
  on the noise family, barely above the 10% of guessing, and below the scratch model's
  17.2%. ImageNet pretraining bought clean accuracy and blur robustness, not noise
  robustness.
- **H2, BatchNorm statistics: supported on size, wrong on where.** `bn` adds 30.2 points
  for the scratch model (predicted: at least 5) and costs 0.7 points on clean images
  (predicted: under 1). The gain is largest on noise (+50.1) as predicted, but blur gains
  the second least (+18.1, after digital +17.1); weather gains +35.3. For the pretrained
  model, contrast goes from 25.6% to 80.8% with nothing but re-estimated statistics.
- **H3, TENT: supported for the scratch model, exceeded for the pretrained one.** `tent`
  beats `bn` by 2.0 points (scratch, inside the predicted 1 to 3) and 4.0 points
  (pretrained, above it), in every seed, and costs accuracy on clean images (-0.6 and
  -1.1 points against `none`), as predicted.
- **H4, labels beat entropy: rejected.** Fine-tuning on 100 labeled corrupted images is
  4.1 points *worse* than TENT for the scratch model and 1.6 points worse for the
  pretrained one, in every seed, and for the scratch model it is also below plain `bn`.
  It also costs the most clean accuracy (-2.5 points, scratch). The ablations below show
  why.
- **H5, smaller gains for the pretrained model: not supported.** The gains are the same
  size: `bn` +30.2 (scratch) vs +29.3 (pretrained), `tent` +32.1 vs +33.2. The
  pretrained model starts higher and ends higher by about the same margin.

### Ablations

Scratch model, seeds 0 to 2, severity 5, mean of the 12 corruptions, with clean accuracy for
the same setting (`docs/robustness/summary.txt`, bottom). Rows without brackets are the
main-run settings on the same 3 seeds.

| setting | severity 5 | clean |
|---|---|---|
| none | 38.0 +/- 2.4 | 86.8 +/- 0.2 |
| bn, batch 8 | 61.5 +/- 0.8 | 78.3 +/- 1.0 |
| bn, batch 16 | 65.0 +/- 1.1 | 82.8 +/- 0.8 |
| bn, batch 64 (main) | 68.4 +/- 0.4 | 86.4 +/- 0.9 |
| bn, batch 256 | 69.2 +/- 0.4 | 87.3 +/- 0.3 |
| bn, class-sorted stream | **18.0 +/- 0.2** | **20.9 +/- 0.5** |
| tent, lr 1e-4 | 68.8 +/- 0.4 | 86.4 +/- 0.6 |
| tent, lr 1e-3 (main) | 70.3 +/- 0.6 | 86.5 +/- 0.5 |
| tent, lr 1e-2 | 55.9 +/- 1.3 | 77.3 +/- 3.0 |
| tent, class-sorted stream | **17.3 +/- 0.5** | **20.3 +/- 1.0** |
| fewshot, k = 1 per class | 52.8 +/- 14.7 | 79.2 +/- 26.2 |
| fewshot, k = 5 | 63.2 +/- 0.8 | 82.9 +/- 0.7 |
| fewshot, k = 10 (main) | 65.9 +/- 1.0 | 84.6 +/- 1.9 |
| fewshot, k = 20 | 68.5 +/- 0.8 | 84.5 +/- 1.0 |
| fewshot, head only, k = 1 / 5 / 10 / 20 | 41.9 / 42.0 / 42.0 / 42.0 | 86.6 to 86.8 |

What they show:

- **Batch statistics need batches.** At batch 8, `bn` loses 8.5 clean points; at 256 it
  matches the source model on clean images (87.3 vs 86.8) and gains 31 points under
  corruption. As predicted.
- **The stream order is the hidden assumption.** Fed the test set sorted by class, both
  `bn` and `tent` fall to 17 to 21%, far below doing nothing (38.0% corrupted, 86.8%
  clean): every batch's statistics then describe one class, and normalizing by them erases
  the very signal that separates classes. Predicted in direction; the size (clean accuracy
  falling 66 points) was not. Any deployment where inputs arrive correlated (one camera,
  one scene, one class at a time) breaks these methods.
- **TENT's learning rate has a cliff.** lr 1e-4 is barely better than `bn` (the updates do
  little); 1e-2 falls 12.5 points below `bn` and loses 9 clean points against the main setting.
- **The few-shot gain is mostly BatchNorm statistics, not labels.** Fine-tuning only the
  classifier head, with the backbone and its BatchNorm statistics frozen, gets 42% at every
  k, 4 points above no adaptation. Fine-tuning everything (BatchNorm in train mode, so its
  running statistics move toward the corrupted images) gets 66 to 69%, and it rises with k,
  but at k = 20 it only matches `bn` (68.5 vs 68.4) and is still below `tent`. With one
  image per class it is unstable across seeds (52.8 +/- 14.7, clean 79.2 +/- 26.2).
  A plausible reading, not tested here: 30 steps on a few dozen images estimate the
  running statistics worse than one pass of test batches does, and the labeled updates
  add little on top. The fair version of this comparison would combine the two (test-batch
  statistics, then a head fit on the labels), which was not in the protocol and was not run.

### Reading the results

- **Most of the damage from these corruptions is a shift in activation statistics.**
  Swapping the training-set BatchNorm statistics for the test batch's, with no learning,
  recovers 30 of the 49 points the scratch model loses at severity 5, and 50 points on
  noise. What is left after that (TENT adds 2 to 4 points) is the part that needs the
  features themselves to change.
- **Pretraining is not robustness.** The ImageNet-initialized model is 9.4 points better
  on clean images and still collapses on noise, harder than the model trained from
  scratch. Its noise accuracy without adaptation is 12.3%; with test-batch statistics it is
  65.0%. Whatever the pretrained features encode, they depend on statistics that noise
  moves. This matches the published observation that ImageNet models rely on texture, but
  that link is an interpretation; nothing here tests it.
- **The cheapest method is the one to deploy first, with a guard.** Test-batch
  statistics need no labels, no gradient and no hyperparameter beyond the batch size; TENT
  adds 2 to 4 points for a backward pass per batch and a learning rate with a cliff. Both
  fail badly when the batch is not a mix of classes, so a deployment needs batches drawn
  across time or sources, or a check on batch diversity before adapting.
- **Five seeds were enough for these comparisons, and the intervals say so.** The
  smallest effect claimed, TENT over test-batch statistics on the scratch model, is
  2.0 +/- 0.2 points, positive in 5 of 5 seeds. The seed-to-seed spread of the source
  models (87.0 +/- 0.4% clean) is larger than some of the clean-accuracy costs, which is
  why every comparison is paired by seed.


## Serving

### Export and parity

`scripts/export_models.py` exports the served model (ImageNet-initialized ResNet-18,
seed 0, chosen by seed number before any comparison, not as the best seed) four ways:

- ONNX fp32 through `torch.onnx.export` (opset 17, dynamic batch axis), checked by
  `onnx.checker`.
- ONNX INT8: ONNX Runtime static quantization, QDQ format, per-channel int8 weights, int8
  activations calibrated on 500 training images (never test images).
- TFLite fp32: the PyTorch weights ported into the Keras model, exported as a SavedModel,
  converted with `TFLiteConverter`.
- TFLite INT8: full-integer kernels (`TFLITE_BUILTINS_INT8`) with the same 500 calibration
  images; float input and output are kept, so every runtime takes the same tensor.

`verify` runs every format over the full 3,625-image test set and over the 12 corruptions at
severity 3 (43,500 images), against PyTorch eager fp32 on CPU as the reference, and reports
the largest absolute logit difference, top-1 agreement and accuracy. Raw output:
`docs/serving/export_parity.txt`.

### The service

`serve/app.py` is FastAPI on ONNX Runtime: `GET /health` (model file, its SHA-256, load
time) and `POST /predict` (an image as the raw body or as multipart field `image`; top-5
classes with probabilities and server-side milliseconds). Preprocessing is
`vtts.data.load_image` followed by the center crop, the same function the evaluation uses,
so the service sees what the offline accuracy saw. Undecodable or empty bodies are 400,
bodies over 10 MiB are 413. The `Dockerfile` has three stages: `runtime` (dependencies and
code, non-root), `service` (the default, with the ONNX model baked in) and `lambda` (no
model; adds the AWS Lambda Web Adapter and boto3, and loads the model from S3 at cold
start). The service image is about 620 MB uncompressed, mostly onnxruntime and NumPy.

### AWS (written, not run)

`deploy/aws/main.tf` describes the Lambda deployment: an ECR repository for the `lambda`
image, a private S3 bucket holding `model.onnx`, an execution role that can read only that
object and write its own log group, a 2 GB x86_64 function with a 30 s timeout, and a
function URL with `AWS_IAM` auth, so only signed requests reach it. Everything is tagged
`project = vision-train-to-serve`; log retention is one day. Lambda fits: the model is 43
MB, inference at batch 1 needs well under 1 GB, and Lambda's free tier covers far more than
a test run. `scripts/aws_run.sh` applies it in two steps (repository and model first, then
the function once the image is pushed), runs `scripts/remote_check.py` with SigV4-signed
requests (cold start, 200 sequential and 200 four-way concurrent predictions on test JPEGs,
correctness checked), saves CloudWatch REPORT lines (init duration, memory used), destroys
everything on any exit and checks by name that nothing is left. CI runs `terraform fmt
-check` and `terraform validate`. It has not been applied: no number in this repository
comes from AWS.

## What building this found

Each of these was a real defect, found by a measurement that did not match, and confirmed
before and after the fix with committed raw output.

1. **Every epoch replayed the same augmented images.** The first 60-epoch scratch run
   plateaued: training loss reached 0.502 by epoch 20 and stayed there (the floor that
   label smoothing 0.1 allows over 10 classes is about 0.50), and test accuracy stalled at
   74.7%. The training loop called `dataset.set_epoch(epoch)` on the main process, but
   `persistent_workers=True` keeps a copy of the dataset in each worker process, made when
   the workers start, so the workers kept seeding augmentation with epoch 0 forever. The
   model memorized 9,469 fixed crops. The epoch now travels inside the index the sampler
   yields (`EpochSampler`), which reaches the workers with every batch; the same seed and
   recipe then reach 87.2%. `tests/test_data.py::test_persistent_workers_see_new_epochs`
   fails on the old code. Logs: `docs/findings/frozen_augmentation_before.txt` and
   `_after.txt`.
2. **Two uvicorn workers added about 45 ms to every keep-alive request.** The first
   load test reported 60 ms per request at concurrency 1 while the service measured 9 ms
   of work; a new curl connection took 12 ms. Same image, only the worker count changed:
   GET /health on a keep-alive connection took 0.8 ms with one worker and 45.3 ms with
   two, while a new connection took about 1.2 ms either way
   (`docs/findings/uvicorn_workers_keepalive.txt`); the same stall reproduced with
   uvicorn run directly, outside Docker. A stall near 40 ms that only hits reused
   connections is the signature of Nagle's algorithm meeting delayed ACKs; the exact
   code path inside uvicorn's multi-process mode was not traced. The service now runs one
   worker per container and does inference in a bounded thread pool (ONNX Runtime
   releases the GIL), which serves concurrent requests in parallel:
   `docs/findings/load_test_before_workers2.txt` vs `docs/serving/load_test.txt`.
3. **The load test measured itself.** With one client process, throughput at
   concurrency 16 (77 requests/s) was half of concurrency 4 (161/s), with or without the
   inference limit. Against the same server and settings, the same 16 concurrent requests
   spread over 4 client processes got 168/s: the single asyncio client was the bottleneck,
   not the service. `scripts/load_test.py --procs` spreads the load; the server then holds
   166 to 169 requests/s from concurrency 4 to 32 with latency growing by queueing, as it
   should (`docs/findings/load_test_single_client_process.txt` vs
   `docs/serving/load_test.txt`; `docs/findings/load_test_unbounded_threads.txt` is the
   same single-client run before the inference limit).
4. **A form-encoded non-image got a validation error, not the documented 400.** CI's
   container check posted `nope` with curl's default `application/x-www-form-urlencoded`
   type; FastAPI tried to bind the declared `UploadFile` parameter and answered with a
   validation error. The handler now reads multipart or the raw body itself, and a test
   covers both shapes.
5. **The export check's own memory grew past 7 GB.** `verify` first ran the Keras model
   with `model.predict` once per batch of 125; each call builds a new input pipeline, and
   resident memory climbed steadily in a WSL guest with 11.7 GiB, endangering the
   evaluation running beside it. It was stopped and now calls a `tf.function` directly.

## Limitations

- One dataset (10 classes, 13,394 images) at 128 px, one architecture. The results are
  evidence about this setting, not about test-time adaptation in general.
- The corruptions are synthetic, built like ImageNet-C. Real shift (a new camera, weather,
  sensor wear) changes more than pixel statistics; nothing here measures that.
- The pretrained backbone saw the Imagenette training images (and these classes) during
  ImageNet pretraining. It never saw a test image.
- The protocol fixed every adaptation hyperparameter in advance; the ablations vary one at
  a time on one model and 3 seeds. Few-shot fine-tuning was not tuned, and a combined method
  (test-batch statistics plus a head fit on labels) was not run.
- Training is not bit-reproducible: cuDNN picks nondeterministic kernels, and GPU fp32
  evaluation uses TF32 convolutions, so seed 0's pretrained model scores 96.33% on the GPU
  and 96.30% in the CPU reference (one image). Deterministic numbers are the data hashes,
  the corruption manifest and, for a fixed checkpoint, the export agreement counts.
- Every timing comes from a desktop whose GPU and CPU were shared with another long job
  for the whole build (at times it held most of the GPU's memory). Training throughput in
  `docs/training/` is therefore lower than the dedicated benchmarks in `docs/perf/`, and
  none of the timings is a clean-machine number.
- DistributedDataParallel ran with one process per run on the one GPU; scaling across GPUs
  was not measured.
- No object detection; the optional detection fine-tune was left out rather than done
  thinly. No AWS run: the Terraform and run script exist, the numbers do not.

## Commands

```bash
scripts/reproduce.sh                                   # everything below, into repro_out/
python -m scripts.prepare_data --raw ~/vtts_data/imagenette2-320 --out ~/vtts_data/cache
python -m scripts.make_corruptions --cache ~/vtts_data/cache --out ~/vtts_data/corrupt > docs/corruptions/manifest.txt
TORCHRUN=torchrun scripts/train_all.sh                 # 10 PyTorch runs
PY=python scripts/train_keras_all.sh                   # 3 Keras runs (TF environment)
python -m scripts.run_robustness --runs ~/vtts_data/runs --corrupt ~/vtts_data/corrupt --out docs/robustness/main.jsonl
python -m scripts.run_robustness ... --suite ablations --models scratch --seeds 0,1,2 --severities 5 --out docs/robustness/ablations.jsonl
python -m scripts.summarize_robustness --main docs/robustness/main.jsonl --ablations docs/robustness/ablations.jsonl
python -m scripts.export_models onnx|tflite|verify --ckpt ~/vtts_data/runs/pretrained_s0/model.pt --out artifacts
python -m scripts.bench_dataloader; python -m scripts.bench_compute torch|keras|torch-input|keras-input
python -m scripts.bench_runtimes --ckpt ... --artifacts artifacts --data ~/vtts_data
python scripts/load_test.py http://localhost:8080 --raw ~/vtts_data/imagenette2-320 --concurrency 16 --procs 4
```

