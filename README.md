# Vision: Train to Serve

[![CI](https://github.com/Manas103/vision-train-to-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/Manas103/vision-train-to-serve/actions/workflows/ci.yml)

A computer vision project that goes from training to a served model, on real images
(Imagenette: 10 ImageNet classes, 13,394 photos). ResNet-18 is trained in PyTorch with
DistributedDataParallel and mixed precision, from scratch and from ImageNet weights, and the
same network is built and trained in TensorFlow/Keras for a measured framework comparison.
The research part is a pre-registered study of robustness under distribution shift: 12
ImageNet-C style corruptions at 5 severities, and four ways to recover at test time (none,
BatchNorm statistics, TENT entropy minimization, few-shot fine-tuning), 5 seeds each with 95%
confidence intervals. The served model is exported to ONNX and TFLite (fp32 and INT8),
checked against PyTorch on the whole test set, and served by FastAPI in Docker.

Python, PyTorch, TensorFlow, Keras, ONNX Runtime, TFLite, FastAPI, Docker, Terraform,
GitHub Actions.

## Results

Every number has a raw output under `docs/`. Accuracies are on a fixed 3,625-image test
split; "+/-" is a 95% t interval over 5 seeds. Timings come from a shared desktop
(RTX 4070 SUPER, Ryzen 7 7800X3D, WSL2) and are machine-dependent.

| what | result |
|---|---|
| ResNet-18 from scratch, 60 epochs, PyTorch | 87.0 +/- 0.4% clean (`docs/training/`) |
| ResNet-18 from ImageNet weights, 15 epochs | 96.4 +/- 0.05% clean |
| same ResNet-18 from scratch in Keras/TensorFlow, 3 seeds | 85.7 +/- 0.8%: 1.3 points below PyTorch (p = 0.005); training step 7 to 8x slower, about 4x faster with XLA (`docs/perf/`) |
| corruptions, severity 5, no adaptation | scratch 38.0 +/- 0.8%, pretrained 49.7 +/- 0.5% (`docs/robustness/summary.txt`) |
| test-batch BatchNorm statistics | +30.2 points (scratch), +29.3 (pretrained), every seed |
| TENT over BatchNorm statistics | +2.0 points (scratch), +4.0 (pretrained), every seed: 70.2% and 82.9% |
| few-shot fine-tuning, 10 labeled images per class, vs TENT | **-4.1** points (scratch), **-1.6** (pretrained): labels lost to entropy |
| ONNX fp32, TFLite fp32 vs PyTorch, 3,625 test images | 3,625 / 3,625 top-1 agree; max logit difference 5.0e-6 and 9.1e-6 (`docs/serving/export_parity.txt`) |
| ONNX INT8, TFLite INT8 | 3,610 and 3,600 / 3,625 agree; accuracy 96.41% and 96.30% vs 96.30% |
| CPU latency, batch 1, 1 thread (timing) | PyTorch 19.1 ms, ONNX Runtime 10.8 ms, TFLite INT8 3.8 ms p50 (`docs/serving/runtime_latency.txt`) |
| FastAPI + ONNX Runtime in Docker, 4 CPUs (timing) | 14.6 ms p50 at concurrency 1; 166 to 169 requests/s from concurrency 4 to 32; 0 errors; 96.6% of answers correct (`docs/serving/load_test.txt`) |

What came out against the hypotheses written down before the runs
([docs/HYPOTHESIS.md](docs/HYPOTHESIS.md)), in [DESIGN.md](DESIGN.md#robustness-results):

- The ImageNet-pretrained model is **less** robust to noise than the one trained from
  scratch: 12.3% vs 17.2% on the noise family at severity 5, near the 10% of guessing.
- Re-estimating BatchNorm statistics on the test batch, with no learning at all, recovers
  most of the loss (+30 points); on noise it adds 50 points.
- Few-shot fine-tuning on 100 labeled corrupted images was predicted to win by 5 points
  and lost to label-free TENT in every seed.
  Fine-tuning only the classifier head gets 42% (vs 38% without adaptation) at every k:
  the gain comes from the BatchNorm statistics that full fine-tuning moves, not the labels.
- Feed the test set sorted by class and both BatchNorm adaptation and TENT fall to 17 to
  21%, far below doing nothing: they assume each batch mixes classes.

## What building it found

- **Every epoch replayed the same augmented images.** `set_epoch` on the dataset never
  reached persistent DataLoader workers; the model memorized one fixed set of crops and
  stalled at 74.7%. Fixed by carrying the epoch inside the sampler index: 87.2%.
- **Two uvicorn workers added about 45 ms to every keep-alive request** (0.8 ms vs 45.3 ms
  for `/health`, same image). Now one worker with bounded threaded inference.
- **Keras 3 trains this model 7 to 8 times slower than PyTorch**, and part of the reason is
  measured: its BatchNorm no longer uses the fused GPU kernel (2 to 4 times slower per layer).
- **The load test was measuring its own client** past concurrency 4; it now uses several
  client processes. Details and raw logs: [DESIGN.md](DESIGN.md#what-building-this-found).

## Architecture

```
Imagenette JPEGs -> uint8 cache -> train (torchrun DDP + AMP | Keras tf.function + mixed_float16)
                                     -> 10 checkpoints -> 12 corruptions x 5 severities -> none | bn | tent | fewshot
served checkpoint -> ONNX fp32/INT8, TFLite fp32/INT8 (parity on all test images) -> FastAPI + ONNX Runtime -> Docker -> AWS Lambda (Terraform)
```

## Running it

```bash
python3 -m venv ~/vtts_torch && ~/vtts_torch/bin/pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124 && ~/vtts_torch/bin/pip install -r requirements-torch.txt
python3 -m venv ~/vtts_tf && ~/vtts_tf/bin/pip install "tensorflow[and-cuda]==2.18.1" -r requirements-tf.txt \
  && ~/vtts_tf/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pytest tests -q                               # 52 tests on CPU, no dataset (3 more in the TF env)
PY_TORCH=~/vtts_torch/bin/python TORCHRUN=~/vtts_torch/bin/torchrun PY_TF=~/vtts_tf/bin/python \
  scripts/reproduce.sh                                  # download, train, evaluate, export into repro_out/
```

```bash
scripts/fetch_model.sh                                  # or export your own into artifacts/
docker build -t vision-train-to-serve . && docker run -p 8080:8080 vision-train-to-serve
curl -H 'content-type: image/jpeg' --data-binary @some.jpg localhost:8080/predict
```

AWS: `scripts/aws_run.sh` deploys the `lambda` image (model in S3, IAM-signed function URL)
with `deploy/aws` Terraform, checks it remotely, saves results to `results/aws/`, destroys
everything and checks nothing is left. It has not been run; no number here comes from AWS.

## Layout

| path | what |
|---|---|
| `vtts/` | data cache and split, datasets, both models, both trainers, corruptions, adaptation methods, statistics, export |
| `serve/app.py`, `Dockerfile` | the service; image targets `service` (model baked in) and `lambda` |
| `scripts/` | one entry point per step: data, corruptions, training, robustness, summaries, export, benchmarks, load test, AWS run |
| `tests/` | data and split, corruption determinism, model parity with torchvision and Keras, DDP gradient sync, adaptation, export parity, API |
| `deploy/aws/` | Terraform for Lambda, ECR, S3 |
| `docs/` | raw output behind every number; `HYPOTHESIS.md`, the pre-registered protocol |

## Scope, stated plainly

- One dataset, 10 classes, 128 px. Imagenette's images are ImageNet images, so the
  pretrained backbone has seen these classes (never these test images).
- The corruptions are built like ImageNet-C, not taken from it; numbers are not comparable
  with published ImageNet-C results.
- One GPU: DistributedDataParallel runs with one process on the GPU, which proves the code
  path, not scaling. Gradient synchronization is verified with two gloo processes on CPU.
- Training is not bit-reproducible (cuDNN picks nondeterministic kernels), which is why
  every model-dependent number is a mean over seeds.
- No object detection: it was optional and was left out rather than done thinly.
- The AWS deployment is written and validated, not run.
