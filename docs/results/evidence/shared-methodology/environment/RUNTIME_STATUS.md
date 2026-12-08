# Harness runtime status

These checks were run on a Delta login node (CPU only) after `materialize.py`, from a clean checkout of this branch. No GPU job has been run from this layout yet.

| Harness | Environment | CPU checks | Ready for GPU | Blocking assets |
| --- | --- | --- | --- | --- |
| Platform study (architecture-lifan3) | `.envs/tdmpc2`, `.envs/dino_wm` per [SETUP.md](SETUP.md) | Unit tests 10/10. Checkpoint, encoder, and input hashes match `research-summary/artifacts.json`; the TD-MPC2 reset fixture is written only by `--capture-reset`, and its archived copy in `run-index/research-summary/` matches | Yes | None |
| TD-MPC2 cheetah-run (cyz4) | `.envs/tdmpc2`, package versions identical to recorded runs | Tests 41/41; dry run; checkpoint `906924fe…` and input bank `c16f972e…` match | Yes | None |
| TD-MPC2 Reach-v2 (mjbove2) | `.envs/tdmpc2`; recorded runs used numpy 1.26.4 (ours 1.24.4) | Tests 39/40 (`test_completion` needs matplotlib); dry run | Only after the input bank exists | `results/tdmpc2/reachv2/inputs/reach.pt` |
| DINO-WM Reach-v3 (tyler) | `.venv/reach`, built with `scripts/setup-reach.sh` | Unit tests pass; all four `prepare` steps and `preflight` pass with stand-in assets | Only after the checkpoint exists | `model_best.pth` |
| vpal2 profiles, counters, energy | `.envs/dino_wm` (matches except Python 3.9.23 vs 3.9.19, pillow), `.envs/tdmpc2` | `py_compile`; argument parsing; energy submit path stages correctly | Yes | None |

## Assets

| Asset | Where it goes | How to obtain |
| --- | --- | --- |
| TD-MPC2 `mw-reach-1.pt` (sha256 `e8e638d1…9ab7`) | `checkpoints/tdmpc2/` | `https://huggingface.co/nicklashansen/tdmpc2/resolve/8fb2a82efb3bae96941da440128fe1332e4394fd/metaworld/mw-reach-1.pt`; hash verified |
| Reach-v2 input bank | `results/tdmpc2/reachv2/inputs/reach.pt` | Regenerate on a GPU with the harness's `collect_inputs` mode, in an environment with Meta-World and gym 0.21, with `2026-10-18/metaworld-collection.patch` applied to `tdmpc2/`. Compare `observation_content_sha256` with `f090661a…ac6c`. GPU nondeterminism may prevent an exact match; the original bank is in an unreadable home directory |
| Reach-v3 checkpoint `outputs/reach-v3-continuation-v1/model/checkpoints/model_best.pth` (sha256 `26743a87…435e`) | as named | Only from its author. Retraining would not reproduce the weights |
| Reach-v3 `hydra.yaml` | `outputs/reach-v3-continuation-v1/model/` | Copy `dino-wm-reachv3/2026-12-characterization/prepared-reach-final-v1/source-config.yaml`; hash matches |
| Reach-v3 dataset `data/reach-v3-pilot-v1` | `data/` or `REACH_DATA_PATH` | `bash scripts/reach-v3.sh collect --output data/reach-v3-pilot-v1 --seed 1000 --steps 64 --train-episodes 12 --val-episodes 6 --policy mixed --noise 0.1 --image-size 224 --camera corner`; all 8 recorded hashes reproduced on CPU |
| DINOv2 `85a2460` hub snapshot for Reach-v3 | `data/torch/hub/` or `TORCH_HOME` | `torch.hub.load('facebookresearch/dinov2:85a24602099d397264d5b30461ad7f3bfd726ca1', 'dinov2_vits14')` |

## Method differences and limits

- **DINOv2 revision.** `setup/dino-pusht.patch` pins DINOv2 `e1277af`. The vpal2 PushT counter run and the Reach-v3 harness used `85a2460`. The only source difference is how the drop-path schedule is computed at construction; Reach-v3 loads its own `85a2460` cache regardless.
- **H200 counter analysis.** Raw H200 Nsight Compute captures are valid, but the analysis scripts accept only A100 and A40 (cyz4, mjbove2), assume A40 roofs (vpal2 `analyze_ncu.py`), or refuse non-A40 devices (vpal2 `ncu_worker.py` for Reach-v3, mjbove2 stage energy). An H200 compute- or memory-side split needs measured H200 roofs and an analysis change.
- **Counter access.** If an H200 counter probe reports an unavailable driver resource, add `--constraint=perf,nvperf`; this allocates the whole node.
