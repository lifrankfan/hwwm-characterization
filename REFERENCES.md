# Sources, citations, and licenses

## Evaluated models

We evaluate TD-MPC2 and DINO-WM. The repositories and papers below identify the two world-model implementations used in our experiments.

| Used component | Original repository and revision | Paper | Retained license |
| --- | --- | --- | --- |
| DINO-WM | [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c), the project submodule revision | Zhou, Pan, LeCun, Pinto. *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning* (2024), [arXiv:2411.04983](https://arxiv.org/abs/2411.04983). | [MIT, original copyright retained](third_party/dino-wm/LICENSE). |
| TD-MPC2 | [nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2/tree/e9f59321933cbc8e11a002b842adc7d4ffae8ff1), the project submodule revision | Hansen, Su, Wang. *TD-MPC2: Scalable, Robust World Models for Continuous Control*, ICLR 2024. The upstream README also requests the original [TD-MPC paper](https://arxiv.org/abs/2203.04955), ICML 2022. | [MIT, original copyright retained](third_party/td-mpc2/LICENSE). |

[references.bib](references.bib) contains the corresponding bibliography, including the original TD-MPC paper requested by the TD-MPC2 authors. Submodule revisions identify our base implementations; capture-specific source hashes and patches identify the measurement changes.

## Implementation dependencies

DINO-WM uses a **DINOv2 visual encoder** internally. Our retained Reach configuration specifies `models.dino.DinoV2Encoder` with `dinov2_vits14`, and records the pretrained encoder asset hash in the [capture manifest](docs/results/evidence/dino-wm-reachv3/2026-12-sweep/prepared-v1/manifest.json). DINOv2 is an implementation dependency of the evaluated DINO-WM model; it is not an additional world model or a separate experimental baseline in our study.

We retain the [DINOv2 repository attribution](https://github.com/facebookresearch/dinov2), the [Oquab et al. backbone citation](https://arxiv.org/abs/2304.07193), and its [Apache-2.0 license](third_party/dinov2/LICENSE) as dependency acknowledgments. The inspected upstream revision has no top-level NOTICE file. Its license retrieval revision is recorded separately from measured runtime capture metadata, which does not establish an exact DINOv2 source commit for every run.

## Performance methodology and tools

Our arithmetic-intensity/ridge analysis follows **Williams, Waterman, and Patterson, “Roofline: An Insightful Visual Performance Model for Multicore Architectures,” Communications of the ACM 52(4), 65–76, 2009**, [DOI:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785). Bibliographic details are also listed by the authors' [Berkeley Lab Roofline group](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/ppan-roofline-publications/). We cite Roofline as the analytical method underlying our arithmetic-intensity and calibrated-ridge comparisons.

“Compute-side” and “memory-side” in our kernel-time tables mean position relative to the calibrated ridge. They do not by themselves establish a saturated stage bottleneck. Calibration, cold-replay limitations, native time weights, missing metrics, and timing boundaries are recorded with the data.

Our measurements use [PyTorch](https://github.com/pytorch/pytorch) (Paszke et al., [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html)), [NVIDIA Nsight Compute](https://developer.nvidia.com/nsight-compute), [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems), and NVIDIA NVML/nvidia-smi. Their versions appear in capture capture metadata. The [PyTorch upstream license](third_party/pytorch/LICENSE) is retained. NVIDIA tools are external dependencies under NVIDIA's own terms; no profiler executables or NVIDIA license grant are included.

## Tasks and environments

The Reach workloads use [Meta-World](https://github.com/Farama-Foundation/Metaworld) and are attributed to Yu et al., *Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning*, CoRL 2019 / PMLR 100 (2020), [paper](https://arxiv.org/abs/1910.10897). [Upstream MIT license](third_party/metaworld/LICENSE).

Cheetah-run uses [DeepMind Control Suite / dm_control](https://github.com/google-deepmind/dm_control) and is attributed to Tunyasuvunakool et al., *dm_control: Software and tasks for continuous control*, Software Impacts 6, 100022 (2020), [DOI](https://doi.org/10.1016/j.simpa.2020.100022). [Upstream Apache-2.0 license](third_party/dm-control/LICENSE). Task names such as Reach-v2 and Reach-v3 remain distinct in the tables.

PushT fixtures and released model assets come through the original DINO-WM implementation and dataset/checkpoint links in its [README](https://github.com/gaoyuezhou/dino_wm/blob/0a9492fa12044b852ae9e001cc74604b79c8bb0c/README.md). Dataset and checkpoint terms remain with their original distribution. This consolidation includes measurements and metadata; it does not distribute trained weights or the task datasets.

## Measurement attribution

Our measurements originate from [lifrankfan/hwwm-characterization](https://github.com/lifrankfan/hwwm-characterization). The following commits identify the original studies; authorship remains attributed to their branch history.

| Original study branch | Measurement commit |
| --- | --- |
| `architecture-lifan3` | [e12530b8f3f6](https://github.com/lifrankfan/hwwm-characterization/tree/e12530b8f3f618001b836c7b9ff1e0c489a918c1) |
| `vpal2` | [985daccdb1fc](https://github.com/lifrankfan/hwwm-characterization/tree/985daccdb1fcbfa41daea3bcd4953f9f1a4ff3b6) |
| `tyler` | [493d52839c0f](https://github.com/lifrankfan/hwwm-characterization/tree/493d52839c0ff1548024abb53b3c2fd52b5ac301) |
| `tdmpc2-profiling-cyz4` | [2422de32c970](https://github.com/lifrankfan/hwwm-characterization/tree/2422de32c970c0444079175834a3891287172c58) |
| `tdmpc2-profiling-mjbove2` | [efa8f587858c](https://github.com/lifrankfan/hwwm-characterization/tree/efa8f587858cfedaeebad2c310f49ce6fe94d6a7) |

Full upstream license texts are in [third_party/](third_party/README.md). Those texts apply to their respective upstream materials and are preserved verbatim. These notices do not assign a new repository-wide license to our measurements or code. Roofline is attributed as a research method; it is not treated as an imported software package.
