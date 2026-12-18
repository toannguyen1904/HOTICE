<div align="center">

# HOTICE: Whole-Body Humanoid Object Transportation in Cluttered Environments

[Paper](https://arxiv.org/abs/2609.25363) | [Website](https://toannguyen1904.github.io/hotice)

</div>

HOTICE trains a Unitree G1 humanoid to carry a box through cluttered scenes with ground,
side and overhead obstacles. It combines

- **Humanoid-Object Decoupled Potential Fields (HOD-PF):** a Standard Guidance Field (SGF) for
  the robot's body and an Object-Centric Guidance Field (OGF) for the carried object and hands;
- a **dual-agent** policy: one agent controls the legs and the other the arms, with shared
  observations and shared rewards;
- **specialist-to-generalist distillation:** one privileged teacher per scene, distilled into
  a single deployable student.

This repository contains the code for scene and HOD-PF generation, training and
visualization. It also comes with the released checkpoints (75 teachers and the student), the
pre-traversal states and the scenes.

## Installation

Linux with an NVIDIA GPU (CUDA 12) and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/toannguyen1904/HOTICE.git && cd HOTICE
uv sync
source .venv/bin/activate
```

The first import of MuJoCo Playground downloads MuJoCo Menagerie, which needs `git` and
internet access. Run every command below from the repository root.

## Data and checkpoints

Download the two archives from [Hugging Face](https://huggingface.co/nanidafvck/HOTICE) into the
repository root:

- `hotice_checkpoints.zip`: the policies and the pre-traversal states (`data/logs/`, `data/warmstart/`);
- `hotice_scenes.zip`: the scenes (`data/assets/`). They can also be regenerated, see
  [Scene generation](#scene-generation).

```bash
uvx --from huggingface_hub hf download nanidafvck/HOTICE --include "*.zip" --local-dir .
unzip hotice_checkpoints.zip && unzip hotice_scenes.zip
```

The resulting layout:

```
data/
├── assets/{TypiObs,RandObs,RealObs}/<scene>/   one folder per scene
│     obs.obj, obs.npy                          obstacle mesh and occupancy grid
│     sdf.npy, bf.npy                           signed distance and boundary (surface normal) fields
│     gf.npy, gf_inflation.npy                  SGF and OGF
├── warmstart/box_pickup_states.npz             32,768 pre-traversal states (robot holding the box)
└── logs/
    ├── student/                                generalist student policy (deployable)
    └── teachers/<Pool>_<scene>/                75 teacher policies, one per training scene
```

Episodes start from a pre-traversal state, in which the robot is already holding the box.

Each run folder holds `checkpoints/config.json` and `checkpoints/<step>/`, which contains the
Brax parameters and the ONNX actors: `policy_lower.onnx` (legs) and `policy_upper.onnx`
(arms).

`scripts/scenes_train75.txt` lists the 75 training scenes (one teacher each).

## Run the student

Play the student in a scene with the interactive MuJoCo viewer, or record a video headlessly:

```bash
python -m hotice.eval.mj_onnx_play --exp-name student --obs-path data/assets/TypiObs/bend
python -m hotice.eval.mj_onnx_play --exp-name student --obs-path data/assets/TypiObs/bend \
    --record --video-path vis/student_bend.mp4
```

`--obs-path` can be any training scene (`scripts/scenes_train75.txt`) or a new scene of your
own made with the [scene generation](#scene-generation) scripts. Each episode starts from a
random pre-traversal state; `--seed` makes it repeatable.

For RealObs scenes, `--realistic-mesh` renders the textured 3D-FRONT room instead of the voxel
mesh (visual only; needs the 3D-FRONT data, see [scene generation](#scene-generation)).

To inspect a scene's obstacle mesh on its own:
`python tools/view_scene_mesh.py --mesh_file data/assets/TypiObs/bend/obs.obj`.

## Train

The default settings are those of the released policies. Runs are written to `data/logs/`;
pass `--wandb` to log to Weights & Biases, or `--debug` for a quick smoke test. The ONNX actors are exported
when training finishes; to export them yourself, run
`python -m hotice.eval.brax2onnx --exp-name <run>`.

Training uses the released pre-traversal states (`data/warmstart/box_pickup_states.npz`).

**1. Teachers**, one per scene:

```bash
bash scripts/train_teachers.sh data/assets/TypiObs/bend           # one scene
bash scripts/train_teachers.sh $(cat scripts/scenes_train75.txt)  # all 75
```

**2. Student:** DAgger distillation from the 75 teachers, followed by PPO fine-tuning.

```bash
# from the released teachers
python train_ppo_dagger.py --run-name my_student \
    --teacher-restore-names $(cat scripts/teachers_train75.txt)
# from teachers trained in step 1
python train_ppo_dagger.py --run-name my_student \
    --teacher-restore-names $(sed 's#^teachers/#my_teachers/#' scripts/teachers_train75.txt)
```

## Scene generation

**Procedural scenes:**
- **TypiObs:** typical obstacles.
- **RandObs:** random obstacles, named `D<difficulty×10>G<#ground>L<#side>O<#overhead>S<seed>`.

```bash
python procedural_obstacle_generation/main.py TypiObs/bend RandObs/D8G1L1O5S62
```

**Realistic scenes (RealObs)** are crops of 3D-FRONT rooms, named `<3D-FRONT scene id>_S<seed>`.
They need the [3D-FRONT and 3D-FUTURE](https://tianchi.aliyun.com/specials/promotion/alibaba-3d-scene-dataset)
datasets: put the `3D-FRONT/`, `3D-FUTURE-model/` and (only for textured rendering)
`3D-FRONT-texture/` folders in `data/3D-FRONT/`, or set `FRONT3D_ROOT`. Then run:

```bash
python realistic_obstacle_generation/main.py 0b4abd30-b157-4ecf-a077-989285598cf2_S4
```

Both generators write `data/assets/<Pool>/<scene>/`, including the SGF (`gf.npy`) and the OGF
(`gf_inflation.npy`).

## Acknowledgements

This code builds on [Click-and-Traverse](https://github.com/GalaxyGeneralRobotics/Click-and-Traverse)
(HumanoidPF and the scene generation), [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)
and [Brax](https://github.com/google/brax).

## Citation

```bibtex
@article{nguyen2026hotice,
  title   = {{HOTICE}: Whole-Body Humanoid Object Transportation in Cluttered Environments},
  author  = {Nguyen, Toan and Yuan, Weiduo and Zhao, Siheng and Wang, Yue and Seita, Daniel},
  journal = {arXiv preprint arXiv:2609.25363},
  year    = {2026}
}
```

## License

Apache-2.0 (see [LICENSE](LICENSE)).
