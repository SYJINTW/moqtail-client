# Copied modules of other repos

Only the files the Gaussian selector (`edge/scheduler.py`) and the scorer (`edge/eval_scene.py`, `edge/lean_render.py`, `edge/eval_quality.py`, `edge/offline_rd.py`) import, copied unchanged from these commits (the list is what Python loaded when importing them, 2026-12-04). The folders are siblings because VCUTS finds the others as its siblings. A change to these files is made upstream first and copied again.

- `VCUTS/` (`ml/`, `selection_core.py`, `utility_calculation.py`): https://github.com/AIINS-NTHU/VCUTS at 94535312d. No licence file upstream.
- `Frustum-for-3DGS/` (`camera/`, `utils/`, `visibility_AABB_pytorch.py`): https://github.com/SYJINTW/Frustum-for-3DGS at 511b3cb48. No licence file upstream.
- `GGSP/` (`tiling.py`): https://github.com/SYJINTW/GGSP at 9bd886f7d. No licence file upstream.
- `GS-Interface/` (`io_3dgs.py`): https://github.com/SYJINTW/GS-Interface at dd27ec7c6, with the change staged but not committed there (`git -C GS-Interface diff --cached io_3dgs.py`). No licence file upstream.
- `LapisGS-object-based-renderer/` (`arguments/`, `gaussian_renderer_lapisgs/`, `scene/`, `streaming_utils/camera_loader.py`, `utils/`): https://github.com/SYJINTW/LapisGS-object-based-renderer at f14fd5d3e, under its `LICENSE.md` (the Gaussian-Splatting License: non-commercial research use).

- `LapisGS-object-based-renderer/submodules/`: the sources of the three CUDA packages of the Python environment (`../../SETUP.md`), at the commits the experiments' environment was built from, `third_party/glm` reduced to its headers: `diff-gaussian-rasterization-lapisgs` (https://github.com/SYJINTW/diff-gaussian-rasterization-lapisgs, e2c2bb7; the scorer also rebuilds it with its work buffers kept, `edge/lean_render.py`), `diff-gaussian-rasterization` (https://github.com/graphdeco-inria/diff-gaussian-rasterization, branch dr_aa, 9c5c202), `simple-knn` (https://gitlab.inria.fr/bkerbl/simple-knn, 86710c2); each under its own licence file.
