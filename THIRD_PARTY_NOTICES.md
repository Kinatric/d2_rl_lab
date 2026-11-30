# Third-party notices

The Kinatric grants in [LICENSING.md](LICENSING.md) do not replace third-party terms. Preserve existing notices and include the applicable license texts with redistributed components.

- `licenses/training-upstream.txt` preserves the previous root license verbatim: Tianyang Wu MIT notice, Unitree/Isaac-related Apache-2.0 notice and RSL-RL BSD notice.
- Keep all files in `docs/licenses/`, all original source copyright/SPDX headers, and `source/rsl_rl/LICENSE` and its dependency notices.
- `docs/licenses/go2_rl_robotlab/NOTICE.txt`, `UPSTREAM.json` and `LOCAL_PATHS.json` preserve the history of D2 assets and adapted utilities from `lookc4/go2_rl_robotlab`, an earlier Kinatric repository. Kinatric confirms ownership of its D2/D2W designs and models; the published hardware designs are CERN-OHL-W-2.0. Historical Apache-2.0 grants and genuine third-party notices remain valid. Training code derives from [wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab); preserve its MIT and other component notices.
- Isaac Lab, Isaac Sim, simulation engines, datasets and other dependencies have their own applicable terms; no license to third-party content is created here.

This inventory describes the source snapshot, not a certification of every dependency or archive. Review the exact contents of each release, including embedded notices in vendor binaries.

The historical migration notes in `docs/from_gym_to_lab.md` reference the Unitree Go2HV motor model. This attribution describes the upstream implementation, not the current D2 hardware.
