# Third-party components

The project-level Apache-2.0 license does not replace the licenses attached to individual vendored files, model weights or source datasets.

| Component | Location | Upstream and retained terms |
| --- | --- | --- |
| ThinkMorph, based on BAGEL | `code/ThinkMorph/`, `code/ablation_switch_ratio/ThinkMorph/` | [ThinkMorph](https://github.com/ThinkMorph/ThinkMorph) and [BAGEL](https://github.com/ByteDance-Seed/Bagel), Apache-2.0; each folder keeps its `LICENSE` and the files keep their notices |
| DiT-derived position and timestep utilities | `modeling/bagel/modeling_utils.py` in `code/ThinkMorph/`, `code/ablation_switch_ratio/ThinkMorph/` and `code/UniRL/unirl/models/bagel/vendor/` | The file headers identify CC BY-NC 4.0 ([DiT license](https://github.com/facebookresearch/DiT/blob/main/LICENSE.txt)); the noncommercial condition is retained |
| AdaReasoner tool server and evaluator | `code/AdaReasoner/tool_server/` | [AdaReasoner](https://github.com/ssmisya/AdaReasoner), MIT as declared in its `setup.py` |
| UniRL | `code/UniRL/` | [UniRL](https://github.com/Tencent-Hunyuan/UniRL), Apache-2.0; its `LICENSE` is included |
| Model implementations bundled with UniRL | `code/UniRL/unirl/models/*/vendor/` | Each file keeps its source notice; Janus-Pro keeps `LICENSE-CODE` |

No relicensing of these files is asserted by the top-level license.
