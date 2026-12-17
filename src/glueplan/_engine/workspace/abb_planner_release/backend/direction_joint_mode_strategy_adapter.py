"""Independent decoding identity; model, features and fixed style scale unchanged."""
from direction_mode_strategy_adapter import ConfiguredDirectionModeStrategy


class ConfiguredJointDirectionModeStrategy(ConfiguredDirectionModeStrategy):
    def __init__(self, checkpoint, *, scene_manifest, tool_variants, relative_style_baseline=None):
        super().__init__(checkpoint, scene_manifest=scene_manifest, tool_variants=tool_variants,
                         relative_style_baseline=relative_style_baseline)
        self.identity = dict(self.identity, decoding_policy='joint_tool_entry_energy_round_robin/v1')
