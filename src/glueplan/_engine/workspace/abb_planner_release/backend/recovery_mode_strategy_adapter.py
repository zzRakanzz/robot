"""Independent decoding identity; model, features and fixed style scale unchanged."""
from direction_joint_mode_strategy_adapter import ConfiguredJointDirectionModeStrategy
from relative_motion_shape_bank import RelativeMotionShapeBank
from relative_motion_recovery import propose_entry_recovery


class ConfiguredRecoveryModeStrategy(ConfiguredJointDirectionModeStrategy):
    def __init__(self, checkpoint, *, scene_manifest, tool_variants, motion_shape_bank, shape_cluster_sizes, relative_style_baseline=None):
        super().__init__(checkpoint, scene_manifest=scene_manifest, tool_variants=tool_variants,
                         relative_style_baseline=relative_style_baseline)
        self.shape_bank=RelativeMotionShapeBank(motion_shape_bank) if motion_shape_bank is not None else None
        self.shape_cluster_sizes=list(shape_cluster_sizes)
        self.recovery_proposal_count=0
        self.identity = dict(self.identity, decoding_policy='joint_tool_entry_energy_round_robin/v1',
            entry_recovery='kinematically_mapped_contact_relative_shape/v2' if self.shape_bank else 'disabled',
            shape_bank=self.shape_bank.identity if self.shape_bank else None,
            shape_cluster_sizes=self.shape_cluster_sizes)

    def propose_entry_paths(self,start_m,goal_m,*,contact_models,physical_scene,robot_id,tool_symbol,kinematic_model):
        if self.shape_bank is None:
            return dict(status='shape_prior_disabled',candidates=[],physical_acceptance_claimed=False)
        result=propose_entry_recovery(self.shape_bank,start_m,goal_m,contact_models=contact_models,
            physical_scene=physical_scene,robot_id=robot_id,tool_symbol=tool_symbol,
            cluster_sizes=self.shape_cluster_sizes,kinematic_model=kinematic_model)
        self.recovery_proposal_count+=1
        return result
