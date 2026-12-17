"""Rigid geometric kinematics for source CAD; no force or controller model."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from source_contract import input_backend

CODE_ROOT = Path(__file__).resolve().parent
ROOT = input_backend().parents[1] / 'realistic_station_20261104'
for dep in (CODE_ROOT/'.deps', CODE_ROOT.parent/'.runtime/car-welding-geometry-deps'):
    sys.path.insert(0,str(dep))

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def rigid(rot=None, shift=None):
    result=np.eye(4)
    if rot is not None: result[:3,:3]=rot
    if shift is not None: result[:3,3]=shift
    return result


@dataclass(frozen=True)
class Arm:
    base_zero: np.ndarray
    rail_sign: float
    rail_bounds: tuple[float,float]
    pivots: np.ndarray
    axes: np.ndarray
    limits_rad: np.ndarray
    mount: np.ndarray
    physical_tip: np.ndarray
    spray_axis: np.ndarray
    virtual_extension_m: float
    joint_ids: tuple[str, ...]
    rated_joint_speed_limits_rad_s: np.ndarray

    @property
    def joint_count(self):
        return len(self.pivots)

    @property
    def axis_count(self):
        return 1 + self.joint_count

    @property
    def axis_bounds(self):
        return np.vstack((self.rail_bounds, self.limits_rad))

    @property
    def axis_metadata(self):
        """Model datums, not the effective speed caps selected by a request.

        This model is one world-X prismatic rail followed by CAD-zero
        revolute axes. Other axis arrangements require an explicit model.
        """
        result = [dict(index=0, name='E1', kind='prismatic', unit='m',
                       bounds=list(self.rail_bounds),
                       axis_world_xyz=[self.rail_sign, 0., 0.])]
        for index, (identity, bounds, rated) in enumerate(zip(
                self.joint_ids, self.limits_rad,
                self.rated_joint_speed_limits_rad_s, strict=True), 1):
            result.append(dict(index=index, name='J' + identity,
                               kind='revolute', unit='rad', bounds=bounds.tolist(),
                               rated_speed_rad_s=float(rated),
                               rated_speed_source='joint_model.joints.max_speed_deg_s'))
        return result

    @classmethod
    def from_files(cls,robot,rail,model,mount):
        matrix=np.asarray(robot['world_from_base_zero_m'],dtype=float)
        joints=model['joints']
        if not joints:
            raise ValueError('The explicit CAD revolute joint list is required')
        return cls(matrix,float(rail['active_sign']),tuple(robot['fixed_e1_interval_m']),
            np.asarray([j['pivot_m'] for j in joints]),np.asarray([j['axis_xyz'] for j in joints]),
            np.deg2rad([j['limits_deg'] for j in joints]),np.asarray(mount['zero_tool_to_robot_matrix']),
            np.asarray(mount['physical_tip_tool_m']),np.asarray(mount['spray_axis_tool_xyz']),
            float(mount['virtual_extension_m']),tuple(str(j['id']) for j in joints),
            np.deg2rad([j['max_speed_deg_s'] for j in joints]))

    def transforms(self,config):
        """Input = E1 metres followed by the model's ordered rotations in radians."""
        config=np.asarray(config,float)
        if config.shape != (self.axis_count,) or not np.isfinite(config).all():
            raise ValueError('Configuration must match the model axis count and be finite')
        base=self.base_zero.copy();base[0,3]+=self.rail_sign*config[0]
        chain=[base]
        if len(self.axes)!=self.joint_count:
            raise ValueError('Each revolute joint needs exactly one axis')
        rotations=Rotation.from_rotvec(self.axes*config[1:,None]).as_matrix()
        for pivot,rot in zip(self.pivots,rotations,strict=True):
            chain.append(chain[-1]@rigid(rot,pivot-rot@pivot))
        return chain

    def tool(self,config):
        return self.transforms(config)[-1]@self.mount

    def process_point(self,config):
        return self.process_point_from_chain(self.transforms(config))

    def process_point_from_chain(self,chain):
        transform=chain[-1]@self.mount
        direction=transform[:3,:3]@self.spray_axis
        outlet=transform[:3,:3]@self.physical_tip+transform[:3,3]
        return outlet+self.virtual_extension_m*direction,direction,outlet

    def point_and_jacobian(self, config):
        """Virtual-point and spray-axis derivatives in the declared world frame."""
        chain=self.transforms(config)
        point,direction,_=self.process_point_from_chain(chain)
        pivots=np.asarray([t[:3,:3]@p+t[:3,3]
                           for t,p in zip(chain[:-1],self.pivots,strict=True)])
        axes=np.asarray([t[:3,:3]@a
                         for t,a in zip(chain[:-1],self.axes,strict=True)])
        # Both derivatives share the world joint axes. Column zero is translation.
        x,y,z=axes.T
        def derivative(offset):
            u,v,w=offset.T
            out=np.empty((3,self.axis_count))
            out[:,0]=0.
            out[0,1:]=y*w-z*v
            out[1,1:]=z*u-x*w
            out[2,1:]=x*v-y*u
            return out
        linear=derivative(point-pivots)
        linear[0,0]=self.rail_sign
        direction_jacobian=derivative(direction)
        return point,direction,linear,direction_jacobian

    def solve(self,target,direction,e1,seed,*,position_tol_m=.0015,angle_tol_deg=3.):
        """Solve one flange configuration with free roll about the spray axis."""
        target=np.asarray(target,float);direction=np.asarray(direction,float)
        direction/=np.linalg.norm(direction)
        lo,hi=self.limits_rad.T
        guess=np.asarray(seed,float)
        if guess.shape == (self.axis_count,):
            guess=guess[1:]
        if guess.shape != (self.joint_count,) or not np.isfinite(guess).all():
            raise ValueError('IK seed must contain the model joint vector or full axis vector')
        guess=np.clip(guess,lo+1e-9,hi-1e-9)

        def residual(q):
            p,a,_=self.process_point(np.r_[e1,q])
            return np.r_[p-target,.18*(a-direction),1e-6*(q-guess)]

        out=least_squares(residual,guess,bounds=(lo,hi),max_nfev=110,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        config=np.r_[e1,out.x]
        p,a,_=self.process_point(config)
        error=float(np.linalg.norm(p-target));angle=float(np.degrees(np.arccos(np.clip(a@direction,-1,1))))
        if error>position_tol_m or angle>angle_tol_deg: return None
        return config,{'position_error_m':error,'spray_axis_error_deg':angle,'evaluations':out.nfev}


def load_arm(robot_id, tool_symbol=None):
    from source_contract import execution_robot_inputs
    config,model,mount=execution_robot_inputs()
    robot=config['robots'][robot_id]
    selected=robot['initial_tool_symbol']if tool_symbol is None else tool_symbol
    mount={**mount,**mount['variants'][selected]}
    rail={'active_sign':robot['e1_world_displacement_per_m'][0]}
    return Arm.from_files(robot,rail,model,mount)
