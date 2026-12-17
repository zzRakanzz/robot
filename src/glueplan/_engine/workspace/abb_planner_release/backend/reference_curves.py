"""Source-order-preserving cubic B-spline references for individual ON/OFF tasks.

Corner transitions are cubic Bezier spans, joined to degree-elevated straight
spans with equal first derivatives in the original arc-length parameter. The
concatenation is stored as a cubic B-spline. Sharp reversals are retained as
explicit one-sided hard corners instead of creating a zero-speed rounded cusp.

The deviation certificate uses the convex hull of Bezier *difference* control
points against the original, same-progress polyline. It bounds every point of
each span, not only a sampled set. It is a reference-fitting certificate, not a
robot geometry or complete-route acceptance result.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.optimize import brentq


SCHEMA='ordered_cubic_reference/v1'
_GAUSS_X,_GAUSS_W=leggauss(24)
_HARD_REVERSAL_DOT=-0.995


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode('utf-8')).hexdigest()


def _points(value):
    points=np.asarray(value,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or len(points)<1 or not np.isfinite(points).all():
        raise ValueError('A single finite ordered XYZ polyline is required')
    return points


def _source_parameter(points):
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
    cumulative=np.r_[0.,np.cumsum(lengths)]
    # Use the same summation order for the total and all progress knots.
    total=float(cumulative[-1])
    parameter=(cumulative/total if total>0 else
               np.linspace(0.,1.,len(points)))
    if len(parameter)>1:parameter[0]=0.;parameter[-1]=1.
    return parameter,total


def _line_controls(first,last):
    return np.stack((first,first+(last-first)/3.,first+2.*(last-first)/3.,last))


def _split_bezier(control,t):
    levels=[np.asarray(control,dtype=float)]
    while len(levels[-1])>1:
        levels.append((1.-t)*levels[-1][:-1]+t*levels[-1][1:])
    return np.array([level[0] for level in levels]),np.array([level[-1] for level in levels[::-1]])


def _restrict_bezier(control,start,stop):
    if not 0.<=start<stop<=1.:
        raise ValueError('A forward nonzero Bezier interval is required')
    left=np.asarray(control,dtype=float)
    if stop<1.:
        left,_=_split_bezier(left,stop)
    if start>0.:
        _,left=_split_bezier(left,start/stop)
    return left


def _bezier(control,t,derivative=0):
    control=np.asarray(control,dtype=float)
    t=np.asarray(t,dtype=float)
    degree=len(control)-1
    if derivative:
        for order in range(derivative):
            control=(degree-order)*np.diff(control,axis=0)
        degree-=derivative
    if degree<0:
        return np.zeros(t.shape+(3,))
    # de Casteljau supports scalar or arbitrary-shaped t, including endpoints.
    values=np.broadcast_to(control,t.shape+control.shape).copy()
    weight=t[...,None,None]
    for _ in range(degree):
        values=(1.-weight)*values[...,:-1,:]+weight*values[...,1:,:]
    return values[...,0,:]


def _arc_length(control,stop=1.):
    if stop<=0.:return 0.
    t=(_GAUSS_X+1.)*(stop/2.)
    speed=np.linalg.norm(_bezier(control,t,1),axis=-1)
    return float(stop/2.*np.dot(_GAUSS_W,speed))


class ReferenceCurve:
    """One source task and one immutable new reference, in metres.

    ``u`` is the original polyline's normalised arc parameter. ``eval`` preserves
    that order; ``sample_arclength`` returns almost uniformly spaced positions
    on the rounded curve and includes the corresponding original parameters.
    Tangents and curvature at a retained hard corner use the right-sided span
    (left-sided at u=1). Such locations are explicitly listed in metadata.
    """
    def __init__(self,record):
        record=deepcopy(record)
        if record.get('schema')!=SCHEMA:
            raise ValueError('Unknown reference schema')
        if (not isinstance(record.get('task_id'),str) or not record['task_id']
                or record.get('source_task_id')!=record['task_id']
                or not isinstance(record.get('source_sha256'),str) or not record['source_sha256']):
            raise ValueError('One explicitly bound source task is required')
        expected=record.pop('reference_revision',None)
        if expected!=fingerprint(record):
            raise ValueError('Curve or source changed without a new reference revision')
        record['reference_revision']=expected
        self._record=record
        self.task_id=record['task_id']
        self.source_sha256=record['source_sha256']
        self.reference_revision=expected
        self.source_points_m=_points(record['source_points_m']).copy()
        self.source_progress=np.asarray(record['source_progress'],float)
        reference_parameter,total=_source_parameter(self.source_points_m)
        if (self.source_progress.shape!=reference_parameter.shape
                or not np.isfinite(self.source_progress).all()
                or not np.allclose(self.source_progress,reference_parameter,atol=1e-12,rtol=0.)):
            raise ValueError('Source parameter must preserve original arc-length order')
        indices=np.asarray(record['cleaned_source_indices'],dtype=int)
        if (len(indices)<1 or indices[0]!=0 or np.any(np.diff(indices)<=0)
                or np.any(indices>=len(self.source_points_m))):
            raise ValueError('Invalid ordered source-point retention map')
        self._source_clean=self.source_points_m[indices]
        self._source_u=self.source_progress[indices]
        self._degree=record['degree']
        self._control=np.asarray(record['control_points_m'],float)
        self._knots=np.asarray(record['knots'],float)
        if self._degree not in (0,3) or not np.isfinite(self._control).all():
            raise ValueError('Only constant or cubic references are supported')
        self._spline=BSpline(self._knots,self._control,self._degree,extrapolate=False)
        self._spans=[]
        for span in record['bezier_spans']:
            first,last=float(span['u0']),float(span['u1'])
            control=np.asarray(span['control_points_m'],float)
            if (not 0.<=first<last<=1. or control.shape!=(4,3)
                    or not np.isfinite(control).all()
                    or self._spans and first!=self._spans[-1][1]):
                raise ValueError('Discontinuous or malformed Bezier span sequence')
            if self._spans and not np.array_equal(control[0],self._spans[-1][2][-1]):
                raise ValueError('Reference position jumps at a span boundary')
            self._spans.append((first,last,control))
        if self._degree==3:
            if not self._spans or self._spans[0][0]!=0. or self._spans[-1][1]!=1.:
                raise ValueError('A complete source interval is required')
            rebuilt=np.concatenate([self._spans[0][2],*[v[2][1:] for v in self._spans[1:]]])
            knots=np.r_[[0.]*4,np.repeat([s[1] for s in self._spans[:-1]],3),[1.]*4]
            if not np.array_equal(rebuilt,self._control) or not np.array_equal(knots,self._knots):
                raise ValueError('B-spline and piecewise representation disagree')
        elif self._spans or self._control.shape!=(1,3) or total!=0.:
            raise ValueError('A constant reference must contain one zero-length source')
        if (not np.array_equal(self.eval(0.),self.source_points_m[0])
                or not np.array_equal(self.eval(1.),self.source_points_m[-1])):
            raise ValueError('Source ON/OFF endpoints were changed')
        self._endpoints=[v[1] for v in self._spans]
        self._lengths=np.array([_arc_length(v[2]) for v in self._spans])
        self._cumulative=np.r_[0.,np.cumsum(self._lengths)]
        self.length_m=float(self._cumulative[-1])
        self.source_length_m=total
        certificate=self.deviation_certificate()
        if certificate['maximum_upper_bound_m']>record['policy']['maximum_fit_error_m']+1e-12:
            raise ValueError('Continuous source-deviation bound exceeds the allowed limit')
        if abs(certificate['maximum_upper_bound_m']-record['metadata']['fit_maximum_upper_bound_m'])>1e-11:
            raise ValueError('Stored reference certificate does not match the curve')

    @classmethod
    def from_polyline(cls,task_id,points_m,*,source_sha256,source_task_id=None,
                      source_progress=None,preferred_fit_error_m=.0005,
                      maximum_fit_error_m=.001):
        points=_points(points_m)
        if source_task_id is not None and source_task_id!=task_id:
            raise ValueError('Cannot combine or relabel different source tasks')
        if (not isfinite(preferred_fit_error_m) or not isfinite(maximum_fit_error_m)
                or not 0<=preferred_fit_error_m<=maximum_fit_error_m or maximum_fit_error_m<=0):
            raise ValueError('Consistent nonnegative source fitting tolerances required')
        progress,total=_source_parameter(points)
        if source_progress is not None and not np.allclose(
                np.asarray(source_progress,float),progress,atol=1e-12,rtol=0.):
            raise ValueError('Provided source progress is reversed or not original arc length')
        indices=[0]
        for i in range(1,len(points)):
            if not np.array_equal(points[i],points[indices[-1]]):indices.append(i)
        clean=points[indices]
        spans=[];rounded=[];hard=[]
        if total>0.:
            distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(clean,axis=0),axis=1))]
            segment_lengths=np.diff(distances)
            directions=np.diff(clean,axis=0)/segment_lengths[:,None]
            radii=np.zeros(len(clean))
            for i in range(1,len(clean)-1):
                cosine=float(np.clip(directions[i-1]@directions[i],-1.,1.))
                sine_half=float(np.sqrt(max(0.,(1.-cosine)/2.)))
                if cosine<=_HARD_REVERSAL_DOT or preferred_fit_error_m==0.:
                    hard.append(dict(source_index=indices[i],u=float(distances[i]/total),
                        reason='near_reversal' if cosine<=_HARD_REVERSAL_DOT else 'zero_fit_budget'))
                    continue
                if sine_half<=1e-9:continue
                radius=min(.2*segment_lengths[i-1],.2*segment_lengths[i],
                           2.*preferred_fit_error_m/sine_half)*.999999
                if radius<=np.finfo(float).eps*max(1.,total):
                    hard.append(dict(source_index=indices[i],u=float(distances[i]/total),reason='tiny_transition'))
                else:
                    radii[i]=radius;rounded.append(indices[i])

            cursor_s=0.;cursor=clean[0].copy()
            def append(first,last,control):
                if last<=first:return
                control=np.array(control,float)
                if spans:control[0]=np.array(spans[-1]['control_points_m'][-1])
                spans.append(dict(u0=float(first/total),u1=float(last/total),control_points_m=control.tolist()))
            for i in range(1,len(clean)-1):
                radius=radii[i]
                if radius:
                    begin=clean[i]-radius*directions[i-1]
                    finish=clean[i]+radius*directions[i]
                    low,high=distances[i]-radius,distances[i]+radius
                    append(cursor_s,low,_line_controls(cursor,begin))
                    append(low,high,np.array([begin,begin+2.*radius/3.*directions[i-1],
                                              finish-2.*radius/3.*directions[i],finish]))
                    cursor_s,cursor=high,finish
                else:
                    append(cursor_s,distances[i],_line_controls(cursor,clean[i]))
                    cursor_s,cursor=distances[i],clean[i].copy()
            append(cursor_s,total,_line_controls(cursor,clean[-1]))
            spans[0]['u0']=0.;spans[-1]['u1']=1.
            spans[0]['control_points_m'][0]=points[0].tolist()
            spans[-1]['control_points_m'][-1]=points[-1].tolist()
            controls=np.concatenate([np.asarray(spans[0]['control_points_m']),
                                    *[np.asarray(s['control_points_m'])[1:] for s in spans[1:]]])
            knots=np.r_[[0.]*4,np.repeat([s['u1'] for s in spans[:-1]],3),[1.]*4]
            degree=3
        else:
            controls=points[:1].copy();knots=np.array([0.,1.]);degree=0
        record=dict(schema=SCHEMA,task_id=task_id,source_task_id=task_id,
            source_sha256=source_sha256,source_polyline_sha256=fingerprint(points.tolist()),
            source_points_m=points.tolist(),source_progress=progress.tolist(),
            cleaned_source_indices=indices,degree=degree,knots=knots.tolist(),
            control_points_m=controls.tolist(),bezier_spans=spans,
            policy=dict(preferred_fit_error_m=float(preferred_fit_error_m),
                        maximum_fit_error_m=float(maximum_fit_error_m)),
            metadata=dict(method='local_arc_parameter_cubic_rounding',
                source_order_preserved=True,source_on_off_endpoints_preserved=True,
                coordinates_projected_to_body=False,robot_geometry_verified=False,
                evidence_level='continuous_Bezier_difference_control_hull_bound',
                continuity='piecewise_cubic_C1_except_explicit_hard_corners',
                rounded_source_indices=rounded,hard_corners=hard,
                curvature_convention='right_sided_at_hard_corner_left_sided_at_final_endpoint',
                duplicate_source_points_removed_for_geometry=len(points)-len(clean),
                fit_maximum_upper_bound_m=0.))
        # Construct an internal view to compute the certificate before signing.
        temporary=object.__new__(cls)
        temporary._spans=[(s['u0'],s['u1'],np.array(s['control_points_m'])) for s in spans]
        temporary._source_clean=clean;temporary._source_u=progress[indices]
        temporary.source_points_m=points
        bound=temporary.deviation_certificate()['maximum_upper_bound_m']
        record['metadata']['fit_maximum_upper_bound_m']=bound
        record['reference_revision']=fingerprint(record)
        return cls(record)

    @classmethod
    def from_dict(cls,value):
        return cls(value)

    def to_dict(self):
        result=deepcopy(self._record)
        # Length is a derived diagnostic; it is kept outside the signed record
        # so deserialising and serialising remains exactly idempotent.
        return result

    def assert_binding(self,task_id,source_sha256):
        if task_id!=self.task_id or source_sha256!=self.source_sha256:
            raise ValueError('Reference is bound to another task or source revision')

    def _parameter(self,u):
        values=np.asarray(u,float)
        if not np.isfinite(values).all() or np.any((values<0.)|(values>1.)):
            raise ValueError('Reference progress must lie in [0,1]')
        return values

    def eval(self,u):
        values=self._parameter(u)
        if self._degree==0:
            return np.broadcast_to(self._control[0],values.shape+(3,)).copy()
        result=np.asarray(self._spline(values))
        # Guarantee exact source endpoints rather than a numerically rounded
        # interpolation result; the knots are clamped as well.
        result=np.where((values==0.)[...,None],self.source_points_m[0],result)
        result=np.where((values==1.)[...,None],self.source_points_m[-1],result)
        return result

    def _derivative(self,u,order):
        values=self._parameter(u)
        if not self._spans:return np.zeros(values.shape+(3,))
        flat=values.reshape(-1);out=np.empty((len(flat),3))
        ends=np.array([s[1] for s in self._spans])
        span_ids=np.minimum(np.searchsorted(ends,flat,side='right'),len(self._spans)-1)
        for i in np.unique(span_ids):
            low,high,control=self._spans[int(i)];mask=span_ids==i
            local=np.clip((flat[mask]-low)/(high-low),0.,1.)
            out[mask]=_bezier(control,local,order)/(high-low)**order
        return out.reshape(values.shape+(3,))

    def tangent(self,u):
        first=self._derivative(u,1)
        speed=np.linalg.norm(first,axis=-1,keepdims=True)
        return np.divide(first,speed,out=np.zeros_like(first),where=speed>0.)

    def curvature(self,u):
        first,second=self._derivative(u,1),self._derivative(u,2)
        speed=np.linalg.norm(first,axis=-1)
        numerator=np.linalg.norm(np.cross(first,second),axis=-1)
        return np.divide(numerator,speed**3,out=np.zeros_like(speed),where=speed>1e-15)

    def eval_interval(self,alpha,u0,u1):
        if not 0.<=u0<=u1<=1.:
            raise ValueError('Along-process source progress cannot be reversed')
        fraction=self._parameter(alpha)
        return self.eval(u0+fraction*(u1-u0))

    def original(self,u):
        values=self._parameter(u)
        if len(self._source_clean)==1:
            return np.broadcast_to(self._source_clean[0],values.shape+(3,)).copy()
        return np.stack([np.interp(values,self._source_u,self._source_clean[:,i]) for i in range(3)],axis=-1)

    def deviation_certificate(self):
        intervals=[]
        magnitude=max(1.,float(np.max(np.abs(self.source_points_m))))
        guard=64.*np.finfo(float).eps*magnitude
        for index,(low,high,control) in enumerate(self._spans):
            interior=self._source_u[(self._source_u>low)&(self._source_u<high)]
            breaks=np.unique(np.r_[low,interior,high])
            for first,last in zip(breaks,breaks[1:]):
                if last<=first:continue
                restricted=_restrict_bezier(control,float((first-low)/(high-low)),
                                            float((last-low)/(high-low)))
                if len(self._source_clean)==1:
                    original=np.repeat(self._source_clean,4,axis=0)
                else:
                    p0=np.array([np.interp(first,self._source_u,self._source_clean[:,j]) for j in range(3)])
                    p1=np.array([np.interp(last,self._source_u,self._source_clean[:,j]) for j in range(3)])
                    original=_line_controls(p0,p1)
                bound=float(np.max(np.linalg.norm(restricted-original,axis=1)))+guard
                intervals.append(dict(span=index,u0=float(first),u1=float(last),upper_bound_m=bound))
        return dict(evidence_level='continuous_Bezier_difference_control_hull_bound',
            definition='sup_u ||C(u)-P_original(u)||, identical ordered source arc parameter',
            maximum_upper_bound_m=max((row['upper_bound_m'] for row in intervals),default=0.),
            numerical_guard_m=guard,intervals=intervals)

    def sample_arclength(self,n=64):
        if not isinstance(n,int) or isinstance(n,bool) or n<2:
            raise ValueError('At least two arc-length samples are required')
        distances=np.linspace(0.,self.length_m,n)
        progress=np.empty(n)
        if self.length_m==0.:
            progress[:]=np.linspace(0.,1.,n)
        else:
            for j,distance in enumerate(distances):
                i=min(bisect_right(self._cumulative,distance)-1,len(self._spans)-1)
                low,high,control=self._spans[i]
                target=min(self._lengths[i],max(0.,distance-self._cumulative[i]))
                if target==0.:fraction=0.
                elif target==self._lengths[i]:fraction=1.
                else:fraction=brentq(lambda t:_arc_length(control,t)-target,0.,1.,xtol=1e-12)
                progress[j]=low+fraction*(high-low)
        progress[0]=0.;progress[-1]=1.
        return dict(points_m=self.eval(progress),u=progress,tangent=self.tangent(progress),
            curvature_m_inv=self.curvature(progress),arc_length_m=distances,
            arc_progress=np.linspace(0.,1.,n),length_m=self.length_m)
