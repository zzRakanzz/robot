"""One process-position criterion, evaluated against the original input curve."""
import numpy as np

SOURCE_POSITION_TOLERANCE_M=.0015
POLICY='original_source_same_progress_position/v2'


def process_tracking(curve,progress,tcp_m):
    tcp=np.asarray(tcp_m,float);original=np.asarray(curve.original(float(progress)),float);fitted=np.asarray(curve.eval(float(progress)),float)
    if tcp.shape!=(3,)or not np.isfinite([tcp,original,fitted]).all():
        raise ValueError('Finite three-dimensional source and nozzle points are required')
    error=float(np.linalg.norm(tcp-original));fitted_error=float(np.linalg.norm(tcp-fitted))
    return dict(original_error_m=error,fitted_error_m=fitted_error,
        original_target_m=original.tolist(),fitted_target_m=fitted.tolist(),
        position_admitted=error<=SOURCE_POSITION_TOLERANCE_M,
        source_position_tolerance_m=SOURCE_POSITION_TOLERANCE_M,policy=POLICY,
        fitted_error_is_diagnostic_only=True)
