"""Fixed whole-station rail intervals for separate planning experiments."""
ROBOTS = ('R11', 'R12', 'R21', 'R22')
RAIL_BOUNDS = {
    'field_3200': {r: ([-3.55, -.35] if r.endswith('1') else [1.35, 4.55]) for r in ROBOTS},
    'extended': {r: [-5., 5.] for r in ROBOTS},
    'layout_3200': {
        'R11': [-2.90, .30], 'R12': [1.25, 4.45],
        'R21': [-3.55, -.35], 'R22': [1.25, 4.45],
    },
}
PROFILE_LABELS = {
    'field_3200': '原名义区间 3.2 m',
    'extended': '扩展导轨对照',
    'layout_3200': '区间位置优化 3.2 m 仿真',
}
