"""Observation and action decompositions for supported MuJoCo tasks."""

# ==============================================================
# HalfCheetah-v2  obs_dim=17  action_dim=6

#
# OBSERVATION_INDEXES:
#   torso_no_vel : z_pos=0, y_theta=1, y_omega=10
#   torso_vel    : x_vel=8, y_vel=9
#   bthigh       : theta=2, omega=11
#   bshin        : theta=3, omega=12
#   bfoot        : theta=4, omega=13
#   fthigh       : theta=5, omega=14
#   fshin        : theta=6, omega=15
#   ffoot        : theta=7, omega=16
#

# agent 0 (bthigh,bshin,bfoot): [2,11,3,12,4,13] + [0,1,10]
# agent 1 (fthigh,fshin,ffoot): [5,14,6,15,7,16] + [0,1,10]
# ==============================================================

HALFCHEETAH_2x3 = {
    'n_agents': 2,
    'obs_dim': 17,
    'action_dim': 6,
    'scheme': '2x3',
    'agent_obsk': '0tnv',
    'agents': [
        {
            'name': 'agent_0_back',
            'parts': ['bthigh', 'bshin', 'bfoot'],
            'indices': [0, 1, 2],          # action indices
            'obs_indices': [2, 11, 3, 12, 4, 13, 0, 1, 10],  
        },
        {
            'name': 'agent_1_front',
            'parts': ['fthigh', 'fshin', 'ffoot'],
            'indices': [3, 4, 5],          # action indices
            'obs_indices': [5, 14, 6, 15, 7, 16, 0, 1, 10],  
        },
    ]
}

# ==============================================================
# HalfCheetah-v2  obs_dim=17  action_dim=6

#
# agent 0 (bthigh,bshin): [2,11,3,12] + [0,1,10]
# agent 1 (bfoot,fthigh): [4,13,5,14] + [0,1,10]
# agent 2 (fshin,ffoot):  [6,15,7,16] + [0,1,10]
# ==============================================================

HALFCHEETAH_3x2 = {
    'n_agents': 3,
    'obs_dim': 17,
    'action_dim': 6,
    'scheme': '3x2',
    'agent_obsk': '0tnv',
    'agents': [
        {
            'name': 'agent_0',
            'parts': ['bthigh', 'bshin'],
            'indices': [0, 1],
            'obs_indices': [2, 11, 3, 12, 0, 1, 10],
        },
        {
            'name': 'agent_1',
            'parts': ['bfoot', 'fthigh'],
            'indices': [2, 3],
            'obs_indices': [4, 13, 5, 14, 0, 1, 10],
        },
        {
            'name': 'agent_2',
            'parts': ['fshin', 'ffoot'],
            'indices': [4, 5],
            'obs_indices': [6, 15, 7, 16, 0, 1, 10],
        },
    ]
}

# ==============================================================
# Hopper-v2  obs_dim=11  action_dim=3

#
# OBSERVATION_INDEXES:
#   torso_no_vel : z_pos=0, y_theta=1, y_omega=7
#   torso_vel    : x_vel=5, z_vel=6
#   thigh_joint  : theta=2, omega=8
#   leg_joint    : theta=3, omega=9
#   foot_joint   : theta=4, omega=10
#

# agent 0 (thigh): [2,8] + [0,1,7]
# agent 1 (leg):   [3,9] + [0,1,7]
# agent 2 (foot):  [4,10] + [0,1,7]
# ==============================================================

HOPPER_3x1 = {
    'n_agents': 3,
    'obs_dim': 11,
    'action_dim': 3,
    'scheme': '3x1',
    'agent_obsk': '0tnv',
    'agents': [
        {
            'name': 'agent_0_thigh',
            'parts': ['thigh_joint'],
            'indices': [0],
            'obs_indices': [2, 8, 0, 1, 7],
        },
        {
            'name': 'agent_1_leg',
            'parts': ['leg_joint'],
            'indices': [1],
            'obs_indices': [3, 9, 0, 1, 7],
        },
        {
            'name': 'agent_2_foot',
            'parts': ['foot_joint'],
            'indices': [2],
            'obs_indices': [4, 10, 0, 1, 7],
        },
    ]
}

# ==============================================================
# Walker2d-v2  obs_dim=17  action_dim=6

#
# OBSERVATION_INDEXES:
#   torso_no_vel    : z_pos=0, y_theta=1, y_omega=10
#   torso_vel       : x_vel=8, z_vel=9
#   thigh_joint     : theta=2, omega=11
#   leg_joint       : theta=3, omega=12
#   foot_joint      : theta=4, omega=13
#   thigh_left_joint: theta=5, omega=14
#   leg_left_joint  : theta=6, omega=15
#   foot_left_joint : theta=7, omega=16
#



# ==============================================================

WALKER2D_2x3 = {
    'n_agents': 2,
    'obs_dim': 17,
    'action_dim': 6,
    'scheme': '2x3',
    'agent_obsk': '0tnv+vel',
    'agents': [
        {
            'name': 'agent_0_right',
            'parts': ['thigh_joint', 'leg_joint', 'foot_joint'],
            'indices': [0, 1, 2],
            'obs_indices': [2, 11, 3, 12, 4, 13, 0, 1, 8, 9, 10],
        },
        {
            'name': 'agent_1_left',
            'parts': ['thigh_left_joint', 'leg_left_joint', 'foot_left_joint'],
            'indices': [3, 4, 5],
            'obs_indices': [5, 14, 6, 15, 7, 16, 0, 1, 8, 9, 10],
        },
    ]
}

WALKER2D_3x2 = {
    'n_agents': 3,
    'obs_dim': 17,
    'action_dim': 6,
    'scheme': '3x2',
    'agent_obsk': '0tnv+vel',
    'agents': [
        {
            'name': 'agent_0_thighs',
            'parts': ['thigh_joint', 'thigh_left_joint'],
            'indices': [0, 3],
            'obs_indices': [2, 11, 5, 14, 0, 1, 8, 9, 10],
        },
        {
            'name': 'agent_1_legs',
            'parts': ['leg_joint', 'leg_left_joint'],
            'indices': [1, 4],
            'obs_indices': [3, 12, 6, 15, 0, 1, 8, 9, 10],
        },
        {
            'name': 'agent_2_feet',
            'parts': ['foot_joint', 'foot_left_joint'],
            'indices': [2, 5],
            'obs_indices': [4, 13, 7, 16, 0, 1, 8, 9, 10],
        },
    ]
}

# ==============================================================

# ==============================================================

_REGISTRY = {
    ('halfcheetah', '2x3'): HALFCHEETAH_2x3,
    ('halfcheetah', '3x2'): HALFCHEETAH_3x2,
    ('hopper',      '3x1'): HOPPER_3x1,
    ('walker2d',    '2x3'): WALKER2D_2x3,
    ('walker2d',    '3x2'): WALKER2D_3x2,
}


def get_obs_decomposition(domain: str, scheme: str) -> dict:
    """Return the decomposition registered for an environment and scheme."""
    key = (domain.lower(), scheme)
    if key not in _REGISTRY:
        raise ValueError(
            f"Unknown decomposition: domain='{domain}', scheme='{scheme}'.\n"
            f"Available configurations: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]


def print_decomposition(domain: str, scheme: str):
    """Print a decomposition in a human-readable form."""
    decomp = get_obs_decomposition(domain, scheme)
    print(f"\n{'='*50}")
    print(f"Environment: {domain}  scheme: {scheme}  agent_obsk: {decomp['agent_obsk']}")
    print(f"obs_dim={decomp['obs_dim']}  action_dim={decomp['action_dim']}  "
          f"n_agents={decomp['n_agents']}")
    print(f"{'='*50}")
    for i, agent in enumerate(decomp['agents']):
        print(f"  Agent {i} ({agent['name']})")
        print(f"    parts      : {agent['parts']}")
        print(f"    action idx : {agent['indices']}  ({len(agent['indices'])}d)")
        print(f"    obs idx    : {agent['obs_indices']}  ({len(agent['obs_indices'])}d)")


if __name__ == '__main__':
    
    for domain, scheme in [('halfcheetah', '2x3'),
                            ('halfcheetah', '3x2'),
                            ('hopper',      '3x1'),
                            ('walker2d',    '2x3')]:
        print_decomposition(domain, scheme)

        decomp = get_obs_decomposition(domain, scheme)

        
        all_act = sorted(sum([a['indices'] for a in decomp['agents']], []))
        assert all_act == list(range(decomp['action_dim'])),\
            f"Action indices do not cover the action space: {all_act}"

        
        for agent in decomp['agents']:
            for idx in agent['obs_indices']:
                assert 0 <= idx < decomp['obs_dim'],\
                    f"obs_index {idx} is out of bounds (obs_dim={decomp['obs_dim']})"

    print("\nAll decomposition configurations are valid.")
