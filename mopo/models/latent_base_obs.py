"""Probabilistic ensemble observation decoder for latent world models."""

from mopo.models.latent_base_dynamics import EnsembleTransitionBNN


class EnsembleObservationBNN(EnsembleTransitionBNN):
    """Maps normalized latent states to an observation distribution.

    It intentionally uses the same ensemble linear stack, SiLU activations,
    bounded log-variance heads, and prediction API as the base dynamics model.
    """

    def __init__(
            self,
            z_dim,
            obs_dim,
            hidden_dim=300,
            num_networks=7,
            num_layers=4,
            min_logvar=-10.0,
            max_logvar=0.5,
    ):
        super().__init__(
            input_dim=z_dim,
            output_dim=obs_dim,
            hidden_dim=hidden_dim,
            num_networks=num_networks,
            num_layers=num_layers,
            min_logvar=min_logvar,
            max_logvar=max_logvar,
        )
        self.z_dim = int(z_dim)
        self.obs_dim = int(obs_dim)


def build_observation_bnn_from_config(config):
    return EnsembleObservationBNN(
        z_dim=int(config["z_dim"]),
        obs_dim=int(config["obs_dim"]),
        hidden_dim=int(config.get("hidden_dim", 300)),
        num_networks=int(config.get("num_networks", 7)),
        num_layers=int(config.get("num_layers", 4)),
        min_logvar=float(config.get("min_logvar", -10.0)),
        max_logvar=float(config.get("max_logvar", 0.5)),
    )
