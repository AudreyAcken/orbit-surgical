"""CNN-based actor-critic networks for image-based RL policies."""

from __future__ import annotations

import copy
import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation


def _cnn_encoder(in_channels: int, channels: list, h: int, w: int):
    """Conv stack + flatten. Returns (module, flat_output_dim)."""
    layers, c = [], in_channels
    for out_c in channels:
        layers += [nn.Conv2d(c, out_c, kernel_size=3, stride=2, padding=1), nn.ELU()]
        h = (h - 1) // 2 + 1
        w = (w - 1) // 2 + 1
        c = out_c
    layers.append(nn.Flatten())
    return nn.Sequential(*layers), c * h * w


def _mlp(in_dim: int, hidden: list, out_dim: int, act: nn.Module) -> nn.Sequential:
    dims = [in_dim] + list(hidden)
    layers = []
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i + 1]), copy.deepcopy(act)]
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class _Base(nn.Module):
    """Interface matching rsl_rl's ActorCritic."""
    is_recurrent = False

    def reset(self, dones=None): pass
    def forward(self): raise NotImplementedError

    @property
    def action_mean(self): return self.distribution.mean
    @property
    def action_std(self): return self.distribution.stddev
    @property
    def entropy(self): return self.distribution.entropy().sum(dim=-1)

    def act(self, obs, **kwargs):
        mean = self._actor_fwd(obs)
        self.distribution = Normal(mean, self.std.expand_as(mean))
        return self.distribution.sample()

    def act_inference(self, obs):
        return self._actor_fwd(obs)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def evaluate(self, critic_obs, **kwargs):
        return self._critic_fwd(critic_obs)


class ActorCriticCNN(_Base):
    """
    Actor and critic both use CNN + MLP.
    Observation layout (concatenated): [proprio_dims... | rgb_flat]
    The image is always the last img_height*img_width*img_channels elements.
    """

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        img_height: int = 128,
        img_width: int = 128,
        img_channels: int = 3,
        cnn_channels: list = [32, 64, 128, 256],
        cnn_output_dim: int = 256,
        actor_hidden_dims: list = [256, 128, 64],
        critic_hidden_dims: list = [256, 128, 64],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        **kwargs,
    ):
        if kwargs:
            print(f"ActorCriticCNN: ignoring extra kwargs: {list(kwargs)}")
        super().__init__()

        act = resolve_nn_activation(activation)
        img_flat = img_height * img_width * img_channels
        self._img_shape = (img_channels, img_height, img_width)
        self._n_proprio_a = num_actor_obs - img_flat
        self._n_proprio_c = num_critic_obs - img_flat

        # Actor: CNN encoder + projection + MLP
        cnn_a, flat_a = _cnn_encoder(img_channels, cnn_channels, img_height, img_width)
        self.actor_cnn = nn.Sequential(cnn_a, nn.Linear(flat_a, cnn_output_dim), copy.deepcopy(act))
        self.actor_mlp = _mlp(cnn_output_dim + self._n_proprio_a, actor_hidden_dims, num_actions, act)

        # Critic: independent CNN encoder + projection + MLP
        cnn_c, flat_c = _cnn_encoder(img_channels, cnn_channels, img_height, img_width)
        self.critic_cnn = nn.Sequential(cnn_c, nn.Linear(flat_c, cnn_output_dim), copy.deepcopy(act))
        self.critic_mlp = _mlp(cnn_output_dim + self._n_proprio_c, critic_hidden_dims, 1, act)

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        Normal.set_default_validate_args(False)

        print(
            f"ActorCriticCNN | img: {img_channels}x{img_height}x{img_width} "
            f"-> cnn_out: {cnn_output_dim} | proprio: {self._n_proprio_a} | actions: {num_actions}"
        )

    def _encode(self, obs: torch.Tensor, cnn: nn.Module, n_proprio: int) -> torch.Tensor:
        proprio = obs[:, :n_proprio]
        img = obs[:, n_proprio:].reshape(-1, *self._img_shape)
        return torch.cat([cnn(img), proprio], dim=-1)

    def _actor_fwd(self, obs):
        return self.actor_mlp(self._encode(obs, self.actor_cnn, self._n_proprio_a))

    def _critic_fwd(self, obs):
        return self.critic_mlp(self._encode(obs, self.critic_cnn, self._n_proprio_c))


class ActorCriticAsymmetric(_Base):
    """
    CNN actor (RGB + proprio) + MLP critic (privileged state, no image).
    Used for teacher/student distillation with asymmetric observations.
    Actor obs layout: [proprio_dims... | rgb_flat]
    Critic receives separate privileged observations (e.g. object position).
    """

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        img_height: int = 128,
        img_width: int = 128,
        img_channels: int = 3,
        cnn_channels: list = [32, 64, 128, 256],
        cnn_output_dim: int = 256,
        actor_hidden_dims: list = [256, 128, 64],
        critic_hidden_dims: list = [256, 128, 64],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        **kwargs,
    ):
        if kwargs:
            print(f"ActorCriticAsymmetric: ignoring extra kwargs: {list(kwargs)}")
        super().__init__()

        act = resolve_nn_activation(activation)
        img_flat = img_height * img_width * img_channels
        self._img_shape = (img_channels, img_height, img_width)
        self._n_proprio = num_actor_obs - img_flat

        # Actor: CNN encoder + MLP
        cnn, flat = _cnn_encoder(img_channels, cnn_channels, img_height, img_width)
        self.actor_cnn = nn.Sequential(cnn, nn.Linear(flat, cnn_output_dim), copy.deepcopy(act))
        self.actor_mlp = _mlp(cnn_output_dim + self._n_proprio, actor_hidden_dims, num_actions, act)

        # Critic: pure MLP on privileged obs (no image)
        self.critic_mlp = _mlp(num_critic_obs, critic_hidden_dims, 1, act)

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        Normal.set_default_validate_args(False)

        print(
            f"ActorCriticAsymmetric | actor: CNN({img_channels}x{img_height}x{img_width}) "
            f"+ MLP, proprio: {self._n_proprio} | critic: MLP({num_critic_obs}D privileged)"
        )

    def _actor_fwd(self, obs):
        proprio = obs[:, :self._n_proprio]
        img = obs[:, self._n_proprio:].reshape(-1, *self._img_shape)
        return self.actor_mlp(torch.cat([self.actor_cnn(img), proprio], dim=-1))

    def _critic_fwd(self, critic_obs):
        return self.critic_mlp(critic_obs)
