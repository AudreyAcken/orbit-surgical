"""Run with the training Python; no simulator required."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from networks.actor_critic_cnn import ActorCriticCNN, ActorCriticAsymmetric


class ImageLayoutTest(unittest.TestCase):
    def test_both_actors_and_visual_critic_receive_channel_planes(self):
        h, w, c, proprio = 4, 6, 3, 5
        image = torch.arange(h*w*c).reshape(1, h, w, c).float()
        obs = torch.cat((torch.ones(1, proprio), image.flatten(1)), dim=1)
        expected = image.permute(0, 3, 1, 2)
        for cls in (ActorCriticCNN, ActorCriticAsymmetric):
            net = cls(obs.shape[1], obs.shape[1] if cls is ActorCriticCNN else 7, 2,
                      img_height=h, img_width=w, img_channels=c, cnn_channels=[2], cnn_output_dim=4,
                      actor_hidden_dims=[4], critic_hidden_dims=[4])
            seen = []
            hook = net.actor_cnn.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].clone()))
            self.assertEqual(net.act_inference(obs).shape, (1, 2))
            torch.testing.assert_close(seen[0], expected)
            hook.remove()
            if cls is ActorCriticCNN:
                hook = net.critic_cnn.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].clone()))
                net.evaluate(obs)
                torch.testing.assert_close(seen[-1], expected)
                hook.remove()


if __name__ == '__main__':
    unittest.main()
