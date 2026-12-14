# coding=utf-8
# Copyright 2024 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import dataclasses
from typing import cast

from absl.testing import absltest
from absl.testing import parameterized
from connectomics.jax.models import convstack
import jax
import jax.numpy as jnp
import numpy as np


class ConvstackTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(
          testcase_name='same_layernorm',
          padding='same',
          use_layernorm=True,
          enumerate_layers=False,
          input_size=17,
      ),
      dict(
          testcase_name='valid_enumerated',
          padding='valid',
          use_layernorm=True,
          enumerate_layers=True,
          input_size=21,
      ),
      dict(
          testcase_name='same_no_layernorm',
          padding='same',
          use_layernorm=False,
          enumerate_layers=False,
          input_size=13,
      ),
  )
  def test_res_convstack_use_bfloat16_parity_and_dtypes(
      self,
      padding: str,
      use_layernorm: bool,
      enumerate_layers: bool,
      input_size: int,
  ):
    base_cfg = convstack.ConvstackConfig(
        depth=2,
        dim=3,
        enumerate_layers=enumerate_layers,
        features=16,
        kernel_shape=(3, 3, 3),
        num_convs=2,
        out_features=1,
        padding=padding,
        use_layernorm=use_layernorm,
    )
    bf16_cfg = dataclasses.replace(base_cfg, use_bfloat16=True)

    fp32_net = convstack.ResConvStack(base_cfg)
    bf16_net = convstack.ResConvStack(bf16_cfg)

    x = jax.random.normal(
        jax.random.PRNGKey(17),
        (2, input_size, input_size, input_size, 2),
        dtype=jnp.float32,
    )
    fp32_vars = fp32_net.init(jax.random.PRNGKey(42), x)
    bf16_vars = bf16_net.init(jax.random.PRNGKey(42), x)

    # Parameter tree structure and dtypes stay float32 for training/checkpoint
    # compatibility.
    self.assertEqual(
        jax.tree.structure(fp32_vars['params']),
        jax.tree.structure(bf16_vars['params']),
    )
    for leaf in jax.tree.leaves(bf16_vars['params']):
      self.assertEqual(leaf.dtype, jnp.float32)

    y_fp32 = cast(jnp.ndarray, fp32_net.apply(fp32_vars, x))
    y_bf16 = cast(jnp.ndarray, bf16_net.apply(fp32_vars, x))
    self.assertEqual(y_fp32.dtype, jnp.float32)
    self.assertEqual(y_bf16.dtype, jnp.float32)
    self.assertEqual(y_fp32.shape, y_bf16.shape)

    y_fp32_np = np.asarray(y_fp32)
    y_bf16_np = np.asarray(y_bf16)
    self.assertLess(float(np.max(np.abs(y_bf16_np - y_fp32_np))), 0.15)
    corr = float(np.corrcoef(y_bf16_np.ravel(), y_fp32_np.ravel())[0, 1])
    self.assertGreater(corr, 0.999)

    # Pre-casting hidden conv kernels to bfloat16 matches float32 params
    # bit-for-bit when use_bfloat16=True.
    precast_params = {
        layer: {
            k: (
                v.astype(jnp.bfloat16)
                if k == 'kernel' and not layer.endswith('output')
                else v
            )
            for k, v in sub.items()
        }
        for layer, sub in fp32_vars['params'].items()
    }
    y_precast = cast(
        jnp.ndarray, bf16_net.apply({'params': precast_params}, x)
    )
    self.assertEqual(y_precast.dtype, jnp.float32)
    np.testing.assert_array_equal(np.asarray(y_precast), y_bf16_np)


if __name__ == '__main__':
  absltest.main()
