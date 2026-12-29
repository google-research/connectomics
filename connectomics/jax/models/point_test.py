# coding=utf-8
# Copyright 2025 The Google Research Authors.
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
import typing

from absl.testing import absltest
from absl.testing import parameterized
from connectomics.jax import spatial
from connectomics.jax.models import point
import flax.linen as nn
import jax
from jax import random
import jax.numpy as jnp
import numpy as np


def _apply_arr(model: nn.Module, *args, **kwargs) -> jax.Array:
  return typing.cast(jax.Array, model.apply(*args, **kwargs))


def _apply_pair(
    model: nn.Module, *args, **kwargs
) -> tuple[jax.Array, jax.Array]:
  return typing.cast(tuple[jax.Array, jax.Array], model.apply(*args, **kwargs))


class PointTest(parameterized.TestCase):

  def get_encoder_config(self):
    sa_mlp_config = point.GroupMLPConfig(
        num_layers=3, features=32, pool_type='max', normalizer='layer'
    )

    la_mlp_config = point.GroupMLPConfig(
        num_layers=1, features=32, pool_type='max', normalizer='layer'
    )

    sa_config = point.LocalAggregationConfig(
        mlp_config=sa_mlp_config, skip_conn=True, anchor_concat=True, k=16
    )

    stage_config = point.PointNeXtStageConfig(
        sa_config=sa_config,
        downsample=1,
        blocks=[
            point.InvResMLPConfig(
                normalizer='layer',
                features=[128, 32],
                la_config=point.LocalAggregationConfig(
                    mlp_config=la_mlp_config, k=16
                ),
            )
        ],
    )

    enc_config = point.PointNeXtEncoderConfig(
        stages=[stage_config, stage_config], embed_dim=64, normalizer='layer'
    )
    return enc_config

  def get_key_feat_coord(self):
    key = random.PRNGKey(0)
    feat = np.zeros([16, 128, 5])
    coord = np.zeros([16, 128, 3])
    return key, feat, coord

  def test_pointnext_classifier(self):

    enc_config = self.get_encoder_config()
    key, feat, coord = self.get_key_feat_coord()

    cfg = point.PointNeXtClassifierConfig(
        enc_config,
        'max',
        'layer',
        [32, 64],
        3,
        pca_align=False,
        num_vector_feats=0,
    )
    model = point.PointNeXtClassifier(cfg)

    params = model.init(key, feat, coord)
    res = _apply_arr(model, params, feat, coord)
    self.assertEqual(res.shape, (16, 3))

  def test_pointnext_encoder(self):
    enc_config = self.get_encoder_config()
    key, feat, coord = self.get_key_feat_coord()

    cond = np.zeros([16, 32])
    encoder_model = point.PointNeXtEncoder(enc_config)
    params_cond = encoder_model.init(key, feat, coord, cond=cond)
    res_cond = _apply_arr(encoder_model, params_cond, feat, coord, cond=cond)
    self.assertEqual(res_cond.shape, (16, 128, 32))

  def test_group_mlp(self):
    mlp_config = point.GroupMLPConfig(
        num_layers=3, features=32, pool_type='max', normalizer='layer'
    )

    model = point.GroupMLP(mlp_config)
    key = random.PRNGKey(0)
    feat = np.random.default_rng(42).random([16, 8, 128, 5])

    params = model.init(key, feat)
    res = _apply_arr(model, params, feat)

    # Pooling over neighbors (k=128) should produce [b, n, features].
    self.assertEqual(res.shape, (16, 8, 32))
    # ReLU output should be non-negative.
    self.assertGreaterEqual(np.min(res), 0.0)
    # With random input, the output should be non-trivial.
    self.assertGreater(np.mean(res), 0.0)
    self.assertGreater(np.max(res), np.mean(res))
    # Deterministic: same params and input should give the same output.
    res2 = _apply_arr(model, params, feat)
    np.testing.assert_array_equal(res, res2)

  def test_lp_pooling(self):
    x = jnp.array([[[3.0, 4.0], [0.0, 0.0]], [[0.0, 0.0], [3.0, 4.0]]])
    res = point._apply_pool(x, 'l2')
    expected = np.array([[3.0, 4.0], [3.0, 4.0]]) / np.sqrt(2)
    np.testing.assert_allclose(res, expected)

    x2 = jnp.array([[[1.0], [1.0]]])
    res_l2 = point._apply_pool(x2, 'l2')  # sqrt((1^2 + 1^2)/2) = 1
    np.testing.assert_allclose(res_l2, [[1.0]])

  def test_apply_pool_with_mask_max(self):
    x = jnp.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    mask = jnp.array([[True, True, False]])
    res = point._apply_pool(x, 'max', mask=mask)
    np.testing.assert_allclose(res, [[3.0, 4.0]])

  def test_apply_pool_with_mask_mean(self):
    x = jnp.array([[[2.0, 4.0], [6.0, 8.0], [100.0, 200.0]]])
    mask = jnp.array([[True, True, False]])
    res = point._apply_pool(x, 'mean', mask=mask)
    np.testing.assert_allclose(res, [[4.0, 6.0]])

  def test_local_aggregation_radius(self):
    key = random.PRNGKey(0)
    feat = np.zeros([2, 32, 5])
    coord = np.random.default_rng(42).random([2, 32, 3]).astype(np.float32)

    mlp_config = point.GroupMLPConfig(
        num_layers=1, features=16, pool_type='max', normalizer='layer'
    )
    la_config = point.LocalAggregationConfig(
        mlp_config=mlp_config, radius=0.5, max_k=8
    )
    model = point.LocalAggregation(la_config)
    params = model.init(key, feat, coord, feat, coord)
    res = _apply_arr(model, params, feat, coord, feat, coord)
    self.assertEqual(res.shape, (2, 32, 16))

  def test_local_aggregation_knn_duplicate_points(self):
    # 4 distinct points, each repeated 8 times: the k=4 nearest neighbors of
    # every anchor are its own copies, so all neighbor offsets are zero.
    key = random.PRNGKey(0)
    unique = np.random.default_rng(42).random([2, 4, 3]).astype(np.float32)
    coord = np.repeat(unique, 8, axis=1)
    feat = np.random.default_rng(43).random([2, 32, 5]).astype(np.float32)

    mlp_config = point.GroupMLPConfig(
        num_layers=1, features=16, pool_type='max', normalizer='layer'
    )
    la_config = point.LocalAggregationConfig(mlp_config=mlp_config, k=4)
    model = point.LocalAggregation(la_config)
    params = model.init(key, feat, coord, feat, coord)
    res = _apply_arr(model, params, feat, coord, feat, coord)
    self.assertEqual(res.shape, (2, 32, 16))
    self.assertTrue(np.all(np.isfinite(res)))  # pyrefly: ignore[no-matching-overload]

  def test_pointnext_classifier_degenerate_coords_finite(self):
    enc_config = self.get_encoder_config()
    key, feat, coord = self.get_key_feat_coord()  # All-zero coordinates.

    cfg = point.PointNeXtClassifierConfig(
        enc_config,
        'max',
        'layer',
        [32, 64],
        3,
        pca_align=False,
        num_vector_feats=0,
    )
    model = point.PointNeXtClassifier(cfg)
    params = model.init(key, feat, coord)
    res = _apply_arr(model, params, feat, coord)
    self.assertTrue(np.all(np.isfinite(res)))  # pyrefly: ignore[no-matching-overload]

  def _make_classifier_config(
      self,
      *,
      pool_type: str = 'l2',
      num_stages: int = 2,
      downsample: int = 2,
      k: int = 8,
      feat_dim: int = 16,
      embed_dim: int = 16,
      include_part_feat: bool = False,
      include_foreign_dist_scalar: bool = False,
      use_random_subsample: bool = False,
      canonical_fps_seed: bool = False,
      pca_align: bool = True,
      num_vector_feats: int = 1,
      post_pca_v4_augment: bool = False,
      interface_pool_radius: float = 0.0,
      aux_contact_head: bool = False,
      prepend_no_sa_stage: bool = False,
  ) -> point.PointNeXtClassifierConfig:
    mlp_cfg = point.GroupMLPConfig(
        num_layers=1, features=feat_dim, pool_type=pool_type, normalizer=''
    )
    block = point.InvResMLPConfig(
        normalizer='',
        features=[feat_dim * 2, feat_dim],
        la_config=point.LocalAggregationConfig(
            mlp_config=mlp_cfg,
            k=k,
            include_part_feat=include_part_feat,
        ),
    )
    stages = []
    if prepend_no_sa_stage:
      stages.append(point.PointNeXtStageConfig(sa_config=None, blocks=[block]))
    stage = point.PointNeXtStageConfig(
        sa_config=point.LocalAggregationConfig(
            mlp_config=mlp_cfg,
            skip_conn=True,
            k=k,
            include_part_feat=include_part_feat,
        ),
        downsample=downsample,
        canonical_fps_seed=canonical_fps_seed,
        blocks=[block],
        use_random_subsample=use_random_subsample,
    )
    stages.extend([stage] * num_stages)
    enc = point.PointNeXtEncoderConfig(
        stages=stages,
        embed_dim=embed_dim,
        normalizer='',
        include_foreign_dist_scalar=include_foreign_dist_scalar,
    )
    return point.PointNeXtClassifierConfig(
        enc_config=enc,
        pool_type=pool_type,
        normalizer='',
        features=[24],
        num_classes=2,
        pca_align=pca_align,
        num_vector_feats=num_vector_feats,
        use_random_subsample=use_random_subsample,
        post_pca_v4_augment=post_pca_v4_augment,
        interface_pool_radius=interface_pool_radius,
        interface_pool_tau=0.03,
        aux_contact_head=aux_contact_head,
    )

  def _assert_grad_tree_finite(self, grads):
    for path, leaf in jax.tree_util.tree_leaves_with_path(grads):
      with self.subTest(param=jax.tree_util.keystr(path)):
        self.assertTrue(np.all(np.isfinite(leaf)))

  @parameterized.named_parameters(
      dict(
          testcase_name='max_binary',
          pool_type='max',
          weights=[[1.0, 1.0, 0.0]],
          expected=[[0.0, 2.0]],
      ),
      dict(
          testcase_name='max_fractional',
          pool_type='max',
          weights=[[0.75, 0.25, 0.0]],
          expected=[[0.0, 1.5]],
      ),
      dict(
          testcase_name='mean_binary',
          pool_type='mean',
          weights=[[1.0, 1.0, 0.0]],
          expected=[[-3.5, -1.0]],
      ),
      dict(
          testcase_name='mean_fractional',
          pool_type='mean',
          weights=[[0.75, 0.25, 0.0]],
          expected=[[-4.25, 0.5]],
      ),
      dict(
          testcase_name='l2_binary',
          pool_type='l2',
          weights=[[1.0, 1.0, 0.0]],
          expected=[[3.8078866, 3.1622777]],
      ),
      dict(
          testcase_name='l2_fractional',
          pool_type='l2',
          weights=[[0.75, 0.25, 0.0]],
          expected=[[4.444097, 2.6457512]],
      ),
  )
  def test_apply_weighted_pool_modes(self, pool_type, weights, expected):
    # Verify weighted pooling behavior across signed inputs; note that `max`
    # computes `max(x * w)`, so zero-weight entries yield `0.0` (designed for
    # non-negative post-ReLU features).
    x_signed = jnp.array(
        [[[-5.0, 2.0], [-2.0, -4.0], [100.0, 100.0]]], dtype=jnp.float32
    )
    got = point._apply_weighted_pool(
        x_signed, jnp.array(weights, dtype=jnp.float32), pool_type
    )
    np.testing.assert_allclose(got, expected, atol=1e-5)

  @parameterized.named_parameters(
      dict(testcase_name='max', pool_type='max', expected=[[0.0, 0.0]]),
      dict(testcase_name='mean', pool_type='mean', expected=[[0.0, 0.0]]),
      dict(testcase_name='l2', pool_type='l2', expected=[[1e-4, 1e-4]]),
      dict(
          testcase_name='attention',
          pool_type='attention',
          expected=[[0.0, 0.0]],
      ),
  )
  def test_apply_weighted_pool_zero_weights(self, pool_type, expected):
    x_signed = jnp.array(
        [[[-5.0, 2.0], [-2.0, -4.0], [100.0, 100.0]]], dtype=jnp.float32
    )
    w_zero = jnp.zeros((1, 3), dtype=jnp.float32)

    class _PoolModule(nn.Module):

      @nn.compact
      def __call__(self, x, w):
        return point._apply_weighted_pool(x, w, pool_type)

    mod = _PoolModule()
    variables = mod.init(random.PRNGKey(0), x_signed, w_zero)
    got = _apply_arr(mod, variables, x_signed, w_zero)
    np.testing.assert_allclose(got, expected, atol=1e-6)

  def test_apply_weighted_pool_attention_excludes_high_logit_point(self):
    x_signed = jnp.array(
        [[[-5.0, 2.0], [-2.0, -4.0], [100.0, 100.0]]], dtype=jnp.float32
    )
    x_perturbed = jnp.array(
        [[[-5.0, 2.0], [-2.0, -4.0], [1e6, -1e6]]], dtype=jnp.float32
    )
    w_binary = jnp.array([[1.0, 1.0, 0.0]], dtype=jnp.float32)
    w_frac = jnp.array([[0.25, 0.75, 0.0]], dtype=jnp.float32)

    class _WeightedAttnModule(nn.Module):

      @nn.compact
      def __call__(self, x, w):
        return point._apply_weighted_pool(x, w, 'attention')

    attn_mod = _WeightedAttnModule()
    # Positive kernel assigns logit +100 to the excluded [100, 100] point.
    attn_vars = {
        'params': {
            'Dense_0': {
                'kernel': jnp.array([[0.5], [0.5]], dtype=jnp.float32),
                'bias': jnp.zeros((1,), dtype=jnp.float32),
            }
        }
    }
    got_binary = _apply_arr(attn_mod, attn_vars, x_signed, w_binary)
    got_perturbed = _apply_arr(attn_mod, attn_vars, x_perturbed, w_binary)
    got_frac = _apply_arr(attn_mod, attn_vars, x_signed, w_frac)

    # Exact invariance to excluded point & output stays in active convex hull.
    np.testing.assert_allclose(got_binary, got_perturbed, atol=1e-6)
    self.assertGreaterEqual(float(got_binary[0, 0]), -5.0 - 1e-5)
    self.assertLessEqual(float(got_binary[0, 0]), -2.0 + 1e-5)
    self.assertGreaterEqual(float(got_binary[0, 1]), -4.0 - 1e-5)
    self.assertLessEqual(float(got_binary[0, 1]), 2.0 + 1e-5)
    # Fractional weights shift attention distribution toward the second point.
    self.assertGreater(float(got_frac[0, 0]), float(got_binary[0, 0]) + 0.5)

  def test_apply_weighted_pool_invalid_pool_type_raises(self):
    x = jnp.ones((1, 3, 2), dtype=jnp.float32)
    w = jnp.ones((1, 3), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'Unsupported weighted pool_type'):
      point._apply_weighted_pool(x, w, 'unknown')

  def test_compute_foreign_dist_exact_clamp_and_chunking(self):
    # Batch 0: 2 partitions with exact distances including coincident (0.0)
    # and > 2.0 separation (3.0). Batch 1: single partition clamped to 2.0.
    coord = jnp.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.3, 0.4, 0.0],
                [3.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
            ],
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
        ],
        dtype=jnp.float32,
    )
    part_id = jnp.array(
        [[0, 1, 0, 1, 1], [7, 7, 7, 7, 7]], dtype=jnp.int32
    )
    got_full = point.compute_foreign_dist(coord, part_id, chunk_size=1024)
    got_chunked = point.compute_foreign_dist(coord, part_id, chunk_size=2)
    expected = np.array(
        [
            [0.0, 0.0, 0.5, np.hypot(2.7, 0.4), np.hypot(5.7, 0.4)],
            [2.0, 2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(got_full, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_chunked, got_full, rtol=0.0, atol=1e-6)

  @parameterized.named_parameters(
      dict(testcase_name='missing_part_id', pass_part=False, pass_anchor=True),
      dict(
          testcase_name='missing_anchor_part_id',
          pass_part=True,
          pass_anchor=False,
      ),
  )
  def test_local_aggregation_include_part_feat_requires_part_ids(
      self, pass_part, pass_anchor
  ):
    key = random.PRNGKey(5)
    feat = jnp.ones((2, 12, 4), dtype=jnp.float32)
    coord = jnp.zeros((2, 12, 3), dtype=jnp.float32)
    valid_part = jnp.zeros((2, 12), dtype=jnp.int32)
    mlp_cfg = point.GroupMLPConfig(
        num_layers=1, features=8, pool_type='l2', normalizer=''
    )

    la = point.LocalAggregation(
        point.LocalAggregationConfig(
            mlp_config=mlp_cfg, k=4, include_part_feat=True
        )
    )
    with self.assertRaisesRegex(ValueError, 'part_id'):
      la.init(
          key,
          feat,
          coord,
          feat,
          coord,
          part_id=valid_part if pass_part else None,
          anchor_part_id=valid_part if pass_anchor else None,
      )

  def test_interface_pool_grads_and_eval_weight_sharing(self):
    key = random.PRNGKey(13)
    rng = np.random.default_rng(19)
    feat = rng.normal(size=[2, 64, 4]).astype(np.float32)
    coord = (rng.random([2, 64, 3]).astype(np.float32) - 0.5) * 0.8
    part_id = np.concatenate(
        [np.zeros([2, 32], dtype=np.int32), np.ones([2, 32], dtype=np.int32)],
        axis=1,
    )

    train_model = point.PointNeXtClassifier(
        self._make_classifier_config(
            use_random_subsample=True,
            interface_pool_radius=0.15,
            aux_contact_head=True,
        )
    )
    eval_model = point.PointNeXtClassifier(
        self._make_classifier_config(
            use_random_subsample=False,
            interface_pool_radius=0.15,
            aux_contact_head=True,
        )
    )

    variables = train_model.init(
        {'params': key, 'subsample': key},
        feat,
        coord,
        part_id=part_id,
        ret_aux=True,
    )

    def _loss_fn(p):
      logits, (aux_logits, _, _) = typing.cast(
          tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
          train_model.apply(
              {'params': p},
              feat,
              coord,
              part_id=part_id,
              ret_aux=True,
              rngs={'subsample': key},
          ),
      )
      return jnp.mean(logits[:, 0]) + jnp.mean(aux_logits)

    loss_val, grads = jax.value_and_grad(_loss_fn)(variables['params'])
    self.assertTrue(np.isfinite(loss_val))
    self._assert_grad_tree_finite(grads)
    self.assertGreater(
        float(jnp.linalg.norm(grads['aux_contact_out']['kernel'])), 0.0
    )
    self.assertGreater(
        float(jnp.linalg.norm(grads['readout_ln']['scale'])), 0.0
    )

    logits_eval = _apply_arr(
        eval_model, variables, feat, coord, part_id=part_id
    )
    self.assertEqual(logits_eval.shape, (2, 2))
    self.assertTrue(np.all(np.isfinite(logits_eval)))  # pyrefly: ignore[no-matching-overload]

  def test_interface_pool_bf16_finite(self):
    key = random.PRNGKey(13)
    rng = np.random.default_rng(19)
    feat = rng.normal(size=[2, 64, 4]).astype(np.float32)
    coord = (rng.random([2, 64, 3]).astype(np.float32) - 0.5) * 0.8
    part_id = np.concatenate(
        [np.zeros([2, 32], dtype=np.int32), np.ones([2, 32], dtype=np.int32)],
        axis=1,
    )
    model = point.PointNeXtClassifier(
        self._make_classifier_config(
            include_part_feat=True,
            include_foreign_dist_scalar=True,
            interface_pool_radius=0.15,
            aux_contact_head=True,
        )
    )
    variables = model.init(key, feat, coord, part_id=part_id)
    params_bf16 = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.bfloat16), variables['params']
    )
    logits_bf16 = _apply_arr(
        model,
        {'params': params_bf16},
        jnp.asarray(feat, dtype=jnp.bfloat16),
        jnp.asarray(coord, dtype=jnp.bfloat16),
        part_id=jnp.asarray(part_id, dtype=jnp.int32),
    )
    self.assertEqual(logits_bf16.dtype, jnp.bfloat16)
    self.assertTrue(np.all(np.isfinite(logits_bf16.astype(jnp.float32))))  # pyrefly: ignore[no-matching-overload]

  def test_encoder_fps_start_idx_applies_only_to_first_downsampling_stage(self):
    key = random.PRNGKey(17)
    rng = np.random.default_rng(23)
    feat = rng.normal(size=[2, 24, 4]).astype(np.float32)
    coord = (rng.random([2, 24, 3]).astype(np.float32) - 0.5) * 0.8

    mlp_cfg = point.GroupMLPConfig(
        num_layers=1, features=8, pool_type='l2', normalizer=''
    )
    sa_cfg = point.LocalAggregationConfig(mlp_config=mlp_cfg, k=4)
    enc_cfg = point.PointNeXtEncoderConfig(
        stages=[
            point.PointNeXtStageConfig(
                sa_config=sa_cfg, downsample=1, blocks=[]
            ),
            point.PointNeXtStageConfig(
                sa_config=sa_cfg, downsample=3, blocks=[]
            ),
            point.PointNeXtStageConfig(
                sa_config=sa_cfg, downsample=2, blocks=[]
            ),
        ],
        embed_dim=8,
        normalizer='',
    )
    enc = point.PointNeXtEncoder(enc_cfg)
    # Index 19 is valid at stage 1 (24 -> 8) but out-of-bounds if reused at
    # stage 2 (8 -> 4), verifying the one-shot `used_start_idx` guard.
    starts = jnp.array([5, 19], dtype=jnp.int32)
    variables = enc.init(
        key, feat, coord, return_feat_coord_tuples=True, fps_start_idx=starts
    )
    tuples = typing.cast(
        list[tuple[jax.Array, jax.Array]],
        enc.apply(
            variables,
            feat,
            coord,
            return_feat_coord_tuples=True,
            fps_start_idx=starts,
        ),
    )
    first_down_coord = tuples[2][1]
    second_down_coord = tuples[3][1]
    np.testing.assert_allclose(first_down_coord[0, 0], coord[0, 5], atol=1e-6)
    np.testing.assert_allclose(first_down_coord[1, 0], coord[1, 19], atol=1e-6)
    self.assertEqual(second_down_coord.shape, (2, 4, 3))
    # Stage 2 falls back to index 0 of stage 1's output (`first_down_coord`).
    np.testing.assert_allclose(
        second_down_coord[:, 0], first_down_coord[:, 0], atol=1e-6
    )

  @parameterized.named_parameters(
      dict(testcase_name='one_vector_feat', num_vec=1),
      dict(testcase_name='zero_vector_feats', num_vec=0),
  )
  def test_post_pca_v4_augment_proper_rotation_and_vector_feats(self, num_vec):
    rng = np.random.default_rng(61)
    coord = (rng.random([2, 32, 3]).astype(np.float32) - 0.5) * 0.8
    feat = rng.normal(size=[2, 32, 5]).astype(np.float32)

    cfg_aug = self._make_classifier_config(
        num_stages=1,
        k=4,
        pca_align=True,
        num_vector_feats=num_vec,
        post_pca_v4_augment=True,
        aux_contact_head=True,
    )
    cfg_noaug = self._make_classifier_config(
        num_stages=1,
        k=4,
        pca_align=True,
        num_vector_feats=num_vec,
        post_pca_v4_augment=False,
        aux_contact_head=True,
    )
    cfg_nopca = self._make_classifier_config(
        num_stages=1,
        k=4,
        pca_align=False,
        num_vector_feats=num_vec,
        aux_contact_head=True,
    )
    m_aug = point.PointNeXtClassifier(cfg_aug)
    m_noaug = point.PointNeXtClassifier(cfg_noaug)
    m_nopca = point.PointNeXtClassifier(cfg_nopca)
    variables = m_aug.init(
        {'params': random.PRNGKey(3), 'dropout': random.PRNGKey(4)},
        feat,
        coord,
        ret_aux=True,
    )

    # Without dropout RNG (eval mode), V_4 augmentation is inactive.
    eval_logits, (_, _, eval_aligned) = typing.cast(
        tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
        m_aug.apply(variables, feat, coord, ret_aux=True),
    )
    eval_noaug = _apply_arr(m_noaug, variables, feat, coord)
    np.testing.assert_allclose(eval_logits, eval_noaug, atol=1e-6)

    pca_coord, pca_feat = spatial.pca_align(coord, feat, num_vec)
    valid_v4 = {(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)}

    apply_train = jax.jit(
        lambda k: m_aug.apply(
            variables, feat, coord, ret_aux=True, rngs={'dropout': k}
        )
    )
    train_a, _ = apply_train(random.PRNGKey(10))
    train_a2, _ = apply_train(random.PRNGKey(10))
    np.testing.assert_array_equal(train_a, train_a2)
    self.assertTrue(np.all(np.isfinite(train_a)))

    found_non_identity = False
    for seed in range(10, 18):
      t_logits, (_, _, t_aligned) = apply_train(random.PRNGKey(seed))
      signs_batch = []
      for b in range(2):
        axis_signs = []
        for a in range(3):
          idx = int(jnp.argmax(jnp.abs(eval_aligned[b, :, a])))
          ratio = float(t_aligned[b, idx, a] / eval_aligned[b, idx, a])  # pyrefly: ignore[bad-index]
          axis_signs.append(int(np.sign(ratio)))
        sign_tuple = tuple(axis_signs)
        self.assertIn(sign_tuple, valid_v4)
        np.testing.assert_allclose(  # pyrefly: ignore[no-matching-overload]
            t_aligned[b],
            eval_aligned[b] * jnp.array(axis_signs, dtype=jnp.float32),
            atol=1e-5,
        )
        signs_batch.append(axis_signs)
        if sign_tuple != (1, 1, 1):
          found_non_identity = True

      if any(s != [1, 1, 1] for s in signs_batch):
        signs_arr = jnp.array(signs_batch, dtype=jnp.float32)[:, None, :]
        expected_feat = pca_feat
        if num_vec > 0:
          expected_feat = jnp.concatenate(
              [pca_feat[..., :3] * signs_arr, pca_feat[..., 3:]], axis=-1
          )
        ref_logits = _apply_arr(
            m_nopca, variables, expected_feat, pca_coord * signs_arr
        )
        np.testing.assert_allclose(t_logits, ref_logits, atol=1e-5)
        if num_vec > 0:
          unflipped_logits = _apply_arr(
              m_nopca, variables, pca_feat, pca_coord * signs_arr
          )
          self.assertFalse(
              np.allclose(t_logits, unflipped_logits, rtol=0.0, atol=1e-4)
          )
    self.assertTrue(found_non_identity)

  def test_partition_features_invariance_sensitivity_and_aux_contact_head(self):
    key = random.PRNGKey(37)
    rng = np.random.default_rng(41)
    feat = rng.normal(size=[2, 32, 7]).astype(np.float32)
    coord = (rng.random([2, 32, 3]).astype(np.float32) - 0.5) * 0.6
    part_id = np.concatenate(
        [np.zeros([2, 16], dtype=np.int32), np.ones([2, 16], dtype=np.int32)],
        axis=1,
    )
    swapped_part_id = 1 - part_id
    single_part_id = np.zeros_like(part_id)

    cfg = self._make_classifier_config(
        num_stages=1,
        k=4,
        include_part_feat=True,
        include_foreign_dist_scalar=True,
        canonical_fps_seed=True,
        interface_pool_radius=0.15,
        aux_contact_head=True,
    )
    model = point.PointNeXtClassifier(cfg)
    variables = jax.jit(
        lambda k, f, c, p: model.init(k, f, c, part_id=p, ret_aux=True)
    )(key, feat, coord, part_id)
    apply_aux = jax.jit(
        lambda v, f, c, p: model.apply(v, f, c, part_id=p, ret_aux=True)
    )

    logits_a, (aux_logits_a, b_coord, aligned_coord) = apply_aux(
        variables, feat, coord, part_id
    )
    logits_b, (aux_logits_b, _, _) = apply_aux(
        variables, feat, coord, swapped_part_id
    )
    logits_single, (aux_logits_single, _, _) = apply_aux(
        variables, feat, coord, single_part_id
    )
    self.assertEqual(logits_a.shape, (2, 2))
    self.assertEqual(aux_logits_a.shape, (2, 16))  # pyrefly: ignore[missing-attribute]
    self.assertEqual(b_coord.shape, (2, 16, 3))  # pyrefly: ignore[missing-attribute]
    self.assertEqual(aligned_coord.shape, (2, 32, 3))  # pyrefly: ignore[missing-attribute]
    self.assertTrue(np.all(np.isfinite(aux_logits_a)))  # pyrefly: ignore[no-matching-overload]
    np.testing.assert_allclose(logits_a, logits_b, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(aux_logits_a, aux_logits_b, rtol=1e-5, atol=1e-5)  # pyrefly: ignore[no-matching-overload]
    self.assertFalse(
        np.allclose(logits_a, logits_single, rtol=0.0, atol=1e-4)
    )
    self.assertFalse(
        np.allclose(aux_logits_a, aux_logits_single, rtol=0.0, atol=1e-4)
    )

  def test_aux_contact_head(self):
    key = random.PRNGKey(43)
    rng = np.random.default_rng(47)
    feat = rng.normal(size=[2, 32, 5]).astype(np.float32)
    coord = (rng.random([2, 32, 3]).astype(np.float32) - 0.5) * 0.6

    model = point.PointNeXtClassifier(
        self._make_classifier_config(
            num_stages=1,
            k=4,
            aux_contact_head=True,
        )
    )
    variables = model.init(key, feat, coord, ret_aux=True)
    logits, (aux_logits, b_coord, aligned_coord) = typing.cast(
        tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
        model.apply(variables, feat, coord, ret_aux=True),
    )
    self.assertEqual(logits.shape, (2, 2))
    self.assertEqual(aux_logits.shape, (2, 16))
    self.assertEqual(b_coord.shape, (2, 16, 3))
    self.assertEqual(aligned_coord.shape, (2, 32, 3))
    self.assertTrue(np.all(np.isfinite(logits)))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(np.isfinite(aux_logits)))  # pyrefly: ignore[no-matching-overload]

  @parameterized.named_parameters(
      dict(
          testcase_name='include_foreign_dist_scalar',
          cfg_kwargs=dict(include_foreign_dist_scalar=True),
          call_kwargs=dict(part_id=None),
          regex='part_id',
      ),
      dict(
          testcase_name='interface_pool_radius',
          cfg_kwargs=dict(interface_pool_radius=0.15),
          call_kwargs=dict(part_id=None),
          regex='part_id',
      ),
      dict(
          testcase_name='ret_aux_without_head',
          cfg_kwargs=dict(aux_contact_head=False),
          call_kwargs=dict(ret_aux=True),
          regex='aux_contact_head',
      ),
  )
  def test_classifier_init_validation_guards(
      self, cfg_kwargs, call_kwargs, regex
  ):
    key = random.PRNGKey(53)
    feat = jnp.ones((2, 16, 4), dtype=jnp.float32)
    coord = jax.random.uniform(key, (2, 16, 3)) - 0.5
    m = point.PointNeXtClassifier(
        self._make_classifier_config(num_stages=1, k=4, **cfg_kwargs)
    )
    with self.assertRaisesRegex(ValueError, regex):
      m.init(key, feat, coord, **call_kwargs)

  def test_classifier_ret_aux_and_ret_pooled_mutually_exclusive(self):
    key = random.PRNGKey(53)
    feat = jnp.ones((2, 16, 4), dtype=jnp.float32)
    coord = jax.random.uniform(key, (2, 16, 3)) - 0.5
    part_id = jnp.concatenate(
        [jnp.zeros((2, 8), dtype=jnp.int32), jnp.ones((2, 8), dtype=jnp.int32)],
        axis=1,
    )
    m = point.PointNeXtClassifier(
        self._make_classifier_config(num_stages=1, k=4, aux_contact_head=True)
    )
    variables = m.init(key, feat, coord, part_id=part_id, ret_aux=True)
    with self.assertRaisesRegex(ValueError, 'mutually exclusive'):
      m.apply(variables, feat, coord, ret_aux=True, ret_pooled=True)

  def test_encoder_compute_d_foreign_without_part_id_raises(self):
    key = random.PRNGKey(59)
    feat = jnp.ones((2, 16, 4), dtype=jnp.float32)
    coord = jax.random.uniform(key, (2, 16, 3)) - 0.5
    enc = point.PointNeXtEncoder(
        self._make_classifier_config(num_stages=1, k=4).enc_config
    )
    with self.assertRaisesRegex(ValueError, 'part_id'):
      enc.init(
          key,
          feat,
          coord,
          part_id=None,
          compute_d_foreign=True,
          method=enc.encode_with_meta,
      )

  def test_sk_and_point_order_invariance_with_interface_pool(self):
    key = random.PRNGKey(101)
    rng = np.random.default_rng(202)
    n_pts = 96
    coord = (rng.random([2, n_pts, 3]).astype(np.float32) - 0.5) * 0.9
    feat = rng.normal(size=[2, n_pts, 6]).astype(np.float32)

    cfg = self._make_classifier_config(
        num_stages=2,
        k=8,
        include_part_feat=True,
        include_foreign_dist_scalar=True,
        canonical_fps_seed=True,
        interface_pool_radius=0.15,
        aux_contact_head=True,
        prepend_no_sa_stage=True,
    )
    model = point.PointNeXtClassifier(cfg)
    init_part = np.zeros([2, n_pts], dtype=np.int32)
    init_part[:, n_pts // 2 :] = 1
    variables = model.init(key, feat, coord, part_id=init_part, ret_aux=True)
    apply_fn = jax.jit(
        lambda f, c, p: model.apply(variables, f, c, part_id=p, ret_aux=False)
    )

    for num_parts in (2, 3, 4):
      with self.subTest(num_parts=num_parts):
        part_id = np.repeat(
            np.arange(num_parts, dtype=np.int32), n_pts // num_parts
        )
        part_id = np.broadcast_to(part_id[None, :], (2, n_pts)).copy()
        logits_orig = np.asarray(apply_fn(feat, coord, part_id))

        seg_perm = np.roll(np.arange(num_parts, dtype=np.int32), 1)
        pt_perm = rng.permutation(n_pts)
        part_perm = seg_perm[part_id][:, pt_perm]
        coord_perm = coord[:, pt_perm, :]
        feat_perm = feat[:, pt_perm, :]
        logits_perm = np.asarray(apply_fn(feat_perm, coord_perm, part_perm))
        np.testing.assert_allclose(
            logits_perm, logits_orig, rtol=0.0, atol=1e-5
        )
        single_part = np.zeros_like(part_id)
        logits_single = np.asarray(apply_fn(feat, coord, single_part))
        self.assertFalse(
            np.allclose(logits_orig, logits_single, rtol=0.0, atol=1e-4)
        )

  def test_local_aggregation_exclude_self_in_invresmlp_and_set_abstraction(
      self,
  ):
    key = random.PRNGKey(131)
    coord = jax.random.uniform(key, (2, 16, 3)) - 0.5
    feat = jax.random.normal(random.PRNGKey(132), (2, 16, 8))
    mlp_cfg = point.GroupMLPConfig(
        num_layers=2, features=8, pool_type='max', normalizer=''
    )

    # InvResMLP with exclude_self=True omits the anchor itself from kNN.
    la_excl = point.LocalAggregation(
        point.LocalAggregationConfig(
            mlp_config=mlp_cfg,
            k=4,
            anchor_feat_offset=False,
            exclude_self=True,
        )
    )
    la_incl = point.LocalAggregation(
        point.LocalAggregationConfig(
            mlp_config=mlp_cfg,
            k=4,
            anchor_feat_offset=False,
            exclude_self=False,
        )
    )
    vars_la = la_excl.init(key, feat, coord, feat, coord)
    # Perturb only point 0's feature strongly; point 0's own output must be
    # unaffected when exclude_self=True and anchor_feat_offset=False.
    feat_mod = feat.at[:, 0, :].set(1e3)
    out_excl_orig = _apply_arr(la_excl, vars_la, feat, coord, feat, coord)
    out_excl_mod = _apply_arr(
        la_excl, vars_la, feat_mod, coord, feat_mod, coord
    )
    np.testing.assert_allclose(
        out_excl_mod[:, 0, :], out_excl_orig[:, 0, :], atol=1e-5
    )
    out_incl_orig = _apply_arr(la_incl, vars_la, feat, coord, feat, coord)
    out_incl_mod = _apply_arr(
        la_incl, vars_la, feat_mod, coord, feat_mod, coord
    )
    self.assertFalse(
        np.allclose(out_incl_mod[:, 0, :], out_incl_orig[:, 0, :], atol=1e-3)
    )

    # SetAbstraction downsampling and InvResMLP both run cleanly with
    # exclude_self=True (including when downsampled size <= k).
    sa = point.SetAbstraction(
        num_points=4,
        random_seed_node=False,
        config=point.LocalAggregationConfig(
            mlp_config=mlp_cfg, k=6, exclude_self=True
        ),
        canonical_fps_seed=True,
    )
    vars_sa = sa.init(key, feat, coord)
    sa_feat, sa_coord = typing.cast(
        tuple[jax.Array, jax.Array], sa.apply(vars_sa, feat, coord)
    )
    self.assertEqual(sa_feat.shape, (2, 4, 8))
    self.assertEqual(sa_coord.shape, (2, 4, 3))
    self.assertTrue(np.all(np.isfinite(sa_feat)))  # pyrefly: ignore[no-matching-overload]

    blk = point.InvResMLP(
        point.InvResMLPConfig(
            la_config=point.LocalAggregationConfig(
                mlp_config=mlp_cfg, k=6, exclude_self=True
            ),
            features=[16, 8],
            normalizer='',
        )
    )
    vars_blk = blk.init(key, sa_feat, sa_coord)
    blk_out = _apply_arr(blk, vars_blk, sa_feat, sa_coord)
    self.assertEqual(blk_out.shape, (2, 4, 8))
    self.assertTrue(np.all(np.isfinite(blk_out)))  # pyrefly: ignore[no-matching-overload]

  def test_local_aggregation_coord_scale_is_invariant_to_distant_outliers(self):
    key = random.PRNGKey(137)
    coord = jnp.array(
        [[
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            [1.0, 0.0, 0.0],
        ]],
        dtype=jnp.float32,
    )
    coord_far = coord.at[0, 4, 0].set(50.0)
    feat = jax.random.normal(key, (1, 5, 4))
    mlp_cfg = point.GroupMLPConfig(
        num_layers=2, features=4, pool_type='max', normalizer=''
    )

    la_fixed = point.LocalAggregation(
        point.LocalAggregationConfig(
            mlp_config=mlp_cfg,
            k=3,
            coord_scale=0.2,
            include_dist_feat=True,
        )
    )
    vars_fixed = la_fixed.init(key, feat, coord, feat, coord)
    out_near = _apply_arr(la_fixed, vars_fixed, feat, coord, feat, coord)
    out_far = _apply_arr(la_fixed, vars_fixed, feat, coord_far, feat, coord_far)
    # Moving an out-of-neighborhood outlier must not affect point 0 when
    # coord_scale is fixed.
    np.testing.assert_allclose(out_near[:, 0, :], out_far[:, 0, :], atol=1e-6)

  @parameterized.named_parameters(
      dict(testcase_name='f32_layer', dtype=jnp.float32, normalizer='layer'),
      dict(testcase_name='bf16_layer', dtype=jnp.bfloat16, normalizer='layer'),
      dict(testcase_name='f32_none', dtype=jnp.float32, normalizer=''),
  )
  def test_local_aggregation_include_dist_feat_coincident_coords_finite(
      self, dtype, normalizer
  ):
    key = random.PRNGKey(139)
    # All coordinates coincident (zero deltas) under default max_dist scaling.
    coord = jnp.zeros((2, 8, 3), dtype=dtype)
    feat = jax.random.normal(key, (2, 8, 6)).astype(dtype)
    la = point.LocalAggregation(
        point.LocalAggregationConfig(
            mlp_config=point.GroupMLPConfig(
                num_layers=2,
                features=8,
                pool_type='max',
                normalizer=normalizer,
            ),
            k=4,
            include_dist_feat=True,
        )
    )
    variables = la.init(key, feat, coord, feat, coord)
    out = _apply_arr(la, variables, feat, coord, feat, coord)
    self.assertEqual(out.shape, (2, 8, 8))
    self.assertTrue(np.all(np.isfinite(out.astype(jnp.float32))))  # pyrefly: ignore[no-matching-overload]

    def loss_fn(params):
      y = _apply_arr(la, {'params': params}, feat, coord, feat, coord)
      return jnp.mean(y.astype(jnp.float32) ** 2)

    grads = jax.grad(loss_fn)(variables['params'])
    self._assert_grad_tree_finite(grads)

  def test_encoder_pos_embed_hidden_and_radius(self):
    key = random.PRNGKey(149)
    # Include an exact origin point to exercise sqrt(r^2 + eps) gradient safety.
    coord = (jax.random.uniform(key, (2, 16, 3)) - 0.5).at[:, 0, :].set(0.0)
    feat = jax.random.normal(random.PRNGKey(151), (2, 16, 4))
    enc = point.PointNeXtEncoder(
        point.PointNeXtEncoderConfig(
            stages=(),
            embed_dim=16,
            normalizer='layer',
            pos_embed_hidden=12,
            pos_embed_radius=True,
        )
    )
    variables = enc.init(key, feat, coord)
    embed_params = variables['params']['EmbedPos_0']
    # pos_embed_radius adds a 4th input channel (3 -> 4) into Dense_0.
    self.assertEqual(embed_params['Dense_0']['kernel'].shape, (4, 12))
    self.assertEqual(embed_params['Dense_1']['kernel'].shape, (12, 16))
    out = _apply_arr(enc, variables, feat, coord)
    self.assertEqual(out.shape, (2, 16, 16))
    self.assertTrue(np.all(np.isfinite(out)))  # pyrefly: ignore[no-matching-overload]

    def loss_fn(params):
      y = _apply_arr(enc, {'params': params}, feat, coord)
      return jnp.mean(y**2)

    self._assert_grad_tree_finite(jax.grad(loss_fn)(variables['params']))

  @parameterized.named_parameters(
      dict(
          testcase_name='bf16_l2_dist',
          feat_dtype=jnp.bfloat16,
          pool_type='l2',
          include_dist_feat=True,
      ),
      dict(
          testcase_name='fp16_l2_dist',
          feat_dtype=jnp.float16,
          pool_type='l2',
          include_dist_feat=True,
      ),
      dict(
          testcase_name='bf16_mean_nodist',
          feat_dtype=jnp.bfloat16,
          pool_type='mean',
          include_dist_feat=False,
      ),
      dict(
          testcase_name='fp16_mean_nodist',
          feat_dtype=jnp.float16,
          pool_type='mean',
          include_dist_feat=False,
      ),
  )
  def test_classifier_preserves_feat_dtype_with_float32_coord(
      self, feat_dtype, pool_type, include_dist_feat
  ):
    key = random.PRNGKey(157)
    rng = np.random.default_rng(163)
    coord = jnp.asarray(
        (rng.random((2, 32, 3)).astype(np.float32) - 0.5) * 0.8
    )
    feat_f32 = jnp.asarray(rng.normal(size=(2, 32, 4)).astype(np.float32))
    feat = feat_f32.astype(feat_dtype)
    part_id = jnp.asarray([[0] * 16 + [1] * 16] * 2, dtype=jnp.int32)

    mlp_cfg = point.GroupMLPConfig(
        num_layers=1, features=8, pool_type=pool_type, normalizer='layer'
    )
    la_cfg = point.LocalAggregationConfig(
        mlp_config=mlp_cfg,
        k=4,
        include_dist_feat=include_dist_feat,
        include_part_feat=True,
    )
    stage = point.PointNeXtStageConfig(
        sa_config=point.LocalAggregationConfig(
            mlp_config=mlp_cfg,
            skip_conn=True,
            k=4,
            include_dist_feat=include_dist_feat,
            include_part_feat=True,
        ),
        downsample=2,
        blocks=[
            point.InvResMLPConfig(
                normalizer='layer', features=[16, 8], la_config=la_cfg
            )
        ],
    )
    model = point.PointNeXtClassifier(
        point.PointNeXtClassifierConfig(
            enc_config=point.PointNeXtEncoderConfig(
                stages=[stage],
                embed_dim=8,
                normalizer='layer',
                pos_embed_hidden=6,
                pos_embed_radius=True,
                include_foreign_dist_scalar=True,
            ),
            pool_type=pool_type,
            normalizer='layer',
            features=[12],
            num_classes=2,
            pca_align=True,
            num_vector_feats=1,
            post_pca_v4_augment=True,
            interface_pool_radius=0.15,
            aux_contact_head=True,
        )
    )
    variables = model.init(
        {'params': key, 'dropout': key},
        feat_f32,
        coord,
        part_id=part_id,
        ret_aux=True,
    )

    def _cast_params(params):
      return jax.tree_util.tree_map(lambda x: x.astype(feat_dtype), params)

    logits, (aux_logits, b_coord, aligned_coord) = typing.cast(
        tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
        model.apply(
            {'params': _cast_params(variables['params'])},
            feat,
            coord,
            part_id=part_id,
            ret_aux=True,
            rngs={'dropout': random.PRNGKey(167)},
        ),
    )
    self.assertEqual(logits.dtype, feat_dtype)
    self.assertEqual(aux_logits.dtype, feat_dtype)
    self.assertEqual(b_coord.dtype, jnp.float32)
    self.assertEqual(aligned_coord.dtype, jnp.float32)
    self.assertTrue(np.all(np.isfinite(logits.astype(jnp.float32))))  # pyrefly: ignore[no-matching-overload]
    self.assertTrue(np.all(np.isfinite(aux_logits.astype(jnp.float32))))  # pyrefly: ignore[no-matching-overload]

    def loss_fn(params):
      out_logits, (out_aux, _, _) = typing.cast(
          tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]],
          model.apply(
              {'params': _cast_params(params)},
              feat,
              coord,
              part_id=part_id,
              ret_aux=True,
              rngs={'dropout': random.PRNGKey(173)},
          ),
      )
      return jnp.mean(out_logits.astype(jnp.float32) ** 2) + jnp.mean(
          out_aux.astype(jnp.float32) ** 2
      )

    self._assert_grad_tree_finite(jax.grad(loss_fn)(variables['params']))

  @parameterized.named_parameters(
      dict(testcase_name='bf16_l2', feat_dtype=jnp.bfloat16, pool_type='l2'),
      dict(testcase_name='fp16_l2', feat_dtype=jnp.float16, pool_type='l2'),
      dict(
          testcase_name='bf16_mean', feat_dtype=jnp.bfloat16, pool_type='mean'
      ),
      dict(testcase_name='fp16_mean', feat_dtype=jnp.float16, pool_type='mean'),
  )
  def test_masked_pool_preserves_feat_dtype_and_finite_grads(
      self, feat_dtype, pool_type
  ):
    key = random.PRNGKey(179)
    # Include an isolated point so the ball-query mask is partially False.
    coord = jnp.array(
        [[
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [5.0, 5.0, 5.0],
        ]],
        dtype=jnp.float32,
    )
    feat_f32 = jnp.zeros((1, 4, 4), dtype=jnp.float32)
    feat = feat_f32.astype(feat_dtype)
    la = point.LocalAggregation(
        point.LocalAggregationConfig(
            mlp_config=point.GroupMLPConfig(
                num_layers=1, features=6, pool_type=pool_type, normalizer=''
            ),
            radius=0.5,
            max_k=4,
        )
    )
    variables = la.init(key, feat_f32, coord, feat_f32, coord)

    def _cast_params(params):
      return jax.tree_util.tree_map(lambda x: x.astype(feat_dtype), params)

    out = _apply_arr(
        la,
        {'params': _cast_params(variables['params'])},
        feat,
        coord,
        feat,
        coord,
    )
    self.assertEqual(out.dtype, feat_dtype)
    self.assertTrue(np.all(np.isfinite(out.astype(jnp.float32))))  # pyrefly: ignore[no-matching-overload]

    def loss_fn(params):
      y = _apply_arr(
          la, {'params': _cast_params(params)}, feat, coord, feat, coord
      )
      return jnp.mean(y.astype(jnp.float32) ** 2)

    self._assert_grad_tree_finite(jax.grad(loss_fn)(variables['params']))


if __name__ == '__main__':
  absltest.main()
