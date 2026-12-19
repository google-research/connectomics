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
"""Tests for spatial routines."""

import jax
import jax.numpy as jnp
import numpy as np

from connectomics.jax import spatial
from absl.testing import absltest
from absl.testing import parameterized


class SpatialTest(parameterized.TestCase):

  def test_pca_align_single_preserves_origin_and_distances(self):
    key1, key2, key3 = jax.random.split(jax.random.PRNGKey(42), 3)
    points = jax.random.uniform(key1, (32, 3))
    vec_feats = jax.random.normal(key2, (32, 3))
    scalar_feats = jax.random.normal(key3, (32, 2))
    feats = jnp.concatenate([vec_feats, scalar_feats], axis=-1)

    aligned, aligned_feats = spatial.pca_align_single(
        points, feats, num_vectors=1
    )

    np.testing.assert_allclose(
        jnp.linalg.norm(jnp.mean(aligned, axis=0)),
        jnp.linalg.norm(jnp.mean(points, axis=0)),
        atol=1e-5,
    )

    orig_dists = spatial.squared_distances(
        points[jnp.newaxis], points[jnp.newaxis]
    )
    aligned_dists = spatial.squared_distances(
        aligned[jnp.newaxis], aligned[jnp.newaxis]
    )
    np.testing.assert_allclose(aligned_dists, orig_dists, atol=1e-5)

    np.testing.assert_allclose(aligned_feats[:, 3:], scalar_feats, atol=1e-6)

    np.testing.assert_allclose(
        jnp.linalg.norm(aligned_feats[:, :3], axis=-1),
        jnp.linalg.norm(vec_feats, axis=-1),
        atol=1e-5,
    )
    self.assertFalse(jnp.allclose(aligned_feats[:, :3], vec_feats, atol=1e-5))

  def test_pca_align_single_uses_highest_matmul_precision(self):
    points = jnp.ones((16, 3), dtype=jnp.float32)
    feats = jnp.ones((16, 4), dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(
        lambda p, f: spatial.pca_align_single(p, f, num_vectors=1)
    )(points, feats).jaxpr
    dot_eqns = [e for e in jaxpr.eqns if e.primitive.name == "dot_general"]
    self.assertLen(dot_eqns, 4)
    for eqn in dot_eqns:
      self.assertEqual(
          eqn.params.get("precision"),
          (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST),
      )

  def test_kdnn_output_matches_spatial_knn(self):
    pc_batch = jax.random.uniform(jax.random.PRNGKey(0), (2, 64, 3))
    _, kdnn_indices = spatial.kdnn(pc_batch, 5)
    spatial_indices = spatial.knn(pc_batch, pc_batch, k=5)
    self.assertTrue(
        jnp.array_equal(
            jnp.sort(kdnn_indices, axis=-1), jnp.sort(spatial_indices, axis=-1)
        )
    )

  def test_random_subsample_points(self):
    batch, n, num = 3, 32, 10
    key = jax.random.PRNGKey(7)
    points = jax.random.uniform(key, (batch, n, 3))

    sampled, sampled_idx = spatial.random_subsample_points(
        points, num, jax.random.PRNGKey(0)
    )

    # Output shapes.
    self.assertEqual(sampled.shape, (batch, num, 3))
    self.assertEqual(sampled_idx.shape, (batch, num))

    # Indices are valid (within [0, n)).
    self.assertTrue(jnp.all(sampled_idx >= 0))
    self.assertTrue(jnp.all(sampled_idx < n))

    # Indices are unique within each batch element (replace=False).
    for b in range(batch):
      self.assertLen(jnp.unique(sampled_idx[b]), num)

    # Sampled coords match input at the returned indices.
    for b in range(batch):
      np.testing.assert_array_equal(
          sampled[b], points[b, sampled_idx[b], :]
      )

    # Different keys give different samples.
    sampled2, _ = spatial.random_subsample_points(
        points, num, jax.random.PRNGKey(1)
    )
    self.assertFalse(jnp.array_equal(sampled, sampled2))

    # Same key is deterministic.
    sampled3, idx3 = spatial.random_subsample_points(
        points, num, jax.random.PRNGKey(0)
    )
    np.testing.assert_array_equal(sampled, sampled3)
    np.testing.assert_array_equal(sampled_idx, idx3)

  def test_ball_query_all_within_radius(self):
    points = jax.random.uniform(jax.random.PRNGKey(0), (2, 32, 3))
    idx, mask = spatial.ball_query(points, points, radius=100.0, max_k=8)
    self.assertEqual(idx.shape, (2, 32, 8))
    self.assertEqual(mask.shape, (2, 32, 8))
    self.assertTrue(jnp.all(mask))

  def test_ball_query_some_outside_radius(self):
    near = jnp.zeros((1, 4, 3))
    far = jnp.ones((1, 4, 3)) * 100.0
    points = jnp.concatenate([near, far], axis=1)  # [1, 8, 3]
    seed = jnp.zeros((1, 1, 3))
    _, mask = spatial.ball_query(seed, points, radius=1.0, max_k=8)
    self.assertEqual(mask.shape, (1, 1, 8))
    self.assertEqual(int(jnp.sum(mask)), 4)

  @parameterized.named_parameters(
      dict(testcase_name="zero", start_val=0),
      dict(testcase_name="negative", start_val=-1),
  )
  def test_subsample_points_default_start_idx_matches_none(self, start_val):
    points = jax.random.uniform(jax.random.PRNGKey(11), (3, 24, 3))
    ref_pts, ref_idx = spatial.subsample_points(points, 8)
    starts = jnp.full((3,), start_val, dtype=jnp.int32)
    got_pts, got_idx = spatial.subsample_points(points, 8, start_idx=starts)
    np.testing.assert_array_equal(got_idx, ref_idx)
    np.testing.assert_allclose(got_pts, ref_pts, atol=1e-6)

  def test_subsample_points_preserves_bfloat16_dtype(self):
    points = jax.random.uniform(jax.random.PRNGKey(13), (2, 16, 3)).astype(
        jnp.bfloat16
    )
    sampled, sampled_idx = spatial.subsample_points(
        points, 6, canonical_seed=True
    )
    self.assertEqual(sampled.dtype, jnp.bfloat16)
    self.assertEqual(sampled.shape, (2, 6, 3))
    self.assertEqual(sampled_idx.shape, (2, 6))
    self.assertTrue(np.all(np.isfinite(sampled.astype(jnp.float32))))

  def test_subsample_points_negative_start_idx_falls_back_to_key(self):
    points = jax.random.uniform(jax.random.PRNGKey(15), (2, 24, 3)) - 0.5
    key = jax.random.PRNGKey(99)
    expected_rand = jax.random.randint(key, (2,), 0, 24, dtype=jnp.int32)
    starts = jnp.array([-1, 7], dtype=jnp.int32)
    _, got_idx = spatial.subsample_points(
        points, 6, key=key, start_idx=starts, canonical_seed=True
    )
    np.testing.assert_array_equal(
        got_idx[:, 0], [int(expected_rand[0]), 7]
    )

  def test_subsample_points_explicit_start_idx(self):
    points = jax.random.uniform(jax.random.PRNGKey(11), (3, 24, 3))
    starts = jnp.array([5, 12, 23], dtype=jnp.int32)
    seeded_pts, seeded_idx = spatial.subsample_points(
        points, 8, start_idx=starts
    )
    np.testing.assert_array_equal(seeded_idx[:, 0], starts)
    for b in range(3):
      with self.subTest(batch=b):
        np.testing.assert_allclose(seeded_pts[b, 0], points[b, int(starts[b])])
        self.assertLen(jnp.unique(seeded_idx[b]), 8)

  def test_subsample_points_canonical_seed_picks_literal_origin_closest(self):
    # Origin-closest points placed at literal non-zero indices 2 and 3.
    points = jnp.array(
        [
            [
                [0.9, 0.0, 0.0],
                [-0.8, 0.4, 0.0],
                [0.05, 0.02, 0.0],
                [0.0, -0.7, 0.5],
                [0.4, 0.6, -0.5],
            ],
            [
                [-0.9, 0.2, 0.0],
                [0.6, -0.6, 0.2],
                [0.3, 0.4, 0.3],
                [-0.02, 0.01, 0.03],
                [0.8, 0.1, -0.7],
            ],
        ],
        dtype=jnp.float32,
    )
    canon_pts, canon_idx = spatial.subsample_points(
        points, 4, canonical_seed=True
    )
    np.testing.assert_array_equal(canon_idx[:, 0], [2, 3])

    perm = jnp.array([4, 2, 0, 3, 1], dtype=jnp.int32)
    perm_pts, _ = spatial.subsample_points(
        points[:, perm, :], 4, canonical_seed=True
    )
    np.testing.assert_allclose(perm_pts, canon_pts, atol=1e-6)

  def test_subsample_points_mixed_start_idx_uses_canonical_fallback(self):
    points = jnp.array(
        [
            [
                [0.9, 0.0, 0.0],
                [-0.8, 0.4, 0.0],
                [0.05, 0.02, 0.0],
                [0.0, -0.7, 0.5],
            ],
            [
                [-0.9, 0.2, 0.0],
                [0.6, -0.6, 0.2],
                [0.3, 0.4, 0.3],
                [-0.02, 0.01, 0.03],
            ],
        ],
        dtype=jnp.float32,
    )
    mixed_starts = jnp.array([1, -1], dtype=jnp.int32)
    _, mixed_idx = spatial.subsample_points(
        points, 3, start_idx=mixed_starts, canonical_seed=True
    )
    np.testing.assert_array_equal(mixed_idx[:, 0], [1, 3])

  def test_fps_module_canonical_seed_and_start_idx(self):
    points = jax.random.uniform(jax.random.PRNGKey(23), (2, 20, 3)) - 0.5
    fps_mod = spatial.FPS(
        num_points=6, random_seed_node=False, canonical_seed=True
    )
    starts = jnp.array([4, -1], dtype=jnp.int32)
    variables = fps_mod.init(jax.random.PRNGKey(0), points, start_idx=starts)
    got_pts, got_idx = fps_mod.apply(variables, points, start_idx=starts)
    ref_pts, ref_idx = spatial.subsample_points(
        points, 6, start_idx=starts, canonical_seed=True
    )
    np.testing.assert_array_equal(got_idx, ref_idx)
    np.testing.assert_allclose(got_pts, ref_pts, atol=1e-6)

  def test_knn_small_point_cloud_pads_with_nearest_neighbor(self):
    points = jnp.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    seed = jnp.array([[[4.8, 0.0, 0.0], [0.9, 0.0, 0.0]]])

    idx = spatial.knn(seed, points, k=5)
    # Nearest-to-farthest valid indices followed by repeats of nearest index.
    np.testing.assert_array_equal(idx, [[[2, 1, 0, 2, 2], [1, 0, 2, 1, 1]]])

    knn_mod = spatial.KNN(k=5)
    variables = knn_mod.init(jax.random.PRNGKey(0), seed, points)
    np.testing.assert_array_equal(
        knn_mod.apply(variables, seed, points), idx
    )

    # Single-point cloud and m >= k exact neighbor ordering.
    single_pt = jnp.array([[[2.0, 0.0, 0.0]]])
    np.testing.assert_array_equal(
        spatial.knn(seed, single_pt, k=3), [[[0, 0, 0], [0, 0, 0]]]
    )
    idx_sub = spatial.knn(seed, points, k=2)
    np.testing.assert_array_equal(idx_sub, [[[2, 1], [1, 0]]])
    self.assertGreaterEqual(int(jnp.min(idx_sub)), 0)
    self.assertLess(int(jnp.max(idx_sub)), 3)

  def test_knn_exclude_idx_normal_small_and_single_point_clouds(self):
    points = jnp.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [7.0, 0.0, 0.0]]]
    )
    exclude_4 = jnp.array([[0, 1, 2, 3]], dtype=jnp.int32)
    # Normal case (m > k): self is excluded and KNN module matches knn().
    idx_normal = spatial.knn(points, points, k=2, exclude_idx=exclude_4)
    np.testing.assert_array_equal(
        idx_normal, [[[1, 2], [0, 2], [1, 0], [2, 1]]]
    )
    knn_mod = spatial.KNN(k=2)
    variables = knn_mod.init(
        jax.random.PRNGKey(0), points, points, exclude_idx=exclude_4
    )
    np.testing.assert_array_equal(
        knn_mod.apply(variables, points, points, exclude_idx=exclude_4),
        idx_normal,
    )

    # Small cloud (m <= k): stays in-bounds, never returns excluded index, and
    # pads by repeating the nearest non-excluded neighbor.
    small_pts = jnp.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]]])
    exclude_3 = jnp.array([[0, 1, 2]], dtype=jnp.int32)
    for k, expected in [
        (3, [[[1, 2, 1], [0, 2, 0], [1, 0, 1]]]),
        (5, [[[1, 2, 1, 1, 1], [0, 2, 0, 0, 0], [1, 0, 1, 1, 1]]]),
    ]:
      with self.subTest(k=k):
        idx_small = spatial.knn(
            small_pts, small_pts, k=k, exclude_idx=exclude_3
        )
        self.assertGreaterEqual(int(jnp.min(idx_small)), 0)
        self.assertLess(int(jnp.max(idx_small)), 3)
        self.assertTrue(bool(jnp.all(idx_small != exclude_3[..., None])))
        np.testing.assert_array_equal(idx_small, expected)

    # Single-point cloud (m == 1): graceful fallback to index 0.
    single_pt = jnp.array([[[2.0, 0.0, 0.0]]])
    idx_single = spatial.knn(
        single_pt, single_pt, k=3, exclude_idx=jnp.array([[0]], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(idx_single, [[[0, 0, 0]]])

  def test_pca_align_batched_matches_single_with_nonuniform_feats(self):
    key1, key2 = jax.random.split(jax.random.PRNGKey(71))
    batch_pts = jax.random.normal(key1, (2, 24, 3))
    batch_feats = jax.random.normal(key2, (2, 24, 5))
    b_aligned, b_feats = spatial.pca_align(batch_pts, batch_feats, 1)
    kw_aligned, kw_feats = spatial.pca_align(
        batch_pts, batch_feats, num_vectors=1
    )
    np.testing.assert_allclose(kw_aligned, b_aligned, atol=1e-6)
    np.testing.assert_allclose(kw_feats, b_feats, atol=1e-6)
    for b in range(2):
      s_aligned, s_feats = spatial.pca_align_single(
          batch_pts[b], batch_feats[b], num_vectors=1
      )
      np.testing.assert_allclose(b_aligned[b], s_aligned, atol=1e-5)
      np.testing.assert_allclose(b_feats[b], s_feats, atol=1e-5)

    _, kw_zero_feats = spatial.pca_align(batch_pts, batch_feats, num_vectors=0)
    np.testing.assert_allclose(kw_zero_feats, batch_feats, atol=1e-6)

  def test_pca_align_single_zero_vector_feats(self):
    key1, key2 = jax.random.split(jax.random.PRNGKey(73))
    points = jax.random.normal(key1, (20, 3))
    scalar_feats = jax.random.normal(key2, (20, 4))
    aligned, aligned_feats = spatial.pca_align_single(
        points, scalar_feats, num_vectors=0
    )
    self.assertEqual(aligned.shape, points.shape)
    np.testing.assert_allclose(aligned_feats, scalar_feats, atol=1e-6)

  @parameterized.named_parameters(
      dict(testcase_name="bf16_vec1", feat_dtype=jnp.bfloat16, num_vectors=1),
      dict(testcase_name="bf16_vec0", feat_dtype=jnp.bfloat16, num_vectors=0),
      dict(testcase_name="fp16_vec1", feat_dtype=jnp.float16, num_vectors=1),
      dict(testcase_name="fp16_vec0", feat_dtype=jnp.float16, num_vectors=0),
  )
  def test_pca_align_preserves_feat_dtype_with_float32_points(
      self, feat_dtype, num_vectors
  ):
    key1, key2 = jax.random.split(jax.random.PRNGKey(79))
    points = jax.random.normal(key1, (2, 20, 3), dtype=jnp.float32)
    feats = jax.random.normal(key2, (2, 20, 5), dtype=jnp.float32).astype(
        feat_dtype
    )
    s_aligned, s_feats = spatial.pca_align_single(
        points[0], feats[0], num_vectors=num_vectors
    )
    self.assertEqual(s_aligned.dtype, jnp.float32)
    self.assertEqual(s_feats.dtype, feat_dtype)
    np.testing.assert_array_equal(
        np.asarray(s_feats[:, num_vectors * 3 :]),
        np.asarray(feats[0, :, num_vectors * 3 :]),
    )

    b_aligned, b_feats = spatial.pca_align(
        points, feats, num_vectors=num_vectors
    )
    self.assertEqual(b_aligned.dtype, jnp.float32)
    self.assertEqual(b_feats.dtype, feat_dtype)
    self.assertTrue(bool(jnp.all(jnp.isfinite(b_feats.astype(jnp.float32)))))

  def test_pca_align_single_rejects_negative_num_vectors(self):
    points = jnp.zeros((4, 3), dtype=jnp.float32)
    feats = jnp.zeros((4, 3), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, "non-negative"):
      spatial.pca_align_single(points, feats, num_vectors=-1)


if __name__ == "__main__":
  absltest.main()
