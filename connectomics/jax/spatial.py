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
"""Routines for processing spatial data (point clouds)."""

import functools
import typing
from absl import logging
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxkd import tree as jaxkd_tree


def subsample_points(
    points: ArrayLike,
    num: int,
    key: flax.typing.PRNGKey | None = None,
    start_idx: ArrayLike | None = None,
    canonical_seed: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Farthest point subsampling.

  Args:
    points: [b, n, 3] point coordinates
    num: number of points to sample
    key: PRNG key
    start_idx: optional [b] integer array of initial seed point indices
      (negative entries fall back to `key`, `canonical_seed`, or index 0)
    canonical_seed: if True and `key is None`, initialize FPS from the point
      closest to the origin (`argmin ||x||^2`) rather than index 0 so FPS is
      invariant to input point ordering

  Returns:
    [b, num, 3] sampled point coordinates, [b, num] sampled point indices
  """
  points = jnp.asarray(points)
  orig_dtype = points.dtype
  points_f32 = points.astype(jnp.float32)

  batch = points_f32.shape[0]
  sampled = jnp.full((batch, num, 3), jnp.nan, dtype=jnp.float32)
  sampled_idx = jnp.zeros((batch, num), dtype=int)
  if key is not None:
    default_idx = jax.random.randint(
        key, (batch,), 0, points_f32.shape[-2], dtype=int
    )
  elif canonical_seed:
    default_idx = jnp.argmin(jnp.sum(points_f32**2, axis=-1), axis=-1)
  else:
    default_idx = jnp.zeros((batch,), dtype=int)

  if start_idx is not None:
    idx_in = jnp.asarray(start_idx, dtype=int)
    idx = jnp.where(idx_in >= 0, idx_in, default_idx)
  else:
    idx = default_idx
  sampled_idx = sampled_idx.at[:, 0].set(idx)
  sampled = sampled.at[:, 0, :].set(points_f32[jnp.arange(batch), idx, :])

  min_dist = jnp.full((batch, points_f32.shape[1]), jnp.inf, dtype=jnp.float32)

  def _find_point(i, v):
    sampled, sampled_idx, min_dist = v
    # linalg.norm is noticeably slower here
    dist = points_f32 - jax.lax.dynamic_slice(
        sampled, (0, i - 1, 0), (batch, 1, 3)
    )  # sampled[:, i-1:i, :]
    dist = (dist**2).sum(axis=-1)

    min_dist = jnp.minimum(min_dist, dist)
    idx = jnp.argmax(min_dist, axis=-1)

    sampled = sampled.at[:, i, :].set(points_f32[jnp.arange(batch), idx, :])
    sampled_idx = sampled_idx.at[:, i].set(idx)
    return sampled, sampled_idx, min_dist

  sampled, sampled_idx, _ = jax.lax.fori_loop(
      1, num, _find_point, (sampled, sampled_idx, min_dist)
  )
  return sampled.astype(orig_dtype), sampled_idx


def squared_distances(a: ArrayLike, b: ArrayLike) -> jax.Array:
  """Returns the squared distances between all point pairs.

  Args:
    a: [b, n, 3] 1st set of points
    b: [b, m, 3] 2nd set of points

  Returns:
    [b, n, m] squared distances
  """
  a = jnp.asarray(a)
  b = jnp.asarray(b)

  return ((a[..., jnp.newaxis, :] - b[..., jnp.newaxis, :, :]) ** 2).sum(
      axis=-1
  )


def pca_align_single(
    points: ArrayLike,
    feats: ArrayLike,
    num_vectors: int = 1,
) -> tuple[jax.Array, jax.Array]:
  """Aligns a point cloud to its principal axes.

  Variance is maximal along X and minimal along Z. Preserves chirality.

  Args:
    points: [n, 3] point coordinates
    feats: [n, f] point features
    num_vectors: number of vector features, stored in the first 3 * num_vectors
      elements of feats

  Returns:
    points, feats after alignment
  """

  if num_vectors < 0:
    raise ValueError(f'num_vectors must be non-negative, got {num_vectors}.')

  orig_dtype = jnp.result_type(points)
  feats_arr = jnp.asarray(feats)

  # Eigendecomposition (eigh) and covariance/rotation matmuls require full
  # float32 precision; without `Precision.HIGHEST`, TPU MXUs default to 7-bit
  # bfloat16 matmuls on float32 inputs, which perturbs near-degenerate axes and
  # 3rd-moment skewness signs relative to CPU/GPU.
  p_hi = jax.lax.Precision.HIGHEST
  points_f32 = jnp.asarray(points, dtype=jnp.float32)

  centered = points_f32 - jnp.mean(points_f32, axis=0)
  cov = jnp.dot(centered.T, centered, precision=p_hi)
  _, eigvecs = jnp.linalg.eigh(cov)

  # Invert order so that primary component is along X.
  rot_mtx = eigvecs[:, ::-1]

  # Ensure mass skews in the positive direction.
  projected = jnp.dot(centered, rot_mtx, precision=p_hi)
  skew_moment = jnp.sum(projected**3, axis=0)
  flips = jnp.sign(skew_moment)

  # Handle case where sign is 0 (perfect symmetry) by defaulting to 1.
  flips = jnp.where(flips == 0, 1.0, flips)

  rot_mtx = rot_mtx * flips

  # Ensure the transform is a true rotation (no mirroring).
  det = jnp.linalg.det(rot_mtx)
  rot_mtx = rot_mtx * jnp.array([1.0, 1.0, jnp.sign(det)])

  # Apply rotation to the original points so that the origin is unchanged.
  aligned = jnp.dot(points_f32, rot_mtx, precision=p_hi).astype(orig_dtype)

  if num_vectors > 0:
    feats_scalar = feats_arr[:, num_vectors * 3 :]
    feats_vec = (
        feats_arr[:, : num_vectors * 3]
        .astype(jnp.float32)
        .reshape(-1, num_vectors, 3)
    )
    feats_vec = (
        jnp.dot(feats_vec, rot_mtx, precision=p_hi)
        .reshape(-1, num_vectors * 3)
        .astype(feats_arr.dtype)
    )
    aligned_feats = jnp.concatenate([feats_vec, feats_scalar], axis=-1)
  else:
    aligned_feats = feats_arr
  return aligned, aligned_feats


@functools.partial(jax.jit, static_argnames=('num_vectors',))
def pca_align(
    points: ArrayLike,
    feats: ArrayLike,
    num_vectors: int = 1,
) -> tuple[jax.Array, jax.Array]:
  """Batch-vectorized PCA alignment over `[b, n, 3]` and `[b, n, f]`."""
  return jax.vmap(pca_align_single, in_axes=(0, 0, None))(
      points, feats, num_vectors
  )


def knn(
    seed: ArrayLike,
    points: ArrayLike,
    k: int,
    exclude_idx: jax.Array | None = None,
) -> jax.Array:
  """Returns the nearest neighbors for every point.

  Args:
    seed: [b, n, 3] points for which to look for neighbors
    points: [b, m, 3] points among which to look for neighbors
    k: number of neighbors to look for
    exclude_idx: optional [b, n] indices in `points` to exclude per seed

  Returns:
    [b, n, k] array of neighbor indieces in 'points'
  """
  seed = jnp.asarray(seed)
  points = jnp.asarray(points)

  orig_m = points.shape[-2]
  dist = squared_distances(seed, points)
  if exclude_idx is not None:
    if orig_m > 1:
      batch_idx = jnp.arange(dist.shape[0])[:, None]
      seed_idx = jnp.arange(dist.shape[1])[None, :]
      dist = dist.at[batch_idx, seed_idx, exclude_idx].set(jnp.inf)
    valid_k = min(k, max(orig_m - 1, 1))
  else:
    valid_k = min(k, orig_m)
  idx = jax.lax.top_k(-dist, valid_k)[1]
  if valid_k < k:
    idx = jnp.concatenate(
        [idx, jnp.repeat(idx[..., :1], k - valid_k, axis=-1)], axis=-1
    )
  return idx


def ball_query(
    seed: ArrayLike, points: ArrayLike, radius: float, max_k: int
) -> tuple[jax.Array, jax.Array]:
  """Returns neighbors within a radius for every point.

  Uses kNN to find max_k candidates, then masks by distance.

  Args:
    seed: [b, n, 3] points for which to look for neighbors
    points: [b, m, 3] points among which to look for neighbors
    radius: maximum distance for a point to be considered a neighbor
    max_k: maximum number of neighbors to return

  Returns:
    [b, n, max_k] array of neighbor indices in 'points'
    [b, n, max_k] boolean mask, True for valid neighbors within radius
  """
  idx = knn(seed, points, max_k)
  k_coord = _batch_lookup(jnp.asarray(points), idx)
  sq_dist = jnp.sum(
      (k_coord - jnp.asarray(seed)[..., None, :]) ** 2, axis=-1
  )
  mask = sq_dist <= radius**2
  return idx, mask


def _batch_lookup(x: jax.Array, idx: jax.Array) -> jax.Array:
  b = x.shape[0]
  n = idx.shape[-2] * idx.shape[-1]
  batch = jnp.repeat(jnp.arange(b), n).reshape(idx.shape)
  return x[batch, idx, :]


class CacheableModule(nn.Module):
  """Interface for operations that can be computed once and cached."""

  def _cached_result_or_none(self):
    if self.has_variable('cache', '__call__'):
      logging.info('Using cached results for %r', self.scope.path_text)  # pyrefly: ignore[missing-attribute]
      v = self.get_variable('cache', '__call__')['0']
      if isinstance(v, dict):
        return tuple(v.values())
      else:
        return v


class KNN(CacheableModule):
  """Cacheable K nearest neigbors."""

  k: int

  @nn.compact
  def __call__(
      self,
      seed: ArrayLike,
      points: ArrayLike,
      exclude_idx: jax.Array | None = None,
  ) -> jax.Array:
    ret = self._cached_result_or_none()
    if ret is not None:
      return typing.cast(jax.Array, ret)
    return knn(seed, points, self.k, exclude_idx=exclude_idx)


class FPS(CacheableModule):
  """Cacheable farthest point sampling."""

  num_points: int
  random_seed_node: bool
  canonical_seed: bool = False

  @nn.compact
  def __call__(
      self, points: ArrayLike, start_idx: ArrayLike | None = None
  ) -> tuple[jax.Array, jax.Array]:
    """Applies farthest point sampling to a point set.

    Args:
      points: [b, n, 3] point coordinates
      start_idx: optional [b] integer array of initial seed point indices

    Returns:
      [b, num, 3] sampled point coordinates, [b, num] sampled point indices
    """
    ret = self._cached_result_or_none()
    if ret is not None:
      return ret

    if self.random_seed_node:
      rng = self.make_rng('dropout')
    else:
      rng = None
    return subsample_points(
        points,
        self.num_points,
        key=rng,
        start_idx=start_idx,
        canonical_seed=self.canonical_seed,
    )


def random_subsample_points(
    points: ArrayLike, num: int, key: flax.typing.PRNGKey
) -> tuple[jax.Array, jax.Array]:
  """Random uniform point subsampling.

  Args:
    points: [b, n, 3] point coordinates
    num: number of points to sample
    key: PRNG key

  Returns:
    [b, num, 3] sampled point coordinates, [b, num] sampled point indices
  """
  points = jnp.asarray(points)
  batch = points.shape[0]

  def _sample_single(key, pts):
    idx = jax.random.choice(key, pts.shape[0], shape=(num,), replace=False)
    return pts[idx], idx

  keys = jax.random.split(key, batch)
  sampled, sampled_idx = jax.vmap(_sample_single)(keys, points)
  return sampled, sampled_idx


@functools.partial(jax.jit, static_argnames=('k',))
def kdnn_single(pc_single: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
  """Gets the k nearest neighbors for a single point cloud using jaxkd.

  Args:
    pc_single: A JAX array representing a single point cloud with shape (N, d).
    k: An integer.

  Returns:
    A tuple containing the distances and indices of the neighbors.
  """
  tree = jaxkd_tree.build_tree(pc_single)
  idx, dists = jaxkd_tree.query_neighbors(tree, pc_single, k=k)
  return dists, idx


kdnn = jax.vmap(kdnn_single, in_axes=(0, None))
"""Gets the k nearest neighbors for a batch of point clouds using jaxkd.

  Args:
    pc_batch: A JAX array representing a batch of point clouds with shape
      (B, N, d).
    k: An integer.

  Returns:
    A tuple containing the distances and indices of the neighbors for each
    point cloud in the batch.
  """
