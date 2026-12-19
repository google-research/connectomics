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
"""Networks for processing point sets.

Relevant papers:
  PCT: https://arxiv.org/pdf/2012.09164.pdf
  PointMLP: https://arxiv.org/pdf/2202.07123.pdf
  PointTransformer:
    https://openaccess.thecvf.com/content/ICCV2021/papers/Zhao_Point_Transformer_ICCV_2021_paper.pdf
  PointNeXt: https://arxiv.org/pdf/2206.04670.pdf

Role of non-parametric operations:
  https://arxiv.org/pdf/2303.08134.pdf
"""

from collections.abc import Sequence

from connectomics.jax import spatial
from flax import struct
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class EmbedPos(nn.Module):
  """Position embedding from XYZ coordinates (differences)."""

  features: int = 32
  hidden_features: int = 3
  include_radius: bool = False

  @nn.compact
  def __call__(self, x: jax.Array) -> jax.Array:
    """Computes position embedding from XYZ coordinates (differences).

    Args:
      x: [...n, 3]: XYZ coordinate (difference)

    Returns:
      [...n, features] embedding
    """
    if self.include_radius:
      rad = jnp.sqrt(
          jnp.sum(x.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + 1e-12
      ).astype(x.dtype)
      x = jnp.concatenate([x, rad], axis=-1)
    x = nn.Dense(self.hidden_features)(x)
    # TODO(riegerfr, mjanusz): verify training instability for higher dim than 3
    x = nn.relu(x)
    x = nn.Dense(self.features)(x)
    return x


def batch_lookup(x: jax.Array, idx: jax.Array) -> jax.Array:
  """Performs a batch lookup.

  Args:
    x: [b, n, c] array with data
    idx: [b, m, c] array with indices to look up

  Returns:
    [b, n, m, c] array
  """
  b = x.shape[0]
  batch = jnp.repeat(jnp.arange(b), np.prod(idx.shape[-2:])).reshape(idx.shape)
  return x[batch, idx, :]


def _apply_pool(
    x: jax.Array, pool_type: str, mask: jax.Array | None = None
) -> jax.Array:
  """Applies a pooling operation over the point dimension.

  Args:
    x: [..., k, c] features to pool over the k dimension
    pool_type: pooling type ('max', 'mean', 'lP', 'attention')
    mask: [..., k] boolean mask, True for valid entries. If None, all entries
      are valid.

  Returns:
    [..., c] pooled features
  """
  mask_expanded = None if mask is None else mask[..., None]

  if pool_type == 'max':
    if mask_expanded is not None:
      x = jnp.where(mask_expanded, x, -jnp.inf)
    return jnp.max(x, axis=-2)
  elif pool_type.startswith('l'):
    p = float(pool_type[1:])
    compute_dtype = jnp.result_type(x.dtype, jnp.float32)
    x_c = x.astype(compute_dtype)
    if mask_expanded is not None:
      assert mask is not None
      x_c = jnp.where(mask_expanded, x_c, 0.0)
      count = jnp.maximum(jnp.sum(mask, axis=-1, keepdims=True), 1).astype(
          compute_dtype
      )
      pooled = (jnp.sum(jnp.abs(x_c) ** p, axis=-2) / count + 1e-8) ** (1.0 / p)
    else:
      pooled = (jnp.mean(jnp.abs(x_c) ** p, axis=-2) + 1e-8) ** (1.0 / p)
    return pooled.astype(x.dtype)
  elif pool_type == 'attention':
    attn = nn.Dense(1)(x)
    if mask_expanded is not None:
      attn = jnp.where(mask_expanded, attn, -jnp.inf)
    attn = nn.softmax(attn, axis=-2)
    return jnp.sum(x * attn, axis=-2)
  else:
    if mask_expanded is not None:
      assert mask is not None
      compute_dtype = jnp.result_type(x.dtype, jnp.float32)
      x_c = jnp.where(mask_expanded, x.astype(compute_dtype), 0.0)
      count = jnp.maximum(jnp.sum(mask, axis=-1, keepdims=True), 1).astype(
          compute_dtype
      )
      return (jnp.sum(x_c, axis=-2) / count).astype(x.dtype)
    return jnp.mean(x, axis=-2)


def _apply_weighted_pool(
    x: jax.Array, weights_f32: jax.Array, pool_type: str
) -> jax.Array:
  """Applies smooth nonnegative-weighted pooling over the point axis (`-2`).

  Note: `pool_type == 'max'` assumes non-negative (e.g. post-ReLU) inputs `x`,
  since zero-weight entries contribute `0.0` to `max(x * w)`.

  Args:
    x: [..., n, c] point features.
    weights_f32: [..., n] nonnegative float32 per-point weights.
    pool_type: pooling mode ('max', 'mean', 'attention', or 'l<p>').

  Returns:
    [..., c] pooled features with the same dtype as `x`.
  """
  w = weights_f32[..., None]
  x_f32 = x.astype(jnp.float32)
  denom = jnp.sum(w, axis=-2) + 1e-8
  if pool_type == 'max':
    return jnp.max(x_f32 * w, axis=-2).astype(x.dtype)
  if pool_type.startswith('l'):
    p = float(pool_type[1:])
    pooled = (jnp.sum(w * (jnp.abs(x_f32) ** p), axis=-2) / denom + 1e-8) ** (
        1.0 / p
    )
    return pooled.astype(x.dtype)
  if pool_type == 'attention':
    logits = nn.Dense(1)(x).astype(jnp.float32)
    has_weight = jnp.any(w > 0.0, axis=-2, keepdims=True)
    weighted_logits = jnp.where(
        w > 0.0,
        logits + jnp.log(jnp.maximum(w, jnp.finfo(jnp.float32).tiny)),
        -jnp.inf,
    )
    safe_logits = jnp.where(has_weight, weighted_logits, 0.0)
    attn = jnp.where(has_weight, nn.softmax(safe_logits, axis=-2), 0.0)
    attn = attn * (jnp.sum(w, axis=-2, keepdims=True) / denom[..., None, :])
    return jnp.sum(x_f32 * attn, axis=-2).astype(x.dtype)
  if pool_type == 'mean':
    return (jnp.sum(w * x_f32, axis=-2) / denom).astype(x.dtype)
  raise ValueError(f'Unsupported weighted pool_type: {pool_type!r}.')


class ConditionedLayerNorm(nn.Module):
  """Layer normalization with optional conditioning."""

  @nn.compact
  def __call__(self, x: jax.Array, cond: jax.Array | None = None) -> jax.Array:
    """Applies layer normalization, optionally conditioned on `cond`.

    Args:
      x: [b,..., c] input data
      cond: [b, c'] conditioning vector

    Returns:
      [b,..., c] normalized data
    """
    if cond is None:
      return nn.LayerNorm()(x)
    else:
      x = nn.LayerNorm(use_bias=False, use_scale=False)(x)

      # Predict bias/scale from `cond`
      bias_scale = nn.Dense(2 * x.shape[-1])(cond)
      bias_scale = jnp.expand_dims(
          bias_scale,
          axis=[i + 1 for i in range(len(x.shape) - len(bias_scale.shape))],
      )
      bias, scale = jnp.split(bias_scale, 2, axis=-1)

      # For training stability, add 1.0 s.t. the initial scale is not (expected)
      # 0.0 but 1.0 as for vanila LayerNorm.
      return x * (scale + 1.0) + bias


def _get_norm(name: str):
  if name.startswith('layer'):
    return ConditionedLayerNorm
  else:
    return lambda: lambda x, *args, **kwargs: x


@struct.dataclass
class GroupMLPConfig:
  """Config for a redisual MLP for point groups.

  Attributes:
    num_layers: number of layers
    features: number of output features
    pool_type: 'max' or 'mean' pooling
    normalizer: type of normalizer to apply before the nonlinearity
  """

  num_layers: int
  features: int
  pool_type: str
  normalizer: str


class GroupMLP(nn.Module):
  """Residual MLP for groups of points."""

  config: GroupMLPConfig

  @nn.compact
  def __call__(
      self,
      x: jax.Array,
      cond: jax.Array | None = None,
      mask: jax.Array | None = None,
  ) -> jax.Array:
    """Applies a residual MLP to every group of up to k neighbors.

    Summarizes the result with pooling.

    Args:
      x: [b, n, k, c] point group features; each of 'n' points is associated
        with 'k' neighbors
      cond: [b, c'] conditioning vector
      mask: [b, n, k] boolean mask, True for valid neighbors

    Returns:
      [b, n, feat] processed data
    """
    cfg = self.config
    norm = _get_norm(cfg.normalizer)

    for _ in range(cfg.num_layers - 1):
      x = nn.Dense(cfg.features // 2)(x)
      x = norm()(x, cond=cond)
      x = nn.relu(x)

    x = nn.Dense(cfg.features)(x)
    x = norm()(x, cond=cond)
    x = nn.relu(x)

    x = _apply_pool(x, cfg.pool_type, mask=mask)

    return x


@struct.dataclass
class LocalAggregationConfig:
  """Config for the local aggregation operation.

  Attributes:
    mlp_config: settings for the MLP to apply to evert group
    k: number of nearest neighbors for the kNN op
    skip_conn: whether to include a skip connection from anchor points
    anchor_concat: whether to concatenate anchor features to those of every
      neighbor point
    anchor_feat_offset: whether to subtract anchor features from the neighbor
      features
    radius: if set, use ball query instead of kNN; only neighbors within this
      distance are aggregated
    max_k: maximum number of neighbors for ball query; required when radius is
      set
    exclude_self: whether to drop the rank-0 self-neighbor in kNN
    coord_scale: fixed physical scale used to normalize neighbor offsets instead
      of whole-cloud max_dist
    include_dist_feat: whether to append scaled Euclidean distance and log1p
      distance to neighbor coordinate features
    include_part_feat: whether to append a cross-partition indicator (`1` when
      neighbor and anchor belong to different partitions)
  """

  mlp_config: GroupMLPConfig
  k: int = 32
  skip_conn: bool = False
  anchor_concat: bool = False
  anchor_feat_offset: bool = True
  radius: float | None = None
  max_k: int | None = None
  exclude_self: bool = False
  coord_scale: float | None = None
  include_dist_feat: bool = False
  include_part_feat: bool = False


def compute_foreign_dist(
    coord: jax.Array,
    part_id: jax.Array,
    chunk_size: int = 1024,
) -> jax.Array:
  """Computes exact S_k-invariant cross-partition nearest Euclidean distance.

  Args:
    coord: [b, n, 3] coordinates in normalized [-1, 1] units (1.0 = 10 um).
    part_id: [b, n] integer partition IDs.
    chunk_size: query chunk size along `n` to bound peak scratch memory.

  Returns:
    [b, n] float32 Euclidean distance to the nearest point with a different
    `part_id` (clamped to 2.0 when all points share one partition).
  """
  coord_f32 = coord.astype(jnp.float32)
  n = coord_f32.shape[1]
  eff_chunk = min(chunk_size, max(n, 1))
  chunks = []
  for start in range(0, n, eff_chunk):
    end = min(start + eff_chunk, n)
    q_coord = coord_f32[:, start:end, :]
    q_part = part_id[:, start:end]
    d2 = spatial.squared_distances(q_coord, coord_f32)
    same_part = q_part[:, :, None] == part_id[:, None, :]
    sentinel = jax.lax.stop_gradient(jnp.max(d2, axis=-1, keepdims=True)) + 1.0
    masked_d2 = jnp.where(same_part, sentinel, d2)
    min_d2 = jnp.min(masked_d2, axis=-1)
    all_same = jnp.all(same_part, axis=-1)
    safe_d2 = jnp.where(all_same, jnp.float32(4.0), jnp.maximum(min_d2, 0.0))
    chunks.append(jnp.sqrt(safe_d2 + 1e-12))
  return jnp.concatenate(chunks, axis=1)


class LocalAggregation(nn.Module):
  """Forms point groups around anchor points.

  Every group is processed in parallel by an MLP, the results
  of which are pooled to compute the updated features of the
  anchor points.
  """

  config: LocalAggregationConfig

  @nn.compact
  def __call__(
      self,
      feat: jax.Array,
      coord: jax.Array,
      anchor_feat: jax.Array,
      anchor_coord: jax.Array,
      cond: jax.Array | None = None,
      anchor_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      anchor_part_id: jax.Array | None = None,
  ) -> jax.Array:
    """Applies the local aggregation op.

    Args:
      feat: [b, n, c] features of all points
      coord: [b, n, 3] coordinates of all points
      anchor_feat: [b, m, c] features of anchor points
      anchor_coord: [b, m, 3] coordinates of anchor points
      cond: [b, c'] per sample conditioning vector
      anchor_idx: optional [b, m] indices of anchors in `coord` for self-masking
      part_id: optional [b, n] integer partition IDs of all points
      anchor_part_id: optional [b, m] integer partition IDs of anchor points

    Returns:
      [b, m, c] new features of anchor points
    """
    cfg = self.config

    # TODO(mjanusz): try topology-aware subsampling instead of kNN
    # Find up to k neighbors for every anchor point.
    mask = None
    if cfg.radius is not None:
      assert cfg.max_k is not None
      k_idx, mask = spatial.ball_query(
          anchor_coord, coord, cfg.radius, cfg.max_k
      )
      num_k = cfg.max_k
    elif cfg.exclude_self:
      if anchor_idx is None:
        anchor_idx = jnp.broadcast_to(
            jnp.arange(anchor_coord.shape[-2])[None, :],
            (anchor_coord.shape[0], anchor_coord.shape[-2]),
        )
      k_idx = spatial.KNN(cfg.k)(
          anchor_coord, coord, exclude_idx=anchor_idx
      )  # [b, m, k]
      num_k = cfg.k
    else:
      k_idx = spatial.KNN(cfg.k)(anchor_coord, coord)  # [b, n, k]
      num_k = cfg.k

    k_feat = batch_lookup(feat, k_idx)  # [b, n, k, c]
    if cfg.anchor_feat_offset:
      k_feat -= anchor_feat[..., None, :]
      # TODO(riegerfr, mjanusz): k_feat[:,:,0,:] is all 0, inefficient,
      # exclude anchor in KNN?

    # Add normalized distances to anchor as additional features.
    k_coord = batch_lookup(coord, k_idx)  # [b, n, k, 3]
    delta_coord = k_coord - anchor_coord[..., None, :]

    if cfg.radius is not None:
      delta_coord = delta_coord / cfg.radius
    elif cfg.coord_scale is not None:
      inv_scale = jnp.asarray(1.0 / cfg.coord_scale, dtype=delta_coord.dtype)
      delta_coord = delta_coord * inv_scale
    else:
      max_dist = jnp.max(
          jnp.linalg.norm(delta_coord, axis=-1, keepdims=True),
          axis=(-1, -2, -3),
          keepdims=True,
      )
      # Guard against 0 / 0 when every neighbor coincides with its anchor
      # (e.g. small point clouds padded with exact copies of their points).
      # Leaves the result unchanged whenever max_dist > 0.
      safe_max = jnp.maximum(max_dist, jnp.finfo(max_dist.dtype).tiny)
      delta_coord /= safe_max

    if cfg.include_dist_feat:
      scaled_dist_f32 = jnp.sqrt(
          jnp.sum(delta_coord.astype(jnp.float32) ** 2, axis=-1, keepdims=True)
          + 1e-12
      )
      new_feat = jnp.concatenate(
          [
              delta_coord.astype(k_feat.dtype),
              scaled_dist_f32.astype(k_feat.dtype),
              jnp.log1p(scaled_dist_f32).astype(k_feat.dtype),
              k_feat,
          ],
          axis=-1,
      )  # [b, n, k, c + 5]
    else:
      new_feat = jnp.concatenate(
          [delta_coord.astype(k_feat.dtype), k_feat], axis=-1
      )  # [b, n, k, c + 3]

    if cfg.include_part_feat:
      if part_id is None or anchor_part_id is None:
        raise ValueError(
            'part_id and anchor_part_id must be provided when'
            ' include_part_feat=True.'
        )
      k_part = batch_lookup(jnp.asarray(part_id)[..., None], k_idx)[..., 0]
      diff_part = (k_part != jnp.asarray(anchor_part_id)[..., None]).astype(
          k_feat.dtype
      )[..., None]
      new_feat = jnp.concatenate([new_feat, diff_part], axis=-1)

    if cfg.anchor_concat:
      # Concat the anchor (fps) features to those of every neighbor.
      new_feat = jnp.concatenate(
          [new_feat, jnp.repeat(anchor_feat[..., None, :], num_k, axis=-2)],
          axis=-1,
      )

    if mask is not None:
      new_feat = jnp.where(mask[..., None], new_feat, 0.0)

    new_feat = GroupMLP(cfg.mlp_config)(
        new_feat, cond=cond, mask=mask
    )  # [b, n, c]

    if cfg.skip_conn:
      # Skip connection from the anchor points.
      ident = nn.Dense(new_feat.shape[-1])(anchor_feat)
      new_feat = nn.relu(new_feat + ident)

    return new_feat


class SetAbstraction(nn.Module):
  """Downsamples the point set to a target size.

  Attributes:
    num_points: target number of points to downsample to
    random_seed_node: whether to use random seed nodes
    config: settings for local aggregation
    use_random_subsample: if True, use random subsampling instead of FPS
    canonical_fps_seed: if True, seed deterministic FPS at `argmin ||x||^2` for
      point-order invariance
  """

  num_points: int
  random_seed_node: bool
  config: LocalAggregationConfig
  use_random_subsample: bool = False
  canonical_fps_seed: bool = False

  @nn.compact
  def call_with_meta(
      self,
      feat: jax.Array,
      coord: jax.Array,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      d_foreign: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Applies set abstraction and returns `(feat, coord, part_id, d_foreign)`."""
    # Select anchor points via subsampling (only when actually downsampling).
    sub_idx = None
    sub_part_id = part_id
    sub_d_foreign = d_foreign
    if self.num_points >= coord.shape[-2]:
      sub_coord = coord
      sub_feat = feat
    else:
      if self.use_random_subsample:
        rng = self.make_rng('subsample')
        sub_coord, sub_idx = spatial.random_subsample_points(
            coord, self.num_points, key=rng
        )
      else:
        sub_coord, sub_idx = spatial.FPS(
            self.num_points,
            self.random_seed_node,
            canonical_seed=self.canonical_fps_seed,
        )(coord, start_idx=fps_start_idx)
      sub_feat = jnp.take_along_axis(feat, sub_idx[..., None], axis=1)
      if part_id is not None:
        sub_part_id = jnp.take_along_axis(part_id, sub_idx, axis=1)
      if d_foreign is not None:
        sub_d_foreign = jnp.take_along_axis(d_foreign, sub_idx, axis=1)

    new_feat = LocalAggregation(self.config)(
        feat,
        coord,
        sub_feat,
        sub_coord,
        cond=cond,
        anchor_idx=sub_idx,
        part_id=part_id,
        anchor_part_id=sub_part_id,
    )
    return new_feat, sub_coord, sub_part_id, sub_d_foreign

  def __call__(
      self,
      feat: jax.Array,
      coord: jax.Array,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      d_foreign: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    new_feat, sub_coord, _, _ = self.call_with_meta(
        feat,
        coord,
        cond=cond,
        fps_start_idx=fps_start_idx,
        part_id=part_id,
        d_foreign=d_foreign,
    )
    return new_feat, sub_coord


@struct.dataclass
class InvResMLPConfig:
  la_config: LocalAggregationConfig
  features: Sequence[int]
  normalizer: str


class InvResMLP(nn.Module):
  """Aggregates data and applies a residual MLP."""

  config: InvResMLPConfig

  @nn.compact
  def __call__(
      self,
      feat: jax.Array,
      coord: jax.Array,
      cond: jax.Array | None = None,
      part_id: jax.Array | None = None,
  ) -> jax.Array:
    cfg = self.config

    norm = _get_norm(cfg.normalizer)
    x = LocalAggregation(cfg.la_config)(
        feat,
        coord,
        feat,
        coord,
        cond=cond,
        part_id=part_id,
        anchor_part_id=part_id,
    )

    for f in cfg.features:
      x = nn.Dense(f)(x)
      x = norm()(x, cond=cond)
      x = nn.relu(x)

    if feat.shape[-1] != x.shape[-1]:
      feat = nn.Dense(x.shape[-1])(feat)

    x = x + feat
    x = nn.relu(x)
    return x


@struct.dataclass
class PointNeXtStageConfig:
  """Configs for a single stage of a PointNeXt network."""

  blocks: Sequence[InvResMLPConfig]
  sa_config: LocalAggregationConfig | None = None
  random_seed_node: bool = False
  downsample: int = 0
  use_random_subsample: bool = False
  canonical_fps_seed: bool = False


class PointNeXtStage(nn.Module):
  """Single stage of a PointNeXt network."""

  config: PointNeXtStageConfig

  @nn.compact
  def call_with_meta(
      self,
      feat: jax.Array,
      coord: jax.Array,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      d_foreign: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Runs the stage and returns `(feat, coord, part_id, d_foreign)`."""
    cfg = self.config

    if cfg.sa_config is not None:
      feat, coord, part_id, d_foreign = SetAbstraction(
          feat.shape[-2] // cfg.downsample,
          cfg.random_seed_node,
          cfg.sa_config,
          use_random_subsample=cfg.use_random_subsample,
          canonical_fps_seed=cfg.canonical_fps_seed,
      ).call_with_meta(
          feat,
          coord,
          cond=cond,
          fps_start_idx=fps_start_idx,
          part_id=part_id,
          d_foreign=d_foreign,
      )
    else:
      # TODO(mjanusz): Consider local per point processing here.
      # Typically used at the beginning of the network.
      pass

    for blk_cfg in cfg.blocks:
      feat = InvResMLP(blk_cfg)(feat, coord, cond=cond, part_id=part_id)

    return feat, coord, part_id, d_foreign

  def __call__(
      self,
      feat: jax.Array,
      coord: jax.Array,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      d_foreign: jax.Array | None = None,
  ) -> tuple[jax.Array, jax.Array]:
    feat, coord, _, _ = self.call_with_meta(
        feat,
        coord,
        cond=cond,
        fps_start_idx=fps_start_idx,
        part_id=part_id,
        d_foreign=d_foreign,
    )
    return feat, coord


@struct.dataclass
class PointNeXtEncoderConfig:
  stages: Sequence[PointNeXtStageConfig]
  embed_dim: int
  normalizer: str
  pos_embed_hidden: int = 3
  pos_embed_radius: bool = False
  include_foreign_dist_scalar: bool = False
  foreign_dist_scale: float = 0.01


class PointNeXtEncoder(nn.Module):
  """Encoder of PointNeXt."""

  config: PointNeXtEncoderConfig

  @nn.compact
  def _encode(
      self,
      feat: jax.Array,
      coord: jax.Array,
      *,
      collect_tuples: bool = False,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      compute_d_foreign: bool = False,
  ) -> tuple[
      jax.Array,
      jax.Array,
      jax.Array | None,
      jax.Array | None,
      list[tuple[jax.Array, jax.Array]] | None,
  ]:
    cfg = self.config

    d_foreign = None
    if cfg.include_foreign_dist_scalar or compute_d_foreign:
      if part_id is None:
        raise ValueError(
            'part_id must be provided when include_foreign_dist_scalar=True'
            ' or compute_d_foreign=True.'
        )
      d_foreign = compute_foreign_dist(coord, part_id)

    if cfg.include_foreign_dist_scalar:
      assert d_foreign is not None
      dist_scale = max(cfg.foreign_dist_scale, 1e-5)
      log_foreign = jnp.log1p(d_foreign[..., None] / dist_scale).astype(
          feat.dtype
      )
      feat = jnp.concatenate([feat, log_foreign], axis=-1)

    norm = _get_norm(cfg.normalizer)
    feat = nn.Dense(cfg.embed_dim)(feat)
    feat = norm()(feat, cond=cond)
    feat = nn.relu(feat)
    feat = feat + EmbedPos(
        cfg.embed_dim,
        hidden_features=cfg.pos_embed_hidden,
        include_radius=cfg.pos_embed_radius,
    )(coord).astype(feat.dtype)

    feat_coord_tuples = [(feat, coord)] if collect_tuples else None
    used_start_idx = False
    for stage_cfg in cfg.stages:
      stage_start_idx = None
      if (
          not used_start_idx
          and stage_cfg.sa_config is not None
          and stage_cfg.downsample > 1
      ):
        stage_start_idx = fps_start_idx
        used_start_idx = True
      stage = PointNeXtStage(stage_cfg)
      feat, coord, part_id, d_foreign = stage.call_with_meta(
          feat,
          coord,
          cond=cond,
          fps_start_idx=stage_start_idx,
          part_id=part_id,
          d_foreign=d_foreign,
      )
      if feat_coord_tuples is not None:
        feat_coord_tuples.append((feat, coord))
    return feat, coord, part_id, d_foreign, feat_coord_tuples

  def encode_with_meta(
      self,
      feat: jax.Array,
      coord: jax.Array,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      compute_d_foreign: bool = False,
  ) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Encodes points and returns `(feat, coord, part_id, d_foreign)`."""
    feat, coord, part_id, d_foreign, _ = self._encode(
        feat,
        coord,
        collect_tuples=False,
        cond=cond,
        fps_start_idx=fps_start_idx,
        part_id=part_id,
        compute_d_foreign=compute_d_foreign,
    )
    return feat, coord, part_id, d_foreign

  def __call__(
      self,
      feat: jax.Array,
      coord: jax.Array,
      return_feat_coord_tuples: bool = False,
      cond: jax.Array | None = None,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      compute_d_foreign: bool = False,
  ) -> jax.Array | Sequence[tuple[jax.Array, jax.Array]]:
    feat, _, _, _, feat_coord_tuples = self._encode(
        feat,
        coord,
        collect_tuples=return_feat_coord_tuples,
        cond=cond,
        fps_start_idx=fps_start_idx,
        part_id=part_id,
        compute_d_foreign=compute_d_foreign,
    )
    if feat_coord_tuples is not None:
      return feat_coord_tuples
    return feat


@struct.dataclass
class PointNeXtClassifierConfig:
  """Configuration settings for a PointNeXt classifier.

  Attributes:
    enc_config: encoder setitngs
    pool_type: pooling op to use (max, mean) for global pooling
    normalizer: normalizer to use (layer, '')
    features: sizes of the hidden layers of the classifier head
    num_classes: number of classes for the classifier
    pca_align: whether to align the point cloud using PCA
    num_vector_feats: number of vector features, stored in the first 3 *
      num_vector_feats elements of feats
    use_random_subsample: whether to use random subsampling instead of FPS
    post_pca_v4_augment: if True, apply random Klein-four V_4 proper 180-deg
      principal-axis sign flips after PCA alignment during training
    interface_pool_radius: if > 0, smooth normalized cross-partition distance
      threshold (`w_i = sigmoid((r - d_foreign_i) / tau)`) pooling across all
      inter-segment contact interfaces simultaneously
    interface_pool_tau: sigmoid transition width for `interface_pool_radius`
    aux_contact_head: whether to attach a train-only superpoint contact head
  """

  enc_config: PointNeXtEncoderConfig
  pool_type: str
  normalizer: str
  features: Sequence[int]
  num_classes: int
  pca_align: bool
  num_vector_feats: int
  use_random_subsample: bool = False
  post_pca_v4_augment: bool = False
  interface_pool_radius: float = 0.0
  interface_pool_tau: float = 0.03
  aux_contact_head: bool = False


class PointNeXtClassifier(nn.Module):
  """Classifier on top of PointNeXt encoder."""

  config: PointNeXtClassifierConfig

  @nn.compact
  def __call__(
      self,
      feat: jax.Array | None,
      coord: jax.Array,
      ret_pooled: bool = False,
      fps_start_idx: jax.Array | None = None,
      part_id: jax.Array | None = None,
      ret_aux: bool = False,
  ) -> (
      jax.Array
      | tuple[jax.Array, jax.Array]
      | tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]
  ):
    """Classifies a batch of 3D point clouds.

    Args:
      feat: optional [b, n, c] per-point features (defaults to zeros if None).
      coord: [b, n, 3] per-point XYZ coordinates.
      ret_pooled: if True, return `(x_pooled, logits)`.
      fps_start_idx: optional [b] seed indices for the first downsampling FPS.
      part_id: optional [b, n] integer segment/partition IDs.
      ret_aux: if True, return `(logits, (aux_logits, b_coord, coord))` where
        `aux_logits` are [b, m] bottleneck superpoint contact logits, `b_coord`
        are [b, m, 3] bottleneck superpoint coordinates, and `coord` are the
        [b, n, 3] post-PCA/post-V4 full-resolution coordinates.

    Returns:
      `logits` ([b, num_classes]), `(x_pooled, logits)` when `ret_pooled=True`,
      or `(logits, (aux_logits, b_coord, coord))` when `ret_aux=True`.
    """
    cfg = self.config
    if feat is None:
      feat = jnp.zeros((coord.shape[0], coord.shape[1], 1))

    if cfg.pca_align:
      coord, feat = spatial.pca_align(coord, feat, cfg.num_vector_feats)
      if cfg.post_pca_v4_augment and self.has_rng('dropout'):
        v4_rng = self.make_rng('dropout')
        signs_xy = jnp.where(
            jax.random.bernoulli(v4_rng, 0.5, shape=(coord.shape[0], 1, 2)),
            1.0,
            -1.0,
        )
        sign_z = signs_xy[..., :1] * signs_xy[..., 1:2]
        v4_signs = jnp.concatenate([signs_xy, sign_z], axis=-1).astype(
            coord.dtype
        )
        coord = coord * v4_signs
        vec_dim = 3 * cfg.num_vector_feats
        if vec_dim > 0:
          feat_vec = feat[..., :vec_dim].reshape(
              feat.shape[0], feat.shape[1], cfg.num_vector_feats, 3
          )
          feat_vec = (
              feat_vec * v4_signs[:, :, None, :].astype(feat.dtype)
          ).reshape(feat.shape[0], feat.shape[1], vec_dim)
          feat = jnp.concatenate([feat_vec, feat[..., vec_dim:]], axis=-1)

    if cfg.interface_pool_radius > 0.0 and part_id is None:
      raise ValueError(
          'part_id must be provided when interface_pool_radius > 0.'
      )

    b_feat, b_coord, _, b_d_foreign = PointNeXtEncoder(
        cfg.enc_config
    ).encode_with_meta(
        feat,
        coord,
        fps_start_idx=fps_start_idx,
        part_id=part_id,
        compute_d_foreign=cfg.interface_pool_radius > 0.0,
    )
    pooled_parts = [_apply_pool(b_feat, cfg.pool_type)]

    if cfg.interface_pool_radius > 0.0:
      assert b_d_foreign is not None
      iface_tau = max(cfg.interface_pool_tau, 1e-4)
      iface_w = jax.nn.sigmoid(
          (cfg.interface_pool_radius - b_d_foreign.astype(jnp.float32))
          / iface_tau
      )
      pooled_parts.append(
          _apply_weighted_pool(b_feat, iface_w, cfg.pool_type)
      )

    aux_logits = None
    if cfg.aux_contact_head:
      aux_h = nn.gelu(nn.Dense(64, name='aux_contact_hid')(b_feat))
      aux_logits = nn.Dense(1, name='aux_contact_out')(aux_h)[..., 0]

    if cfg.interface_pool_radius > 0.0:
      x = jnp.concatenate(pooled_parts, axis=-1)
      x = nn.LayerNorm(dtype=x.dtype, name='readout_ln')(x)
    else:
      x = pooled_parts[0]
    x_pooled = x

    norm = _get_norm(cfg.normalizer)
    # Classification head.
    for num_features in cfg.features:
      x = norm()(x)
      x = nn.Dense(num_features)(x)
      x = nn.relu(x)

    # Final projection.
    x = nn.Dense(cfg.num_classes)(x)
    if ret_aux:
      if ret_pooled:
        raise ValueError(
            'ret_aux=True and ret_pooled=True are mutually exclusive.'
        )
      if aux_logits is None:
        raise ValueError('ret_aux=True requires aux_contact_head=True.')
      return x, (aux_logits, b_coord, coord)
    return x if not ret_pooled else (x_pooled, x)
