// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Strategy for selecting multi-tensor contraction order in `einsum_path` / `einsum`.
#derive(Eq, @debug.Debug)
pub(all) enum PathStrategy {
  /// Fast greedy minimum-cost pair selection.
  Greedy
  /// Exact branch-and-bound FLOPs optimization for small/medium networks.
  BranchAndBound
}

///|
/// Shared configuration for tensor execution, printing, and contraction path planning.
///
/// Arbitrated via `@moonknob.Merge` following `Preset < Config < Flat` precedence.
#derive(Eq, @debug.Debug)
pub(all) struct VecConfig {
  /// Use `v128` SIMD fast paths when buffers are contiguous and owned.
  use_simd : Bool
  /// Contraction path optimization strategy for `einsum` with 3+ operands.
  einsum_strategy : PathStrategy
  /// Maximum operand count allowed for exact `BranchAndBound` before falling back to `Greedy`.
  exact_path_limit : Int32
  /// Default floating-point dtype for untyped factory functions.
  default_dtype : DType
}

///|
/// Default `VecConfig` preset.
pub fn VecConfig::preset() -> VecConfig {
  {
    use_simd: true,
    einsum_strategy: Greedy,
    exact_path_limit: 8,
    default_dtype: F64,
  }
}

///|
/// Resolves a `VecConfig` from optional preset/config record and flat parameter overrides.
#callsite(autofill(loc))
pub fn VecConfig::resolve(
  config? : VecConfig,
  use_simd? : Bool,
  einsum_strategy? : PathStrategy,
  exact_path_limit? : Int32,
  default_dtype? : DType,
  wins~ : @moonknob.Wins = Extra,
  loc~ : SourceLoc,
) -> VecConfig {
  ignore(loc)
  let base = match config {
    Some(c) => c
    None => VecConfig::preset()
  }
  let m = @moonknob.Merge::new(wins)
  {
    use_simd: m.pick("use_simd", base.use_simd, use_simd),
    einsum_strategy: m.pick(
      "einsum_strategy",
      base.einsum_strategy,
      einsum_strategy,
    ),
    exact_path_limit: m.pick(
      "exact_path_limit",
      base.exact_path_limit,
      exact_path_limit,
    ),
    default_dtype: m.pick("default_dtype", base.default_dtype, default_dtype),
  }
}
