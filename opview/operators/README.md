# opview/operators

Fixed, parameter-free maps from microvolt EEG `x_uv [B, C, T]` at 256 Hz to the input
coordinates and auxiliary targets of the five views. Nothing here is trained or fitted. The view
models in `opview/models` call them for their inputs and band-power targets,
`opview/features/operator_blocks.py` calls them for the operator (O) arm, and
`opview/pretrain/statistics.py` calls them when it fits target statistics. Everything except
`scalp_harmonics.py` first divides by ten (µV/10).

## Files
| File | What it does (one line) |
|---|---|
| `amplitude.py` | µV → µV/10, with input checks |
| `lags.py` | Dynamics input: level plus causal lag differences |
| `spectral.py` | patch rFFT, causal log band power (retention targets), whole-window frequency operator, phase coherence |
| `cross_spectral.py` | Relation operator: reference-free anchor projection, band-mean Welch cross-spectra per atom |
| `scalp_harmonics.py` | Projective operator: degree-1–3 spherical-harmonic chart, 16-sample projector tokens |
| `__init__.py` | package docstring only |

## amplitude.py
`amplitude_coordinates(x_uv) -> x_uv / 10`. Raises unless the input is a non-empty floating `[B, C, T]` tensor.

## lags.py
Input coordinates of the Dynamics view.
- `causal_difference_coordinates(x_uv [B,C,T], lags=LAGS) -> fields [B,C,1+L,T], valid [1+L,T]`.
- Field 0 is the level x/10; field 1+i is the past-only difference x[t] − x[t − l_i] (µV/10), `LAGS = (1, 2, 4, …, 128)` samples (3.9 ms to 0.5 s).
- The first l samples of lag l have no past: they are 0 and `valid=False`. A lag ≥ T raises.
- Used by `models/dynamics.py` (tokens, target validity), `features/operator_blocks.py`, `pretrain/statistics.py`.

## spectral.py
Spectral coordinates shared by Frequency and by every band-power retention target.
- `rfft_patch_coordinates(x [B,C,T], patch_size, sample_rate_hz=256, max_frequency_hz=None) -> PatchSpectrum(real, imag [B,C,N,F], frequencies_hz [F], patch_starts_samples [N])`: non-overlapping patches (T must be a multiple of the patch), `rfft(norm="ortho")`, bins 0 … ⌊f_max·P/256⌋ inclusive (DC kept; callers drop it). With f_max = 75 Hz: 76/151/301 bins for P = 256/512/1024.
- `causal_log_band_power(x_uv, patch_samples=P, window_samples=W) -> log_power [B,C,N,5], valid [N]`: N = T//P; token j gets the periodic-Hann periodogram 2|X|²/(256·Σw²) of x/10 over the W samples ending on its last sample, averaged over the rFFT bins of each band [1,4), [4,8), [8,13), [13,30), [30,75) Hz (`retention_band_matrix`), floored at 1e-12, natural log. Units (µV/10)²/Hz.
  - The first W/P − 1 tokens have no full window: value log(1e-12), `valid=False`. N ≤ W/P − 1 raises.
  - float32, `no_grad`, autocast off; frames are processed in chunks of ≤ 2²² elements, which fixes the float32 rounding.
  - Callers: Waveform (P = W = 256, on 10·z of the RMS-normalised signal), Dynamics (P = 16, W = 512); `channel_mean_log_band_power` (mean of the logs over channels, `[B,N,5]`): Projective (P = 16, W = 512), Relation (P = W = atom).
- `relative_phase(spectrum) -> [B,C,N,F−1,2]`: unit phasors of the non-DC bins rotated by the conjugate direction of their channel-mean phasor (norm clamped at 1e-3); per bin the channel mean of the real part is then the resultant length.
- `frequency_operator(x_uv) -> [B,C,F,3]` for T ∈ {256, 512, 1024} only: one orthonormal rFFT atom of x/10, F = 75·T/256 non-DC bins ≤ 75 Hz, channels `log1p(|X|²)`, relative phasor real, imaginary. Only the tests call it; `features/operator_blocks.py` has a copy without the length restriction.
- `phase_coherence(operator [B,C,F,3]) -> float32 [B,F]`: channel mean (float64) of the rotated real part.

## cross_spectral.py
Relation operator: one complex K × K cross-spectral density per atom and band.
- Supports s ∈ {1, 2, 4} s; `support_config(s, max_anchors=12)` gives atom s·256 samples, atom hop s·128, Welch segment 0.5/1/4 s with 50 % overlap (M = 3/3/1 segments per atom), and the anchor cap min(max_anchors, fewest bins in a band × M) = 3/9/14 with `max_anchors=14` (the model config).
- Bands `RELATION_BANDS_HZ`: [0.5,4), [4,8), [8,13), [13,30), [30,45), [45,75] Hz (last closed).
- `anchor_basis(xyz [C,3], K) -> W [C,K]` float64: Gaussian RBFs exp(−½(‖u − a_k‖/0.45)²) of the unit electrode directions u around K `fibonacci_anchors` (upper hemisphere, z from 1 down to 0.1), centred over channels, rank K and condition ≤ 1e8 required (else `ValueError`), then whitened twice: WᵀW = I and 1ᵀW = 0 (independent of the reference).
- `derivation_basis(endpoint_xyz [E,3], incidence [C,E], anchors) -> [C,K]`: for signed derivations without point positions (each row +1/−1 endpoints): polar factor UVᵀ of B·Φ(endpoints), K = min(anchors, rank B).
- `relation_operator(x_uv, xyz | None, config, measurement=None) -> {csd [B,P,6,K,K] complex128, valid [B,P,6], atom_start_samples [P], tail_uncovered_samples}`:
  1. atoms of s·256 samples at hop s·128, P = 1 + (T − atom)//hop (T < atom and non-finite input raise; no padding);
  2. project x/10 (float64) onto W; K = min(cap, C − 1) on point montages (C ≥ 3);
  3. `welch_band_csd`: constant detrend, periodic Hann, scale 1/√(256·Σw²), ×√2 on non-DC, non-Nyquist bins, mean of X·Xᴴ over segments and the band's bins, Hermitised: a one-sided density in (µV/10)²/Hz.
- `ridge_validity`: a band is valid when its CSD is finite with trace > 1e-12 (positive definiteness after the ridge 1e-3·trace/K then always holds).
- `waveform_atoms(x, config) -> [B·P, C, atom]`, batch-major (row b·P + p).
- Used by `models/relation.py`, `features/operator_blocks.py`; `fibonacci_anchors` also by `features/export.py`.

## scalp_harmonics.py
Projective operator: the direction of each sample's scalp map in a 15-d harmonic chart, pooled into 16-sample tokens. Works on raw µV (no /10).
- `real_scalp_harmonics(xyz) -> [C,15]` float64: real spherical harmonics of degrees 1–3 (orthonormal on the unit sphere) at the electrode directions.
- `resolve_chart(xyz) -> ScalpChart`: columns centred over channels (Y_c). Exact chart when C ≥ 16, rank 15 and condition ≤ 1024: analysis A = pinv(Y_c) `[15,C]`. Otherwise (C ≥ 4) the ridge chart A = (G + 0.1·diag(G_ii·l(l+1)/8))⁻¹Y_cᵀ, G = Y_cᵀY_c, with resolution diagonal R = diag((G+Λ)⁻¹G) clamped to [0,1]. Duplicate directions raise.
- `harmonic_directions`: average reference (float64); coefficients c = A·x [B,15,T] (ridge chart: divided by max(R, 0.05)); chart RMS = ‖c‖/√(4π), the RMS over the sphere of the fitted field in µV; direction θ = c/‖c‖. A sample is valid iff GFP = ‖x‖/√C > 2 µV, ‖UUᵀx‖² ≥ 0.8‖x‖², and the projection and the coefficients exceed 64·eps·max(C,15) relative floors.
  - `orthonormal_sensor_basis` U holds all min(C,15) columns of a thin SVD (not only the rank), so for C ≤ 15, and for a full-rank 16-channel chart, UUᵀ is the identity on average-referenced data and the 80 % test never fails.
- `aggregate_tokens`: non-overlapping 16-sample tokens (62.5 ms, trailing samples dropped); Q = Σ wθθᵀ / Σ w with w = RMS²·valid; `projector_vector` = upper triangle of Q with off-diagonals ×√2 (120-d, a Frobenius isometry); `log_chart_rms` = ½·log(mean RMS² over valid samples); a token is valid iff it holds a valid sample; invalid tokens are 0.
- `scalp_state_tokens(x_uv, xyz, chart=None) -> ScalpStateTokens(projector_vector [B,N,120], log_chart_rms [B,N], valid [B,N])`, float64.
- Used by `models/projective.py` (targets, charts cached per montage), `features/operator_blocks.py`, and through the model by `pretrain/statistics.py`.
