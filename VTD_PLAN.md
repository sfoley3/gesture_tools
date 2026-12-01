# Vocal Tract Distance (VTD) from SAM2 masks — `src/extract_vtd.py`

> **Current method: `--grid-method static`** (default when the config does not set
> `grid_method`). The sections below the next heading describe the older per-frame
> wall-tracing methods (`arc`, `midline`, `fixed`), which are still available.

## Static per-speaker grid (`grid_method = "static"`)

The grid is built once per speaker. Per frame it only translates with the slowly
tracked head; otherwise only the boundary positions *along* each line change.

**Stage A, once per speaker (`build_speaker_reference`)**

1. Each clip is aligned to the speaker by one translation, estimated by
   cross-correlating the time-averaged rigid masks (`upper lip - palate` +
   `pharyngeal wall`).
2. Every region is averaged over all aligned frames into an occupancy map (fraction
   of frames a pixel is tissue). Its 0.5 level is the temporal median of the mask.
3. The reference roof and floor are traced on those median masks (`_roof_airway`,
   `_floor_airway`), starting at the lip aperture.
4. The posterior end is a fixed point on the time-averaged pharyngeal wall, level
   with the bottom of the tongue's back edge that is present in `term_pct`% of
   frames (default 90). It no longer depends on a per-frame mask extent.
5. The tract is split at the median velum centroid; `n` interior gridlines per cavity
   are placed evenly along each cavity midline, perpendicular to it
   (`_cavity_gridlines`). Saved as `grid.npz` (origins `O`, normals `N`, reference
   crossings, per-clip shifts).

**Stage B, per frame (`measure_static`)**

Head position: each frame's rigid masks (palate + pharyngeal wall) are
cross-correlated with the speaker reference; that translation, low-passed in time
(`roof_sigma`, default 5 frames), moves the gridline origins. It is saved as `head
(T, 2)` in `lines/{basename}.npz`.

Each mask is blurred by 0.7 px and sampled every 0.2 px along each gridline, so
boundaries are sub-pixel. Going from roof to floor on a line:

- floor `f` = first tongue / lower-lip-jaw tissue;
- roof `r` = the palate / pharyngeal-wall edge of this frame's own mask on that
  line, low-passed in time per line (5-frame median, then Gaussian `roof_sigma`). Slow
  head lift or tilt passes through; frame-to-frame SAM2 flicker does not. The velum is
  taken per frame (after the existing dropout repair) and is used where it hangs below
  that edge.
- Line 0 is the lip aperture, not a gridline measurement: the smallest gap between
  the upper-lip and lower-lip masks within 8 px of the lip gridline origin
  (`_lip_aperture`), measured sub-pixel along the closest pair. It reaches 0 at
  closure wherever the lips meet. Its two points are NOT the closest pair (which
  jumps along the lip surface): they sit on the fixed lip gridline, centred on its
  origin and `VTD` apart, so the lip anchor is as fixed as the other anchors.
- On a velar line with no velum on it in that frame, the roof stays at the reference
  roof instead of receding into the velopharyngeal port.
- If no floor tissue is found within 6 px beyond the reference floor (e.g. the tongue
  tip has left a front line), `f` saturates there and the frame is flagged.
- `r(t)` and `f(t)` on each line get a `vtd_median`-frame temporal median (default 3).
- Roof and floor are then lightly smoothed along the tract (Gaussian over
  neighbouring gridlines, `line_sigma`, default 0.6 lines; 0 = off). The smoothing
  fades out where the raw gap is under 1 px, so a constriction on one line is not
  averaged open by its neighbours. The lip line is excluded.

`VTD = f - r` (0 = contact). `lines/{basename}.npz` also holds `valid (T, L)`: False
where the floor saturated, or on velar lines of frames whose velum was repaired.

Tests: `tests/test_static_grid.py` (synthetic tract with palate flicker, a shifted
clip and a slow head lift).

## Older methods

Measures the airway width across the whole vocal tract by tracing **two walls**
from the SAM2 tissue masks and measuring the distance between them along `L`
grid lines. Deliberately simple: **no lingual origin, no semipolar / Proctor
grid, no larynx.** Just two lines and the distances between them.

## Masks

Five segmented regions (case-insensitive substring match):
`upper lip - palate`, `lower lip - jaw`, `tongue`, `velum`, `pharyngeal wall`.
There is **no larynx/glottis mask**.

Face-left convention: front of mouth = low x (left), back/pharynx = high x
(right), roof = low y (top), floor = high y (bottom).

## The two lines (per frame)

**Roof (upper wall)** — one continuous line, front → back:

1. bottom (airway-facing) edge of `upper lip - palate` (lips → hard palate)
2. straight bridge → bottom edge of `velum`
3. straight bridge from the **velum's bottom-right point to its closest point on
   the pharyngeal wall**
4. pharyngeal-wall (airway-facing / left) edge from that junction **down to the
   bottom** — the wall is *not* traced upward past the junction, and its bottom
   horizontal curl is trimmed.

The velum is included and joined gracefully to both the palate and the wall with
straight bridges, so there are no loop-arounds — one direct line from the lips to
the near-bottom of the pharyngeal wall.

**Floor (lower wall)** — one continuous line, front → back:

1. top (airway-facing) edge of `lower lip - jaw`
2. straight bridge to the tongue's front (left-most) point
3. tongue **upper surface** via the existing contour method
   (`extract_upper_contour`: split the tongue contour at the jaw junction and
   the root, keep the upper path) down to the tongue root.

## Mask smoothing

Because staircase pixelation inflates distances, each mask is anti-alias
smoothed before tracing: keep the largest component, upsample `--upscale`× with
cubic interpolation, Gaussian blur (`--pre-sigma`), threshold at 0.5. Edges are
traced on the upscaled mask and divided back to original resolution; the
assembled line is lightly Gaussian-smoothed along its path (`--sigma-path`).

## VTD

Both walls are arc-length resampled to `L = --n-gridlines` corresponding points
(front → back); `VTD[t, l] = ‖roof_l − floor_l‖`. Because both lines follow the
tract, connecting equal-arc-length points makes the grid follow the natural
bend. The anterior-most line is the lip aperture; the **posterior-most line
connects the tongue root/bottom to the pharyngeal wall** — the requested
posterior endpoint. Per-speaker global min-max per grid line gives the
normalized `[0,1]` VTD (0 = max constriction), aggregated into `(L, bins)`
histograms (Shi 2024 style).

## Outputs — `{data_dir}/[spk/]vtd/`

```
pts/{basename}.npy    (T, L)      raw VTD in pixels
norm/{basename}.npy   (T, L)      per-speaker min-max normalized
hist/{basename}.npy   (L, bins)   per-gridline histogram of normalized VTD
lines/{basename}.npz  roof,floor  (T, L, 2) resampled wall points (QA)
diagnostic/{spk}_frame.png        one MRI frame + masks + lines + VTD points
diagnostic/{basename}_vtd.mp4     per-frame MRI overlay (--n-videos videos)
```

Both diagnostics render **over the MRI frame** with translucent masks, the roof
line (green), floor line (red), grid lines (cyan) and VTD points (yellow). If a
video is missing they fall back to a blank canvas.

## CLI

```
conda run -n myenv python src/extract_vtd.py [--spk N ...] \
    --n-gridlines 40 --n-videos 5 --bins 20 \
    --upscale 8 --pre-sigma 1.5 --sigma-path 1.5
```

Config keys mirror the other scripts (`data_dir`, `spk_base`, `video_dir`,
`n_diagnostic`) plus `n_gridlines`, `n_bins`, `upscale`, `pre_sigma`,
`sigma_path`. Registered as `extract-vtd` in `pyproject.toml`.

## Validation

Verified on synthetic masks: parallel-line VTD is constant and exact; the roof
reaches the pharyngeal wall and the floor reaches the tongue root; VTD has `L`
finite lines with no gaps; per-speaker normalization is in `[0,1]`; and the
diagnostic image/video render the two lines, grid and points over the frame.

## Follow-ups

- Shared arc-tracing helpers are duplicated inside `extract_vtd.py` to avoid
  disturbing the other scripts; factoring them into a `mask_geometry.py` is a
  clean follow-up.
- Correspondence is by equal arc length. If tract-normal pairing is preferred in
  curved regions, a midline-perpendicular variant can be added behind a flag.
