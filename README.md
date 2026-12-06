# Road Lane Line Detection (MATLAB)

Classical computer vision that finds and tracks the left and right lane boundaries in forward-facing driving video, then draws them back onto every frame with the drivable region shaded between them. No machine learning and no training data: every step is an image-processing operation you can inspect.

Final project for **ENGS 111: Digital Image Processing**, Thayer School of Engineering at Dartmouth (June 2026).

**[Read the full report (PDF)](docs/ENGS111_Lane_Detection_Report.pdf)**

![One frame after each stage of the pipeline](media/stages.png)
<sub>Illustration from the final presentation: one frame shown after each of the three stages.</sub>

## What it does

- **Input:** ordinary dashcam video from a single forward-facing RGB camera, processed one frame at a time.
- **Output:** the same video with the left and right lane boundaries drawn as red curves, the drivable region shaded green, and a frame counter.
- **Holds steady on hard frames:** follows gentle curves, keeps a dashed or briefly hidden line on screen, and rejects single-frame glitches caused by shadows, guardrails or other vehicles.

## How it works

<img src="media/pipeline.png" alt="Pipeline flowchart" width="420" align="right">

The pipeline has two halves: per-frame **detection** finds lane evidence in one image, and cross-frame **tracking** turns a sequence of noisy estimates into a stable overlay.

**Stage 1: see the road clearly**
- Resize each frame to 540 px tall and convert to grayscale.
- CLAHE (contrast-limited adaptive histogram equalization) lifts local contrast tile by tile, so markings in shadow or on faded paint reappear without amplifying noise.
- Gaussian smoothing (σ = 1.4) removes pixel noise before edge detection.

**Stage 2: find the lane pixels**
- Canny edges (hysteresis thresholds 0.04 and 0.14) find sharp intensity transitions.
- HSV color masks pick out white and yellow paint, cleaned up with morphology.
- The two cues are fused: keep edges that are also lane-colored, plus the outline of the color mask itself, so faded paint that is too weak for Canny still counts.
- A trapezoidal region of interest throws away the sky, trees and roadside.

**Stage 3: from points to a stable lane**
- The Hough transform (ρ = x cos θ + y sin θ) recovers straight segments; slope and position filters sort them into left and right and drop the rest.
- Each boundary is fitted as a quadratic, x = a·t² + b·t + c, in a normalized vertical coordinate t ∈ [0, 1]. Fitting x as a function of y avoids infinite slopes on near-vertical lanes, and normalizing t keeps least squares well conditioned.
- A line fit first rejects outlier points (residual above max(25 px, 2σ)). The quadratic is used only with at least 6 points spanning 35% of the region; otherwise it falls back to a straight line.

<br clear="right">

<p align="center">
  <img src="media/clahe.png" alt="CLAHE: split into tiles, then equalize each" width="49%">
  <img src="media/roi.png" alt="Trapezoidal region of interest" width="49%"><br>
  <sub>Left: CLAHE equalizes tile by tile with a clip limit. Right: the trapezoidal region of interest, corners as fractions of frame width W and height H.</sub>
</p>

<p align="center">
  <img src="media/curve-fit.png" alt="Straight-line fit versus quadratic fit on the same Hough points" width="720"><br>
  <sub>Same Hough points: a straight fit (red) cuts across the bend, a quadratic (green) follows it.</sub>
</p>

### The tracking layer

On video, a new fit is only trusted if it passes two gates, and it is smoothed before it is drawn:

| Mechanism | What it does | Failure it prevents |
|---|---|---|
| **Plausibility gate** | Rejects fits that are too curved, too slanted, off-screen or on the wrong side | Wild fits when a shadow or vehicle edge out-votes the lane |
| **Consistency gate** | Rejects a fit whose bottom position jumps more than 6% of the frame width, a tolerance that grows the longer the line has been lost | Single-frame jumps that make the overlay "freak out" |
| **Exponential smoothing** | C<sub>t</sub> = 0.8·C<sub>t−1</sub> + 0.2·Ĉ<sub>t</sub> over the whole curve | Flicker |
| **Lost-track timeout** | Drops a line after 12 frames without a good detection, then re-acquires it cleanly | Stale lines lingering on screen |
| **Partner fallback** | Predicts a missing boundary as a parallel copy of the other one, offset by the running lane-width estimate | A dashed or briefly hidden side collapsing |

The lane-width estimate only updates on frames where both sides were genuinely detected, so the fallback stays trustworthy.

## Results

Compared with an earlier version that fitted one straight line with no temporal gating, the quadratic fit fixed the geometry on bends, and the tracking layer removed the flicker and the sudden jumps. That was the single largest improvement in perceived quality: **for video, stability came from accepting and smoothing estimates at the model level, not from per-pixel tuning.**

| Scenario | Observed behavior | Rating |
|---|---|---|
| Straight road, good light | Accurate and stable; the drivable region tracks cleanly | Excellent |
| Gentle curve | The quadratic model follows the bend | Good |
| Dashed markings | The fallback sustains the dashed side | Good |
| Shadows / faded paint | Gating holds steady; occasional brief loss | Fair |
| Sharp curve / junction | The low-order model and parallel fallback strain | Limited |
| Night / glare / heavy occlusion | Out of scope; color cues break down | Poor |

The report also sets out a reproducible protocol for numbers beyond visual inspection: detection rate against hand-annotated frames, and lateral stability as the mean frame-to-frame change in each boundary's bottom position.

## Run it

Requirements: MATLAB with the **Image Processing Toolbox** and **Computer Vision Toolbox**.

1. Put a forward-facing driving clip next to `lane_detection_video.m`.
2. Set `inputVideoName` at the top of the script to your clip's file name.
3. Run the script. It shows each frame as it goes and writes `lane_detection_output.mp4`.

Every tunable value (smoothing α, jump tolerance, timeout, plausibility limits) sits in the **Settings** block at the top of the script.

| Parameter | Default | Effect of increasing |
|---|---|---|
| Smoothing `alpha` | 0.80 | Calmer overlay, slower reaction to real changes |
| Jump tolerance `P.jumpTolFrac` | 0.06 | Tolerates more motion, admits more spurious jumps |
| Lost-track timeout `MAX_LOST` | 12 frames | Holds a line through longer dropouts, risks staleness |
| Canny thresholds | [0.04 0.14] | Fewer, stronger edges; very high values lose faded paint |
| CLAHE clip limit | 0.005 | Brighter shadows and faded paint, more amplified noise |

No video is included in this repository.

## Limitations and next steps

Because it relies on visible geometry and color rather than a learned prior, the method degrades at night, in glare and heavy weather, under heavy occlusion, and on sharp curves. Next steps from the report:

- A bird's-eye (inverse-perspective) view with sliding-window polynomial fitting for sharp curves
- Color thresholds that adapt to lighting
- A Kalman or particle filter in place of the heuristic gates
- A learning-based front end for night, glare and occlusion
- Lane curvature and lateral offset estimates to feed a lane-keeping controller

## Repository layout

```
lane_detection_video.m                  full pipeline (detection, fitting, tracking, rendering)
docs/ENGS111_Lane_Detection_Report.pdf  final report with method, analysis and references
media/                                  figures used in this README
```

## Key references

- J. Canny, "A Computational Approach to Edge Detection," IEEE TPAMI, 1986.
- R. O. Duda and P. E. Hart, "Use of the Hough Transformation to Detect Lines and Curves in Pictures," CACM, 1972.
- M. Aly, "Real Time Detection of Lane Markers in Urban Streets," IEEE Intelligent Vehicles Symposium, 2008.
- R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., 2018.

The full list is in the report.

---

Michael Dang · [michaeldang.me](https://michaeldang.me) · [LinkedIn](https://www.linkedin.com/in/michaeldang1)
