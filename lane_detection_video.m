%% ENGS 111 Project: Road Lane Line Detection on Video (Robust)
% Michael Dang
%
% Classical lane detection applied frame-by-frame to a video, with a
% robustness layer that decides WHICH detections to trust so the lane
% overlay stops jumping around on hard clips.
%
% Pipeline: grayscale + local contrast (CLAHE) -> Gaussian smoothing ->
% Canny edges + HSV color segmentation (+ morphological boundary) ->
% trapezoidal ROI -> Hough Transform -> slope/location filtering ->
% denser point sampling -> robust 2nd-order curve fit ->
% plausibility + temporal-consistency gating -> smoothing -> draw.
%
% New in this version (still all ENGS 111 material):
%   A. Denser point sampling along each Hough segment -> lower-variance fits
%   B. PLAUSIBILITY checks: reject fits that are nearly horizontal, on the
%      wrong side, off-screen, or absurdly curved
%   C. TEMPORAL CONSISTENCY gate: reject a fit that jumps too far from the
%      recent estimate (the main cause of "freaking out")
%   D. LOST-TRACK timeout: stop drawing a stale line after it has been
%      un-detectable for too long, then cleanly re-acquire
%   E. One-side-from-the-other FALLBACK: if only one boundary is found,
%      predict the other from the last known lane width (handles dashed /
%      occluded sides without the overlay collapsing)

clear; close all; clc;

%% Input and output video names

inputVideoName  = 'nD_1.mp4';      % <-- change to your input video
outputVideoName = 'lane_detection_output.mp4';

vid = VideoReader(inputVideoName);

writer = VideoWriter(outputVideoName, 'MPEG-4');
writer.FrameRate = vid.FrameRate;
open(writer);

%% Settings (everything tunable is here)

alpha         = 0.80;   % temporal smoothing (1 = very smooth/slow, 0 = jittery/fast)
nCurveSamples = 20;     % points used to draw each curved lane
segSampleK    = 5;      % points sampled along each Hough segment
MAX_LOST      = 12;     % frames a line may persist after detection is lost

% Plausibility / consistency thresholds, as fractions of frame width.
P.jumpTolFrac      = 0.06;   % max bottom-x change per frame to accept a fit
P.curvatureMaxFrac = 0.60;   % max |a| (bend) allowed
P.slantMaxFrac     = 0.85;   % max horizontal travel over the ROI height
P.xBottomPad       = 0.25;   % how far off-screen a bottom intercept may sit
P.sideLeftMaxFrac  = 0.70;   % left lane bottom-x must be left of this
P.sideRightMinFrac = 0.30;   % right lane bottom-x must be right of this
P.minWidthFrac     = 0.15;   % plausible lane-width band (bottom of frame)
P.maxWidthFrac     = 1.10;

% Lane state carried between frames: quadratic coefficients [a b c] for
% x = a*t^2 + b*t + c, t = normalized vertical position (0 bottom, 1 top).
prevLeftCoeffs  = [];
prevRightCoeffs = [];
leftLost  = 0;          % frames since last accepted left detection
rightLost = 0;
laneWidthBottom = [];   % running estimate of lane width at the frame bottom

frameNum = 0;

%% Process video frame by frame

while hasFrame(vid)

    frameNum = frameNum + 1;

    I = readFrame(vid);
    I = imresize(I, [540 NaN]);          % consistent processing size
    [rows, cols, ~] = size(I);

    %% Step 1: Grayscale + local contrast enhancement (CLAHE)   [Notes 03]
    grayImg = rgb2gray(I);
    grayImg = adapthisteq(grayImg, 'ClipLimit', 0.005, 'NumTiles', [8 8]);

    %% Step 2: Gaussian smoothing
    smoothImg = imgaussfilt(grayImg, 1.4);

    %% Step 3: Canny edge detection
    edgeImg = edge(smoothImg, 'Canny', [0.04 0.14]);

    %% Step 4: HSV color thresholding for white / yellow markings
    hsvImg = rgb2hsv(I);
    H = hsvImg(:,:,1);
    S = hsvImg(:,:,2);
    V = hsvImg(:,:,3);

    whiteMask  = V > 0.72 & S < 0.28;
    yellowMask = H > 0.08 & H < 0.18 & S > 0.30 & V > 0.35;
    laneColorMask = whiteMask | yellowMask;

    laneColorMask = bwareaopen(laneColorMask, 30);
    laneColorMask = imclose(laneColorMask, strel('disk', 3));
    laneColorMask = imdilate(laneColorMask, strel('disk', 2));

    %% Step 5: Trapezoidal region of interest
    bottomLeft  = [round(0.00 * cols), rows];
    bottomRight = [round(1.00 * cols), rows];
    topRight    = [round(0.62 * cols), round(0.45 * rows)];
    topLeft     = [round(0.38 * cols), round(0.45 * rows)];

    xMask = [bottomLeft(1), topLeft(1), topRight(1), bottomRight(1)];
    yMask = [bottomLeft(2), topLeft(2), topRight(2), bottomRight(2)];
    roiMask = poly2mask(xMask, yMask, rows, cols);

    %% Step 6: Combine edges, color, and ROI                    [Notes 07]
    colorEdges  = laneColorMask & ~imerode(laneColorMask, strel('disk', 1));
    maskedEdges = ((edgeImg & laneColorMask) | colorEdges) & roiMask;
    maskedEdges = bwareaopen(maskedEdges, 15);

    %% Step 7: Hough Transform
    [HoughMat, theta, rho] = hough(maskedEdges);
    peaks = houghpeaks(HoughMat, 25, 'Threshold', 0.18 * max(HoughMat(:)));
    lines = houghlines(maskedEdges, theta, rho, peaks, ...
        'FillGap', 70, 'MinLength', 35);

    %% Step 8: Filter Hough segments into left / right point sets
    % (A) Sample several points ALONG each accepted segment, not just the
    %     two endpoints, so the curve fit has more support and varies less.
    leftPoints  = [];
    rightPoints = [];

    for i = 1:length(lines)
        p1 = lines(i).point1;
        p2 = lines(i).point2;
        x1 = p1(1); y1 = p1(2);
        x2 = p2(1); y2 = p2(2);

        if x2 == x1
            continue;                       % skip exactly vertical
        end

        slope = (y2 - y1) / (x2 - x1);
        midX  = (x1 + x2) / 2;
        midY  = (y1 + y2) / 2;

        if abs(slope) < 0.35,  continue; end   % too horizontal
        if abs(slope) > 5,     continue; end   % near-vertical noise
        if midY < 0.45 * rows, continue; end   % too close to the horizon

        % Densify this segment
        tt = linspace(0, 1, segSampleK)';
        xs = x1 + tt * (x2 - x1);
        ys = y1 + tt * (y2 - y1);
        segPts = [xs ys];

        if slope < 0 && midX < 0.55 * cols
            leftPoints  = [leftPoints;  segPts];
        elseif slope > 0 && midX > 0.45 * cols
            rightPoints = [rightPoints; segPts];
        end
    end

    %% Step 9: Robust curve fit for each boundary
    yBottom = rows;
    yTop    = round(0.50 * rows);

    [currLeftCoeffs,  okLeft ] = fitLaneCurve(leftPoints,  yTop, yBottom);
    [currRightCoeffs, okRight] = fitLaneCurve(rightPoints, yTop, yBottom);

    %% Step 10: Gate + smooth each lane (plausibility, consistency, timeout)
    [smoothLeftCoeffs,  leftLost,  accL] = updateLane(currLeftCoeffs,  okLeft, ...
        prevLeftCoeffs,  leftLost,  alpha, 'left',  cols, P, MAX_LOST);
    [smoothRightCoeffs, rightLost, accR] = updateLane(currRightCoeffs, okRight, ...
        prevRightCoeffs, rightLost, alpha, 'right', cols, P, MAX_LOST);

    prevLeftCoeffs  = smoothLeftCoeffs;
    prevRightCoeffs = smoothRightCoeffs;

    % Update the lane-width estimate only from frames where BOTH sides were
    % genuinely accepted (not predicted), so the fallback stays trustworthy.
    if accL && accR
        wNow = smoothRightCoeffs(3) - smoothLeftCoeffs(3);   % width at bottom
        if wNow > P.minWidthFrac * cols && wNow < P.maxWidthFrac * cols
            if isempty(laneWidthBottom)
                laneWidthBottom = wNow;
            else
                laneWidthBottom = 0.9 * laneWidthBottom + 0.1 * wNow;
            end
        end
    end

    %% Step 11: Decide what to draw (with one-side fallback)
    drawLeft   = smoothLeftCoeffs;     % may be [] if dropped / never seen
    drawRight  = smoothRightCoeffs;
    leftActive  = ~isempty(drawLeft);
    rightActive = ~isempty(drawRight);

    % If only one side is known, predict the other as a parallel curve
    % shifted by the known lane width (same a,b; intercept offset).
    if leftActive && ~rightActive && ~isempty(laneWidthBottom)
        drawRight    = drawLeft;
        drawRight(3) = drawLeft(3) + laneWidthBottom;
    elseif rightActive && ~leftActive && ~isempty(laneWidthBottom)
        drawLeft     = drawRight;
        drawLeft(3)  = drawRight(3) - laneWidthBottom;
    end

    %% Step 12: Draw overlay
    finalFrame = I;

    leftPts  = [];
    rightPts = [];
    if ~isempty(drawLeft)
        leftPts  = sampleCurve(drawLeft,  yTop, yBottom, nCurveSamples);
    end
    if ~isempty(drawRight)
        rightPts = sampleCurve(drawRight, yTop, yBottom, nCurveSamples);
    end

    % Shaded drivable region, only when both lanes exist and don't cross
    if ~isempty(leftPts) && ~isempty(rightPts)
        widthB = drawRight(3) - drawLeft(3);
        if widthB > P.minWidthFrac * cols
            polyPts = [leftPts; flipud(rightPts)];
            polyVec = reshape(polyPts', 1, []);
            finalFrame = insertShape(finalFrame, 'FilledPolygon', polyVec, ...
                'Color', 'green', 'Opacity', 0.25);
        end
    end

    % Lane curves as red polylines
    if ~isempty(leftPts)
        finalFrame = insertShape(finalFrame, 'Line', polylineSegments(leftPts), ...
            'Color', 'red', 'LineWidth', 6);
    end
    if ~isempty(rightPts)
        finalFrame = insertShape(finalFrame, 'Line', polylineSegments(rightPts), ...
            'Color', 'red', 'LineWidth', 6);
    end

    % Frame label
    finalFrame = insertText(finalFrame, [20 20], ['Frame ', num2str(frameNum)], ...
        'FontSize', 18, 'BoxColor', 'black', 'TextColor', 'white');

    %% Display and save
    imshow(finalFrame);
    title('Video Lane Detection (robust)');
    drawnow;

    writeVideo(writer, finalFrame);
end

%% Finish
close(writer);
disp('Video processing complete.');
disp(['Saved output video as: ', outputVideoName]);

%% ----------------------------------------------------------------------
%% Local functions
%% ----------------------------------------------------------------------

function [coeffs, ok] = fitLaneCurve(pts, yTop, yBottom)
% Fit x = a*t^2 + b*t + c, with t the normalized vertical position
% (0 bottom, 1 top). Returns [a b c]; a line fit has a = 0.
% Includes residual-based outlier rejection. ok = false if data is weak.

    coeffs = [];
    ok = false;

    if size(pts, 1) < 2
        return;
    end

    x = pts(:,1);
    y = pts(:,2);

    t = (yBottom - y) ./ (yBottom - yTop);   % normalize for conditioning

    if std(t) < 1e-3            % points all at ~the same height -> unreliable
        return;
    end

    % Outlier rejection: fit a line, drop points far from it
    pLine = polyfit(t, x, 1);
    res   = abs(x - polyval(pLine, t));
    thr   = max(25, 2 * std(res));
    keep  = res <= thr;
    if sum(keep) >= 2
        t = t(keep);
        x = x(keep);
    end

    % Choose order from how much the points spread vertically
    span = max(t) - min(t);
    if numel(x) >= 6 && span >= 0.35
        deg = 2;
    else
        deg = 1;
    end

    p = polyfit(t, x, deg);
    if deg == 1
        coeffs = [0, p(1), p(2)];
    else
        coeffs = p;
    end
    ok = true;
end


function ok = isPlausibleLane(coeffs, side, cols, P)
% Reject fits that cannot be a real lane boundary.
    ok = false;
    if isempty(coeffs)
        return;
    end
    a  = coeffs(1);
    xB = coeffs(3);                 % bottom intercept (t = 0)
    xT = polyval(coeffs, 1);        % top intercept    (t = 1)

    if xB < -P.xBottomPad * cols || xB > (1 + P.xBottomPad) * cols, return; end
    if abs(xT - xB) > P.slantMaxFrac * cols,                        return; end
    if abs(a)       > P.curvatureMaxFrac * cols,                    return; end
    if strcmp(side, 'left')  && xB > P.sideLeftMaxFrac  * cols,     return; end
    if strcmp(side, 'right') && xB < P.sideRightMinFrac * cols,     return; end

    ok = true;
end


function ok = isConsistent(coeffsNew, coeffsPrev, lostCount, cols, P)
% Reject a fit that jumps too far from the recent estimate. The tolerance
% grows the longer we have been lost, so the tracker can re-acquire.
    if isempty(coeffsPrev)
        ok = true;
        return;
    end
    dxBottom = abs(coeffsNew(3) - coeffsPrev(3));
    tol = P.jumpTolFrac * cols * (1 + lostCount);
    ok = dxBottom <= tol;
end


function [smoothCoeffs, lostCount, accepted] = updateLane(currCoeffs, okFit, ...
        prevSmooth, lostCount, alpha, side, cols, P, MAX_LOST)
% Accept a new fit only if it is valid, plausible, and temporally
% consistent. Smooth accepted fits; hold the last good fit otherwise;
% drop the line entirely once it has been lost for too long.
    accepted = false;
    smoothCoeffs = prevSmooth;

    valid = okFit && isPlausibleLane(currCoeffs, side, cols, P) ...
                  && isConsistent(currCoeffs, prevSmooth, lostCount, cols, P);

    if valid
        if isempty(prevSmooth)
            smoothCoeffs = currCoeffs;                 % first lock
        else
            smoothCoeffs = alpha * prevSmooth + (1 - alpha) * currCoeffs;
        end
        lostCount = 0;
        accepted  = true;
    else
        lostCount = lostCount + 1;
        if lostCount > MAX_LOST
            smoothCoeffs = [];        % drop stale line; allow clean re-acquire
        end
    end
end


function pts = sampleCurve(coeffs, yTop, yBottom, N)
% Sample the lane curve at N points from the bottom to the top of the ROI.
    t = linspace(0, 1, N)';
    x = polyval(coeffs, t);
    y = yBottom - t .* (yBottom - yTop);
    pts = [x, y];
end


function seg = polylineSegments(pts)
% Convert points into consecutive [x1 y1 x2 y2] segments for insertShape.
    seg = [pts(1:end-1, :), pts(2:end, :)];
end
