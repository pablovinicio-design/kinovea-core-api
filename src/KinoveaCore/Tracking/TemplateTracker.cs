/*
Derived from Kinovea, file Kinovea.ScreenManager/Tracking/Tracking/TemplateMatching/TrackerTemplateMatching.cs
Copyright © Joan Charmant 2024.
jcharmant@gmail.com

This file is part of Kinovea.

Kinovea is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License version 2
as published by the Free Software Foundation.

Kinovea is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Kinovea. If not, see http://www.gnu.org/licenses/.

Modifications for kinovea-core-api (2026):
- Removed all user interface code (drawing, gizmos, System.Drawing, Bitmap).
- Templates are stored as OpenCvSharp Mat objects instead of Bitmap objects.
- Dropped the timeline of templates; the tracker keeps only the current reference.
- The parabola refinement uses the closed-form solution for three points
  instead of MathNet.Numerics (same result), and returns the integer peak
  when the parabola is degenerate.
- Added guards for search windows smaller than the template and for NaN scores.
*/
using OpenCvSharp;

namespace KinoveaCore.Tracking;

/// <summary>Parameters of the template matching tracker. Defaults are Kinovea's.</summary>
public sealed class TrackerParameters
{
    public const int MaxWindowSize = 400;

    private int searchWidth = 100;
    private int searchHeight = 100;
    private int blockWidth = 20;
    private int blockHeight = 20;

    /// <summary>Width of the search window in pixels.</summary>
    public int SearchWidth { get => searchWidth; set => searchWidth = Clamp(value); }

    /// <summary>Height of the search window in pixels.</summary>
    public int SearchHeight { get => searchHeight; set => searchHeight = Clamp(value); }

    /// <summary>Width of the template in pixels.</summary>
    public int BlockWidth { get => blockWidth; set => blockWidth = Clamp(value); }

    /// <summary>Height of the template in pixels.</summary>
    public int BlockHeight { get => blockHeight; set => blockHeight = Clamp(value); }

    /// <summary>Matches below this score are tracking failures.</summary>
    public double SimilarityThreshold { get; set; } = 0.5;

    /// <summary>Matches above this score keep the reference template; fair matches update it.</summary>
    public double TemplateUpdateThreshold { get; set; } = 0.8;

    /// <summary>Use an elliptical mask so the corners of the template do not match background.</summary>
    public bool UseMask { get; set; } = false;

    internal int EffectiveSearchWidth => Math.Max(searchWidth, blockWidth);

    internal int EffectiveSearchHeight => Math.Max(searchHeight, blockHeight);

    private static int Clamp(int v)
    {
        if (v < 3)
            throw new ArgumentOutOfRangeException(nameof(v), "Windows must be at least 3 pixels.");
        return Math.Min(v, MaxWindowSize);
    }
}

/// <summary>Result of one tracking step.</summary>
/// <param name="X">Horizontal position in pixels (sub-pixel).</param>
/// <param name="Y">Vertical position in pixels (sub-pixel).</param>
/// <param name="Similarity">Correlation score of the match, 0 when tracking failed.</param>
/// <param name="Matched">False if tracking failed; the position is then the previous one.</param>
public readonly record struct TrackPoint(double X, double Y, double Similarity, bool Matched);

/// <summary>
/// Tracks one point through a sequence of images by normalized template matching,
/// following the algorithm of Kinovea. Images must all have the same size and type
/// (for example 8-bit BGR).
/// </summary>
public sealed class TemplateTracker : IDisposable
{
    private readonly TrackerParameters parameters;
    private Mat? template;
    private Mat? mask;
    private PointD last;

    public TemplateTracker(TrackerParameters? parameters = null)
    {
        this.parameters = parameters ?? new TrackerParameters();
    }

    public PointD LastPoint => last;

    /// <summary>Sets the reference template from the image at the given point.</summary>
    public void Initialize(Mat image, PointD point)
    {
        ArgumentNullException.ThrowIfNull(image);
        SetTemplate(image, point);
        last = point;
    }

    /// <summary>Finds the point in the next image.</summary>
    public TrackPoint Step(Mat image)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (template is null)
            throw new InvalidOperationException("Call Initialize before Step.");
        if (image.Type().Value != template.Type().Value)
            throw new ArgumentException("The image type differs from the type used to initialize the tracker.", nameof(image));

        var (similarity, location) = MatchTemplate(image);

        if (similarity == 0 || similarity < parameters.SimilarityThreshold)
            return new TrackPoint(last.X, last.Y, 0, false);

        // A "good" match keeps the reference to avoid drift; a "fair" one updates it.
        if (similarity <= parameters.TemplateUpdateThreshold)
            SetTemplate(image, location);

        last = location;
        return new TrackPoint(location.X, location.Y, similarity, true);
    }

    public void Dispose()
    {
        template?.Dispose();
        mask?.Dispose();
        template = null;
        mask = null;
    }

    private void SetTemplate(Mat image, PointD point)
    {
        int tw = parameters.BlockWidth;
        int th = parameters.BlockHeight;

        // The rounding must match the one used when matching.
        int ax = (int)Math.Round(point.X);
        int ay = (int)Math.Round(point.Y);
        int startX = Math.Max(ax - (int)(tw / 2.0f), 0);
        int startY = Math.Max(ay - (int)(th / 2.0f), 0);
        int width = Math.Min(tw, image.Width - startX);
        int height = Math.Min(th, image.Height - startY);
        if (width <= 0 || height <= 0)
            throw new ArgumentOutOfRangeException(nameof(point), "The point is outside the image.");

        var fresh = new Mat(th, tw, image.Type(), Scalar.All(0));
        using (var roi = new Mat(image, new Rect(startX, startY, width, height)))
        using (var dst = new Mat(fresh, new Rect(0, 0, width, height)))
        {
            roi.CopyTo(dst);
        }

        template?.Dispose();
        template = fresh;
    }

    private (double Similarity, PointD Location) MatchTemplate(Mat image)
    {
        int tw = template!.Width;
        int th = template.Height;

        // Template matching is aligned with the pixel grid; the output is sub-pixel.
        int ax = (int)Math.Round(last.X);
        int ay = (int)Math.Round(last.Y);
        int sw = parameters.EffectiveSearchWidth;
        int sh = parameters.EffectiveSearchHeight;
        int sx = ax - (int)(sw / 2.0f);
        int sy = ay - (int)(sh / 2.0f);

        int x0 = Math.Max(sx, 0);
        int y0 = Math.Max(sy, 0);
        int x1 = Math.Min(sx + sw, image.Width);
        int y1 = Math.Min(sy + sh, image.Height);
        int w = x1 - x0;
        int h = y1 - y0;
        if (w < tw || h < th)
            return (0, last);

        using var roi = new Mat(image, new Rect(x0, y0, w, h));
        using var simi = new Mat();

        Mat? currentMask = parameters.UseMask ? GetMask(tw, th) : null;
        Cv2.MatchTemplate(roi, template!, simi, TemplateMatchModes.CCoeffNormed, currentMask);
        Cv2.MinMaxLoc(simi, out _, out double max, out _, out Point maxLoc);

        // The map may contain garbage near the edges when masking: retry without the mask.
        if (double.IsInfinity(max) || max > 1.0)
        {
            Cv2.MatchTemplate(roi, template!, simi, TemplateMatchModes.CCoeffNormed);
            Cv2.MinMaxLoc(simi, out _, out max, out _, out maxLoc);
        }

        if (double.IsNaN(max) || double.IsInfinity(max))
            return (0, last);

        if (max < parameters.SimilarityThreshold)
            return (max, last);

        double locX;
        double locY;
        bool onEdge = maxLoc.X == 0 || maxLoc.X == simi.Width - 1 || maxLoc.Y == 0 || maxLoc.Y == simi.Height - 1;
        if (max == 1.0 || onEdge)
        {
            locX = maxLoc.X;
            locY = maxLoc.Y;
        }
        else
        {
            (locX, locY) = RefineLocationParabola(simi, maxLoc, (float)max);
        }

        // Back to the center of the template, using the truncated half size like Kinovea.
        var best = new PointD(
            x0 + locX + (int)(tw / 2.0f),
            y0 + locY + (int)(th / 2.0f));
        return (max, best);
    }

    private Mat GetMask(int tw, int th)
    {
        if (mask is not null && mask.Width == tw && mask.Height == th)
            return mask;

        mask?.Dispose();
        mask = new Mat(th, tw, MatType.CV_8UC1, Scalar.All(0));
        Cv2.Ellipse(mask, new Point(tw / 2, th / 2), new Size(tw / 2, th / 2), 0, 0, 360, Scalar.All(255), -1);
        return mask;
    }

    /// <summary>Fits a parabola through the best score and its two neighbors on each axis.</summary>
    private static (double X, double Y) RefineLocationParabola(Mat map, Point loc, float centralValue)
    {
        double xl = map.At<float>(loc.Y, loc.X - 1);
        double xr = map.At<float>(loc.Y, loc.X + 1);
        double yt = map.At<float>(loc.Y - 1, loc.X);
        double yb = map.At<float>(loc.Y + 1, loc.X);

        return (loc.X + PeakOffset(xl, centralValue, xr), loc.Y + PeakOffset(yt, centralValue, yb));
    }

    // Peak of the parabola through (-1, a), (0, b), (1, c): offset = -B / (2A), A = (a + c) / 2 - b, B = (c - a) / 2.
    private static double PeakOffset(double a, double b, double c)
    {
        double curvature = (a + c) / 2.0 - b;
        double slope = (c - a) / 2.0;
        if (!(curvature < 0))
            return 0;

        double offset = -slope / (2.0 * curvature);
        return double.IsFinite(offset) ? offset : 0;
    }
}
