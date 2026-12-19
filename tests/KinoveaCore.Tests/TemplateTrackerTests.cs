using KinoveaCore;
using KinoveaCore.Tracking;
using OpenCvSharp;
using Xunit;

namespace KinoveaCore.Tests;

public class TemplateTrackerTests
{
    private const int W = 240;
    private const int H = 200;
    private const int PatchSize = 30;

    // Textured background and a distinct textured patch, both from a seeded generator.
    private static Mat NoiseImage(int rows, int cols, int seed, double sigma)
    {
        var rng = new Random(seed);
        var bytes = new byte[rows * cols * 3];
        rng.NextBytes(bytes);
        var m = new Mat(rows, cols, MatType.CV_8UC3);
        System.Runtime.InteropServices.Marshal.Copy(bytes, 0, m.Data, bytes.Length);
        var blurred = new Mat();
        Cv2.GaussianBlur(m, blurred, new Size(0, 0), sigma);
        m.Dispose();
        // Stretch contrast so blurring does not flatten the texture.
        var stretched = new Mat();
        Cv2.Normalize(blurred, stretched, 0, 255, NormTypes.MinMax);
        blurred.Dispose();
        return stretched;
    }

    private static Mat Frame(Mat background, Mat patch, int px, int py)
    {
        var frame = background.Clone();
        using var target = new Mat(frame, new Rect(px, py, patch.Width, patch.Height));
        patch.CopyTo(target);
        return frame;
    }

    [Fact]
    public void FollowsAPatchMovingByWholePixels()
    {
        using var background = NoiseImage(H, W, seed: 1, sigma: 1.5);
        using var patch = NoiseImage(PatchSize, PatchSize, seed: 2, sigma: 2.0);

        int px = 20, py = 30;
        using var first = Frame(background, patch, px, py);
        var parameters = new TrackerParameters { BlockWidth = 24, BlockHeight = 24, SearchWidth = 80, SearchHeight = 80 };
        using var tracker = new TemplateTracker(parameters);

        // Kinovea convention: the point is the patch center, top-left plus the truncated half size.
        tracker.Initialize(first, new PointD(px + PatchSize / 2, py + PatchSize / 2));

        for (int step = 1; step <= 10; step++)
        {
            int cx = px + 3 * step;
            int cy = py + 2 * step;
            using var frame = Frame(background, patch, cx, cy);
            TrackPoint result = tracker.Step(frame);

            Assert.True(result.Matched, $"step {step} lost the target");
            Assert.InRange(result.Similarity, 0.9, 1.0001);
            Assert.Equal(cx + PatchSize / 2, result.X, 0.3);
            Assert.Equal(cy + PatchSize / 2, result.Y, 0.3);
        }
    }

    [Fact]
    public void EstimatesHalfPixelShift()
    {
        using var background = NoiseImage(H, W, seed: 3, sigma: 1.5);
        using var patch = NoiseImage(PatchSize, PatchSize, seed: 4, sigma: 2.0);

        int px = 60, py = 60;
        using var first = Frame(background, patch, px, py);

        using var shifted = new Mat();
        using var affine = new Mat(2, 3, MatType.CV_64FC1, Scalar.All(0));
        affine.Set(0, 0, 1.0);
        affine.Set(0, 2, 0.5);
        affine.Set(1, 1, 1.0);
        affine.Set(1, 2, 0.5);
        Cv2.WarpAffine(first, shifted, affine, new Size(W, H), InterpolationFlags.Linear, BorderTypes.Replicate);

        var parameters = new TrackerParameters { BlockWidth = 24, BlockHeight = 24, SearchWidth = 60, SearchHeight = 60 };
        using var tracker = new TemplateTracker(parameters);
        var start = new PointD(px + PatchSize / 2, py + PatchSize / 2);
        tracker.Initialize(first, start);

        TrackPoint result = tracker.Step(shifted);

        Assert.True(result.Matched);
        Assert.Equal(start.X + 0.5, result.X, 0.25);
        Assert.Equal(start.Y + 0.5, result.Y, 0.25);
    }

    [Fact]
    public void ReportsFailureWhenTargetDisappears()
    {
        using var background = NoiseImage(H, W, seed: 5, sigma: 1.5);
        using var patch = NoiseImage(PatchSize, PatchSize, seed: 6, sigma: 2.0);

        int px = 80, py = 80;
        using var first = Frame(background, patch, px, py);
        var parameters = new TrackerParameters { BlockWidth = 24, BlockHeight = 24, SearchWidth = 60, SearchHeight = 60 };
        using var tracker = new TemplateTracker(parameters);
        var start = new PointD(px + PatchSize / 2, py + PatchSize / 2);
        tracker.Initialize(first, start);

        // A flat gray image: nothing to correlate with, the score is 0.
        using var empty = new Mat(H, W, MatType.CV_8UC3, new Scalar(128, 128, 128));
        TrackPoint result = tracker.Step(empty);

        Assert.False(result.Matched);
        Assert.Equal(0.0, result.Similarity);
        Assert.Equal(start.X, result.X);
        Assert.Equal(start.Y, result.Y);
    }

    [Fact]
    public void StepBeforeInitializeThrows()
    {
        using var tracker = new TemplateTracker();
        using var image = new Mat(50, 50, MatType.CV_8UC3, Scalar.All(0));
        Assert.Throws<InvalidOperationException>(() => tracker.Step(image));
    }
}
