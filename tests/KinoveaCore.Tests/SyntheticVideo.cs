using OpenCvSharp;

namespace KinoveaCore.Tests;

/// <summary>Builds a small MJPEG video where a textured patch moves at a constant speed.</summary>
internal static class SyntheticVideo
{
    public const int W = 240;
    public const int H = 200;
    public const int PatchSize = 30;
    public const int Frames = 15;
    public const int StepX = 3;
    public const int StepY = 2;
    public const int StartX = 20;
    public const int StartY = 30;

    /// <summary>Center of the patch in frame 0, using Kinovea's convention (top-left plus half size).</summary>
    public static readonly PointD Center0 = new(StartX + PatchSize / 2, StartY + PatchSize / 2);

    public static string Create()
    {
        string path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".avi");
        using var background = Noise(H, W, 11, 1.5);
        using var patch = Noise(PatchSize, PatchSize, 12, 2.0);
        using var writer = new VideoWriter(path, FourCC.MJPG, 30.0, new Size(W, H), true);
        if (!writer.IsOpened())
            throw new InvalidOperationException("The video writer could not open the output file.");

        for (int i = 0; i < Frames; i++)
        {
            using var frame = background.Clone();
            using (var target = new Mat(frame, new Rect(StartX + StepX * i, StartY + StepY * i, PatchSize, PatchSize)))
            {
                patch.CopyTo(target);
            }

            writer.Write(frame);
        }

        return path;
    }

    private static Mat Noise(int rows, int cols, int seed, double sigma)
    {
        var rng = new Random(seed);
        var bytes = new byte[rows * cols * 3];
        rng.NextBytes(bytes);
        using var raw = new Mat(rows, cols, MatType.CV_8UC3);
        System.Runtime.InteropServices.Marshal.Copy(bytes, 0, raw.Data, bytes.Length);
        using var blurred = new Mat();
        Cv2.GaussianBlur(raw, blurred, new Size(0, 0), sigma);
        var stretched = new Mat();
        Cv2.Normalize(blurred, stretched, 0, 255, NormTypes.MinMax);
        return stretched;
    }
}
