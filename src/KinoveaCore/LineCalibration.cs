namespace KinoveaCore;

/// <summary>A point in image coordinates (pixels).</summary>
public readonly record struct PointD(double X, double Y);

/// <summary>
/// Converts pixel distances to real-world units from a reference segment of
/// known length, like the line calibration in Kinovea. Original code for this
/// project; the idea follows Kinovea (GPL-2.0).
/// </summary>
public sealed class LineCalibration
{
    public LineCalibration(PointD a, PointD b, double realLength, string unit = "m")
    {
        if (!(realLength > 0) || double.IsInfinity(realLength))
            throw new ArgumentException("The real length must be a positive, finite number.", nameof(realLength));

        double pixels = Distance(a, b);
        if (pixels <= 0)
            throw new ArgumentException("The two reference points must be different.", nameof(b));

        PixelsPerUnit = pixels / realLength;
        Unit = unit;
    }

    public double PixelsPerUnit { get; }

    public string Unit { get; }

    public double ToUnits(double pixels) => pixels / PixelsPerUnit;

    public double DistanceInUnits(PointD a, PointD b) => ToUnits(Distance(a, b));

    private static double Distance(PointD a, PointD b)
    {
        double dx = b.X - a.X;
        double dy = b.Y - a.Y;
        return Math.Sqrt(dx * dx + dy * dy);
    }
}
