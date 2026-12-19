using KinoveaCore;
using Xunit;

namespace KinoveaCore.Tests;

public class LineCalibrationTests
{
    [Fact]
    public void ScaleComesFromReferenceSegment()
    {
        var cal = new LineCalibration(new PointD(0, 0), new PointD(100, 0), 2.0);
        Assert.Equal(50.0, cal.PixelsPerUnit, 6);
    }

    [Fact]
    public void ConvertsDiagonalDistance()
    {
        var cal = new LineCalibration(new PointD(0, 0), new PointD(100, 0), 2.0);
        // 3-4-5 triangle scaled to 150 px = 3 m at 50 px/m
        double d = cal.DistanceInUnits(new PointD(10, 10), new PointD(100, 130));
        Assert.Equal(3.0, d, 6);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(double.NaN)]
    public void RejectsInvalidRealLength(double length)
    {
        Assert.Throws<ArgumentException>(() =>
            new LineCalibration(new PointD(0, 0), new PointD(10, 0), length));
    }

    [Fact]
    public void RejectsIdenticalPoints()
    {
        Assert.Throws<ArgumentException>(() =>
            new LineCalibration(new PointD(5, 5), new PointD(5, 5), 1.0));
    }
}
