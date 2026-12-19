using System.Globalization;
using System.Text.Json;
using KinoveaCore.Cli;
using KinoveaCore.Tracking;
using Xunit;

namespace KinoveaCore.Tests;

public class VideoTrackerTests
{
    // Position of the patch center at a given frame.
    private static double ExpectedX(int frame) => SyntheticVideo.Center0.X + SyntheticVideo.StepX * frame;

    private static double ExpectedY(int frame) => SyntheticVideo.Center0.Y + SyntheticVideo.StepY * frame;

    [Fact]
    public void TracksAPatchThroughAVideoFile()
    {
        string path = SyntheticVideo.Create();
        try
        {
            TrackingRun run = VideoTracker.Track(path, SyntheticVideo.Center0);

            Assert.Equal(SyntheticVideo.Frames, run.Samples.Count);
            Assert.Equal(30.0, run.Fps, 3);
            Assert.All(run.Samples, s => Assert.True(s.Matched, $"lost the target at frame {s.Frame}"));

            TrackSample last = run.Samples[^1];
            Assert.Equal(ExpectedX(SyntheticVideo.Frames - 1), last.X, 1.0);
            Assert.Equal(ExpectedY(SyntheticVideo.Frames - 1), last.Y, 1.0);
            Assert.Equal(10 / 30.0, run.Samples[10].TimeSeconds, 6);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void HonorsStartAndEndFrames()
    {
        string path = SyntheticVideo.Create();
        try
        {
            var start = new PointD(ExpectedX(5), ExpectedY(5));
            TrackingRun run = VideoTracker.Track(path, start, startFrame: 5, endFrame: 9);

            Assert.Equal(5, run.Samples.Count);
            Assert.Equal(5, run.Samples[0].Frame);
            Assert.Equal(9, run.Samples[^1].Frame);
            Assert.Equal(ExpectedX(9), run.Samples[^1].X, 1.0);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ThrowsWhenStartFrameIsBeyondTheVideo()
    {
        string path = SyntheticVideo.Create();
        try
        {
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                VideoTracker.Track(path, SyntheticVideo.Center0, startFrame: 500));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ThrowsWhenTheVideoDoesNotExist()
    {
        Assert.Throws<FileNotFoundException>(() =>
            VideoTracker.Track("does-not-exist.avi", SyntheticVideo.Center0));
    }

    private static (int Code, string Out, string Err) RunCli(params string[] args)
    {
        var stdout = new StringWriter();
        var stderr = new StringWriter();
        int code = CliRunner.Run(args, stdout, stderr);
        return (code, stdout.ToString(), stderr.ToString());
    }

    [Fact]
    public void CliWritesCalibratedCsv()
    {
        string path = SyntheticVideo.Create();
        try
        {
            var (code, output, _) = RunCli("track", path, "--point", "35,45", "--calib", "0,0,100,0,2,m");

            Assert.Equal(0, code);
            string[] lines = output.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.Equal("frame,time_s,x_px,y_px,similarity,matched,x_m,y_m", lines[0]);
            Assert.Equal(SyntheticVideo.Frames + 1, lines.Length);

            string[] last = lines[^1].Split(',');
            double xPx = double.Parse(last[2], CultureInfo.InvariantCulture);
            double xM = double.Parse(last[6], CultureInfo.InvariantCulture);
            Assert.Equal(ExpectedX(SyntheticVideo.Frames - 1), xPx, 1.0);
            Assert.Equal(xPx / 50.0, xM, 3); // 100 px = 2 m, so 50 px per meter
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CliWritesJson()
    {
        string path = SyntheticVideo.Create();
        try
        {
            var (code, output, _) = RunCli("track", path, "--point", "35,45", "--format", "json");

            Assert.Equal(0, code);
            using JsonDocument doc = JsonDocument.Parse(output);
            Assert.Equal(SyntheticVideo.Frames, doc.RootElement.GetProperty("points").GetArrayLength());
            Assert.Equal(30.0, doc.RootElement.GetProperty("metadata").GetProperty("fps").GetDouble(), 3);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void CliWritesToAFile()
    {
        string video = SyntheticVideo.Create();
        string output = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".csv");
        try
        {
            var (code, stdout, _) = RunCli("track", video, "--point", "35,45", "--out", output);

            Assert.Equal(0, code);
            Assert.Contains($"Wrote {SyntheticVideo.Frames} points", stdout);
            Assert.True(File.Exists(output));
        }
        finally
        {
            File.Delete(video);
            File.Delete(output);
        }
    }

    [Fact]
    public void CliReportsUsageErrors()
    {
        Assert.Equal(2, RunCli().Code);

        var unknown = RunCli("track", "x.avi", "--point", "1,1", "--nope");
        Assert.Equal(2, unknown.Code);
        Assert.Contains("Unknown option", unknown.Err);

        var noPoint = RunCli("track", "x.avi");
        Assert.Equal(2, noPoint.Code);
        Assert.Contains("--point", noPoint.Err);
    }

    [Fact]
    public void CliReportsMissingFilesWithExitCodeOne()
    {
        var result = RunCli("track", "does-not-exist.avi", "--point", "10,10");
        Assert.Equal(1, result.Code);
        Assert.Contains("Video not found", result.Err);
    }

    private static TrackingRun SmallRun() => new(
        "clip.mp4", 30.0, 100, 100,
        new List<TrackSample>
        {
            new(0, 0.0, 10, 20, 1.0, true),
            new(1, 1 / 30.0, 12, 24, 0.95, true),
        });

    [Fact]
    public void TrcHasHeaderAndConvertedValues()
    {
        var calibration = new LineCalibration(new PointD(0, 0), new PointD(100, 0), 2.0, "m"); // 50 px per m
        string trc = TrackingExport.ToTrc(SmallRun(), calibration, "Hip");

        string[] lines = trc.Split('\n');
        Assert.StartsWith("PathFileType\t4\t(X/Y/Z)\tclip.trc", lines[0]);
        Assert.Equal("30\t30\t2\t1\tm\t30\t1\t2", lines[2]);
        Assert.Equal("Frame#\tTime\tHip\t\t", lines[3]);
        Assert.Equal("\t\tX1\tY1\tZ1", lines[4]);
        Assert.Equal("1\t0\t0.2\t-0.4\t0", lines[6]);
        Assert.Equal("2\t0.033333\t0.24\t-0.48\t0", lines[7]);
    }

    [Fact]
    public void TrcRejectsUnitsOtherThanMetersOrMillimeters()
    {
        var calibration = new LineCalibration(new PointD(0, 0), new PointD(100, 0), 2.0, "cm");
        Assert.Throws<ArgumentException>(() => TrackingExport.ToTrc(SmallRun(), calibration));
    }

    [Fact]
    public void CliTrcWithoutCalibrationIsAUsageError()
    {
        var result = RunCli("track", "x.avi", "--point", "1,1", "--format", "trc");
        Assert.Equal(2, result.Code);
        Assert.Contains("--calib", result.Err);
    }
}
