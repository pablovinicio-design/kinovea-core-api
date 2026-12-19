using System.Globalization;
using System.Text;
using KinoveaCore.Tracking;

namespace KinoveaCore.Cli;

/// <summary>Command line front end. Kept separate from Main so it can be tested.</summary>
public static class CliRunner
{
    public const string Usage = """
        kinovea-core: track a point through a video (unofficial, derived from Kinovea, GPL-2.0)

        Usage:
          kinovea-core track <video> --point X,Y [options]

        Options:
          --point X,Y            position of the point in the start frame, in pixels (required)
          --start-frame N        frame where the point is placed (default 0)
          --end-frame N          last frame to process (default: end of the video)
          --block WxH            template size in pixels (default 20x20)
          --search WxH           search window size in pixels (default 100x100)
          --threshold T          minimum similarity to accept a match, 0 to 1 (default 0.5)
          --calib x1,y1,x2,y2,length[,unit]
                                 calibrate from a segment of known length (default unit: m)
          --flip-y               with --calib, make calibrated Y grow upward
          --format csv|json|trc  output format (default csv); trc needs --calib in m or mm (Y up)
          --out FILE             write to a file instead of standard output

        Exit codes: 0 ok, 1 runtime error, 2 invalid usage.
        """;

    public static int Run(string[] args, TextWriter stdout, TextWriter stderr)
    {
        try
        {
            if (args.Length == 0)
            {
                stderr.WriteLine(Usage);
                return 2;
            }

            if (args[0] is "-h" or "--help" or "help")
            {
                stdout.WriteLine(Usage);
                return 0;
            }

            if (args[0] != "track")
                throw new ArgumentException($"Unknown command '{args[0]}'.");

            return Track(args.Skip(1).ToArray(), stdout, stderr);
        }
        catch (ArgumentException ex)
        {
            stderr.WriteLine($"Error: {ex.Message}");
            stderr.WriteLine("Run 'kinovea-core help' for usage.");
            return 2;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or OpenCvSharp.OpenCVException)
        {
            stderr.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static int Track(string[] a, TextWriter stdout, TextWriter stderr)
    {
        string? video = null;
        PointD? point = null;
        int startFrame = 0;
        int? endFrame = null;
        int blockW = 20, blockH = 20, searchW = 100, searchH = 100;
        double threshold = 0.5;
        string? calibText = null;
        bool flipY = false;
        string format = "csv";
        string? outPath = null;

        for (int i = 0; i < a.Length; i++)
        {
            string arg = a[i];
            switch (arg)
            {
                case "--point": point = ParsePoint(Next(a, ref i, arg), arg); break;
                case "--start-frame": startFrame = ParseInt(Next(a, ref i, arg), arg); break;
                case "--end-frame": endFrame = ParseInt(Next(a, ref i, arg), arg); break;
                case "--block": (blockW, blockH) = ParseSize(Next(a, ref i, arg), arg); break;
                case "--search": (searchW, searchH) = ParseSize(Next(a, ref i, arg), arg); break;
                case "--threshold": threshold = ParseDouble(Next(a, ref i, arg), arg); break;
                case "--calib": calibText = Next(a, ref i, arg); break;
                case "--flip-y": flipY = true; break;
                case "--format": format = Next(a, ref i, arg).ToLowerInvariant(); break;
                case "--out": outPath = Next(a, ref i, arg); break;
                default:
                    if (arg.StartsWith("--", StringComparison.Ordinal))
                        throw new ArgumentException($"Unknown option '{arg}'.");
                    if (video is not null)
                        throw new ArgumentException("Only one video can be given.");
                    video = arg;
                    break;
            }
        }

        if (video is null)
            throw new ArgumentException("A video file is required.");
        if (point is null)
            throw new ArgumentException("--point X,Y is required.");
        if (format is not ("csv" or "json" or "trc"))
            throw new ArgumentException($"Unknown format '{format}'. Use csv, json or trc.");

        LineCalibration? calibration = calibText is null ? null : ParseCalibration(calibText);

        var parameters = new TrackerParameters
        {
            BlockWidth = blockW,
            BlockHeight = blockH,
            SearchWidth = searchW,
            SearchHeight = searchH,
            SimilarityThreshold = threshold,
        };

        if (format == "trc" && calibration is null)
            throw new ArgumentException("--format trc needs --calib.");

        TrackingRun run = VideoTracker.Track(video, point.Value, startFrame, endFrame, parameters);

        string text = format switch
        {
            "json" => TrackingExport.ToJson(run, calibration, flipY),
            "trc" => TrackingExport.ToTrc(
                run,
                calibration ?? throw new ArgumentException("--format trc needs --calib."),
                flipY: true),
            _ => TrackingExport.ToCsv(run, calibration, flipY),
        };

        int lost = run.Samples.Count(s => !s.Matched);
        if (lost > 0)
            stderr.WriteLine($"Warning: the target was lost in {lost} of {run.Samples.Count} frames; those rows repeat the last known position.");

        if (outPath is null)
        {
            stdout.Write(text);
        }
        else
        {
            File.WriteAllText(outPath, text, new UTF8Encoding(false));
            stdout.WriteLine($"Wrote {run.Samples.Count} points to {outPath}");
        }

        return 0;
    }

    private static string Next(string[] a, ref int i, string option)
    {
        if (++i >= a.Length)
            throw new ArgumentException($"Option {option} needs a value.");
        return a[i];
    }

    private static int ParseInt(string text, string option)
    {
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value))
            throw new ArgumentException($"Option {option} needs a whole number, got '{text}'.");
        return value;
    }

    private static double ParseDouble(string text, string option)
    {
        if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value))
            throw new ArgumentException($"Option {option} needs a number, got '{text}'.");
        return value;
    }

    private static PointD ParsePoint(string text, string option)
    {
        string[] parts = text.Split(',');
        if (parts.Length != 2)
            throw new ArgumentException($"Option {option} needs X,Y, got '{text}'.");
        return new PointD(ParseDouble(parts[0], option), ParseDouble(parts[1], option));
    }

    private static (int, int) ParseSize(string text, string option)
    {
        string[] parts = text.ToLowerInvariant().Split('x');
        if (parts.Length != 2)
            throw new ArgumentException($"Option {option} needs WxH, got '{text}'.");
        return (ParseInt(parts[0], option), ParseInt(parts[1], option));
    }

    private static LineCalibration ParseCalibration(string text)
    {
        string[] parts = text.Split(',');
        if (parts.Length is not (5 or 6))
            throw new ArgumentException("Option --calib needs x1,y1,x2,y2,length[,unit].");

        var a = new PointD(ParseDouble(parts[0], "--calib"), ParseDouble(parts[1], "--calib"));
        var b = new PointD(ParseDouble(parts[2], "--calib"), ParseDouble(parts[3], "--calib"));
        double length = ParseDouble(parts[4], "--calib");
        return parts.Length == 6
            ? new LineCalibration(a, b, length, parts[5])
            : new LineCalibration(a, b, length);
    }
}
