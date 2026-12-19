using OpenCvSharp;

namespace KinoveaCore.Tracking;

/// <summary>One tracked position in one video frame.</summary>
public sealed record TrackSample(int Frame, double TimeSeconds, double X, double Y, double Similarity, bool Matched);

/// <summary>The result of tracking one point through a video.</summary>
public sealed record TrackingRun(string VideoPath, double Fps, int Width, int Height, IReadOnlyList<TrackSample> Samples);

/// <summary>Tracks a point through a video file with the template matching tracker.</summary>
public static class VideoTracker
{
    /// <param name="videoPath">Path of the video file.</param>
    /// <param name="start">Position of the point in the start frame, in pixels.</param>
    /// <param name="startFrame">Zero-based frame where the point is placed.</param>
    /// <param name="endFrame">Last frame to process (inclusive); null for the end of the video.</param>
    /// <param name="parameters">Tracker parameters; Kinovea's defaults if null.</param>
    public static TrackingRun Track(
        string videoPath,
        PointD start,
        int startFrame = 0,
        int? endFrame = null,
        TrackerParameters? parameters = null)
    {
        if (startFrame < 0)
            throw new ArgumentOutOfRangeException(nameof(startFrame), "The start frame cannot be negative.");
        if (endFrame is int end && end < startFrame)
            throw new ArgumentOutOfRangeException(nameof(endFrame), "The end frame cannot be before the start frame.");
        if (!File.Exists(videoPath))
            throw new FileNotFoundException("Video not found.", videoPath);

        using var capture = new VideoCapture(videoPath);
        if (!capture.IsOpened())
            throw new InvalidDataException("Could not open the video file.");

        double fps = capture.Fps;
        if (!(fps > 0) || double.IsInfinity(fps))
            throw new InvalidDataException("The video does not report a valid frame rate.");

        var samples = new List<TrackSample>();
        using var tracker = new TemplateTracker(parameters);
        using var frame = new Mat();
        int width = 0;
        int height = 0;
        int index = -1;
        bool started = false;

        while (capture.Read(frame) && !frame.Empty())
        {
            index++;
            if (index < startFrame)
                continue;
            if (endFrame is int last && index > last)
                break;

            width = frame.Width;
            height = frame.Height;
            double time = index / fps;

            if (!started)
            {
                tracker.Initialize(frame, start);
                samples.Add(new TrackSample(index, time, start.X, start.Y, 1.0, true));
                started = true;
            }
            else
            {
                TrackPoint result = tracker.Step(frame);
                samples.Add(new TrackSample(index, time, result.X, result.Y, result.Similarity, result.Matched));
            }
        }

        if (!started)
            throw new ArgumentOutOfRangeException(nameof(startFrame), "The video has fewer frames than the start frame.");

        return new TrackingRun(videoPath, fps, width, height, samples);
    }
}
