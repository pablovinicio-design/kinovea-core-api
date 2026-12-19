using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace KinoveaCore.Tracking;

/// <summary>Writes tracking results as CSV or JSON text (invariant culture, dot decimals).</summary>
public static class TrackingExport
{
    /// <summary>
    /// CSV with one row per frame. With a calibration, two extra columns hold the
    /// position in real units; <paramref name="flipY"/> makes Y grow upward.
    /// </summary>
    public static string ToCsv(TrackingRun run, LineCalibration? calibration = null, bool flipY = false)
    {
        var sb = new StringBuilder();
        sb.Append("frame,time_s,x_px,y_px,similarity,matched");
        if (calibration is not null)
            sb.Append(",x_").Append(calibration.Unit).Append(",y_").Append(calibration.Unit);
        sb.Append('\n');

        foreach (TrackSample s in run.Samples)
        {
            sb.Append(s.Frame.ToString(CultureInfo.InvariantCulture)).Append(',')
              .Append(Format(s.TimeSeconds, "0.######")).Append(',')
              .Append(Format(s.X, "0.###")).Append(',')
              .Append(Format(s.Y, "0.###")).Append(',')
              .Append(Format(s.Similarity, "0.####")).Append(',')
              .Append(s.Matched ? "true" : "false");

            if (calibration is not null)
            {
                sb.Append(',').Append(Format(calibration.ToUnits(s.X), "0.######"))
                  .Append(',').Append(Format(calibration.ToUnits(flipY ? -s.Y : s.Y), "0.######"));
            }

            sb.Append('\n');
        }

        return sb.ToString();
    }

    /// <summary>JSON with a metadata block and a list of points.</summary>
    public static string ToJson(TrackingRun run, LineCalibration? calibration = null, bool flipY = false)
    {
        var document = new
        {
            metadata = new
            {
                producer = "kinovea-core-api",
                video = Path.GetFileName(run.VideoPath),
                fps = run.Fps,
                width = run.Width,
                height = run.Height,
                unit = calibration?.Unit,
                pixelsPerUnit = calibration?.PixelsPerUnit,
            },
            points = run.Samples.Select(s => new
            {
                frame = s.Frame,
                time = s.TimeSeconds,
                x = s.X,
                y = s.Y,
                similarity = s.Similarity,
                matched = s.Matched,
                xUnits = calibration is null ? (double?)null : calibration.ToUnits(s.X),
                yUnits = calibration is null ? (double?)null : calibration.ToUnits(flipY ? -s.Y : s.Y),
            }).ToList(),
        };

        var options = new JsonSerializerOptions
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        };
        return JsonSerializer.Serialize(document, options);
    }

    /// <summary>
    /// TRC text (OpenSim / motion-capture style) for a single marker. TRC needs real
    /// units, so a calibration is required and its unit must be "m" or "mm". The data is
    /// 2D: Z is written as 0. Frames where the target was lost keep the last known
    /// position, as the tracker does.
    /// </summary>
    public static string ToTrc(TrackingRun run, LineCalibration calibration, string markerName = "Marker1", bool flipY = true)
    {
        ArgumentNullException.ThrowIfNull(calibration);
        if (calibration.Unit is not ("m" or "mm"))
            throw new ArgumentException("TRC export needs a calibration in 'm' or 'mm'.", nameof(calibration));
        if (string.IsNullOrWhiteSpace(markerName) || markerName.Any(c => char.IsWhiteSpace(c)))
            throw new ArgumentException("The marker name must not be empty or contain spaces.", nameof(markerName));

        int first = run.Samples.Count > 0 ? run.Samples[0].Frame + 1 : 1;
        string fps = Format(run.Fps, "0.######");
        var sb = new StringBuilder();
        sb.Append("PathFileType\t4\t(X/Y/Z)\t").Append(Path.GetFileNameWithoutExtension(run.VideoPath)).Append(".trc\n");
        sb.Append("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n");
        sb.Append(fps).Append('\t').Append(fps).Append('\t')
          .Append(run.Samples.Count.ToString(CultureInfo.InvariantCulture)).Append("\t1\t")
          .Append(calibration.Unit).Append('\t').Append(fps).Append('\t')
          .Append(first.ToString(CultureInfo.InvariantCulture)).Append('\t')
          .Append(run.Samples.Count.ToString(CultureInfo.InvariantCulture)).Append('\n');
        sb.Append("Frame#\tTime\t").Append(markerName).Append("\t\t\n");
        sb.Append("\t\tX1\tY1\tZ1\n\n");

        foreach (TrackSample s in run.Samples)
        {
            sb.Append((s.Frame + 1).ToString(CultureInfo.InvariantCulture)).Append('\t')
              .Append(Format(s.TimeSeconds, "0.######")).Append('\t')
              .Append(Format(calibration.ToUnits(s.X), "0.######")).Append('\t')
              .Append(Format(calibration.ToUnits(flipY ? -s.Y : s.Y), "0.######")).Append("\t0\n");
        }

        return sb.ToString();
    }

    private static string Format(double value, string format) =>
        value.ToString(format, CultureInfo.InvariantCulture);
}
