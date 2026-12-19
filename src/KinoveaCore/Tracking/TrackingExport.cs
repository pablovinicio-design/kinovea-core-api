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

    private static string Format(double value, string format) =>
        value.ToString(format, CultureInfo.InvariantCulture);
}
