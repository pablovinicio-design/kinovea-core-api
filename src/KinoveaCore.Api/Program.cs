using System.Globalization;
using KinoveaCore;
using KinoveaCore.Tracking;
using Microsoft.AspNetCore.Http.Features;
using OpenCvSharp;

const long MaxUploadBytes = 200L * 1024 * 1024;

var builder = WebApplication.CreateBuilder(args);

// Listen on localhost only unless the operator sets ASPNETCORE_URLS. The service accepts
// video uploads and has no authentication, so it should not face a network by default.
if (string.IsNullOrEmpty(builder.Configuration["urls"]) && string.IsNullOrEmpty(Environment.GetEnvironmentVariable("ASPNETCORE_URLS")))
    builder.WebHost.UseUrls("http://127.0.0.1:5080");

builder.WebHost.ConfigureKestrel(o => o.Limits.MaxRequestBodySize = MaxUploadBytes);
builder.Services.Configure<FormOptions>(o => o.MultipartBodyLengthLimit = MaxUploadBytes);

var app = builder.Build();

app.MapGet("/health", () => Results.Ok(new { status = "ok", producer = "kinovea-core-api" }));

app.MapPost("/track", async (HttpRequest request, CancellationToken cancel) =>
{
    if (!request.HasFormContentType)
        return Problem("Send the request as multipart/form-data.");

    IFormCollection form = await request.ReadFormAsync(cancel);
    IFormFile? video = form.Files.GetFile("video");
    if (video is null || video.Length == 0)
        return Problem("Missing the 'video' file field.");

    TrackRequest options;
    try
    {
        options = TrackRequest.Parse(form);
    }
    catch (ArgumentException ex)
    {
        return Problem(ex.Message);
    }

    string extension = SafeExtension(video.FileName);
    string tempPath = Path.Combine(Path.GetTempPath(), "kinovea-" + Guid.NewGuid().ToString("N") + extension);
    try
    {
        await using (var stream = File.Create(tempPath))
            await video.CopyToAsync(stream, cancel);

        TrackingRun run = VideoTracker.Track(tempPath, options.Point, options.StartFrame, options.EndFrame, options.Parameters);
        // Report the name the caller uploaded, not the temporary file.
        run = run with { VideoPath = Path.GetFileName(video.FileName) };

        return options.Format switch
        {
            "json" => Results.Text(TrackingExport.ToJson(run, options.Calibration, options.FlipY), "application/json"),
            "trc" => Results.Text(
                TrackingExport.ToTrc(run, options.Calibration!, flipY: true),
                "text/plain"),
            _ => Results.Text(TrackingExport.ToCsv(run, options.Calibration, options.FlipY), "text/csv"),
        };
    }
    catch (ArgumentException ex)
    {
        return Problem(ex.Message);
    }
    catch (Exception ex) when (ex is IOException or InvalidDataException or OpenCVException)
    {
        return Problem("The video could not be read: " + ex.Message, StatusCodes.Status422UnprocessableEntity);
    }
    finally
    {
        try { File.Delete(tempPath); } catch (IOException) { }
    }
});

app.Run();

static IResult Problem(string message, int status = StatusCodes.Status400BadRequest) =>
    Results.Json(new { error = message }, statusCode: status);

static string SafeExtension(string fileName)
{
    string ext = Path.GetExtension(fileName ?? "").ToLowerInvariant();
    return ext.Length is > 1 and <= 6 && ext.Skip(1).All(char.IsAsciiLetterOrDigit) ? ext : ".mp4";
}

/// <summary>Options read from the multipart form fields of POST /track.</summary>
internal sealed record TrackRequest(
    PointD Point,
    int StartFrame,
    int? EndFrame,
    TrackerParameters Parameters,
    LineCalibration? Calibration,
    bool FlipY,
    string Format)
{
    public static TrackRequest Parse(IFormCollection form)
    {
        string? pointText = form["point"].FirstOrDefault();
        if (string.IsNullOrWhiteSpace(pointText))
            throw new ArgumentException("Missing the 'point' field (X,Y in pixels).");
        double[] p = Numbers(pointText, 2, "point");

        int startFrame = Int(form["startFrame"].FirstOrDefault(), 0, "startFrame");
        int? endFrame = form["endFrame"].FirstOrDefault() is { Length: > 0 } e ? Int(e, 0, "endFrame") : null;

        var parameters = new TrackerParameters();
        if (form["block"].FirstOrDefault() is { Length: > 0 } block)
        {
            (int w, int h) = Size(block, "block");
            parameters.BlockWidth = w;
            parameters.BlockHeight = h;
        }

        if (form["search"].FirstOrDefault() is { Length: > 0 } search)
        {
            (int w, int h) = Size(search, "search");
            parameters.SearchWidth = w;
            parameters.SearchHeight = h;
        }

        if (form["threshold"].FirstOrDefault() is { Length: > 0 } th)
            parameters.SimilarityThreshold = Numbers(th, 1, "threshold")[0];

        LineCalibration? calibration = null;
        if (form["calib"].FirstOrDefault() is { Length: > 0 } calib)
        {
            string[] parts = calib.Split(',');
            if (parts.Length is not (5 or 6))
                throw new ArgumentException("'calib' must be x1,y1,x2,y2,length[,unit].");
            double[] n = Numbers(string.Join(',', parts.Take(5)), 5, "calib");
            calibration = new LineCalibration(new PointD(n[0], n[1]), new PointD(n[2], n[3]), n[4], parts.Length == 6 ? parts[5].Trim() : "m");
        }

        string format = (form["format"].FirstOrDefault() ?? "csv").ToLowerInvariant();
        if (format is not ("csv" or "json" or "trc"))
            throw new ArgumentException("'format' must be csv, json or trc.");
        if (format == "trc" && calibration is null)
            throw new ArgumentException("format trc needs 'calib'.");

        bool flipY = string.Equals(form["flipY"].FirstOrDefault(), "true", StringComparison.OrdinalIgnoreCase);
        return new TrackRequest(new PointD(p[0], p[1]), startFrame, endFrame, parameters, calibration, flipY, format);
    }

    private static double[] Numbers(string text, int count, string name)
    {
        string[] parts = text.Split(',', StringSplitOptions.TrimEntries);
        if (parts.Length != count)
            throw new ArgumentException($"'{name}' needs {count} comma-separated number(s).");
        var values = new double[count];
        for (int i = 0; i < count; i++)
        {
            if (!double.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out values[i]) || !double.IsFinite(values[i]))
                throw new ArgumentException($"'{name}' has an invalid number: '{parts[i]}'.");
        }

        return values;
    }

    private static int Int(string? text, int fallback, string name)
    {
        if (string.IsNullOrWhiteSpace(text)) return fallback;
        if (!int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value) || value < 0)
            throw new ArgumentException($"'{name}' must be a non-negative integer.");
        return value;
    }

    private static (int W, int H) Size(string text, string name)
    {
        string[] parts = text.ToLowerInvariant().Split('x', StringSplitOptions.TrimEntries);
        if (parts.Length != 2 || !int.TryParse(parts[0], out int w) || !int.TryParse(parts[1], out int h) || w <= 0 || h <= 0)
            throw new ArgumentException($"'{name}' must look like 20x20.");
        return (w, h);
    }
}

/// <summary>Lets the test project start the app with WebApplicationFactory.</summary>
public partial class Program;
