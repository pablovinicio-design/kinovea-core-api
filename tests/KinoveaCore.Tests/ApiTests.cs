using System.Net;
using System.Text.Json;
using Microsoft.AspNetCore.Mvc.Testing;
using Xunit;

namespace KinoveaCore.Tests;

public class ApiTests : IClassFixture<WebApplicationFactory<Program>>
{
    private readonly WebApplicationFactory<Program> factory;

    public ApiTests(WebApplicationFactory<Program> factory) => this.factory = factory;

    private static MultipartFormDataContent Form(string videoPath, params (string Name, string Value)[] fields)
    {
        var content = new MultipartFormDataContent();
        var file = new ByteArrayContent(File.ReadAllBytes(videoPath));
        file.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("video/x-msvideo");
        content.Add(file, "video", "clip.avi");
        foreach (var (name, value) in fields)
            content.Add(new StringContent(value), name);
        return content;
    }

    [Fact]
    public async Task HealthReturnsOk()
    {
        using HttpClient client = factory.CreateClient();
        HttpResponseMessage response = await client.GetAsync("/health");

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Contains("\"status\":\"ok\"", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task TrackReturnsCsvByDefault()
    {
        string video = SyntheticVideo.Create();
        try
        {
            using HttpClient client = factory.CreateClient();
            using var content = Form(video, ("point", "35,45"));
            HttpResponseMessage response = await client.PostAsync("/track", content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            string body = await response.Content.ReadAsStringAsync();
            string[] lines = body.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.Equal("frame,time_s,x_px,y_px,similarity,matched", lines[0]);
            Assert.Equal(SyntheticVideo.Frames + 1, lines.Length);
        }
        finally
        {
            File.Delete(video);
        }
    }

    [Fact]
    public async Task TrackReturnsJsonWithUploadedFileName()
    {
        string video = SyntheticVideo.Create();
        try
        {
            using HttpClient client = factory.CreateClient();
            using var content = Form(video, ("point", "35,45"), ("format", "json"), ("calib", "0,0,100,0,2,m"));
            HttpResponseMessage response = await client.PostAsync("/track", content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            using JsonDocument doc = JsonDocument.Parse(await response.Content.ReadAsStringAsync());
            Assert.Equal("clip.avi", doc.RootElement.GetProperty("metadata").GetProperty("video").GetString());
            Assert.Equal(SyntheticVideo.Frames, doc.RootElement.GetProperty("points").GetArrayLength());
        }
        finally
        {
            File.Delete(video);
        }
    }

    [Fact]
    public async Task TrackReturnsTrc()
    {
        string video = SyntheticVideo.Create();
        try
        {
            using HttpClient client = factory.CreateClient();
            using var content = Form(video, ("point", "35,45"), ("format", "trc"), ("calib", "0,0,100,0,2,m"));
            HttpResponseMessage response = await client.PostAsync("/track", content);

            Assert.Equal(HttpStatusCode.OK, response.StatusCode);
            Assert.StartsWith("PathFileType\t4\t(X/Y/Z)\tclip.trc", await response.Content.ReadAsStringAsync());
        }
        finally
        {
            File.Delete(video);
        }
    }

    [Fact]
    public async Task TrackRejectsBadInput()
    {
        string video = SyntheticVideo.Create();
        try
        {
            using HttpClient client = factory.CreateClient();

            using (var noPoint = Form(video))
                Assert.Equal(HttpStatusCode.BadRequest, (await client.PostAsync("/track", noPoint)).StatusCode);

            using (var trcNoCalib = Form(video, ("point", "35,45"), ("format", "trc")))
                Assert.Equal(HttpStatusCode.BadRequest, (await client.PostAsync("/track", trcNoCalib)).StatusCode);

            using (var noFile = new MultipartFormDataContent { { new StringContent("35,45"), "point" } })
                Assert.Equal(HttpStatusCode.BadRequest, (await client.PostAsync("/track", noFile)).StatusCode);

            using var notAVideo = new MultipartFormDataContent
            {
                { new ByteArrayContent(new byte[] { 1, 2, 3, 4 }), "video", "x.avi" },
                { new StringContent("35,45"), "point" },
            };
            Assert.Equal((HttpStatusCode)422, (await client.PostAsync("/track", notAVideo)).StatusCode);
        }
        finally
        {
            File.Delete(video);
        }
    }
}
