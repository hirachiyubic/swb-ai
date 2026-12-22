using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;

namespace SwbAi.Arena;

public sealed class ArenaApiException(HttpStatusCode status, string error, string message)
    : Exception($"{(int)status} {error}: {message}")
{
    public HttpStatusCode Status { get; } = status;
    public string Error { get; } = error;
    public string ApiMessage { get; } = message;
}

/// <summary>
/// SV AiRENA の HTTP クライアント。認証は X-Api-Key（個別キー sva_key_...）、
/// または共通キー sva_user_... ＋ X-Agent-Index。キーは呼び出し側が環境変数から渡す。
/// </summary>
public sealed class ArenaClient
{
    public const string DefaultBaseUrl = "https://api.sv-ai-arena.dev";

    private readonly HttpClient _http;
    private readonly string _apiKey;
    private readonly int? _agentIndex;

    public ArenaClient(HttpClient http, string apiKey, int? agentIndex = null)
    {
        _http = http;
        _apiKey = apiKey;
        _agentIndex = agentIndex;
        _http.BaseAddress ??= new Uri(DefaultBaseUrl);
    }

    /// <summary>ネットワークや 5xx の一時的な失敗を数回だけ再試行する。</summary>
    public int MaxRetries { get; init; } = 4;

    public Func<TimeSpan, CancellationToken, Task> Delay { get; init; } = Task.Delay;

    // ---------- ユーザー共通キー（X-Agent-Index なし） ----------

    public Task<List<SavedDeck>> ListDecksAsync(CancellationToken ct = default) =>
        SendAsync<List<SavedDeck>>(HttpMethod.Get, "/api/deck/user-key", null, withAgentIndex: false, ct);

    public Task<SavedDeck> SaveDeckAsync(SaveDeckRequest req, CancellationToken ct = default) =>
        SendAsync<SavedDeck>(HttpMethod.Post, "/api/deck/user-key", req, withAgentIndex: false, ct);

    public Task<List<AgentSummary>> ListAgentsAsync(CancellationToken ct = default) =>
        SendAsync<List<AgentSummary>>(HttpMethod.Get, "/api/agent/user-key", null, withAgentIndex: false, ct);

    public Task<CreateAgentResponse> CreateAgentAsync(CreateAgentRequest req, CancellationToken ct = default) =>
        SendAsync<CreateAgentResponse>(HttpMethod.Post, "/api/agent/user-key", req, withAgentIndex: false, ct);

    /// <summary>エージェントの名前と使うデッキを変える。待機中・対局中は 409。</summary>
    public Task<AgentSummary> UpdateAgentAsync(int agentIndex, CreateAgentRequest req, CancellationToken ct = default) =>
        SendAsync<AgentSummary>(HttpMethod.Put, $"/api/agent/user-key/{agentIndex}", req, withAgentIndex: false, ct);

    // ---------- 対局（個別キー、または共通キー＋X-Agent-Index） ----------

    public Task<JoinGameResponse> JoinGameAsync(bool newGame, string? roomKey, CancellationToken ct = default)
    {
        var q = new List<string>();
        if (newGame) q.Add("newGame=true");
        if (!string.IsNullOrEmpty(roomKey)) q.Add("key=" + Uri.EscapeDataString(roomKey));
        string path = "/api/join-game" + (q.Count > 0 ? "?" + string.Join("&", q) : "");
        return SendAsync<JoinGameResponse>(HttpMethod.Post, path, new { }, withAgentIndex: true, ct);
    }

    /// <summary>pollPath は /api からの相対パス（例 /matchmaking/{ticketId}）。</summary>
    public Task<JoinGameResponse> PollAsync(string pollPath, CancellationToken ct = default)
    {
        string path = pollPath.StartsWith("/api/") ? pollPath : "/api" + (pollPath.StartsWith('/') ? "" : "/") + pollPath;
        return SendAsync<JoinGameResponse>(HttpMethod.Post, path, null, withAgentIndex: true, ct);
    }

    public Task<GameStateResponse> GetStateAsync(string gameId, CancellationToken ct = default) =>
        SendAsync<GameStateResponse>(HttpMethod.Get, $"/api/games/{gameId}/state", null, withAgentIndex: true, ct);

    public Task<GameStateResponse> SubmitActionAsync(string gameId, SubmitActionRequest req, CancellationToken ct = default) =>
        SendAsync<GameStateResponse>(HttpMethod.Post, $"/api/games/{gameId}/action", req, withAgentIndex: true, ct, retryTransient: false);

    public Task<GameStateResponse> ResignAsync(string gameId, CancellationToken ct = default) =>
        SendAsync<GameStateResponse>(HttpMethod.Post, $"/api/games/{gameId}/resign", new { }, withAgentIndex: true, ct, retryTransient: false);

    // ---------- 共通処理 ----------

    private async Task<T> SendAsync<T>(HttpMethod method, string path, object? body, bool withAgentIndex, CancellationToken ct, bool retryTransient = true)
    {
        for (int attempt = 0; ; attempt++)
        {
            using var req = new HttpRequestMessage(method, path);
            req.Headers.Add("X-Api-Key", _apiKey);
            if (withAgentIndex && _agentIndex is int idx) req.Headers.Add("X-Agent-Index", idx.ToString());
            if (body is not null)
                req.Content = new StringContent(JsonSerializer.Serialize(body, ArenaJson.Options), Encoding.UTF8, "application/json");

            HttpResponseMessage resp;
            try
            {
                resp = await _http.SendAsync(req, ct);
            }
            catch (HttpRequestException) when (retryTransient && attempt < MaxRetries)
            {
                await Delay(Backoff(attempt), ct);
                continue;
            }

            using (resp)
            {
                if (resp.IsSuccessStatusCode)
                    return (await resp.Content.ReadFromJsonAsync<T>(ArenaJson.Options, ct))!;

                if ((int)resp.StatusCode >= 500 && retryTransient && attempt < MaxRetries)
                {
                    await Delay(Backoff(attempt), ct);
                    continue;
                }
                string text = await resp.Content.ReadAsStringAsync(ct);
                ApiError? err = null;
                try { err = JsonSerializer.Deserialize<ApiError>(text, ArenaJson.Options); } catch (JsonException) { }
                throw new ArenaApiException(resp.StatusCode, err?.Error ?? "http_error", err?.Message ?? text);
            }
        }
    }

    private static TimeSpan Backoff(int attempt) => TimeSpan.FromSeconds(Math.Min(16, 1 << attempt));
}
