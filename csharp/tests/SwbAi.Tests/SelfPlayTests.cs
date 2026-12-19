using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using SwbAi.Arena;
using SwbAi.Cli;
using SwbAi.Core;
using Xunit;

namespace SwbAi.Tests;

public class SelfPlayTests
{
    private static readonly CardDb Cards = CardDb.LoadDefault();
    private static readonly ChoiceHints Hints = ChoiceHints.LoadDefault();

    private static GameStateResponse State(string name) =>
        System.Text.Json.JsonSerializer.Deserialize<GameStateResponse>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", name)), ArenaJson.Options)!;

    [Fact]
    public void HintsAreLoaded() => Assert.True(Hints.Count >= 5);

    [Fact]
    public void ImariDiscardChoiceMapsToOtherHandCards()
    {
        var s = State("arena_state_main.json");
        var v = ArenaAdapter.ToView(s, Cards);
        // 手札 [9コスト, 2コスト, 執事] の位置1でイマリを出す想定。候補は残り2枚
        var a = new LegalAction { ActionType = "move", MoveKind = "Play", Index = 1, CardId = 10574120, Choices = [0, 1] };
        var c = ArenaAdapter.ChoiceCandidates(a, v, Hints);
        Assert.Equal(new int?[] { 0, 2 }, c.Select(x => x.Choice!.Slot));
        Assert.All(c, x => Assert.Equal(ChoiceZone.Hand, x.Choice!.Zone));
        // RuleBot は軽い方（位置2、執事）を捨てる
        Assert.Equal(1, new RuleBot(Cards).Choose(v with { Phase = Phase.Choice }, c));
    }

    [Fact]
    public void EnemyTargetChoiceUsesBoardWhenCountMatches()
    {
        var s = State("arena_state_main.json");
        var v = ArenaAdapter.ToView(s, Cards);
        var a = new LegalAction { ActionType = "move", MoveKind = "Play", Index = 0, CardId = 11074110, Choices = [0] };
        var c = ArenaAdapter.ChoiceCandidates(a, v, Hints);
        Assert.Equal(ChoiceZone.Board, c.Single().Choice!.Zone);
        Assert.False(c.Single().Choice!.Mine);
    }

    [Fact]
    public void UnknownOrMismatchedChoicesStayOpaque()
    {
        var v = ArenaAdapter.ToView(State("arena_state_main.json"), Cards);
        var unknown = new LegalAction { ActionType = "move", MoveKind = "Play", Index = 0, CardId = 10573310, Choices = [0, 1, 2] };
        Assert.All(ArenaAdapter.ChoiceCandidates(unknown, v, Hints), x => Assert.Equal(ChoiceZone.Unknown, x.Choice!.Zone));
        var mismatch = new LegalAction { ActionType = "move", MoveKind = "Play", Index = 0, CardId = 11074110, Choices = [0, 1, 2, 3] };
        Assert.All(ArenaAdapter.ChoiceCandidates(mismatch, v, Hints), x => Assert.Equal(ChoiceZone.Unknown, x.Choice!.Zone));
    }

    /// <summary>X-Agent-Index ごとに待機し、2体そろったら対局を作る偽サーバー。対局は state を取った時点で終局済み。</summary>
    private sealed class PairingArena : HttpMessageHandler
    {
        private readonly object _gate = new();
        private readonly Dictionary<string, (string Game, int Seat)> _assigned = [];
        private readonly HashSet<string> _waiting = [];
        private int _games;
        public readonly List<string> Rooms = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage req, CancellationToken ct)
        {
            string agent = req.Headers.GetValues("X-Agent-Index").Single();
            string path = req.RequestUri!.AbsolutePath;
            string json;
            lock (_gate)
            {
                if (path == "/api/join-game")
                {
                    Rooms.Add(req.RequestUri.Query);
                    if (!_assigned.ContainsKey(agent))
                    {
                        var other = _waiting.FirstOrDefault(a => a != agent);
                        if (other is null) _waiting.Add(agent);
                        else
                        {
                            _waiting.Remove(other);
                            string g = $"00000000-0000-4000-8000-{++_games:D12}";
                            _assigned[other] = (g, 0);
                            _assigned[agent] = (g, 1);
                        }
                    }
                    json = _assigned.TryGetValue(agent, out var m)
                        ? $$"""{"status":"matched","gameId":"{{m.Game}}","seat":{{m.Seat}},"opponentName":"x","opponentRating":1500,"isRated":false}"""
                        : """{"status":"waiting","gameId":null,"seat":null,"opponentName":null,"opponentRating":null}""";
                }
                else
                {
                    var (g, seat) = _assigned[agent];
                    var n = JsonNode.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "arena_state_main.json")))!;
                    n["gameId"] = g; n["status"] = "finished"; n["phase"] = "finished"; n["isYourTurn"] = false;
                    n["yourSeat"] = seat; n["legalActions"] = new JsonArray(); n["battle"]!["winner"] = 0;
                    json = n.ToJsonString();
                    _assigned.Remove(agent);
                }
            }
            return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(json, Encoding.UTF8, "application/json") });
        }
    }

    [Fact]
    public async Task RunsBothAgentsAndWritesLogs()
    {
        var fake = new PairingArena();
        string dir = Path.Combine(Path.GetTempPath(), "swbai-selfplay-" + Guid.NewGuid().ToString("N"));
        ArenaClient ClientFor(int? i) => new(new HttpClient(fake) { BaseAddress = new Uri("https://arena.test") }, "sva_user_test", i) { Delay = (_, _) => Task.CompletedTask };

        int code = await SelfPlay.RunAsync(3, "room-x", "1,2", new RuleBot(Cards), new RandomBot(1), dir, Cards, Hints, ClientFor, CancellationToken.None);

        Assert.Equal(0, code);
        Assert.All(fake.Rooms, q => Assert.Equal("?key=room-x", q));
        var jsonl = Directory.GetFiles(dir, "*.jsonl").Single();
        var lines = File.ReadAllLines(jsonl);
        Assert.Equal(3, lines.Length);
        Assert.Contains("結果:", File.ReadAllText(Directory.GetFiles(dir, "*.log").Single()));
    }
}
