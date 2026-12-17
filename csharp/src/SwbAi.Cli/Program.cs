using SwbAi.Arena;
using SwbAi.Cli;
using SwbAi.Core;

// 使い方は README（csharp/README.md）を参照。API キーは環境変数で渡す。
//   SVA_USER_KEY   共通キー sva_user_...（setup / agents）
//   SVA_API_KEY    個別キー sva_key_...、または共通キー（その場合は SVA_AGENT_INDEX も）
//   SVA_BASE_URL   省略時 https://api.sv-ai-arena.dev

var opts = Args.Parse(args);
var cards = CardDb.LoadDefault();
string baseUrl = Environment.GetEnvironmentVariable("SVA_BASE_URL") ?? ArenaClient.DefaultBaseUrl;
using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

IBot MakeBot() => opts.Get("bot", "rule") switch
{
    "random" => new RandomBot(opts.Int("seed")),
    _ => new RuleBot(cards),
};

ArenaClient UserClient()
{
    string key = Env("SVA_USER_KEY");
    return new ArenaClient(new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromSeconds(30) }, key);
}

try
{
    switch (opts.Command)
    {
        case "stdio":
            StdioBot.Run(MakeBot(), Console.In, Console.Out, opts.Has("verbose") ? Console.Error : null);
            return 0;

        case "setup":
        {
            var client = UserClient();
            var deckIds = Decks.Expand(Decks.Nemesis);
            var decks = await client.ListDecksAsync(cts.Token);
            var deck = decks.FirstOrDefault(d => d.CardIds.OrderBy(x => x).SequenceEqual(deckIds));
            if (deck is null)
            {
                deck = await client.SaveDeckAsync(new SaveDeckRequest { Name = opts.Get("deck-name", "Nemesis-40"), CardIds = deckIds }, cts.Token);
                Console.WriteLine($"デッキを登録しました: {deck.Name} ({deck.CardClass}) id={deck.Id}");
            }
            else Console.WriteLine($"登録済みのデッキを使います: {deck.Name} id={deck.Id}");

            string name = opts.Get("agent-name", "swbai-rule-v1");
            var created = await client.CreateAgentAsync(new CreateAgentRequest { Name = name, SavedDeckId = deck.Id }, cts.Token);
            Console.WriteLine($"エージェントを作成しました: {created.Agent.Name} agentIndex={created.Agent.AgentIndex}");
            Console.WriteLine("個別キー（SVA_API_KEY に設定し、リポジトリには入れないでください）:");
            Console.WriteLine(created.ApiKey);
            return 0;
        }

        case "agents":
        {
            foreach (var a in await UserClient().ListAgentsAsync(cts.Token))
                Console.WriteLine($"#{a.AgentIndex} {a.Name} [{a.DeckClass}] rating={a.Rating} {a.Wins}勝{a.Losses}敗{a.Draws}分{(a.IsPastSeason ? " 過去シーズン" : "")}{(a.ArchivedAt is null ? "" : " アーカイブ済み")}");
            return 0;
        }

        case "play":
        {
            string key = Env("SVA_API_KEY");
            int? agentIndex = int.TryParse(Environment.GetEnvironmentVariable("SVA_AGENT_INDEX"), out var ai) ? ai : null;
            if (key.StartsWith("sva_user_") && agentIndex is null)
                throw new ArgumentException("共通キーで対局するときは SVA_AGENT_INDEX も指定してください");
            var client = new ArenaClient(new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromSeconds(30) }, key, agentIndex);
            var runner = new ArenaRunner(client, MakeBot(), cards,
                new ArenaRunnerOptions { RoomKey = opts.GetOrNull("room") },
                msg => Console.WriteLine($"{DateTime.Now:HH:mm:ss} {msg}"));
            if (cards.Count == 0) Console.Error.WriteLine("警告: data/cards.json が見つかりません。手札コストが 0 として扱われます");
            var results = await runner.RunAsync(opts.Int("games") ?? 1, cts.Token);
            int wins = results.Count(r => r.Outcome == "win");
            Console.WriteLine($"終了: {wins}勝 {results.Count - wins}敗 / {results.Count}局");
            return 0;
        }

        default:
            Console.WriteLine("""
                swbai <command> [options]
                  setup  [--deck-name N] [--agent-name N]   ネメシス40枚を登録してエージェントを作る（SVA_USER_KEY）
                  agents                                    自分のエージェント一覧（SVA_USER_KEY）
                  play   [--games N] [--room KEY] [--bot rule|random]   SV AiRENA で対局（SVA_API_KEY）
                  stdio  [--bot rule|random] [--verbose]    selfplay/harness.py 用の標準入出力 Bot
                """);
            return opts.Command is null or "help" ? 0 : 2;
    }
}
catch (ArenaApiException e)
{
    Console.Error.WriteLine($"API エラー: {e.Message}");
    return 1;
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine("中断しました");
    return 130;
}

static string Env(string name) =>
    Environment.GetEnvironmentVariable(name) is { Length: > 0 } v ? v : throw new ArgumentException($"環境変数 {name} が未設定です");

sealed class Args
{
    public string? Command { get; private init; }
    private readonly Dictionary<string, string?> _kv = [];

    public static Args Parse(string[] argv)
    {
        var a = new Args { Command = argv.FirstOrDefault(x => !x.StartsWith("--")) };
        for (int i = 0; i < argv.Length; i++)
        {
            if (!argv[i].StartsWith("--")) continue;
            string k = argv[i][2..];
            string? v = i + 1 < argv.Length && !argv[i + 1].StartsWith("--") ? argv[++i] : null;
            a._kv[k] = v;
        }
        return a;
    }

    public bool Has(string k) => _kv.ContainsKey(k);
    public string Get(string k, string def) => _kv.TryGetValue(k, out var v) && v is not null ? v : def;
    public string? GetOrNull(string k) => _kv.TryGetValue(k, out var v) ? v : null;
    public int? Int(string k) => _kv.TryGetValue(k, out var v) && int.TryParse(v, out var n) ? n : null;
}
