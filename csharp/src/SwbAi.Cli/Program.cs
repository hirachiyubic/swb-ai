using SwbAi.Arena;
using SwbAi.Cli;
using SwbAi.Core;
using SwbAi.Policy;

// 使い方は README（csharp/README.md）を参照。API キーは環境変数で渡す。
//   SVA_USER_KEY   共通キー sva_user_...（setup / agents）
//   SVA_API_KEY    個別キー sva_key_...、または共通キー（その場合は SVA_AGENT_INDEX も）
//   SVA_BASE_URL   省略時 https://api.sv-ai-arena.dev

var opts = Args.Parse(args);
var cards = CardDb.LoadDefault();
var hints = ChoiceHints.LoadDefault();
string baseUrl = Environment.GetEnvironmentVariable("SVA_BASE_URL") ?? ArenaClient.DefaultBaseUrl;
using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cts.Cancel(); };

IBot MakeBot(string? name = null) => (name ?? opts.Get("bot", "rule")) switch
{
    "random" => new RandomBot(opts.Int("seed")),
    "rule" => new RuleBot(cards),
    "policy" => MakePolicy(),
    "teacher" => MakeTeacher(),
    var other => throw new ArgumentException($"--bot は rule / random / policy / teacher のどれかです（{other}）"),
};

// swb-core 付属の探索 Bot（--worlds、--beam で強さと速さを調整。既定 2 / 8）
IBot MakeTeacher()
{
    SwbNative.EnsureLoaded();
    bool quiet = opts.Command == "stdio" && !opts.Has("verbose");
    Action<string>? log = quiet ? null : msg => Console.Error.WriteLine(msg);
    return new ArenaTeacherBot(cards, opts.Int("worlds") ?? 2, opts.Int("beam") ?? 8, (ulong)(opts.Int("seed") ?? 0), log,
        ParseWeights(opts.GetOrNull("weights")),
        opts.GetOrNull("value-model") is { } vm ? new PolicyModel(vm) : null,
        float.Parse(opts.Get("value-alpha", "1"), System.Globalization.CultureInfo.InvariantCulture),
        opts.Int("world-chunk"),
        ParseWeights(opts.GetOrNull("search")),
        opts.GetOrNull("opp-value-model") is { } ovm ? new PolicyModel(ovm) : null,
        opts.Int("opp-value-class"),
        opts.GetOrNull("mulligan") is { } mk ? Decks.MulliganByName(mk) : null,
        opts.GetOrNull("prior-model") is { } pm ? new PolicyModel(pm) : null,
        float.Parse(opts.Get("prior-weight", "0.03"), System.Globalization.CultureInfo.InvariantCulture));
}

// --weights hand_power=0.15,hand_card=1.3（none で swb-core の既定値、省略で調整済みの値）
static IReadOnlyDictionary<string, float>? ParseWeights(string? s)
{
    if (s is null) return null;
    var d = new Dictionary<string, float>();
    if (s == "none") return d;
    foreach (var kv in s.Split(',', StringSplitOptions.RemoveEmptyEntries))
    {
        var p = kv.Split('=');
        if (p.Length != 2 || !float.TryParse(p[1], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v))
            throw new ArgumentException($"--weights は 名前=値 をカンマ区切りで（{kv}）");
        d[p[0].Trim()] = v;
    }
    return d;
}

// BC 方策（--model に bc_policy.onnx、または環境変数 SWB_MODEL）。swb_ffi と data/swb_bundle.json も要る
IBot MakePolicy()
{
    string path = opts.GetOrNull("model") ?? Environment.GetEnvironmentVariable("SWB_MODEL")
        ?? throw new ArgumentException("--bot policy には --model <bc_policy.onnx のパス> が必要です");
    SwbNative.EnsureLoaded();
    bool quiet = opts.Command == "stdio" && !opts.Has("verbose");
    Action<string>? log = quiet ? null : msg => Console.Error.WriteLine(msg);
    if (!quiet) Console.Error.WriteLine($"方策を読み込みました: {path}（{SwbNative.Version}）");
    return new ArenaPolicyBot(new PolicyModel(path), cards, log);
}

ArenaClient UserClientFor(int? agentIndex) =>
    new(new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromSeconds(30) }, UserKey(), agentIndex);

ArenaClient UserClient() => UserClientFor(null);

// 同じ40枚が登録済みならそれを、なければ新しく登録して返す
async Task<SavedDeck> SavedDeckFor(ArenaClient client, string deckName)
{
    var ids = Decks.Expand(Decks.ByName(deckName));
    var deck = (await client.ListDecksAsync(cts.Token)).FirstOrDefault(d => d.CardIds.OrderBy(x => x).SequenceEqual(ids));
    if (deck is not null)
    {
        Console.WriteLine($"登録済みのデッキを使います: {deck.Name} id={deck.Id}");
        return deck;
    }
    deck = await client.SaveDeckAsync(new SaveDeckRequest { Name = opts.Get("deck-name", $"{char.ToUpperInvariant(deckName[0])}{deckName[1..]}-40"), CardIds = ids }, cts.Token);
    Console.WriteLine($"デッキを登録しました: {deck.Name} ({deck.CardClass}) id={deck.Id}");
    return deck;
}

string UserKey()
{
    string key = Env("SVA_USER_KEY");
    if (!key.StartsWith("sva_user_"))
        throw new ArgumentException("SVA_USER_KEY には共通キー（sva_user_...）を入れてください。sva_key_... は対局用の個別キーで、SVA_API_KEY に入れます");
    return key;
}

try
{
    switch (opts.Command)
    {
        case "stdio":
            StdioBot.Run(MakeBot(), Console.In, Console.Out, opts.Has("verbose") ? Console.Error : null, cards);
            return 0;

        case "setup":
        {
            var client = UserClient();
            var deck = await SavedDeckFor(client, opts.Get("deck", "nightmare"));

            string name = opts.Get("agent-name", "swbai-rule-v1");
            var created = await client.CreateAgentAsync(new CreateAgentRequest { Name = name, SavedDeckId = deck.Id }, cts.Token);
            Console.WriteLine($"エージェントを作成しました: {created.Agent.Name} agentIndex={created.Agent.AgentIndex}");
            Console.WriteLine("個別キー（SVA_API_KEY に設定し、リポジトリには入れないでください）:");
            Console.WriteLine(created.ApiKey);
            return 0;
        }

        case "set-deck":
        {
            var client = UserClient();
            int index = opts.Int("agent") ?? throw new ArgumentException("--agent にエージェント番号（swbai agents で確認）を入れてください");
            var current = (await client.ListAgentsAsync(cts.Token)).FirstOrDefault(a => a.AgentIndex == index)
                ?? throw new ArgumentException($"エージェント #{index} がありません");
            var deck = await SavedDeckFor(client, opts.Get("deck", "nightmare"));
            string name = opts.Get("agent-name", current.Name);
            await client.UpdateAgentAsync(index, new UpdateAgentRequest { Name = name, SavedDeckId = deck.Id }, cts.Token);
            Console.WriteLine($"#{index} {name} のデッキを {deck.Name} にしました");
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
                throw new ArgumentException("SVA_API_KEY に共通キー（sva_user_...）が入っています。setup で表示された個別キー（sva_key_...）を入れるか、共通キーのまま使うなら SVA_AGENT_INDEX にエージェント番号（swbai agents で確認）も入れてください");
            if (!key.StartsWith("sva_user_") && !key.StartsWith("sva_key_"))
                throw new ArgumentException("SVA_API_KEY の形式が違います（sva_key_... か sva_user_... のはずです）");
            var client = new ArenaClient(new HttpClient { BaseAddress = new Uri(baseUrl), Timeout = TimeSpan.FromSeconds(30) }, key, agentIndex);
            var bot = MakeBot();
            var runner = new ArenaRunner(client, bot, cards,
                new ArenaRunnerOptions { RoomKey = opts.GetOrNull("room"), StateDir = opts.GetOrNull("state-dir") },
                msg => Console.WriteLine($"{DateTime.Now:HH:mm:ss} {msg}"), hints);
            if (bot is ArenaTeacherBot tb)
                runner.GameEnded = _ => Console.WriteLine($"{DateTime.Now:HH:mm:ss}   通算: リーサル計算で倒し切った手番 {tb.LethalTurns}（手 {tb.LethalMoves}）、" +
                    $"リーサル計算1回の最大 {tb.LethalMaxSeconds:F1}秒、探索 {tb.SearchMoves} 手 / RuleBot {tb.FallbackMoves} 手");
            if (cards.Count == 0) Console.Error.WriteLine("警告: data/cards.json が見つかりません。手札コストが 0 として扱われます");
            var results = await runner.RunAsync(opts.Int("games") ?? 1, cts.Token);
            int wins = results.Count(r => r.Outcome == "win");
            Console.WriteLine($"終了: {wins}勝 {results.Count - wins}敗 / {results.Count}局");
            return 0;
        }

        case "specs":
        {
            // --state-dir で残した state（1行1手番）を、swb-core に渡す LiveSpec に直して1行ずつ出す（振り返り用）
            foreach (var line in File.ReadLines(opts.Get("states", "states.jsonl")))
            {
                var st = System.Text.Json.JsonSerializer.Deserialize<GameStateResponse>(line, ArenaJson.Options)!;
                if (st.Status != "finished") Console.WriteLine(LiveSpecBuilder.Build(st, cards));
            }
            return 0;
        }

        case "bench-memory":
        {
            // 探索 Bot を LiveSpec の列（1行1局面）で繰り返し動かし、メモリの増え方を見る診断用
            SwbNative.EnsureLoaded();
            var specs = File.ReadAllLines(opts.Get("specs", "specs.jsonl"));
            using var teacher = new SwbNative.Teacher(opts.Int("worlds") ?? 16, opts.Int("beam") ?? 64, 1);
            using var vm = opts.GetOrNull("value-model") is { } vmp ? new PolicyModel(vmp) : null;
            if (vm is not null) teacher.SetValueModel(vm, float.Parse(opts.Get("value-alpha", "0.5"), System.Globalization.CultureInfo.InvariantCulture));
            if (opts.Int("world-chunk") is { } wc) teacher.SetParam("world_chunk", wc);
            foreach (var (name, v) in ParseWeights(opts.GetOrNull("search")) ?? new Dictionary<string, float>()) teacher.SetParam(name, v);
            int rounds = opts.Int("rounds") ?? 1, k = 0, rolled = 0;
            double total = 0, slowest = 0;
            for (int r = 0; r < rounds; r++)
                foreach (var spec in specs)
                {
                    using var env = new SwbNative.Env(spec);
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    teacher.Act(env);
                    double sec = sw.Elapsed.TotalSeconds;
                    total += sec;
                    if (sec > slowest) slowest = sec;
                    if (teacher.LastRollouts().Count > 0) rolled++;
                    if (sec > 30) Console.WriteLine($"  {k + 1}手目: {sec:F0}秒");
                    if (++k % 100 == 0)
                        Console.WriteLine($"{k}手 RSS={Environment.WorkingSet / (1 << 20)}MB GCヒープ={GC.GetTotalMemory(false) / (1 << 20)}MB");
                }
            Console.WriteLine($"{k}手 平均 {total / Math.Max(k, 1):F1}秒 最大 {slowest:F0}秒 続きを打って比べた手 {rolled} RSS={Environment.WorkingSet / (1 << 20)}MB");
            return 0;
        }

        case "selfplay":
            return await SelfPlay.RunAsync(opts.Int("games") ?? 10, opts.GetOrNull("room"), opts.Get("agents", "1,2"),
                MakeBot(opts.Get("bot-a", "rule")), MakeBot(opts.Get("bot-b", "rule")),
                opts.Get("log-dir", "results"), cards, hints, UserClientFor, cts.Token);

        default:
            Console.WriteLine("""
                swbai <command> [options]
                  setup  [--deck nightmare|royal|bishop|nemesis|nightmare11|royal-snow|royal-enhance|nightmare11-mid|nightmare11-revive] [--deck-name N] [--agent-name N]
                                                            40枚のデッキを登録してエージェントを作る（SVA_USER_KEY）
                  set-deck --agent 番号 --deck 名前 [--agent-name N]  エージェントのデッキ（と名前）を変える（SVA_USER_KEY）
                  agents                                    自分のエージェント一覧（SVA_USER_KEY）
                  play   [--games N] [--room KEY] [--bot rule|random|policy|teacher] [--model bc_policy.onnx]
                         [--worlds 2 --beam 8 --weights hand_power=0.15,...]   teacher の強さと評価の重み
                         [--value-model ppo_policy.onnx --value-alpha 1]       teacher の盤面評価をモデルの勝ち負け予測に
                         [--opp-value-model allclass.onnx]                     相手視点の局面だけ別のモデルで採点
                         [--mulligan nightmare|nightmare11|royal-snow|royal-enhance|nightmare11-mid|nightmare11-revive|nightmare11-seat]                            デッキ専用のマリガン（省略でコスト3以下を残す）
                         [--prior-model arena_bc.onnx --prior-weight 0.03]     上位の手をまねた方策を探索の評価に足す
                         [--opp-value-class 6]                                 相手がそのクラス番号のときだけ（6 はビショップ）
                         [--search compact=0,node_cap=40000]                    teacher の探索の作り（compact=0 で局面を丸ごと持つ元の探索）
                         [--search lethal_nodes=1000000,lethal_worlds=8]        teacher の探索の前にリーサル計算（このターンで倒し切る手順を探す）
                         [--search second_plan=1]                               後攻のナイトメアの打ち方（1 前のめり、2 キャットまでエクストラPPをためる）
                         [--search policy_only=1]                               先読みをやめ、手・選択・マリガンをすべて方策（方策入りの .tkn）で決める
                         [--search policy_mulligan=1]                           先読みは残し、マリガンだけ方策で決める
                         [--state-dir DIR]                                      自分の手番ごとの state を残す（棋譜の振り返り用）
                         [--world-chunk 4]                                      元の探索（compact=0）で一度に探索する世界の数（0 で分けない）
                                                            SV AiRENA で対局（SVA_API_KEY）
                  selfplay [--games N] [--agents 1,2] [--bot-a rule] [--bot-b rule] [--room KEY] [--log-dir results]
                                                            自分のエージェント2体をルームマッチで連続対戦（SVA_USER_KEY）
                  stdio  [--bot rule|random|policy] [--model M] [--verbose]   selfplay/harness.py 用の標準入出力 Bot
                """);
            return opts.Command is null or "help" ? 0 : 2;
    }
}
catch (ArenaApiException e)
{
    Console.Error.WriteLine($"API エラー: {e.Message}");
    if (e.Status == System.Net.HttpStatusCode.Unauthorized) Console.Error.WriteLine("キーが正しいか（コピー漏れや余分な文字がないか）確認してください");
    return 1;
}
catch (ArgumentException e)
{
    Console.Error.WriteLine($"設定エラー: {e.Message}");
    return 2;
}
catch (Exception e) when (e is DllNotFoundException or FileNotFoundException or SwbNativeException)
{
    Console.Error.WriteLine($"方策の準備に失敗しました: {e.Message}");
    Console.Error.WriteLine("swb_ffi.dll（Windows）/ libswb_ffi.so を実行ファイルの隣か native/ に置き、data/swb_bundle.json があるか確認してください");
    return 1;
}
catch (HttpRequestException e)
{
    Console.Error.WriteLine($"通信エラー: {e.Message}（ネットワーク接続を確認してください）");
    return 1;
}
catch (OperationCanceledException)
{
    Console.Error.WriteLine("中断しました");
    return 130;
}

static string Env(string name)
{
    string v = (Environment.GetEnvironmentVariable(name) ?? "").Trim();
    if (v.Length == 0) throw new ArgumentException($"環境変数 {name} が未設定です");
    if (v.Any(ch => ch > 0x7E || ch < 0x21))
        throw new ArgumentException($"{name} に半角英数字以外の文字（全角文字や空白など）が入っています。マイページからキーをコピーし直してください");
    return v;
}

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
