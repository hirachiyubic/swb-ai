using System.Text.Json;
using SwbAi.Arena;
using SwbAi.Core;

namespace SwbAi.Cli;

/// <summary>
/// 自分のエージェント2体を、同じ合言葉のルームマッチで指定局数だけ連続対戦させる（レートは動かない）。
/// 共通キー1本＋X-Agent-Index で2体を動かすので、個別キーは要らない。
/// ログは log-dir/selfplay-日時.log、1局ごとの結果は同名の .jsonl に保存する。
/// </summary>
public static class SelfPlay
{
    public static async Task<int> RunAsync(
        int games, string? room, string agents, IBot botA, IBot botB, string logDir,
        CardDb cards, ChoiceHints hints, Func<int?, ArenaClient> clientFor, CancellationToken ct)
    {
        var idx = agents.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        if (idx.Length != 2 || idx[0] == idx[1]) throw new ArgumentException("--agents は 1,2 のように別々のエージェント番号を2つ指定してください（swbai agents で確認）");
        room ??= "swbai-self-" + Guid.NewGuid().ToString("N")[..12];

        Directory.CreateDirectory(logDir);
        string stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss");
        string logPath = Path.Combine(logDir, $"selfplay-{stamp}.log");
        string jsonlPath = Path.Combine(logDir, $"selfplay-{stamp}.jsonl");
        using var logFile = new StreamWriter(logPath, append: false) { AutoFlush = true };
        var gate = new object();
        void Log(string who, string msg)
        {
            string line = $"{DateTime.Now:HH:mm:ss} [{who}] {msg}";
            lock (gate)
            {
                logFile.WriteLine(line);
                // 画面には対局の開始・結果だけ出す（1手ごとの行はファイルにだけ残す）
                if (!msg.StartsWith("  ")) Console.WriteLine(line);
            }
        }

        Console.WriteLine($"自己対戦: エージェント #{idx[0]}({botA.Name}) 対 #{idx[1]}({botB.Name})、{games}局、合言葉 {room}");
        Console.WriteLine($"ログ: {Path.GetFullPath(logPath)}");

        var opt = new ArenaRunnerOptions { RoomKey = room, MatchPollInterval = TimeSpan.FromSeconds(3) };
        var runnerA = new ArenaRunner(clientFor(idx[0]), botA, cards, opt, m => Log($"#{idx[0]}", m), hints);
        var runnerB = new ArenaRunner(clientFor(idx[1]), botB, cards, opt, m => Log($"#{idx[1]}", m), hints);
        // 片方が落ちたら、もう片方が相手を待ち続けないように両方止める
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct);
        async Task<List<GameResult>> Run(ArenaRunner r)
        {
            try { return await r.RunAsync(games, linked.Token); }
            catch { linked.Cancel(); throw; }
        }
        var results = await Task.WhenAll(Run(runnerA), Run(runnerB));

        int aWins = results[0].Count(r => r.Outcome == "win");
        int bWins = results[1].Count(r => r.Outcome == "win");
        int aFirstWins = results[0].Count(r => r.Outcome == "win" && r.Seat == 0);
        using (var jsonl = new StreamWriter(jsonlPath))
        {
            foreach (var r in results[0])
                jsonl.WriteLine(JsonSerializer.Serialize(new
                {
                    gameId = r.GameId,
                    agentA = idx[0],
                    agentB = idx[1],
                    aSeat = r.Seat,
                    winnerSeat = r.Winner,
                    bothLose = r.BothLose,
                    turns = r.Turns,
                    outcomeForA = r.Outcome,
                }));
        }
        string summary = $"結果: #{idx[0]}({botA.Name}) {aWins}勝 / #{idx[1]}({botB.Name}) {bWins}勝 / 全{results[0].Count}局（#{idx[0]} の先攻時の勝ち {aFirstWins}）";
        Log("total", summary);
        Console.WriteLine($"1局ごとの結果: {Path.GetFullPath(jsonlPath)}");
        return 0;
    }
}
