using System.Net;
using System.Text.Json;
using SwbAi.Core;

namespace SwbAi.Arena;

public sealed record GameResult(string GameId, int Seat, int? Winner, bool BothLose, int Turns, string? Opponent)
{
    public string Outcome => BothLose ? "both_lose" : Winner is null ? "no_result" : Winner == Seat ? "win" : "loss";
}

public sealed class ArenaRunnerOptions
{
    /// <summary>ルームマッチの合言葉。null なら公開レート戦。</summary>
    public string? RoomKey { get; init; }

    /// <summary>マッチング待機の確認間隔（API は30秒以内を要求）。</summary>
    public TimeSpan MatchPollInterval { get; init; } = TimeSpan.FromSeconds(5);

    /// <summary>相手の手番中に state を見に行く間隔。</summary>
    public TimeSpan StatePollInterval { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>この時間マッチしなければ諦める。</summary>
    public TimeSpan MatchTimeout { get; init; } = TimeSpan.FromMinutes(30);

    /// <summary>自分の手番ごとの state を「対局ID.jsonl」に残すフォルダ（棋譜の振り返り用）。null なら残さない。</summary>
    public string? StateDir { get; init; }
}

/// <summary>マッチング → 盤面取得 → 行動送信 を1局ずつ回す SV AiRENA 接続エージェント。</summary>
public sealed class ArenaRunner(ArenaClient client, IBot bot, CardDb cards, ArenaRunnerOptions? options = null, Action<string>? log = null, ChoiceHints? hints = null)
{
    private readonly ArenaRunnerOptions _opt = options ?? new();
    private readonly Action<string> _log = log ?? (_ => { });

    /// <summary>これまでの自分の1手（state を受けてから行動が通るまで）の最大時間。</summary>
    public TimeSpan MaxMoveTime { get; private set; }

    /// <summary>1局終わるごとに呼ばれる（結果のまとめの表示用）。</summary>
    public Action<GameResult>? GameEnded { get; set; }
    private readonly HashSet<string> _finished = [];

    public Func<TimeSpan, CancellationToken, Task> Delay { get; init; } = Task.Delay;

    public async Task<List<GameResult>> RunAsync(int games, CancellationToken ct = default)
    {
        var results = new List<GameResult>();
        for (int g = 0; g < games && !ct.IsCancellationRequested; g++)
        {
            var (gameId, opp) = await MatchAsync(ct);
            var r = await PlayGameAsync(gameId, opp, ct);
            results.Add(r);
            int w = results.Count(x => x.Outcome == "win");
            _log($"[{g + 1}/{games}] {r.Outcome} vs {r.Opponent} turns={r.Turns} game={r.GameId}  (通算 {w}勝{results.Count - w}敗、1手の最大 {MaxMoveTime.TotalSeconds:F0}秒)");
            GameEnded?.Invoke(r);
        }
        return results;
    }

    /// <summary>進行中の対局があれば再開し、なければキューに並んで相手を待つ。</summary>
    public async Task<(string GameId, string? Opponent)> MatchAsync(CancellationToken ct = default)
    {
        _log($"SV AiRENA に参加リクエストを送ります{(_opt.RoomKey is null ? "（レート戦）" : $"（ルームマッチ 合言葉={_opt.RoomKey}）")}");
        var resp = await client.JoinGameAsync(newGame: false, _opt.RoomKey, ct);
        if (resp.Status == "matched" && resp.GameId is string gid && _finished.Contains(gid))
            resp = await client.JoinGameAsync(newGame: true, _opt.RoomKey, ct);

        var deadline = DateTime.UtcNow + _opt.MatchTimeout;
        if (resp.Status != "matched") _log($"マッチング待機中{(_opt.RoomKey is null ? "（レート戦）" : "（ルームマッチ）")}…");
        while (resp.Status != "matched")
        {
            if (DateTime.UtcNow > deadline) throw new TimeoutException("マッチングが成立しませんでした");
            if (resp.Status != "waiting") throw new InvalidOperationException($"想定外の join-game 応答です: status={resp.Status}");
            await Delay(_opt.MatchPollInterval, ct);
            // pollPath が無い待機応答もある（公式サンプルも join-game を再送している）。そのときは join-game を送り直す
            resp = resp.PollPath is string poll
                ? await client.PollAsync(poll, ct)
                : await client.JoinGameAsync(newGame: false, _opt.RoomKey, ct);
        }
        _log($"対局開始 game={resp.GameId} seat={resp.Seat} 相手={resp.OpponentName}({resp.OpponentRating}) rated={resp.IsRated}");
        return (resp.GameId!, resp.OpponentName);
    }

    public async Task<GameResult> PlayGameAsync(string gameId, string? opponent = null, CancellationToken ct = default)
    {
        var state = await client.GetStateAsync(gameId, ct);
        int idle = 0;
        var waitSince = DateTime.UtcNow;
        var lastWaitLog = DateTime.UtcNow;
        while (state.Status != "finished")
        {
            ct.ThrowIfCancellationRequested();
            if (!state.IsYourTurn)
            {
                // 相手の手番が長いときは、何を待っているか分かるように1分ごとに状態を残す
                if (DateTime.UtcNow - lastWaitLog > TimeSpan.FromSeconds(60))
                {
                    lastWaitLog = DateTime.UtcNow;
                    _log($"  待機 {(int)(DateTime.UtcNow - waitSince).TotalSeconds}秒: seq={state.Seq} phase={state.Phase} current={state.Battle.Current} " +
                         $"turns={state.Battle.TotalTurns} isYourTurn={state.IsYourTurn} legal={state.LegalActions.Count}");
                }
                await Delay(_opt.StatePollInterval, ct);
                state = await client.GetStateAsync(gameId, ct);
                continue;
            }
            waitSince = lastWaitLog = DateTime.UtcNow;
            SaveState(gameId, state);
            var t0 = DateTime.UtcNow;
            var next = await ActOnceAsync(gameId, state, ct);
            var took = DateTime.UtcNow - t0;
            if (took > MaxMoveTime) MaxMoveTime = took;
            if (took > TimeSpan.FromSeconds(30)) _log($"  1手に {(int)took.TotalSeconds}秒かかりました（seq={state.Seq}）");
            if (next.Seq == state.Seq && next.IsYourTurn && next.Status != "finished")
            {
                // 何も通らなかった。詰まり防止に少し待って取り直す
                if (++idle > 5) throw new InvalidOperationException($"seq={state.Seq} でどの手も受理されませんでした");
                await Delay(_opt.StatePollInterval, ct);
                next = await client.GetStateAsync(gameId, ct);
            }
            else idle = 0;
            state = next;
        }
        SaveState(gameId, state);
        _finished.Add(gameId);
        return new GameResult(gameId, state.YourSeat, state.Battle.Winner, state.Battle.IsBothLose, state.Battle.TotalTurns, opponent);
    }

    private void SaveState(string gameId, GameStateResponse state)
    {
        if (_opt.StateDir is not { } dir) return;
        Directory.CreateDirectory(dir);
        File.AppendAllText(Path.Combine(dir, $"{gameId}.jsonl"), JsonSerializer.Serialize(state, ArenaJson.Options) + "\n");
    }

    /// <summary>
    /// 手番で1行動を決めて送る。choices が足りない（400 invalid_choices）なら後続の選択を足して再送し、
    /// それでも通らない手は外して選び直す。409（seq 不一致など）は state を取り直して返す。
    /// </summary>
    public async Task<GameStateResponse> ActOnceAsync(string gameId, GameStateResponse state, CancellationToken ct = default)
    {
        var view = ArenaAdapter.ToView(state, cards);
        var all = ArenaAdapter.ToCandidates(state, view, cards);
        var banned = new HashSet<ArenaCandidate>();

        while (true)
        {
            var pool = all.Where(c => !banned.Contains(c)).ToList();
            if (pool.Count == 0) return state;
            int chosen = bot is IArenaBot ab
                ? ab.ChooseArena(state, view, pool)
                : bot.Choose(view, pool.Select(p => p.Candidate).ToList());
            var pick = pool[Math.Clamp(chosen, 0, pool.Count - 1)];

            int firstPick = 0;
            var planned = (bot as IArenaBot)?.PlannedChoices;
            if (planned is { Count: > 0 } && pick.Source.ActionType == "move" && pick.Source.Choices is { Count: > 0 } pc0)
            {
                firstPick = Math.Max(0, pc0.IndexOf(planned[0]));
            }
            else if (pick.Source.ActionType == "move" && pick.Source.Choices is { Count: > 1 } ch)
            {
                var opts = ArenaAdapter.ChoiceCandidates(pick.Source, view, hints ?? ChoiceHints.Empty);
                int k = Math.Clamp(bot.Choose(view with { Phase = Phase.Choice }, opts), 0, opts.Count - 1);
                firstPick = k;
                if (opts[k].Choice?.Zone != ChoiceZone.Unknown) _log($"    選択 {opts[k].Label}");
            }

            var baseReq = ArenaAdapter.ToRequest(pick, state.Seq);
            var attempts = ArenaAdapter.ChoiceAttempts(pick.Source, firstPick);
            if (planned is { Count: > 0 } && pick.Source.ActionType == "move" && pick.Source.Choices is { Count: > 0 })
                attempts.Insert(0, [.. planned]);
            foreach (var choices in attempts)
            {
                baseReq.Choices = choices;
                try
                {
                    var next = await client.SubmitActionAsync(gameId, baseReq, ct);
                    _log($"  seq={state.Seq} {pick.Candidate}{(choices is null ? "" : " choices=[" + string.Join(",", choices) + "]")}");
                    return next;
                }
                catch (ArenaApiException e) when (e.Status == HttpStatusCode.BadRequest && e.Error == "invalid_choices")
                {
                    continue;
                }
                catch (ArenaApiException e) when (e.Status == HttpStatusCode.BadRequest)
                {
                    _log($"  拒否 {pick.Candidate}: {e.Error} {e.ApiMessage}");
                    break;
                }
                catch (ArenaApiException e) when (e.Status == HttpStatusCode.Conflict)
                {
                    _log($"  409 {e.Error}: state を取り直します");
                    return await client.GetStateAsync(gameId, ct);
                }
            }
            banned.Add(pick);
        }
    }
}
