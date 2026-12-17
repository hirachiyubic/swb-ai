namespace SwbAi.Core;

/// <summary>合法手から一様に選ぶ。評価の下限と接続確認用。</summary>
public sealed class RandomBot(int? seed = null) : IBot
{
    private readonly Random _rng = seed is int s ? new Random(s) : new Random();

    public string Name => "random";

    public int Choose(GameView view, IReadOnlyList<Candidate> candidates) => _rng.Next(candidates.Count);
}
