namespace SwbAi.Core;

public static class Decks
{
    /// <summary>SV AiRENA 1位 Nemesis-Champ と同じネメシス40枚（2026-12-16 時点、cardId: 枚数）。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nemesis = new Dictionary<int, int>
    {
        [10503210] = 3, [10573310] = 3, [10574120] = 3, [10874110] = 2, [10874120] = 3,
        [10974120] = 2, [11002110] = 1, [11003210] = 3, [11071110] = 3, [11072110] = 3,
        [11072310] = 2, [11073110] = 3, [11073310] = 3, [11074110] = 3, [11074120] = 3,
    };

    /// <summary>SV AiRENA の Nightmare-Champ（ナイトメア、レート 2069）と同じ40枚（2026-12-17 時点）。
    /// 探索 Bot 同士の対戦（21デッキ相手、210局）でネメシスより勝率が高かった。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare = new Dictionary<int, int>
    {
        [10052110] = 2, [10651120] = 1, [10751120] = 2, [10752110] = 3, [10753310] = 3,
        [10754110] = 3, [10754120] = 3, [10803310] = 1, [10854110] = 1, [10854120] = 2,
        [10951120] = 3, [10952110] = 3, [10954110] = 3, [10954120] = 3, [11002110] = 2,
        [11054110] = 2, [11054120] = 3,
    };

    /// <summary>SV AiRENA の Royal-Champ（ロイヤル、レート 2019）と同じ40枚（2026-12-17 時点）。
    /// 探索 Bot 同士の対戦（21デッキ相手、210局）でネメシスより勝率が高かった。</summary>
    public static readonly IReadOnlyDictionary<int, int> Royal = new Dictionary<int, int>
    {
        [10021110] = 2, [10624110] = 2, [10624120] = 3, [10724110] = 3, [10724120] = 3,
        [10804110] = 2, [10822310] = 1, [10823310] = 2, [10824110] = 3, [10924120] = 1,
        [11003210] = 3, [11021110] = 3, [11022110] = 3, [11023110] = 3, [11023310] = 3,
        [11024110] = 3,
    };

    /// <summary>SV AiRENA 上位のビショップ「きんちゃく」（レート 2001、ランキング 12 位）と同じ40枚（2026-12-21 時点）。
    /// 上位50体のビショップ7体のうち4体がほぼ同じ構成（35〜40枚が共通）の「地害の兎」型。</summary>
    public static readonly IReadOnlyDictionary<int, int> Bishop = new Dictionary<int, int>
    {
        [10061210] = 2, [10062210] = 2, [10861110] = 3, [10861120] = 2, [10863110] = 3,
        [10864120] = 3, [10962120] = 3, [11002110] = 3, [11061110] = 3, [11062110] = 3,
        [11062120] = 1, [11062310] = 3, [11063110] = 3, [11063310] = 3, [11064110] = 3,
    };

    public const int NemesisClassId = 7;

    /// <summary>名前（nemesis / nightmare / royal / bishop）からデッキを引く。</summary>
    public static IReadOnlyDictionary<int, int> ByName(string name) => name.ToLowerInvariant() switch
    {
        "nemesis" => Nemesis,
        "nightmare" => Nightmare,
        "royal" => Royal,
        "bishop" => Bishop,
        _ => throw new ArgumentException($"--deck は nemesis / nightmare / royal / bishop のどれかです（{name}）"),
    };

    public static List<int> Expand(IReadOnlyDictionary<int, int> deck) =>
        deck.OrderBy(kv => kv.Key).SelectMany(kv => Enumerable.Repeat(kv.Key, kv.Value)).ToList();
}
