using SwbAi.Core;

namespace SwbAi.Arena;

/// <summary>
/// カード表（swb-core）にまだない新しいカードを、種類が同じ単純なカードに置き換える。
/// 1枚でも知らない番号があると swb-core が局面も相手のデッキも受け取らず、その対局の探索が全部止まるため。
/// 場の攻撃力・体力・キーワードは AiRENA の値をそのまま渡すので正しいが、能力は読めない。
/// </summary>
public static class UnknownCards
{
    // ニュートラルの基本フォロワー（2・3・4コスト）
    private static readonly int[] Followers = [10001110, 10002110, 10001130];
    private const int Amulet = 10911210;
    private const int Spell = 10103310;

    /// <summary>代わりのカード番号。番号の6桁目が種類（1 フォロワー、2 アミュレット、3 スペル）。</summary>
    public static int StandIn(int cardId) => (cardId / 100 % 10) switch
    {
        2 => Amulet,
        3 => Spell,
        _ => Followers[cardId / 10 % Followers.Length],
    };

    /// <summary>state の中の知らないカードをその場で置き換え、置き換えたカードの番号を返す。</summary>
    public static IReadOnlySet<int> Replace(GameStateResponse s, CardDb cards)
    {
        var found = new SortedSet<int>();
        if (cards.Count == 0) return found;

        void Fix(CardRef? c)
        {
            if (c is null || c.CardId == 0 || cards.Get(c.CardId) is not null) return;
            found.Add(c.CardId);
            c.CardId = StandIn(c.CardId);
        }

        foreach (var p in new[] { s.Battle.First, s.Battle.Second })
        {
            foreach (var c in p.InitialDeck.Concat(p.DestroyedFollowers).Concat(p.PublicSpent)) Fix(c);
            foreach (var b in p.Board)
            {
                // 場の種類は番号より AiRENA の type が正しい（結晶で置かれたフォロワーなど）
                if (b.Type == "amulet" && cards.Get(b.Card.CardId) is null)
                {
                    found.Add(b.Card.CardId);
                    b.Card.CardId = Amulet;
                }
                else Fix(b.Card);
            }
            foreach (var h in p.Hand ?? []) Fix(h.Card);
            foreach (var h in p.PublicHand ?? []) Fix(h.Card);
            foreach (var d in p.Deck ?? []) Fix(d.Card);
        }
        foreach (var e in s.ActionHistory ?? []) Fix(e.Card);
        return found;
    }
}
