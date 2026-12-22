using SwbAi.Core;
using Xunit;

namespace SwbAi.Tests;

public class RuleBotTests
{
    private static readonly CardDb Cards = CardDb.LoadDefault();

    private static Side SideOf(int life, int pp, params Unit[] board) => new(life, pp, pp, 2, 2, false, board, 3, 30);

    private static GameView View(Side me, Side opp, params HandCard[] hand) => new(Phase.Main, 8, true, me, opp, hand);

    private static Unit F(int slot, int atk, int hp, Kw kw = Kw.None) => new(slot, 10874120, false, atk, hp, hp, kw);

    [Fact]
    public void CardTableIsLoaded()
    {
        Assert.True(Cards.Count > 900);
        Assert.Equal(9, Cards.Get(11074110)!.Cost);
    }

    [Fact]
    public void AttacksFaceWhenLethal()
    {
        var v = View(SideOf(20, 0, F(0, 3, 3), F(1, 2, 2)), SideOf(5, 0, F(0, 1, 1)));
        var c = new List<Candidate>
        {
            new(ActKind.EndTurn),
            new(ActKind.AttackFollower, 0, 0),
            new(ActKind.AttackLeader, 0),
            new(ActKind.AttackLeader, 1),
        };
        Assert.Equal(2, new RuleBot(Cards).Choose(v, c));
    }

    [Fact]
    public void EvolvesWhenEvolveCompletesLethal()
    {
        var v = View(SideOf(20, 0, F(0, 3, 3), F(1, 2, 2)), SideOf(7, 0));
        var c = new List<Candidate>
        {
            new(ActKind.EndTurn),
            new(ActKind.AttackLeader, 0),
            new(ActKind.AttackLeader, 1),
            new(ActKind.SuperEvolve, 0),
            new(ActKind.Evolve, 1),
        };
        Assert.Equal(4, new RuleBot(Cards).Choose(v, c));
    }

    [Fact]
    public void PrefersFreeKillOverSmallFaceDamage()
    {
        var v = View(SideOf(20, 0, F(0, 3, 4)), SideOf(20, 0, F(0, 2, 2), F(1, 5, 5)));
        var c = new List<Candidate>
        {
            new(ActKind.EndTurn),
            new(ActKind.AttackLeader, 0),
            new(ActKind.AttackFollower, 0, 0),
            new(ActKind.AttackFollower, 0, 1),
        };
        Assert.Equal(2, new RuleBot(Cards).Choose(v, c));
    }

    [Fact]
    public void PlaysTheCombinationThatSpendsMostPp()
    {
        // PP 5、手札コスト 4・3・2 → 3+2 の組が最大。重い方（3）から出す
        var v = View(SideOf(20, 5), SideOf(20, 0), new HandCard(0, 10874120, 4), new HandCard(1, 10874120, 3), new HandCard(2, 10874120, 2));
        var c = new List<Candidate>
        {
            new(ActKind.EndTurn),
            new(ActKind.Play, 0, CardId: 10874120, Cost: 4),
            new(ActKind.Play, 1, CardId: 10874120, Cost: 3),
            new(ActKind.Play, 2, CardId: 10874120, Cost: 2),
        };
        Assert.Equal(2, new RuleBot(Cards).Choose(v, c));
    }

    [Fact]
    public void MulliganReturnsExpensiveCards()
    {
        var hand = new[] { new HandCard(0, 1, 2), new HandCard(1, 2, 9), new HandCard(2, 3, 1), new HandCard(3, 4, 7) };
        var v = new GameView(Phase.Mulligan, 0, true, SideOf(20, 0), SideOf(20, 0), hand);
        var c = Enumerable.Range(0, 16)
            .Select(m => new Candidate(ActKind.Mulligan, Replace: Enumerable.Range(0, 4).Where(b => (m >> b & 1) == 1).ToList()))
            .ToList();
        int pick = new RuleBot(Cards).Choose(v, c);
        Assert.Equal(new[] { 1, 3 }, c[pick].Replace);
    }

    [Fact]
    public void ChoosesBiggestEnemyAsEffectTarget()
    {
        var v = View(SideOf(20, 0, F(0, 1, 1)), SideOf(20, 0, F(0, 1, 1), F(1, 4, 4)));
        var c = new List<Candidate>
        {
            new(ActKind.Choose, Choice: new ChoiceTarget(ChoiceZone.Board, true, 0, null)),
            new(ActKind.Choose, Choice: new ChoiceTarget(ChoiceZone.Board, false, 0, null)),
            new(ActKind.Choose, Choice: new ChoiceTarget(ChoiceZone.Board, false, 1, null)),
        };
        Assert.Equal(2, new RuleBot(Cards).Choose(v, c));
    }

    [Theory]
    [InlineData(3, 3, 2, 2, true)]   // 3/3 で 2/2 を取って生き残る
    [InlineData(2, 2, 2, 2, false)]  // 相打ち（同価値なので 0、しない）
    [InlineData(1, 5, 4, 4, false)]  // 倒せない
    public void TradeScoreSign(int atk, int hp, int tAtk, int tHp, bool positive)
    {
        double s = RuleBot.TradeScore(F(0, atk, hp), F(0, tAtk, tHp));
        Assert.Equal(positive, s > 0);
    }
}

public class DeckTests
{
    [Theory]
    [InlineData("nemesis")]
    [InlineData("nightmare")]
    [InlineData("royal")]
    [InlineData("bishop")]
    [InlineData("bishop-ex")]
    public void Deck_Has40KnownCardsAndAtMost3Copies(string name)
    {
        var deck = Decks.ByName(name);
        Assert.Equal(40, deck.Values.Sum());
        Assert.All(deck.Values, n => Assert.InRange(n, 1, 3));
        var cards = CardDb.LoadDefault();
        if (cards.Count == 0) return;
        Assert.All(deck.Keys, id => Assert.NotNull(cards.Get(id)));
    }

    [Fact]
    public void Mulligan_KeepsListedCardsUpToTheirLimit()
    {
        var bot = new RuleBot(CardDb.LoadDefault()) { MulliganKeep = Decks.NightmareMulligan };
        // 大佐（6）は残し、中尉（2）は1枚だけ、ラズ（2）は表にないので戻す
        var hand = new[] { new HandCard(0, 10952110, 6), new HandCard(1, 10951120, 2), new HandCard(2, 10951120, 2), new HandCard(3, 10751120, 2) };
        Assert.Equal([2, 3], bot.MulliganReturns(hand).Order());
        // 表がなければ従来どおりコスト3以下を残す
        Assert.Equal([0], new RuleBot(CardDb.LoadDefault()).MulliganReturns(hand).Order());
    }

    [Fact]
    public void Decks_ClassIsReadFromCardIds()
    {
        Assert.Equal(5, Decks.ClassOf(Decks.Expand(Decks.Nightmare)));
        Assert.Equal(6, Decks.ClassOf(Decks.Expand(Decks.Bishop)));
        // どのクラスの表も、ナイトメアの40枚にある札だけを、入っている枚数まで
        Assert.All(Decks.NightmareMulliganByClass.Values, t => Assert.All(t, kv => Assert.InRange(kv.Value, 1, Decks.Nightmare[kv.Key])));
        Assert.Equal(7, Decks.NightmareMulliganByClass.Count);
    }

    [Fact]
    public void BishopMulligan_KeepsKeyCardsAndSwitchesByOpponentClass()
    {
        Assert.Equal(7, Decks.BishopMulliganByClass.Count);
        Assert.All(Decks.BishopMulliganByClass.Values, t => Assert.All(t, kv => Assert.InRange(kv.Value, 1, Math.Max(Decks.Bishop.GetValueOrDefault(kv.Key), Decks.BishopEx.GetValueOrDefault(kv.Key)))));
        Assert.Same(Decks.BishopMulliganByClass[1], Decks.MulliganFor(Decks.BishopMulligan, 1));
        Assert.Same(Decks.BishopMulligan, Decks.MulliganFor(Decks.BishopMulligan, 0));
        Assert.Same(Decks.NightmareMulliganByClass[6], Decks.MulliganFor(Decks.NightmareMulligan, 6));
        // ラピッドハットは重いが残し、荒廃の繁殖は戻す
        var bot = new RuleBot(CardDb.LoadDefault()) { MulliganKeep = Decks.MulliganFor(Decks.BishopMulligan, 5) };
        Assert.Equal([1], bot.MulliganReturns([new HandCard(0, 11064110, 5), new HandCard(1, 11062310, 3)]).Order());
    }
}
