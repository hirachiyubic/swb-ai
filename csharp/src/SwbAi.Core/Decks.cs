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

    /// <summary>上の Royal から「二等分の日常」2枚と「リライブリライフ」1枚を抜き、第11弾の「銀世界の烈火・ティナ」を3枚入れたもの。
    /// 第11弾の強いデッキ14種と手元で84戦して57勝（元の Royal は54勝、スノーマンは48勝）。</summary>
    public static readonly IReadOnlyDictionary<int, int> RoyalTina = new Dictionary<int, int>
    {
        [10021110] = 2, [10624110] = 2, [10624120] = 3, [10724110] = 3, [10724120] = 3,
        [10804110] = 2, [10824110] = 3, [10924120] = 1, [11003210] = 3, [11021110] = 3,
        [11022110] = 3, [11023110] = 3, [11023310] = 3, [11024110] = 3, [11123110] = 3,
    };

    /// <summary>SV AiRENA 上位のビショップ「きんちゃく」（レート 2001、ランキング 12 位）と同じ40枚（2026-12-21 時点）。
    /// 上位50体のビショップ7体のうち4体がほぼ同じ構成（35〜40枚が共通）の「地害の兎」型。</summary>
    public static readonly IReadOnlyDictionary<int, int> Bishop = new Dictionary<int, int>
    {
        [10061210] = 2, [10062210] = 2, [10861110] = 3, [10861120] = 2, [10863110] = 3,
        [10864120] = 3, [10962120] = 3, [11002110] = 3, [11061110] = 3, [11062110] = 3,
        [11062120] = 1, [11062310] = 3, [11063110] = 3, [11063310] = 3, [11064110] = 3,
    };

    /// <summary>第11弾のナイトメア。2026-12-23 に実戦で当たった中で一番レートが高かったナイトメア（1724）と同じ40枚。
    /// ケルベロス、ニルム＆ヘイヴ、フィーナ、ヴァンピィ、ディザイアスパイダーの新カード5種13枚が入る。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare11 = new Dictionary<int, int>
    {
        [10052110] = 1, [10752110] = 3, [10753310] = 3, [10754110] = 3, [10754120] = 3,
        [10851120] = 3, [10951120] = 3, [10953110] = 2, [10954120] = 3, [11054120] = 3,
        [11103110] = 3, [11152110] = 2, [11153110] = 3, [11154110] = 2, [11154120] = 3,
    };

    /// <summary>第11弾のスノーマンロイヤル（stage10/plans.py の royal_snow。ルールBot 14 体の総当たりで勝率 85%）。</summary>
    public static readonly IReadOnlyDictionary<int, int> RoyalSnow = new Dictionary<int, int>
    {
        [10021110] = 2, [10624110] = 3, [10721310] = 2, [10724120] = 3, [10824110] = 3,
        [10921120] = 2, [11103110] = 3, [11104120] = 2, [11121310] = 2, [11122110] = 3,
        [11122120] = 3, [11123110] = 3, [11123310] = 3, [11124110] = 3, [11124120] = 3,
    };

    /// <summary>エンハンスロイヤル。ランクマでレート1906まで上がり、こちらに6戦6勝した enhance-royal-a の40枚（2026-12-23）。</summary>
    public static readonly IReadOnlyDictionary<int, int> RoyalEnhance = new Dictionary<int, int>
    {
        [10622110] = 2, [10622310] = 3, [10623110] = 3, [10623310] = 3, [10624110] = 3,
        [10624120] = 3, [10722310] = 1, [10822310] = 1, [11103110] = 3, [11121310] = 3,
        [11122120] = 3, [11123110] = 3, [11123310] = 3, [11124110] = 3, [11124120] = 3,
    };

    /// <summary>復活寄りの第11弾ナイトメア。レート1797の midrange-nightmare-a の40枚（2026-12-23）。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare11Mid = new Dictionary<int, int>
    {
        [10751120] = 2, [10752110] = 3, [10753310] = 2, [10754110] = 3, [10754120] = 3,
        [10851120] = 3, [10951120] = 3, [10952110] = 3, [10954110] = 3, [10954120] = 3,
        [11054110] = 1, [11054120] = 3, [11103110] = 2, [11154110] = 3, [11154120] = 3,
    };

    /// <summary>第11弾環境の復活ナイトメア。レート1612の edamame の40枚（2026-12-23）。手元で強い14デッキに84戦64勝と、試した中で一番勝った。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare11Revive = new Dictionary<int, int>
    {
        [10052110] = 3, [10751120] = 3, [10752110] = 3, [10753310] = 3, [10754110] = 3,
        [10754120] = 3, [10854110] = 1, [10854120] = 1, [10951120] = 3, [10952110] = 3,
        [10954110] = 3, [10954120] = 3, [11002110] = 3, [11054110] = 2, [11054120] = 3,
    };

    /// <summary>第11弾の兎ビショップ。ランキングの swb-BIS-s11 と同じ40枚（2026-12-24 時点）。
    /// run50 のモデル同士（探索なし、各1,290局）では、ビショップの中で勝率が一番高かった（63%）。</summary>
    public static readonly IReadOnlyDictionary<int, int> BishopRabbit11 = new Dictionary<int, int>
    {
        [10061210] = 2, [10062210] = 3, [10861110] = 3, [10861120] = 2, [10862310] = 1,
        [10863110] = 2, [10864120] = 3, [10962120] = 3, [11001110] = 2, [11002110] = 3,
        [11061110] = 1, [11062110] = 3, [11062310] = 3, [11063110] = 3, [11063310] = 3,
        [11064110] = 3,
    };

    /// <summary>第11弾のアイテール入り兎ビショップ。sanbo-Rabbit-Bishop-2 と同じ40枚（2026-12-26）。1億局モデルで、ランキングのデッキ相手に 58.9%（6,388局）とビショップの中で一番勝った。</summary>
    public static readonly IReadOnlyDictionary<int, int> BishopAether11 = new Dictionary<int, int>
    {
        [10061210] = 2, [10062210] = 3, [10861110] = 3, [10861120] = 1, [10863110] = 3,
        [10864120] = 3, [10962120] = 3, [11001110] = 3, [11002110] = 3, [11061110] = 1,
        [11062110] = 1, [11062310] = 3, [11063110] = 3, [11063310] = 3, [11064110] = 3,
        [11164120] = 2,
    };

    /// <summary>第11弾の天剣＆ギルダリア入りロイヤル。レート1870の TurnPlanner-Royal と同じ40枚（2026-12-26）。1億局モデルで、ランキングのデッキ相手に 58.0%（6,389局）とロイヤルの中で一番勝った。</summary>
    public static readonly IReadOnlyDictionary<int, int> RoyalTurn11 = new Dictionary<int, int>
    {
        [10021110] = 1, [10622310] = 3, [10624110] = 3, [10624120] = 3, [10724110] = 3,
        [10724120] = 3, [10824110] = 3, [11121310] = 3, [11122110] = 3, [11122120] = 3,
        [11123110] = 3, [11123310] = 3, [11124110] = 3, [11124120] = 3,
    };

    /// <summary>第11弾の兎ビショップ。svsim-s11-usagi と同じ40枚（2026-12-26）。1億局モデルで、ランキングのデッキ相手に 58.8%（6,387局）とビショップの2番目。調教師3枚・加工人2枚でアイテールなし。</summary>
    public static readonly IReadOnlyDictionary<int, int> BishopUsagi11 = new Dictionary<int, int>
    {
        [10061210] = 2, [10062210] = 3, [10861110] = 3, [10861120] = 2, [10863110] = 3,
        [10864120] = 3, [10962120] = 3, [11001110] = 2, [11002110] = 2, [11061110] = 2,
        [11062110] = 3, [11062310] = 3, [11063110] = 3, [11063310] = 3, [11064110] = 3,
    };

    public const int NemesisClassId = 7;

    /// <summary>名前（nemesis / nightmare / royal / bishop / nightmare11 / royal-snow）からデッキを引く。</summary>
    public static IReadOnlyDictionary<int, int> ByName(string name) => name.ToLowerInvariant() switch
    {
        "nemesis" => Nemesis,
        "nightmare" => Nightmare,
        "royal" => Royal,
        "royal-tina" => RoyalTina,
        "bishop" => Bishop,
        "bishop-rabbit11" => BishopRabbit11,
        "bishop-aether11" => BishopAether11,
        "bishop-usagi11" => BishopUsagi11,
        "royal-turn11" => RoyalTurn11,
        "nightmare11" => Nightmare11,
        "royal-snow" => RoyalSnow,
        "royal-enhance" => RoyalEnhance,
        "nightmare11-mid" => Nightmare11Mid,
        "nightmare11-revive" => Nightmare11Revive,
        _ => throw new ArgumentException($"--deck は nemesis / nightmare / royal / bishop / bishop-rabbit11 / bishop-aether11 / bishop-usagi11 / royal-turn11 / nightmare11 / royal-snow / royal-enhance / nightmare11-mid / nightmare11-revive のどれかです（{name}）"),
    };

    /// <summary>
    /// ナイトメア40枚のマリガンで残す札（cardId: 残す最大枚数）。同じ40枚で SV AiRENA のレート2111の Nightmare-Champ が
    /// 実際に残した割合（2026-12-22、189局）から、半分以上残していた札を選んだ。ほかは全部戻す。
    /// </summary>
    public static readonly IReadOnlyDictionary<int, int> NightmareMulligan = new Dictionary<int, int>
    {
        [10952110] = 3, // 淵底の大佐（2コストのアミュレットとして使える）
        [10752110] = 1, // タイトロープキャット
        [10052110] = 2, // 魅惑のサキュバス・リリム
        [11002110] = 1, // 信心の天使・デュナメス
        [10651120] = 1, // ゴーストエスケーパー
        [11054120] = 2, // ドゥームズチェンジ・グレモリー
        [10951120] = 1, // 幽冥の中尉
        [10754110] = 1, // 傍死のアナテマ・徒姫
        [10954110] = 1, // イステンデッドVSマルチルゲート
    };

    /// <summary>第11弾ナイトメア（Nightmare11）のマリガンで残す枚数。1・2コストを厚く、3〜5コストは軸になる札を1枚だけ。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare11Mulligan = new Dictionary<int, int>
    {
        [10052110] = 1, [11154120] = 2, [11152110] = 1, [10951120] = 1, [11054120] = 1,
        [10851120] = 1, [10753310] = 1, [11103110] = 1, [11153110] = 1, [10752110] = 1,
    };

    /// <summary>スノーマンロイヤルのマリガンで残す枚数。stage10 の方針（斥候・リーシャ＆ナノ・ティナを軸に3コスト以下）に合わせた。</summary>
    public static readonly IReadOnlyDictionary<int, int> RoyalSnowMulligan = new Dictionary<int, int>
    {
        [11122110] = 2, [11124120] = 1, [11123110] = 1, [11103110] = 1, [11104120] = 1,
        [10021110] = 1, [11123310] = 1, [11121310] = 1, [10721310] = 1,
    };

    /// <summary>エンハンスロイヤルのマリガンで残す枚数。enhance-royal-a が序盤に使っていた札（天剣・行軍・モニカ・リーシャ＆ナノ・ティナ）を中心にした。</summary>
    public static readonly IReadOnlyDictionary<int, int> RoyalEnhanceMulligan = new Dictionary<int, int>
    {
        [10623310] = 1, [10622310] = 1, [10624120] = 1, [11123310] = 1, [11124120] = 1,
        [11123110] = 1, [11103110] = 1, [11121310] = 1,
    };

    /// <summary>復活寄りの第11弾ナイトメアのマリガンで残す枚数。序盤のフォロワーと、2コストで置ける大佐、軸になる中盤の札を1枚ずつ。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare11MidMulligan = new Dictionary<int, int>
    {
        [10952110] = 2, [11054120] = 2, [11154120] = 2, [10951120] = 1, [10851120] = 1,
        [10751120] = 1, [10753310] = 1, [10752110] = 1, [11103110] = 1,
    };

    /// <summary>
    /// 相手クラス別（1 エルフ〜7 ネメシス）のナイトメアのマリガン。ほぼ同じ40枚でレート1900以上の7体の公開対局から、
    /// 相手クラスごとに半分以上残していた札を選んだ（2026-12-22）。エルフ相手はグレモリーや徒姫を戻す、など相手で大きく変わる。
    /// </summary>
    public static readonly IReadOnlyDictionary<int, IReadOnlyDictionary<int, int>> NightmareMulliganByClass = new Dictionary<int, IReadOnlyDictionary<int, int>>
    {
        [1] = new Dictionary<int, int> { [10052110] = 1, [10651120] = 1, [10752110] = 1, [10753310] = 1, [10951120] = 1, [10952110] = 1, [11002110] = 1 }, // エルフ
        [2] = new Dictionary<int, int> { [10052110] = 1, [10651120] = 1, [10751120] = 1, [10752110] = 1, [10754110] = 1, [10951120] = 1, [10952110] = 2, [11002110] = 1, [11054120] = 2 }, // ロイヤル
        [3] = new Dictionary<int, int> { [10052110] = 1, [10651120] = 1, [10751120] = 1, [10752110] = 1, [10753310] = 2, [10754110] = 1, [10951120] = 1, [10952110] = 2, [11002110] = 1, [11054120] = 2 }, // ウィッチ
        [4] = new Dictionary<int, int> { [10052110] = 1, [10651120] = 1, [10752110] = 1, [10753310] = 1, [10754110] = 1, [10951120] = 1, [10952110] = 2, [11002110] = 1, [11054120] = 2 }, // ドラゴン
        [5] = new Dictionary<int, int> { [10052110] = 1, [10651120] = 1, [10751120] = 1, [10752110] = 1, [10754110] = 1, [10951120] = 1, [10952110] = 2, [11002110] = 1, [11054120] = 1 }, // ナイトメア
        [6] = new Dictionary<int, int> { [10052110] = 2, [10651120] = 1, [10751120] = 1, [10752110] = 1, [10753310] = 1, [10854120] = 1, [10951120] = 1, [10952110] = 1, [11002110] = 1, [11054120] = 2 }, // ビショップ
        [7] = new Dictionary<int, int> { [10052110] = 1, [10651120] = 1, [10752110] = 1, [10753310] = 1, [10754110] = 1, [10951120] = 1, [10952110] = 1, [10954110] = 1, [11002110] = 1, [11054120] = 2 }, // ネメシス
    };

    /// <summary>
    /// 復活寄りの第11弾ナイトメアが先攻のときの、相手クラス別のマリガン。レート1640以上のほぼ同じ40枚11体の公開対局と、
    /// 残し方だけを変えた手元の対局の両方から選んだ（2026-12-25、selfplay/topgap/README.md）。別の手札で勝率が上がったロイヤルとビショップだけを載せ、
    /// ほかのクラスと後攻は NightmareMulliganByClass を使う。
    /// </summary>
    public static readonly IReadOnlyDictionary<int, IReadOnlyDictionary<int, int>> Nightmare11FirstMulliganByClass = new Dictionary<int, IReadOnlyDictionary<int, int>>
    {
        [2] = new Dictionary<int, int> { [10052110] = 1, [10751120] = 1, [10752110] = 1, [10753310] = 1, [10951120] = 2, [10952110] = 1, [11002110] = 1, [11054120] = 2 }, // ロイヤル
        [6] = new Dictionary<int, int> { [10052110] = 2, [10751120] = 1, [10752110] = 1, [10753310] = 2, [10951120] = 2, [11002110] = 1, [11054120] = 2 }, // ビショップ
    };

    /// <summary>先攻だけ Nightmare11FirstMulliganByClass を使う印。中身は NightmareMulligan と同じで、相手クラスが分からないときに使う。</summary>
    public static readonly IReadOnlyDictionary<int, int> Nightmare11SeatMulligan = new Dictionary<int, int>(NightmareMulligan);

    /// <summary>相手クラスと先攻後攻から、実際に使うナイトメアの表を選ぶ。クラス別の表がない基本の表なら、そのまま返す。</summary>
    public static IReadOnlyDictionary<int, int> ResolveMulligan(IReadOnlyDictionary<int, int> table, int oppClass, bool isFirst)
    {
        bool seat = ReferenceEquals(table, Nightmare11SeatMulligan);
        if (!seat && !ReferenceEquals(table, NightmareMulligan)) return table;
        if (seat && isFirst && Nightmare11FirstMulliganByClass.TryGetValue(oppClass, out var first)) return first;
        return NightmareMulliganByClass.TryGetValue(oppClass, out var t) ? t : table;
    }

    /// <summary>デッキの札から、クラス番号（カード番号の4桁目。0 はニュートラル）を決める。分からなければ 0。</summary>
    public static int ClassOf(IEnumerable<int> cardIds) =>
        cardIds.Select(id => id / 10000 % 10).Where(c => c != 0).GroupBy(c => c).OrderByDescending(g => g.Count()).Select(g => g.Key).FirstOrDefault();

    /// <summary>
    /// 後攻のナイトメアのマリガンで残す枚数。人の攻略記事の後攻の打ち方を、AiRENA の40枚に合わせたもの
    /// （出典は selfplay/value_tune/README.md）。plan は探索側の second_plan と同じ番号。
    /// 1（前のめり）: 1・2コストを厚く残し、そろってからキャットやライブを残す。
    /// 2（ため）: 2コストは1枚だけにして、4ターン目のキャットと大佐・徒姫を残す。
    /// </summary>
    public static IReadOnlyDictionary<int, int> NightmareSecondMulligan(int plan, int oppClass, IEnumerable<int> hand)
    {
        const int Lilim = 10052110, Raz = 10751120, Lieutenant = 10951120, Gremory = 11054120, Dynames = 11002110,
            Live = 10753310, Cat = 10752110, Ceres = 10854120, Colonel = 10952110, Tohime = 10754110, Gate = 10954110;
        const int Royal = 2, Witch = 3, NightmareClass = 5, BishopClass = 6;
        if (plan is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(plan));
        var cards = hand.ToList();
        var keep = new Dictionary<int, int>();
        bool Keep(int id)
        {
            if (cards.Count(c => c == id) <= keep.GetValueOrDefault(id)) return false;
            keep[id] = keep.GetValueOrDefault(id) + 1;
            return true;
        }

        int low = Keep(Lilim) ? 1 : 0;
        int twoLimit = plan == 1 ? 2 : 1, two = 0;
        // 違う2コストを1枚ずつ見てから、同じ札の2枚目を見る
        foreach (int id in new[] { Gremory, Raz, Lieutenant, Gremory, Raz, Lieutenant })
            if (two < twoLimit && Keep(id)) two++;
        low += two;

        if (plan == 1)
        {
            // 2コストの結晶として2ターン目に置ける
            if (two < 2) Keep(Colonel);
            if (low >= 1)
            {
                Keep(Dynames);
                Keep(Live);
            }
            if (low >= 2) Keep(oppClass == BishopClass ? Ceres : Cat);
            return keep;
        }

        Keep(Dynames);
        Keep(Live);
        Keep(oppClass == BishopClass ? Ceres : Cat);
        bool colonel = oppClass is Royal or Witch or NightmareClass && Keep(Colonel);
        if (oppClass is Royal or Witch or NightmareClass && (colonel || two > 0)) Keep(Tohime);
        if (oppClass == Royal && two > 0) Keep(Gate);
        return keep;
    }

    public static IReadOnlyDictionary<int, int>? MulliganByName(string name) => name.ToLowerInvariant() switch
    {
        "nightmare" => NightmareMulligan,
        "nightmare11" => Nightmare11Mulligan,
        "royal-snow" => RoyalSnowMulligan,
        "royal" or "royal-tina" or "bishop-rabbit11" => null, // 専用の表はまだない。コスト3以下を残す
        "royal-enhance" => RoyalEnhanceMulligan,
        "nightmare11-mid" => Nightmare11MidMulligan,
        "nightmare11-revive" => NightmareMulligan, // 核になる札が第10弾の40枚と同じなので、相手クラス別の表もそのまま使う
        "nightmare11-seat" => Nightmare11SeatMulligan, // 上に加えて、先攻のロイヤル・ビショップ相手だけ第11弾の上位に合わせた表を使う
        "cost" => null,
        _ => throw new ArgumentException($"--mulligan は nightmare / nightmare11 / royal-snow / royal-enhance / nightmare11-mid / nightmare11-revive / nightmare11-seat / cost のどれかです（{name}）"),
    };

    public static List<int> Expand(IReadOnlyDictionary<int, int> deck) =>
        deck.OrderBy(kv => kv.Key).SelectMany(kv => Enumerable.Repeat(kv.Key, kv.Value)).ToList();
}
