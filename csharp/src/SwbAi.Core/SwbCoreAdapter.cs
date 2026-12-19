using System.Text.Json;

namespace SwbAi.Core;

/// <summary>
/// swb-core の live_view（局面）と describe_action（合法手）の JSON を GameView / Candidate に変換する。
/// selfplay/harness.py がこの2つをそのまま送ってくる。
/// </summary>
public static class SwbCoreAdapter
{
    private static readonly Dictionary<string, Kw> KwNames = new()
    {
        ["守护"] = Kw.Guard,
        ["疾驰"] = Kw.Storm,
        ["突进"] = Kw.Rush,
        ["必杀"] = Kw.Bane,
        ["毁灭"] = Kw.Bane,
        ["虹吸"] = Kw.Drain,
        ["吸血"] = Kw.Drain,
        ["屏障"] = Kw.Barrier,
        ["威慑"] = Kw.Intimidate,
        ["潜行"] = Kw.Ambush,
        ["潜伏"] = Kw.Ambush,
    };

    public static GameView ToView(JsonElement view, int mySeat, IReadOnlyList<Candidate> candidates)
    {
        var me = view.GetProperty("me");
        var opp = view.GetProperty("opp");
        var hand = new List<HandCard>();
        var ids = me.GetProperty("hand");
        var info = me.TryGetProperty("hand_info", out var hi) ? hi : default;
        for (int i = 0; i < ids.GetArrayLength(); i++)
        {
            int cost = info.ValueKind == JsonValueKind.Array && i < info.GetArrayLength() ? info[i].GetProperty("cost").GetInt32() : 0;
            hand.Add(new HandCard(i, ids[i].GetInt32(), cost));
        }
        Phase phase = candidates.Any(x => x.Kind == ActKind.Mulligan) ? Phase.Mulligan
            : candidates.All(x => x.Kind == ActKind.Choose) ? Phase.Choice
            : Phase.Main;
        return new GameView(
            phase,
            view.GetProperty("turn").GetInt32(),
            view.GetProperty("first").GetInt32() == mySeat,
            ToSide(me, hand.Count),
            ToSide(opp, opp.TryGetProperty("hand_hidden", out var hh) ? hh.GetInt32() : 0),
            hand);
    }

    private static Side ToSide(JsonElement p, int handCount)
    {
        var board = new List<Unit>();
        int slot = 0;
        foreach (var u in p.GetProperty("board").EnumerateArray())
        {
            int card = u.GetProperty("card").GetInt32();
            if (u.GetProperty("kind").GetString() == "amulet")
            {
                int? cd = u.TryGetProperty("countdown", out var c) && c.ValueKind == JsonValueKind.Number ? c.GetInt32() : null;
                board.Add(new Unit(slot++, card, true, 0, 0, 0, Kw.None, Countdown: cd));
                continue;
            }
            var kw = Kw.None;
            if (u.TryGetProperty("kw", out var kws))
                foreach (var k in kws.EnumerateArray())
                    if (KwNames.TryGetValue(k.GetString() ?? "", out var f)) kw |= f;
            if (u.TryGetProperty("barrier", out var b) && b.ValueKind == JsonValueKind.Number && b.GetInt32() > 0) kw |= Kw.Barrier;
            if (u.TryGetProperty("ambush", out var am) && am.ValueKind == JsonValueKind.True) kw |= Kw.Ambush;
            board.Add(new Unit(
                slot++, card, false,
                u.GetProperty("atk").GetInt32(), u.GetProperty("hp").GetInt32(), u.GetProperty("max_hp").GetInt32(), kw,
                Bool(u, "evolved"), Bool(u, "super_evolved")));
        }
        return new Side(
            p.GetProperty("hp").GetInt32(),
            p.GetProperty("pp").GetInt32(),
            p.GetProperty("max_pp").GetInt32(),
            p.GetProperty("evo").GetInt32(),
            p.GetProperty("super_evo").GetInt32(),
            Bool(p, "evolved_this_turn"),
            board,
            handCount,
            p.GetProperty("deck_count").GetInt32());
    }

    public static Candidate ToCandidate(JsonElement a, JsonElement view)
    {
        string type = a.GetProperty("type").GetString() ?? "";
        int HandCost(int slot)
        {
            var hi = view.GetProperty("me").GetProperty("hand_info");
            return slot < hi.GetArrayLength() ? hi[slot].GetProperty("cost").GetInt32() : 0;
        }
        switch (type)
        {
            case "end_turn":
                return new Candidate(ActKind.EndTurn, Label: "end_turn");
            case "use_extra_pp":
                return new Candidate(ActKind.ExtraPp, Label: "extra_pp");
            case "play":
            {
                int s = a.GetProperty("hand_slot").GetInt32();
                return new Candidate(ActKind.Play, s, CardId: Int(a, "card"), Cost: HandCost(s), Label: $"play {Int(a, "card")}");
            }
            case "play_special":
            {
                int s = a.GetProperty("hand_slot").GetInt32();
                string mt = a.TryGetProperty("mode_type", out var m) ? m.GetString() ?? "" : "";
                var kind = mt switch
                {
                    "enhance" => ActKind.PlayEnhanced,
                    "accelerate" => ActKind.PlayAccelerate,
                    "crystallize" => ActKind.PlayCrystallize,
                    _ => ActKind.Play,
                };
                int cost = a.TryGetProperty("mode_cost", out var mc) && mc.ValueKind == JsonValueKind.Number ? mc.GetInt32() : HandCost(s);
                return new Candidate(kind, s, CardId: Int(a, "card"), Cost: cost, Label: $"{mt} {Int(a, "card")}");
            }
            case "begin_fusion":
                return new Candidate(ActKind.Fuse, a.GetProperty("hand_slot").GetInt32(), CardId: Int(a, "card"), Label: "fusion");
            case "attack":
            {
                var t = a.GetProperty("target");
                bool leader = t.GetProperty("zone").GetString() == "leader";
                int src = a.GetProperty("attacker_slot").GetInt32();
                return leader
                    ? new Candidate(ActKind.AttackLeader, src, CardId: Int(a, "attacker"), Label: $"attack leader by {src}")
                    : new Candidate(ActKind.AttackFollower, src, t.GetProperty("slot").GetInt32(), Int(a, "attacker"), Label: $"attack {t.GetProperty("slot").GetInt32()} by {src}");
            }
            case "evolve":
                return new Candidate(ActKind.Evolve, a.GetProperty("board_slot").GetInt32(), CardId: Int(a, "card"), Label: "evolve");
            case "super_evolve":
                return new Candidate(ActKind.SuperEvolve, a.GetProperty("board_slot").GetInt32(), CardId: Int(a, "card"), Label: "super_evolve");
            case "activate":
                return new Candidate(ActKind.Act, a.GetProperty("board_slot").GetInt32(), CardId: Int(a, "card"), Label: "activate");
            case "choose":
                return ToChoose(a);
            default:
                return new Candidate(ActKind.Choose, Label: type);
        }
    }

    private static Candidate ToChoose(JsonElement a)
    {
        var opt = a.GetProperty("option");
        string optionId = opt.TryGetProperty("option_id", out var oid) ? oid.GetString() ?? "" : "";
        string label = opt.TryGetProperty("label", out var l) ? l.GetString() ?? "" : "";
        int index = a.TryGetProperty("option_index", out var oi) ? oi.GetInt32() : 0;
        if (optionId.StartsWith("mulligan:"))
        {
            var replace = Enumerable.Range(0, 10).Where(b => (index >> b & 1) == 1).ToList();
            return new Candidate(ActKind.Mulligan, Replace: replace, Label: label);
        }
        string kind = a.TryGetProperty("choice_kind", out var ck) ? ck.GetString() ?? "" : "";
        ChoiceTarget target;
        if (opt.TryGetProperty("target", out var t) && t.ValueKind == JsonValueKind.Object)
        {
            var zone = (t.TryGetProperty("zone", out var z) ? z.GetString() : null) switch
            {
                "board" => ChoiceZone.Board,
                "hand" => ChoiceZone.Hand,
                "graveyard" => ChoiceZone.Graveyard,
                "leader" => ChoiceZone.Leader,
                _ => ChoiceZone.Unknown,
            };
            bool? mine = t.TryGetProperty("owner", out var o) ? o.GetString() == "self" : null;
            int? slot = t.TryGetProperty("slot", out var s) && s.ValueKind == JsonValueKind.Number ? s.GetInt32() : null;
            int? card = t.TryGetProperty("card", out var cd) && cd.ValueKind == JsonValueKind.Number ? cd.GetInt32() : null;
            target = new ChoiceTarget(zone, mine, slot, card, label);
        }
        else
        {
            var zone = kind switch
            {
                "mode" => ChoiceZone.Mode,
                "fusion" or "confirm" when optionId.EndsWith(":confirm") => ChoiceZone.Confirm,
                "fusion" => ChoiceZone.Fusion,
                _ => ChoiceZone.Unknown,
            };
            target = new ChoiceTarget(zone, null, null, null, label);
        }
        return new Candidate(ActKind.Choose, Choice: target, Label: label);
    }

    private static int Int(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : 0;

    private static bool Bool(JsonElement e, string name) =>
        e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.True;
}
