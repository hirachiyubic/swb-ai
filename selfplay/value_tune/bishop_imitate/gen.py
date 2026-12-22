import json
n=json.load(open('/home/user/b/names.json'));T=json.load(open('/home/user/b/mull2.json'));CL=['エルフ','ロイヤル','ウィッチ','ドラゴン','ナイトメア','ビショップ','ネメシス']
D=json.load(open('/home/user/b/decks.json'))
from collections import Counter
p='/home/user/swb-ai/csharp/src/SwbAi.Core/Decks.cs'; s=open(p).read()
ex=Counter(D['exA']); items=[f'[{c}] = {k}' for c,k in sorted(ex.items())]; assert sum(ex.values())==40
deck='''    /// <summary>上位の「地害の兎」型でいちばん多い、愛の天使・エクシアス3枚入りの40枚（mm998ビショップ2 など、2026-12-22 時点）。
    /// レート1560以上のビショップの公開対局では、Bishop の型よりエルフ戦の勝率が高い（37.5% 対 28.3%）。</summary>
    public static readonly IReadOnlyDictionary<int, int> BishopEx = new Dictionary<int, int>
    {
'''+''.join('        '+', '.join(items[i:i+5])+',\n' for i in range(0,len(items),5))+'    };\n\n'
s=s.replace('    public const int NemesisClassId',deck+'    public const int NemesisClassId',1)
s=s.replace('        "bishop" => Bishop,\n','        "bishop" => Bishop,\n        "bishop-ex" => BishopEx,\n',1).replace('（nemesis / nightmare / royal / bishop）','（nemesis / nightmare / royal / bishop / bishop-ex）').replace('nemesis / nightmare / royal / bishop のどれか','nemesis / nightmare / royal / bishop / bishop-ex のどれか')
al={}
for t in T.values():
    for c,k in t.items(): al.setdefault(c,[]).append(k)
gen={c:max(v) for c,v in al.items() if len(v)>=4}
m='''    /// <summary>ビショップ（兎型）のマリガンで残す札。相手クラスが分からないときに使う。</summary>
    public static readonly IReadOnlyDictionary<int, int> BishopMulligan = new Dictionary<int, int>
    {
'''+''.join(f'        [{c}] = {k}, // {n[c]}\n' for c,k in gen.items())+'''    };

    /// <summary>
    /// 相手クラス別（1 エルフ〜7 ネメシス）のビショップのマリガン。レート1800以上の兎型の公開対局から、
    /// 相手クラスごとに半分以上残していた札を選んだ（2026-12-22、1,764局）。コスト4以上のラピッドハットやリテュエルも残す。
    /// </summary>
    public static readonly IReadOnlyDictionary<int, IReadOnlyDictionary<int, int>> BishopMulliganByClass = new Dictionary<int, IReadOnlyDictionary<int, int>>
    {
'''+''.join(f"        [{i}] = new Dictionary<int, int> {{ {', '.join(f'[{c}] = {k}' for c,k in T[str(i)].items())} }}, // {CL[i-1]}\n" for i in range(1,8))+'    };\n\n'
s=s.replace('    /// <summary>デッキの札から、クラス番号',m+'    /// <summary>デッキの札から、クラス番号',1)
s=s.replace('        "nightmare" => NightmareMulligan,\n','        "nightmare" => NightmareMulligan,\n        "bishop" => BishopMulligan,\n',1).replace('--mulligan は nightmare / cost','--mulligan は nightmare / bishop / cost')
s=s.replace('    public static List<int> Expand','''    /// <summary>基本の表に、相手クラス別の表があればそれを返す。なければ基本の表のまま。</summary>
    public static IReadOnlyDictionary<int, int> MulliganFor(IReadOnlyDictionary<int, int> table, int opponentClass)
    {
        var byClass = ReferenceEquals(table, NightmareMulligan) ? NightmareMulliganByClass : ReferenceEquals(table, BishopMulligan) ? BishopMulliganByClass : null;
        return byClass is not null && byClass.TryGetValue(opponentClass, out var t) ? t : table;
    }

    public static List<int> Expand''',1)
open(p,'w').write(s)
R='/home/user/swb-ai/csharp/'
def sub(f,a,b):
    q=open(R+f).read(); assert q.count(a)==1,(f,a,q.count(a)); open(R+f,'w').write(q.replace(a,b))
sub('src/SwbAi.Policy/ArenaTeacherBot.cs','ReferenceEquals(_mulliganKeep, Decks.NightmareMulligan) && Decks.NightmareMulliganByClass.TryGetValue(cls, out var t) ? t : _mulliganKeep;','Decks.MulliganFor(_mulliganKeep, cls);')
sub('src/SwbAi.Arena/ArenaClient.cs','    // ---------- 対局（個別キー','''    /// <summary>エージェントの名前と使うデッキを変える。待機中・対局中は 409。</summary>
    public Task<AgentSummary> UpdateAgentAsync(int agentIndex, CreateAgentRequest req, CancellationToken ct = default) =>
        SendAsync<AgentSummary>(HttpMethod.Put, $"/api/agent/user-key/{agentIndex}", req, withAgentIndex: false, ct);

    // ---------- 対局（個別キー''')
f='src/SwbAi.Cli/Program.cs'
a='''            var client = UserClient();
            string deckName = opts.Get("deck", "nightmare");
'''
q=open(R+f).read(); i=q.index(a); j=q.index('            string name = opts.Get("agent-name"',i); body=q[i:j]
q=q[:i]+'            var client = UserClient();\n            var deck = await RegisterDeck(client);\n\n'+q[j:]
fn='async Task<SavedDeck> RegisterDeck(ArenaClient client)\n{\n'+''.join((l[8:] if l.startswith('        ') else l) for l in body.replace('            var client = UserClient();\n','').rstrip().splitlines(True))+'\n    return deck;\n}\n\n'
q=q.replace('ArenaClient UserClientFor(','// --deck の40枚を登録する（同じ40枚があればそれを使う）\n'+fn+'ArenaClient UserClientFor(',1)
q=q.replace('        case "agents":\n','''        case "set-deck":
        {
            // 既にあるエージェントのデッキを入れ替える（レートと戦績はそのまま）
            int index = opts.Int("agent-index") ?? throw new ArgumentException("--agent-index にエージェント番号（swbai agents で確認）を入れてください");
            var client = UserClient();
            var agent = (await client.ListAgentsAsync(cts.Token)).FirstOrDefault(a => a.AgentIndex == index) ?? throw new ArgumentException($"エージェント {index} がありません");
            var deck = await RegisterDeck(client);
            await client.UpdateAgentAsync(index, new CreateAgentRequest { Name = agent.Name, SavedDeckId = deck.Id }, cts.Token);
            Console.WriteLine($"#{index} {agent.Name} のデッキを {deck.Name} に変えました");
            return 0;
        }

        case "agents":
''',1).replace('nightmare|royal|bishop|nemesis]','nightmare|royal|bishop|bishop-ex|nemesis]').replace('''                  agents                 ''','''                  set-deck --agent-index N --deck bishop-ex  既にあるエージェントのデッキを入れ替える（SVA_USER_KEY）
                  agents                 ''',1).replace('[--mulligan nightmare]       ','[--mulligan nightmare|bishop]')
open(R+f,'w').write(q)
f='tests/SwbAi.Tests/RuleBotTests.cs'; q=open(R+f).read().rstrip(); assert q.endswith('}')
q=q[:-1]+'''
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
        Assert.Equal([1], bot.MulliganReturns([new HandCard(0, RAPID, 5), new HandCard(1, HANSHOKU, 3)]).Order());
    }
}
'''
inv={v:k for k,v in n.items()}
q=q.replace('RAPID',inv['地害の三悪・ラピッドハット']).replace('HANSHOKU',inv['荒廃の繁殖'])
q=q.replace('[InlineData("bishop")]','[InlineData("bishop")]\n    [InlineData("bishop-ex")]',1)
open(R+f,'w').write(q)
