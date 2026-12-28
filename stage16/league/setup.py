import json,shutil,subprocess,sys,time,re
from pathlib import Path
T=Path('/mnt/project-files/cpu_league'); O=Path('/mnt/project-files/cpu_token_classes'); C=O/'code'
(T/'models').mkdir(parents=True,exist_ok=True); (T/'runs').mkdir(exist_ok=True)
D=[('nightmare','ミッドレンジナイトメア',None,'focus_nm6_now.json'),('nemesis_doll','人形ネメシス','nemesis_doll_r2',None),('witch_spell','スペルウィッチ','witch_spell2_r2',None),('elf_tempo','テンポエルフ','elf_tempo',None),('royal_enhance','エンハンスロイヤル','royal_enhance',None),('bishop_rabbit','兎ビショップ','bishop_rabbit',None),('dragon_face','フェイスドラゴン','dragon_face',None),('nightmare_aggro','アグロナイトメア','nightmare_aggro',None),('witch_chimera','キマイラウィッチ','witch_chimera_r2',None)]
CN=["エルフ","ロイヤル","ウィッチ","ドラゴン","ナイトメア","ビショップ","ネメシス"]
M={}
for k,t,run,fo in D:
    fo=fo or f'focus_{run}.json'; f=json.loads((C/fo).read_text())
    if run:
        src=max((O/'runs'/run/'steps').glob('step_*M.pt')); 
        subprocess.run([sys.executable,'-B',str(Path(__file__).parent/'code'/'finish.py'),'--root',str(O/'runs'/run),'--out',str(T/'models'/f'{k}_c00.critic.pt')],check=True)
        e=[json.loads(l) for l in open(O/'runs'/run/'eval.jsonl')][-1]
    else:
        src=C/'nm6.pt'; shutil.copyfile(C/'critic_nm6.pt',T/'models'/f'{k}_c00.critic.pt'); e=None
    shutil.copyfile(src,T/'models'/f'{k}_c00.pt')
    M[k]=dict(title=t,cls=CN[f['class_id']-1],class_id=f['class_id'],cards=f['card_ids'],focus=fo,file=str(T/'models'/f'{k}_c00.pt'),critic=str(T/'models'/f'{k}_c00.critic.pt'),ver=0,v4=e and dict(win=e['win'],first=e['first'],second=e['second'],games=e['eval_games']))
shutil.copyfile(O/'final'/'all7.pt',T/'models'/'generic_c00.pt'); shutil.copyfile(C/'critic_nm6.pt',T/'models'/'generic_c00.critic.pt')
M['generic']=dict(title='汎用モデル（全デッキ）',cls='汎用',class_id=0,cards=None,focus=None,file=str(T/'models'/'generic_c00.pt'),critic=str(T/'models'/'generic_c00.critic.pt'),ver=0,v4=None)
plan=dict(order=[d[0] for d in D]+['generic'],cycles=2,games=600,workers=16,foes=['v4.pt','v3.pt','fc50M.bin'],after=str(O/'runs'/'witch_chimera_r2'/'DONE'),refresh=dict(witch_chimera=str(O/'runs'/'witch_chimera_r2')),set=dict(goal_samples=5e7,critic_samples=2e6,lr=1.2e-4,outer=2.0))
if len(sys.argv)<2:
    (T/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=1))
    (T/'state.json').write_text(json.dumps(dict(cycle=1,phase='wait',deck=None,run=None,members=M,history=[],before=dict(title='キマイラウィッチを追加学習中',run=str(O/'runs'/'witch_chimera_r2'),goal=2e8),cycles=2,order=plan['order'],time=time.time()),ensure_ascii=False,indent=1))
    print('ok')
