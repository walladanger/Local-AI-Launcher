import subprocess, time, json, urllib.request, tkinter as tk
import launcher as a
smi=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True,timeout=10).stdout
assert len([x for x in smi.splitlines() if 'RTX 3090' in x and int(x.rsplit(',',1)[1])<1024])==2, '3090s not both idle'
root=tk.Tk();root.withdraw()
app=a.App(root);root.update_idletasks()
assert not app.running_state(), 'Existing launcher server running'
if not app.model:raise RuntimeError('No cached model')
app.ctx.set('4096')
try:
    app.start()
    print('Started isolated runtime using',app.binary.get(),flush=True)
    j=json.loads(app.state.read_text())
    headers={'Authorization':'Bearer '+app.key,'Content-Type':'application/json'}
    for attempt in range(100):
        if app.proc.poll() is not None:raise RuntimeError('Native server exited: '+str(app.proc.returncode))
        try:
            result=a.get_json(a.endpoint(j['port'])+'/models',timeout=.5,headers=headers)
            if a.ALIAS in [m.get('id') for m in result.get('data',[])]:break
        except Exception:pass
        time.sleep(1.5)
    else:raise TimeoutError('Model did not load')
    print('Authenticated /v1/models verified',flush=True)
    req=urllib.request.Request(a.endpoint(j['port'])+'/chat/completions',data=json.dumps({'model':a.ALIAS,'messages':[{'role':'user','content':'Reply with the word READY and nothing else.'}],'max_tokens':64,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}).encode(),headers=headers)
    with urllib.request.urlopen(req,timeout=60) as r:out=json.load(r)
    print('Completion:',out['choices'][0]['message'].get('content'),'usage:',out.get('usage'),flush=True)
    if not out['choices'][0]['message'].get('content'):raise RuntimeError('No visible assistant content')
    print(subprocess.run(['nvidia-smi','--query-gpu=name,memory.used','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout,flush=True)
finally:
    if app.proc:app.stop()
    root.destroy()
