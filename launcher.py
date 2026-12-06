from pathlib import Path
import hashlib,json,os,re,secrets,shutil,subprocess,sys,threading,time,urllib.request,urllib.parse,webbrowser,zipfile
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog

ROOT=Path(__file__).resolve().parent
RUNTIME=ROOT/'runtime'
PORT=8787
BACKENDS=Path.home()/'.lmstudio'/'extensions'/'backends'
def reusable_runtime():
    candidates=[]
    for d in BACKENDS.glob('llama.cpp-win-x86_64-nvidia-cuda12-avx2-*'):
        m=re.fullmatch(r'llama\.cpp-win-x86_64-nvidia-cuda12-avx2-(\d+(?:\.\d+)*)',d.name)
        if m and (d/'llama-server.exe').is_file():candidates.append((tuple(map(int,m[1].split('.'))),d/'llama-server.exe'))
    vendor=BACKENDS/'vendor'/'win-llama-cuda12-vendor-v2'
    return (max(candidates)[1],vendor) if candidates and (vendor/'cudart64_12.dll').is_file() else (None,None)
def default_binary():
    owned=RUNTIME/'llama-server.exe'
    if owned.is_file():return owned
    return reusable_runtime()[0] or owned
ALIAS='local-coder'
NO_WINDOW=getattr(subprocess,'CREATE_NO_WINDOW',0)
CATALOG={
 'Qwen Code': (('qwen.cmd','qwen.exe'),'@qwen-code/qwen-code','https://github.com/QwenLM/qwen-code'),
 'OpenCode': (('opencode.cmd','opencode.exe'),'@opencode/cli','https://opencode.ai/docs/'),
 'Gemini CLI': (('gemini.cmd','gemini.exe'),'@google/gemini-cli','https://github.com/google-gemini/gemini-cli'),
 'Claude Code': (('claude.exe','claude.cmd'),None,'https://code.claude.com/docs/en/setup'),
 'Codex CLI': (('codex.cmd','codex.exe'),'@openai/codex','https://github.com/openai/codex'),
}
HF='https://huggingface.co'
HEXDIGEST=re.compile(r'sha256:[0-9a-f]{64}')
def endpoint(port):return f'http://127.0.0.1:{port}/v1'
def valid_repo(s):return re.fullmatch(r'[\w.-]+/[\w.-]+',s,re.ASCII) and all(p not in ('.','..') for p in s.split('/'))
def ollama_entries(cache):
    cache=Path(cache)
    root=cache/'manifests'/'registry.ollama.ai'/'library'
    if not root.is_dir():return {}
    entries={}
    for p in sorted(root.glob('*/*')):
        try:
            if p.stat().st_size>1024*1024:continue
            layers=json.loads(p.read_text(encoding='utf-8'))['layers']
            def blob(suffix):
                rows=[x for x in layers if x['mediaType'].endswith(suffix)]
                if len(rows)!=1:return None
                d=rows[0]['digest']
                if not HEXDIGEST.fullmatch(d):return None
                f=cache/'blobs'/d.replace(':','-')
                if not f.is_file() or f.stat().st_size!=rows[0].get('size'):return None
                with f.open('rb') as handle:return f if handle.read(4)==b'GGUF' else None
            model=blob('.image.model')
            if model:entries[p.parent.name+':'+p.name]=(model,blob('.image.projector'))
        except (OSError,ValueError,KeyError,TypeError):continue
    return entries
def get_json(url,timeout=10,headers=None):
    request=urllib.request.Request(url,headers=headers or {})
    if urllib.parse.urlsplit(url).hostname in ('127.0.0.1','localhost'):
        response=urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=timeout)
    else:response=urllib.request.urlopen(request,timeout=timeout)
    with response as r:
        return json.loads(r.read(2*1024*1024))
def hf_files(repo):
    if not valid_repo(repo):raise ValueError('Use owner/repository.')
    j=get_json(HF+'/api/models/'+repo)
    sha=j.get('sha','')
    if not re.fullmatch(r'[a-f0-9]{40}',sha):raise ValueError('Cannot pin the repository revision.')
    return sha,[x['rfilename'] for x in j.get('siblings',[]) if x['rfilename'].lower().endswith('.gguf')]
def transfer(url,dest,progress,digest=None,magic=None,resume=False):
    if dest.exists():
        if magic:
            with dest.open('rb') as f:
                if f.read(len(magic))!=magic:raise ValueError('Existing file is not GGUF: '+str(dest))
            return dest
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_name(dest.name+'.part')
    offset=part.stat().st_size if resume and part.is_file() else 0
    request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
    try:
        response=urllib.request.urlopen(request,timeout=45)
    except urllib.error.HTTPError as e:
        if offset and e.code==416:response=urllib.request.urlopen(url,timeout=45)
        else:raise
    with response as r:
        size=int(r.headers.get('Content-Length','0'))
        if r.status==206:
            if not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Invalid resume range')
        else:offset=0
        free=shutil.disk_usage(dest.parent).free
        if size and size+64*1024**2>free:raise OSError('Insufficient disk space.')
        total=size+offset; current=offset; last=0
        with part.open('ab' if offset else 'wb') as f:
            while block:=r.read(1024*1024):
                f.write(block);current+=len(block)
                if time.monotonic()-last>0.4:
                    progress(f'Downloading {dest.name}: {current/2**20:,.0f} / {total/2**20:,.0f} MiB');last=time.monotonic()
        if size and current!=total:raise IOError('Incomplete download. Retry to resume.')
    if digest:
        with part.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        if actual!=digest:raise ValueError('SHA-256 verification failed.')
    if magic:
        with part.open('rb') as f:
            if f.read(len(magic))!=magic:raise ValueError('Downloaded file is not GGUF.')
    part.replace(dest);return dest
def gpu_uuids():
    smi=shutil.which('nvidia-smi')
    if not smi:return []
    c=subprocess.run([smi,'--query-gpu=name,uuid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=10,creationflags=NO_WINDOW)
    return [line.split(',',1)[1].strip() for line in c.stdout.splitlines() if line.split(',',1)[0].strip()=='NVIDIA GeForce RTX 3090']
def build_args(exe,model,proj,port,ctx,key,devices):
    cmd=[str(exe),'--model',str(model),'--alias',ALIAS,'--host','127.0.0.1','--no-webui','--port',str(port),'-c',str(ctx),'-np','1','-ngl','99' if devices else '0']
    if len(devices)>1:cmd+=['--split-mode','layer','--tensor-split','1,1']
    if proj:cmd+=['--mmproj',str(proj)]
    return cmd
def which_cli(name):
    return next((p for n in CATALOG.get(name,((),None,None))[0] if (p:=shutil.which(n))),None)
def real_path(p):
    if not p or not Path(p).is_file():raise ValueError('Choose an existing file.')
    return Path(p).resolve()
def safe_exec(p):
    p=str(real_path(p))
    if any(c in p for c in '"%&|<>^!\r\n'):raise ValueError('Use an executable path without shell metacharacters.')
    if Path(p).suffix.lower() not in ('.exe','.cmd','.bat','.com'):raise ValueError('Choose an EXE, COM, CMD, or BAT file.')
    return p
def win_cli(p,args):
    p=safe_exec(p)
    if Path(p).suffix.lower() in ('.cmd','.bat'):
        if not all(re.fullmatch(r'[a-zA-Z0-9_./:@-]+',x) for x in args):raise ValueError('Unsupported batch argument.')
        return f'"{os.environ.get("COMSPEC",r"C:\Windows\System32\cmd.exe")}" /d /s /k ""{p}" {" ".join(args)}"'
    return [p,*args]
def session_env(name,port,key,ctx):
    env=os.environ.copy()
    if name=='Qwen Code':
        env.update(OPENAI_BASE_URL=endpoint(port),OPENAI_API_KEY=key,OPENAI_MODEL=ALIAS)
    if name=='OpenCode':
        config_dir=ROOT/'opencode-local'
        config_dir.mkdir(exist_ok=True)
        model='launcher-local/'+ALIAS
        provider={'name':'Launcher Local','env':['LAUNCHER_MODEL_API_KEY'],'package':'@opencode/ai/providers/openai-compatible','settings':{'baseURL':endpoint(port)},'models':{ALIAS:{'name':ALIAS,'limit':{'context':ctx,'output':min(4096,ctx//4)}}}}
        config={'model':model,'providers':{'launcher-local':provider}}
        (config_dir/'opencode.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        env.update(OPENCODE_CONFIG_DIR=str(config_dir),LAUNCHER_MODEL_API_KEY=key,OPENCODE_DISABLE_FREE_MODELS='1')
        env.pop('OPENCODE_CONFIG_CONTENT',None)
        env.pop('OPENAI_API_KEY',None)
    return env

class App:
    def __init__(self,root):
        self.root=root; self.proc=None;self.key=None;self.job=False;self.model=None;self.proj=None;self.custom='';self.port_active=None
        root.title('Local AI Launcher');root.geometry('900x650');root.minsize(760,600);root.configure(bg='#14171d')
        style=ttk.Style();style.theme_use('clam')
        style.configure('.',background='#1b2028',foreground='#e2e9f0',fieldbackground='#242c36',bordercolor='#303c4c',font=('Segoe UI',10))
        style.configure('TButton',padding=(10,7),background='#2c3b4c');style.map('TButton',background=[('active','#3b5065')])
        style.map('TCombobox',fieldbackground=[('readonly','#242c36')],foreground=[('readonly','#e2e9f0')])
        bg=ttk.Frame(root,padding=20);bg.pack(fill='both',expand=True);bg.columnconfigure(1,weight=1)
        ttk.Label(bg,text='Local AI Launcher',font=('Segoe UI Semibold',22)).grid(row=0,column=0,columnspan=3,sticky='w')
        ttk.Label(bg,text='Headless llama.cpp  •  CLI startup  •  Local model library').grid(row=1,column=0,columnspan=3,sticky='w',pady=(2,17))
        self.binary=tk.StringVar(value=str(default_binary()));self.port=tk.StringVar(value=str(PORT))
        self.ctx=tk.StringVar(value='4096');self.mode=tk.StringVar(value='Both RTX 3090s')
        self.cwd=tk.StringVar(value=r'D:\GitHub-Triage' if Path(r'D:\GitHub-Triage').exists() else str(Path.home()))
        self.choice=tk.StringVar(value='Qwen Code');self.loaded=tk.StringVar(value='No model selected')
        self.cache=tk.StringVar(value=os.environ.get('OLLAMA_MODELS',r'D:\MODELS\Ollama' if Path(r'D:\MODELS\Ollama').exists() else str(Path.home()/'.ollama'/'models')))
        self.entry(bg,2,'llama-server',self.binary,'Browse EXE',self.browse_binary)
        self.entry(bg,3,'Project folder',self.cwd,'Browse folder',self.browse_cwd)
        ttk.Label(bg,text='Coding CLI').grid(row=4,column=0,sticky='w',pady=5)
        ttk.Combobox(bg,textvariable=self.choice,values=(*CATALOG,'Custom CLI'),state='readonly').grid(row=4,column=1,sticky='ew',padx=8)
        y=ttk.Frame(bg);y.grid(row=4,column=2,sticky='w')
        for t,f in [('Browse CLI',self.browse_cli),('Find / Install',self.install_cli)]:ttk.Button(y,text=t,command=lambda fn=f:self.ui(fn)).pack(side='left',padx=2)
        ttk.Label(bg,text='Model').grid(row=5,column=0,sticky='w',pady=7)
        ttk.Label(bg,textvariable=self.loaded,wraplength=390).grid(row=5,column=1,sticky='w',padx=8)
        y=ttk.Frame(bg);y.grid(row=5,column=2,sticky='w')
        for t,f in [('Local GGUF',self.browse_model),('Ollama cache',self.pick_cache),('Hugging Face',self.pick_hf)]:ttk.Button(y,text=t,command=lambda fn=f:self.ui(fn)).pack(side='left',padx=2)
        y=ttk.Frame(bg);y.grid(row=6,column=0,columnspan=3,sticky='w',pady=14)
        ttk.Label(y,text='Port').pack(side='left');ttk.Entry(y,textvariable=self.port,width=7).pack(side='left',padx=7)
        ttk.Label(y,text='Context').pack(side='left');ttk.Entry(y,textvariable=self.ctx,width=9).pack(side='left',padx=7)
        ttk.Combobox(y,textvariable=self.mode,values=('Both RTX 3090s','RTX 3090 #1','RTX 3090 #2','CPU only'),state='readonly',width=20).pack(side='left',padx=7)
        y=ttk.Frame(bg);y.grid(row=7,column=0,columnspan=3,sticky='w',pady=(0,12))
        for t,f in [('Install CUDA runtime',self.install_runtime),('Start / Load',self.start),('Stop / Unload',self.stop),('Launch CLI',self.launch),('Copy URL',self.copy),('Copy key',self.copy_key),('Open log',self.open_log)]:
            ttk.Button(y,text=t,command=lambda fn=f:self.ui(fn)).pack(side='left',padx=3)
        self.status=tk.StringVar(value='Select a model and a CLI. Ollama is not required to run.')
        ttk.Label(bg,textvariable=self.status,wraplength=810).grid(row=8,column=0,columnspan=3,sticky='w')
        ttk.Label(bg,text='Qwen Code and OpenCode have local profiles. Other CLIs launch with their own provider settings.\nClosing this control panel leaves its server running. Use Stop / Unload first if you want to free VRAM.',wraplength=820).grid(row=9,column=0,columnspan=3,sticky='w',pady=16)
        self.state=ROOT/'owned-server.json';self.log=ROOT/'llama-server.log'
        exact='qwen4:35b-a3b-q4_K_M'
        cached=ollama_entries(self.cache.get())
        fallback=Path(r'D:\MODELS\LM Studio Model Folder\lmstudio-community\Qwen3.8-27B-GGUF\Qwen3.8-27B-Q4_K_M.gguf')
        if exact in cached and ((RUNTIME/'llama-server.exe').is_file() or not fallback.is_file()):self.assign(*cached[exact],label=exact)
        elif fallback.is_file():self.assign(fallback)
        if self.state.exists():self.status.set('A prior launch was recorded. Use Stop / Unload or check its status before starting another.')
    def ui(self,fn):
        try:fn()
        except Exception as e:messagebox.showerror('Local AI Launcher',str(e),parent=self.root)
    def entry(self,where,row,label,var,button,cb):
        ttk.Label(where,text=label).grid(row=row,column=0,sticky='w',pady=5)
        ttk.Entry(where,textvariable=var).grid(row=row,column=1,sticky='ew',padx=8)
        ttk.Button(where,text=button,command=lambda:self.ui(cb)).grid(row=row,column=2,sticky='w')
    def background(self,fn,done=lambda result:None):
        if self.job:raise RuntimeError('A download or background check is already running.')
        self.job=True
        def finish(result,error):
            self.job=False
            if error:
                self.status.set('Action did not complete.')
                messagebox.showerror('Local AI Launcher',error,parent=self.root)
            else:self.ui(lambda:done(result))
        def run():
            try:r=fn()
            except Exception as e:self.root.after(0,finish,None,str(e))
            else:self.root.after(0,finish,r,None)
        threading.Thread(target=run,daemon=True).start()
    def progress(self,text):self.root.after(0,self.status.set,text)
    def browse_binary(self):
        p=filedialog.askopenfilename(filetypes=[('llama-server','llama-server.exe')])
        if p:self.binary.set(p)
    def browse_cwd(self):
        p=filedialog.askdirectory(initialdir=self.cwd.get())
        if p:self.cwd.set(p)
    def browse_cli(self):
        p=filedialog.askopenfilename(filetypes=[('Windows CLI','*.exe *.cmd *.bat *.com')])
        if p:self.custom=safe_exec(p);self.choice.set('Custom CLI');self.status.set('Custom CLI: '+self.custom)
    def choose(self,title,options,callback):
        if not options:raise ValueError('No compatible entries found.')
        w=tk.Toplevel(self.root);w.title(title);w.geometry('660x360')
        body=ttk.Frame(w,padding=12);body.pack(fill='both',expand=True)
        bar=ttk.Scrollbar(body);bar.pack(side='right',fill='y')
        lb=tk.Listbox(body,bg='#242c36',fg='#e2e9f0',yscrollcommand=bar.set);lb.pack(fill='both',expand=True);bar.config(command=lb.yview)
        for o in options:lb.insert('end',o)
        def select():
            if lb.curselection():
                item=options[lb.curselection()[0]];w.destroy();self.ui(lambda:callback(item))
        lb.bind('<Double-Button-1>',lambda _:select());ttk.Button(body,text='Select',command=select).pack(pady=6)
    def assign(self,model,proj=None,label=None):
        self.model=real_path(model);self.proj=real_path(proj) if proj else None
        self.loaded.set((label or self.model.name)+(' + vision projector' if self.proj else ''))
        self.status.set('Model selected. Click Start / Load.')
    def browse_model(self):
        p=filedialog.askopenfilename(initialdir=r'D:\MODELS' if Path(r'D:\MODELS').exists() else str(Path.home()),filetypes=[('GGUF models','*.gguf')])
        if p:
            if Path(p).name.lower().startswith('mmproj'):raise ValueError('Choose the main model, not a vision projector.')
            self.assign(p)
    def pick_cache(self):
        items=ollama_entries(self.cache.get())
        if not items:
            p=filedialog.askdirectory(title='Select existing Ollama model cache')
            if not p:return
            self.cache.set(p);items=ollama_entries(p)
        self.choose('Reuse existing Ollama weights without running Ollama',list(items),lambda k:self.assign(*items[k],label=k))
    def pick_hf(self):
        w=tk.Toplevel(self.root);w.title('Hugging Face model library');w.geometry('590x150')
        row=ttk.Frame(w,padding=14);row.pack(fill='both',expand=True)
        ttk.Label(row,text='Enter a public GGUF repository, e.g. owner/model-GGUF').pack(anchor='w')
        repo_var=tk.StringVar();ttk.Entry(row,textvariable=repo_var).pack(fill='x',pady=8)
        ttk.Button(row,text='Browse public GGUF catalog',command=lambda:webbrowser.open(HF+'/models?library=gguf')).pack(side='left')
        def lookup():
            repo=repo_var.get().strip();w.destroy()
            self.background(lambda:hf_files(repo),lambda j:self.choose('Select a GGUF and quantization',j[1],lambda name:self.download_model(repo,j[0],name,j[1])))
        ttk.Button(row,text='List files',command=lambda:self.ui(lookup)).pack(side='right')
    def download_model(self,repo,rev,name,files):
        shard=re.search(r'^(.*)-(\d{5})-of-(\d{5})\.gguf$',name,re.I)
        if shard:
            group=[f for f in files if re.fullmatch(re.escape(shard[1])+r'-\d{5}-of-'+shard[3]+r'\.gguf',f,re.I)]
            if len(group)!=int(shard[3]):raise ValueError('The repository does not list all model shards.')
            group.sort()
        else:group=[name]
        if Path(name).name.lower().startswith('mmproj'):raise ValueError('Select main weights, not a projector.')
        if not messagebox.askokcancel('Download model',f'Download {len(group)} file(s) for {name} from {repo}? Models can be many GB.',parent=self.root):return
        def run():
            selected=[]
            for f in group:
                path=Path(f)
                if path.is_absolute() or any(x in ('..','.') or ':' in x for x in path.parts) or '\\' in f:raise ValueError('Invalid model file name')
                url=HF+'/'+repo+'/resolve/'+rev+'/'+urllib.parse.quote(f,safe='/')
                selected.append(transfer(url,ROOT/'models'/repo/rev/path,self.progress,magic=b'GGUF',resume=True))
            return selected[0]
        self.background(run,lambda p:self.assign(p))
    def install_cli(self):
        name=self.choice.get()
        if name not in CATALOG:raise ValueError('Use Browse CLI to add an installed executable. Install new tools from their official publisher.')
        _,package,url=CATALOG[name];current=which_cli(name)
        if current:
            if messagebox.askyesno('CLI already installed',f'{name} is installed at:\n{current}\n\nOpen its official page?',parent=self.root):webbrowser.open(url)
            return
        if not package:webbrowser.open(url);return
        npm=shutil.which('npm.cmd')
        if not npm:raise ValueError('Install official Node.js with npm first.')
        if not messagebox.askokcancel('Install CLI',f'Install {name} via npm?\nPackage: {package}\nPublisher documentation: {url}\nThis runs that package installer under your Windows account.',parent=self.root):return
        def run():
            cmd=win_cli(npm,['install','--global',package]).replace(' /d /s /k ',' /d /s /c ',1)
            with (ROOT/'cli-install.log').open('ab') as log:
                c=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=NO_WINDOW,timeout=900)
            if c.returncode:raise RuntimeError('npm install failed; see cli-install.log.')
        self.status.set('Installing '+name+'…');self.background(run,lambda _:self.status.set(name+' installed; select Launch CLI.'))
    def install_runtime(self):
        if (RUNTIME/'llama-server.exe').exists():
            self.binary.set(str(RUNTIME/'llama-server.exe'));self.status.set('Pinned CUDA runtime already present.');return
        lock=json.loads((ROOT/'runtime.lock.json').read_text())['llama']
        if not messagebox.askokcancel('Install runtime',f'Download official llama.cpp {lock["tag"]} CUDA binaries (~770 MB) and verify their SHA-256 checksums?',parent=self.root):return
        def run():
            assets=lock['assets']; staging=ROOT/'runtime-staging'
            for a in assets:
                url=a['browser_download_url']
                if not url.startswith('https://github.com/ggml-org/llama.cpp/releases/download/'+lock['tag']+'/'):raise ValueError('Invalid runtime publisher')
                dest=ROOT/'downloads'/a['name']
                if dest.exists():
                    with dest.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
                    if actual!=a['digest'].split(':')[1]:raise ValueError('Cached runtime checksum mismatch')
                else:transfer(url,dest,self.progress,digest=a['digest'].split(':')[1],resume=True)
                with zipfile.ZipFile(dest) as z:
                    for member in z.infolist():
                        n=Path(member.filename)
                        if n.is_absolute() or '..' in n.parts or ':' in member.filename or '\\' in member.filename:raise ValueError('Unsafe archive path')
                    z.extractall(staging)
            exes=list(staging.rglob('llama-server.exe'))
            if len(exes)!=1:raise ValueError('Could not identify the runtime executable.')
            RUNTIME.mkdir(exist_ok=True)
            for f in staging.rglob('*'):
                if f.is_file() and f.suffix.lower() in ('.dll','.exe'):
                    if (RUNTIME/f.name).exists() and f.name=='llama-server.exe':raise FileExistsError(f.name)
                    if f.name!='llama-server.exe':shutil.copy2(f,RUNTIME/f.name)
            shutil.copy2(exes[0],RUNTIME/'llama-server.exe')
        self.background(run,lambda _:(self.binary.set(str(RUNTIME/'llama-server.exe')),self.status.set('CUDA runtime installed.')))
    def running_state(self):
        if not self.state.exists():return None
        j=json.loads(self.state.read_text())
        if self.proc and self.proc.pid==j['pid']:return j if self.proc.poll() is None else None
        return j if self.check_process(j) else None
    def check_process(self,j,stop=False):
        pid=int(j['pid']);wanted=str(j['exe'])
        env=os.environ.copy();env.update(LOCAL_LAUNCHER_EXE=wanted,LOCAL_LAUNCHER_ARG=str(j['marker']))
        code=f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; if($p -and $p.ExecutablePath -eq $env:LOCAL_LAUNCHER_EXE -and $p.CommandLine.Contains($env:LOCAL_LAUNCHER_ARG)){{"
        code+=f'Stop-Process -Id {pid} -ErrorAction Stop; ' if stop else ''
        code+="exit 0};exit 1"
        return subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',code],env=env,creationflags=NO_WINDOW,timeout=12).returncode==0
    def start(self):
        if self.job:raise RuntimeError('Wait for the active download or check.')
        if self.running_state():raise ValueError('Stop / Unload the existing launcher server first.')
        exe=real_path(self.binary.get())
        if exe.name.lower()!='llama-server.exe':raise ValueError('Choose llama-server.exe.')
        model=real_path(self.model)
        port=int(self.port.get());ctx=int(self.ctx.get())
        if not 1024<=port<=65535 or not 512<=ctx<=262144:raise ValueError('Port: 1024–65535. Context: 512–262144.')
        import socket
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',port))==0:raise ValueError('Port already in use. Choose another port.')
        env=os.environ.copy(); mode=self.mode.get()
        devices=[] if mode=='CPU only' else gpu_uuids()
        if mode=='Both RTX 3090s' and len(devices)!=2:raise ValueError('Two RTX 3090s were not detected.')
        if mode.startswith('RTX 3090'):
            i=int(mode[-1])-1
            if len(devices)<=i:raise ValueError('Selected RTX 3090 not detected.')
            devices=[devices[i]]
        env['CUDA_VISIBLE_DEVICES']=','.join(devices) if devices else '-1'
        key=secrets.token_urlsafe(24);marker=ROOT/('server-'+secrets.token_hex(8)+'.args')
        marker.write_text(key+'\n',encoding='ascii')
        argv=build_args(exe,model,self.proj,port,ctx,key,devices)+['--api-key-file',str(marker)]
        env={k:v for k,v in env.items() if not k.startswith('LLAMA_ARG_') and k!='LLAMA_API_KEY'}
        reuse,vendor=reusable_runtime()
        if reuse and exe==reuse.resolve():env['PATH']=str(vendor)+os.pathsep+env.get('PATH','')
        with self.log.open('wb') as f:self.proc=subprocess.Popen(argv,env=env,cwd=exe.parent,stdout=f,stderr=subprocess.STDOUT,creationflags=NO_WINDOW)
        j={'pid':self.proc.pid,'exe':str(exe),'port':port,'ctx':ctx,'marker':str(marker)}
        self.state.write_text(json.dumps(j),encoding='utf-8');self.key=key;self.port_active=port
        self.status.set('Loading model on '+mode+'…')
        self.poll(j,time.monotonic()+180)
    def poll(self,j,deadline):
        if not self.state.exists():return
        if self.proc and self.proc.poll() is not None:
            self.status.set(f'Server exited ({self.proc.returncode}). Open log for details.');return
        try:
            models=get_json(endpoint(j['port'])+'/models',timeout=0.3,headers={'Authorization':'Bearer '+Path(j['marker']).read_text().strip()})
            if ALIAS in [x.get('id') for x in models.get('data',[])]:
                self.status.set('Ready: '+endpoint(j['port'])+'  |  '+ALIAS);return
        except Exception:pass
        if time.monotonic()<deadline:self.root.after(1500,self.poll,j,deadline)
        else:self.status.set('Still loading or unavailable. Open log to inspect.')
    def stop(self):
        j=self.running_state()
        if j and self.proc and self.proc.pid==j['pid']:self.proc.terminate();self.proc.wait(timeout=10)
        elif j and not self.check_process(j,True):raise RuntimeError('Could not verify the owned server process.')
        if self.state.exists():
            old=json.loads(self.state.read_text());marker=Path(old['marker'])
            if marker.parent==ROOT and re.fullmatch(r'server-[a-f0-9]{16}\.args',marker.name):marker.unlink(missing_ok=True)
            self.state.unlink()
        self.status.set('Launcher server stopped. Other apps were not changed.')
    def copy(self):
        j=self.running_state(); port=j['port'] if j else int(self.port.get())
        self.root.clipboard_clear();self.root.clipboard_append(endpoint(port))
        self.status.set('Copied '+endpoint(port))
    def copy_key(self):
        j=self.running_state()
        if not j:raise ValueError('Start / Load the model before copying the key.')
        self.root.clipboard_clear();self.root.clipboard_append(Path(j['marker']).read_text().strip())
        self.status.set('Copied the current local API key. Do not share it.')
    def open_log(self):
        if not self.log.exists():raise ValueError('Start the server to create a log.')
        os.startfile(self.log)
    def launch(self):
        name=self.choice.get();p=self.custom if name=='Custom CLI' else which_cli(name)
        if not p:raise ValueError('CLI not found. Use Find / Install or Browse CLI.')
        cwd=Path(self.cwd.get())
        if not cwd.is_dir():raise ValueError('Select an existing project folder.')
        args=[];env=os.environ.copy()
        if name in ('Qwen Code','OpenCode'):
            j=self.running_state()
            if not j:raise ValueError('Start / Load the local model first.')
            port=j['port'];key=Path(j['marker']).read_text().strip()
            info=get_json(endpoint(port)+'/models',timeout=3,headers={'Authorization':'Bearer '+key})
            if ALIAS not in [x.get('id') for x in info.get('data',[])]:raise ValueError('The selected local model is not ready.')
            env=session_env(name,port,key,j['ctx'])
            if name=='Qwen Code':args=['--auth-type','openai','--openai-base-url',endpoint(port),'--model',ALIAS,'--approval-mode','default','--advisor','off']
            else:
                if not messagebox.askokcancel('OpenCode local profile','OpenCode will open in a private session. Verify /models shows Launcher Local / local-coder before sending a task. Project settings can override the default model.',parent=self.root):return
                args=['--standalone']
        elif not messagebox.askokcancel('Launch with existing settings',f'{name} will use its own existing configuration, which may call a cloud provider. Continue?',parent=self.root):return
        subprocess.Popen(win_cli(p,args),cwd=cwd,env=env,creationflags=subprocess.CREATE_NEW_CONSOLE)
        self.status.set('Opened '+name+' in a new console.')
if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
