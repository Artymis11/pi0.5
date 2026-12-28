"""Offline/integration inference interface. No CAN, robot driver or hotkeys.
Keep the MEM fork in its own interpreter to isolate its patched OpenPI imports.
"""
from adapter import *
import subprocess,sys,os,socket,struct,secrets,contextlib
def send(sock,payload):
    sock.sendall(struct.pack('!I',len(payload))+payload)
def read(sock):
    def take(n):
        buf=bytearray()
        while len(buf)<n:
            segment=sock.recv(n-len(buf))
            if not segment:raise EOFError('planner disconnected')
            buf.extend(segment)
        return bytes(buf)
    n=struct.unpack('!I',take(4))[0]
    if n>2_000_000:raise ValueError(n)
    return take(n)
def planner(fd):
    sock=socket.socket(fileno=fd)
    path=Path.cwd()
    sys.path.insert(0,str(path))
    assert sha(path/'source640.json')=='4ff3fbd0fa375e8666e389fefbd062549b4f6f93d9ae98421d963a88ebb05e11' and sha(path/'norm.json')==NORM
    import policy
    assert policy.GOAL==GOAL and tuple(policy.COLORS)==COLORS
    send(sock,b'READY')
    while True:
        packet=read(sock)
        if packet==b'END':break
        old,prior=packet[0:2]
        s=np.frombuffer(packet,offset=2,count=42,dtype='<f4').reshape(6,7).copy()
        x=np.frombuffer(packet,offset=170,dtype=np.uint8).reshape(6,2,224,224,3).copy()
        summary,prob=policy.decide(x,s,old)
        result=dict(summary=summary,prob=prob.tolist(),raw_summary=summary,recovered=False,mode='raw-v1')
        send(sock,json.dumps(result,allow_nan=False).encode())
class Session:
    def __init__(self,action,plan,rng=None):
        self.action=action
        self.plan=plan
        self.rng=np.random.default_rng() if rng is None else rng
        self.episode=None
    def decide(self,goal,x,s,old,prior):
        if goal!=GOAL or not 0<=old<16 or not isinstance(prior,bool):raise ValueError('invalid plan')
        if x.shape!=(6,2,224,224,3) or x.dtype!=np.uint8 or s.shape!=(6,7) or not np.isfinite(s).all():raise ValueError('history')
        if not prior and (old!=0 or not np.all(s==s[0]) or not np.all(x==x[0])):raise ValueError('initial history')
        self.episode=None
        result=self.plan(bytes([old,int(prior)])+s.astype('<f4').tobytes()+x.tobytes())
        prob=np.array(result['prob'])
        if not (prob.shape==(4,) and np.isfinite(prob).all() and np.min(prob)>=0 and abs(prob.sum()-1)<1e-6):raise ValueError('planner')
        self.color=int(self.rng.choice(4,p=prob/prob.sum()))
        self.episode=secrets.token_hex(12)
        return dict(result,choice=self.color,episode=self.episode)
    def act(self,goal,x,s,episode,prefix=None,delay=0,noise=None):
        if goal!=GOAL or not episode or self.episode!=episode:raise ValueError('stale episode or switched prompt')
        if noise is None:noise=self.rng.standard_normal((50,32),dtype=np.float32)
        return self.action.sample(x,s,self.color,noise,prefix,delay)
@contextlib.contextmanager
def open_session(mem_path,mem_gpu='0'):
    import frozen
    root=Path(mem_path).resolve()
    assert sha(root/'source640.json')=='4ff3fbd0fa375e8666e389fefbd062549b4f6f93d9ae98421d963a88ebb05e11' and sha(root/'norm.json')==NORM
    subprocess.run(['sha256sum','--status','-c','release.sha256'],cwd=root,check=True)
    parent,child=socket.socketpair()
    parent.settimeout(310)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=mem_gpu,TOKENIZER=str(Path(os.environ['OPENPI_DATA_HOME'])/'big_vision/paligemma_tokenizer.model'))
    proc=subprocess.Popen([sys.executable,'-Bu',str(HERE/'paired_session.py'),str(child.fileno())],
                          cwd=root,pass_fds=(child.fileno(),),env=env)
    child.close()
    try:
        if read(parent)!=b'READY':raise RuntimeError('planner startup')
        action=frozen.load()
        def plan(data):
            send(parent,data)
            return json.loads(read(parent))
        yield Session(action,plan)
    finally:
        try:
            if proc.poll() is None:send(parent,b'END')
        except OSError:pass
        parent.close()
        try:proc.wait(timeout=8)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=8)
if __name__=='__main__':planner(int(sys.argv[1]))

