"""Reference mechanisms for four independent PhaseBrain commitment hypotheses.

Each model generates one whole cadence in parallel. This is a Phase-1 synthetic
pilot; it is deliberately not marked complete without the official evaluator.
"""
from __future__ import annotations
import hashlib,json,os,random,re,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
PAD,BOS,EOS,BYTE=0,1,2,3
VOCAB=259
MAX_LEN=96
RESOLVED,HYPOTHESIS,UNKNOWN=0,1,2
ACTIONS={"PASS":0,"ASK":1,"UNKNOWN":2,"DEVELOP":3}

def encode(text,n=MAX_LEN):
    raw=text.encode("utf-8",errors="replace")[:n-2]
    return [BOS,*[BYTE+x for x in raw],EOS]+[PAD]*max(0,n-len(raw)-2)

def clauses(text):
    return [x.strip() for x in re.split(r"(?<=[.!?;])\s+|\n+",text.strip()) if x.strip()][:32]

def mutate(text,rng):
    ms=list(re.finditer(r"\b\d+(?:\.\d+)?\b",text))
    if ms:
        m=ms[rng.randrange(len(ms))]; v=m.group(); nv=str(int(float(v))+1) if float(v).is_integer() else str(float(v)+1)
        return text[:m.start()]+nv+text[m.end():],1
    for a,b in [(" is "," is not "),(" are "," are not "),(" not "," "),(" can "," cannot ")]:
        i=text.lower().find(a)
        if i>=0:return text[:i]+b+text[i+len(a):],2
    ws=text.split()
    if len(ws)>1:
        i=rng.randrange(len(ws)); ws[i]="possibly" if ws[i].lower()!="possibly" else "certainly"
        return " ".join(ws),3
    return text+" possibly",3

def training_texts(question, clause, bad, positive, mode):
    """Return model inputs and target, keeping context-only inputs independent of gold."""
    if mode == "context_only":
        return question, question, question, clause, True
    if mode == "candidate_revision":
        return question, clause if positive else bad, bad if positive else clause, clause, positive
    raise ValueError("invalid training_arm")

class Tenor(nn.Module):
    """Stable Transformer context; voices read it but never rewrite it."""
    def __init__(self,w=96):
        super().__init__(); self.w=w; self.emb=nn.Embedding(VOCAB,w,padding_idx=PAD)
        layer=nn.TransformerEncoderLayer(w,4,2*w,batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.pos=nn.Embedding(MAX_LEN,w)
    def forward(self,ids):
        pos=torch.arange(ids.size(1),device=ids.device)
        x=self.emb(ids)+self.pos(pos)[None]
        h=self.enc(x,src_key_padding_mask=(ids==PAD))
        mask=(ids!=PAD).to(h.dtype).unsqueeze(-1)
        return h,(h*mask).sum(1)/mask.sum(1).clamp_min(1)

class CadenceDecoder(nn.Module):
    def __init__(self,w=96):
        super().__init__(); self.w=w; self.pos=nn.Embedding(MAX_LEN,w)
        self.expand=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,MAX_LEN*w))
        self.out=nn.Linear(w,VOCAB)
    def forward(self,h):
        z=self.expand(h).view(h.size(0),MAX_LEN,self.w)+self.pos.weight[None]
        return self.out(z)

def status_head(w=96): return nn.Linear(w,3)

class DynamicBuffers(nn.Module):
    """Resize persistent, append-only memory before loading a checkpoint."""
    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in getattr(self, "dynamic_buffers", ( )):
            key = prefix + name
            if key in state_dict:
                old = getattr(self, name)
                incoming = state_dict[key]
                if incoming.ndim != old.ndim or incoming.shape[1:] != old.shape[1:]:
                    raise ValueError(f"incompatible memory buffer {key}")
                setattr(self, name, old.new_empty(incoming.shape))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

class CCE(DynamicBuffers):
    dynamic_buffers = ("motifs", "motif_actions")
    """Four shared-weight contrapuntal states; dissonance drives selective loops."""
    def __init__(self,w=96):
        super().__init__(); self.tenor=Tenor(w); self.roles=nn.Embedding(4,w)
        self.cell=nn.GRUCell(w,w); self.cross=nn.MultiheadAttention(w,4,batch_first=True)
        self.commit=nn.ModuleList([nn.Linear(w,256) for _ in range(4)])
        self.critic=nn.Sequential(nn.Linear(256*2+w, w),nn.GELU(),nn.Linear(w,1))
        self.fail=nn.Linear(w,3); self.controller=nn.Sequential(nn.Linear(10,w),nn.Tanh(),nn.Linear(w,4)); self.cadence_status=nn.Linear(w,3)
        self.read=nn.Linear(w,1); self.decoder=CadenceDecoder(w)
        self.register_buffer("motifs",torch.empty(0,w),persistent=True)
        self.register_buffer("motif_actions",torch.empty(0,dtype=torch.long),persistent=True)
    def forward(self,ids,proposal=None,challenge=None,max_loops=4,known=True):
        t,base=self.tenor(ids); b=base.size(0)
        if proposal is None: proposal=ids
        if challenge is None: challenge=proposal
        _,pv=self.tenor(proposal); _,cv=self.tenor(challenge)
        states=torch.stack([base+pv+self.roles.weight[0],base+cv+self.roles.weight[1],
                            base+self.roles.weight[2],base+self.roles.weight[3]],1)
        if self.motifs.numel():
            idx=F.normalize(base,dim=-1)@F.normalize(self.motifs,dim=-1).T
            init=self.motifs[idx.argmax(-1)]; states=states+0.1*init[:,None,:]
        rates=torch.tensor([1.0,.25,.5,.1],device=ids.device).view(1,4,1)
        budget=torch.ones((b,1),device=ids.device)
        for k in range(max_loops):
            reads,_=self.cross(states,t,t,key_padding_mask=(ids==PAD),need_weights=False)
            z=torch.tanh(torch.stack([self.commit[i](states[:,i]) for i in range(4)],dim=1))
            tensions=[]; per_voice=[[] for _ in range(4)]
            for i in range(4):
                for j in range(i+1,4):
                    ti=self.critic(torch.cat([z[:,i],z[:,j],base],-1)).sigmoid()
                    tensions.append(ti); per_voice[i].append(ti); per_voice[j].append(ti)
            tv=torch.cat(tensions,-1); voice_t=torch.stack([torch.cat(v,-1).amax(-1) for v in per_voice],dim=1)
            g=torch.cat([tv, self.fail(base).softmax(-1)[:,:2],budget,torch.full_like(budget,k/max_loops)],-1)
            action=self.controller(g).argmax(-1)
            active=(voice_t>0.45)&(action==ACTIONS["DEVELOP"]).unsqueeze(-1)
            if k==0: active=voice_t>0.45
            inp=((base[:,None,:]+self.roles.weight[None]+reads)*rates).reshape(-1,self.tenor.w)
            delta=self.cell(inp,states.reshape(-1,self.tenor.w)).view_as(states)
            states=torch.where(active.unsqueeze(-1),delta,states)
            budget=budget-0.15*active.any(-1,keepdim=True).to(budget.dtype)
        z=torch.tanh(torch.stack([self.commit[i](states[:,i]) for i in range(4)],dim=1))
        tv=torch.stack([self.critic(torch.cat([z[:,i],z[:,j],base],-1)).sigmoid().squeeze(-1)
                        for i in range(4) for j in range(i+1,4)],-1)
        tension=torch.stack([tv.max(-1).values,tv.mean(-1)],-1)
        fail=self.fail(base); decision=self.controller(torch.cat([tv,fail.softmax(-1)[:,:2],budget,torch.ones_like(budget)],-1))
        weights=F.softmax(-self.read(states).squeeze(-1),dim=1)
        resolved=(states*weights.unsqueeze(-1)).sum(1)
        return {"logits":self.decoder(resolved),"status":self.cadence_status(resolved),"memory_key":base,
                "tension":tension,"action_logits":decision,"aux":tv.square().mean()+0.05*F.cross_entropy(fail,torch.full((b,),0 if known else 2,dtype=torch.long,device=ids.device)),
                "trace":{"macro_loops":k+1,"voice_rates":[1,.25,.5,.1],"tension":tension.detach().cpu().tolist(),"action":decision.argmax(-1).detach().cpu().tolist()}}
    @torch.no_grad()
    def consolidate(self,tenor,action):
        self.motifs=torch.cat([self.motifs,tenor.detach().reshape(1,-1)],0)[-4096:]
        self.motif_actions=torch.cat([self.motif_actions,torch.tensor([action],device=self.motif_actions.device)])[-4096:]

class Notario(DynamicBuffers):
    dynamic_buffers = ("precedents",)
    """Typed claim ledger, recurrent editor, warrant gate, and licensed renderer."""
    TYPES=5 # derived/cited/assumed/unknown/refuted
    def __init__(self,w=96,n=32):
        super().__init__(); self.tenor=Tenor(w); self.n=n; self.w=w
        self.parse=nn.Linear(w,n*w); self.proposal_proj=nn.Linear(w,w); self.challenge_proj=nn.Linear(w,w); self.kind=nn.Embedding(self.TYPES,w)
        self.dep=nn.MultiheadAttention(w,4,batch_first=True); self.edit=nn.GRUCell(w,w)
        self.op=nn.Linear(w,5); self.warrant=nn.Linear(w,3); self.verify=nn.Linear(2*w+1,3)
        self.dissonance=nn.Linear(w,1); self.decoder=CadenceDecoder(w); self.render=nn.Linear(w,w); self.response_status=nn.Linear(w,3)
        self.register_buffer("precedents",torch.empty(0,w),persistent=True)
    def forward(self,ids,proposal=None,challenge=None,max_loops=4,known=True):
        t,base=self.tenor(ids); b=base.size(0)
        if proposal is None: proposal=ids
        if challenge is None: challenge=proposal
        _,pv=self.tenor(proposal); _,cv=self.tenor(challenge)
        ledger=self.parse(base+self.proposal_proj(pv)+self.challenge_proj(cv)).view(b,self.n,self.w)+self.kind.weight[None,0:1,:]
        if self.precedents.numel():
            sims=F.normalize(base,dim=-1)@F.normalize(self.precedents,dim=-1).T
            ledger=ledger+0.05*self.precedents[sims.argmax(-1)][:,None,:]
        deps,_=self.dep(ledger,ledger,ledger,need_weights=False); ledger=ledger+deps
        warrant=self.warrant(ledger).softmax(-1); miss=1-warrant[...,:2].sum(-1,keepdim=True)
        contrary=self.dissonance(ledger).sigmoid(); depth=0
        for k in range(max_loops):
            d=(contrary+miss+0.1*k).squeeze(-1); idx=d.topk(max(1,self.n//4),dim=-1).indices
            mask=torch.zeros_like(d).scatter_(1,idx,1).unsqueeze(-1).bool()
            cand=self.edit(base[:,None,:].expand(-1,self.n,-1).reshape(-1,self.w),ledger.reshape(-1,self.w)).view_as(ledger)
            ledger=torch.where(mask,cand,ledger); depth=k+1
            if float(d.max().detach())<0.3: break
        typ=self.op(ledger); verifier=self.verify(torch.cat([ledger,base[:,None,:].expand(-1,self.n,-1),warrant[...,:1]],-1))
        # Unsourced factual entries become UNKNOWN; assumed is visible and cannot masquerade as derived.
        labels=typ.argmax(-1); gate=verifier.argmax(-1)
        licensed=(gate==0)&((labels==0)|(labels==1)|(labels==2))
        rendered=self.render(ledger)*licensed.unsqueeze(-1)
        pooled=rendered.sum(1)/licensed.sum(1,keepdim=True).clamp_min(1)
        logits=self.decoder(pooled)
        # An empty licensed ledger cannot emit an unconstrained claim.
        fallback=torch.tensor(encode("UNKNOWN: falta garantia suficiente."),device=ids.device)
        blocked=F.one_hot(fallback,VOCAB).to(logits.dtype).mul(40).unsqueeze(0).expand(b,-1,-1)
        logits=torch.where(licensed.any(-1)[:,None,None],logits,blocked)
        return {"logits":logits,"status":self.response_status(pooled),
                "aux":F.cross_entropy(verifier.reshape(-1,3),torch.full((b*self.n,),0 if known else 2,device=ids.device,dtype=torch.long))+miss.mean(),
                "trace":{"ledger_entries":self.n,"licensed":licensed.sum(-1).detach().cpu().tolist(),"loops":depth,"unlicensed_blocked":True},"memory_key":base}
    @torch.no_grad()
    def consolidate_precedent(self,key):
        self.precedents=torch.cat([self.precedents,key.detach().reshape(1,-1)],0)[-2048:]
    @torch.no_grad()
    def render_claim(self,text,status,warrant):
        if status==2 or warrant<=0:return {"text":"Não tenho garantia suficiente para afirmar isso.","status":"UNKNOWN"}
        if status==1:return {"text":"Assumindo que "+text,"status":"ASSUMED"}
        return {"text":text,"status":"DERIVED_OR_CITED"}

class CF(nn.Module):
    """Assertion, warrant, falsifier streams; recurrent loops prioritize falsifier."""
    def __init__(self,w=96):
        super().__init__(); self.tenor=Tenor(w); self.roles=nn.Embedding(3,w); self.cell=nn.GRUCell(w,w)
        self.interval=nn.Sequential(nn.Linear(w*3,w),nn.Tanh(),nn.Linear(w,1))
        self.falsifier=nn.Linear(w,128); self.falsifier_read=nn.Linear(128,w); self.fail=nn.Linear(w,3); self.controller=nn.Linear(3,3)
        self.emit=nn.Linear(w,w); self.decoder=CadenceDecoder(w); self.gate=nn.Linear(w+1,3)
    def forward(self,ids,proposal=None,challenge=None,max_loops=4,known=True):
        t,base=self.tenor(ids)
        if proposal is None: proposal=ids
        if challenge is None: challenge=proposal
        _,pv=self.tenor(proposal); _,cv=self.tenor(challenge)
        states=torch.stack([base+pv+self.roles.weight[0],base+self.roles.weight[1],base+cv+self.roles.weight[2]],dim=1)
        states=states*torch.tensor([1.0,.5,.25],device=ids.device).view(1,3,1)
        loops=0; action=torch.zeros(ids.size(0),dtype=torch.long,device=ids.device)
        for k in range(max_loops):
            a,g,f=states[:,0],states[:,1],states[:,2]
            d=torch.stack([self.interval(torch.cat([a,g,base],-1)),self.interval(torch.cat([a,f,base],-1)),self.interval(torch.cat([g,f,base],-1))],-1).sigmoid().squeeze(1)
            action_probs=self.controller(d).softmax(-1); action=action_probs.argmax(-1)
            # A soft develop probability trains the controller through the F update.
            fnew=self.cell(base+self.roles.weight[2],f)
            amount=action_probs[:,1:2]*(d.max(-1,keepdim=True).values>0.25).to(f.dtype)
            f=f+amount*(fnew-f); states=torch.stack([a,g,f],dim=1); loops+=1
        a,g,f=states[:,0],states[:,1],states[:,2]
        scores=torch.stack([self.interval(torch.cat([a,g,base],-1)),self.interval(torch.cat([a,f,base],-1)),self.interval(torch.cat([g,f,base],-1))],-1).sigmoid().squeeze(1)
        zf=self.falsifier(f); fail=self.fail(f); tension=scores.max(-1,keepdim=True).values
        status=self.gate(torch.cat([a,tension],-1))
        logits=self.decoder(self.emit(a+g+self.falsifier_read(zf)))
        if not self.training:
            # Gate the emitted cadence at inference, leaving training differentiable.
            choices=status.argmax(-1)
            fallback=torch.tensor(encode("UNKNOWN: falta evidência suficiente."),device=ids.device)
            unknown=F.one_hot(fallback,VOCAB).to(logits.dtype).mul(40).unsqueeze(0).expand_as(logits)
            prefix=encode("Talvez: ")[1:len("Talvez: ".encode("utf-8"))+1]
            prefix_ids=torch.tensor([BOS,*prefix],device=ids.device)
            prefix_logits=F.one_hot(prefix_ids,VOCAB).to(logits.dtype).mul(40).unsqueeze(0).expand(ids.size(0),-1,-1)
            hedged=torch.cat([prefix_logits,logits[:,1:MAX_LEN-len(prefix_ids)+1]],dim=1)
            logits=torch.where((choices==2)[:,None,None],unknown,torch.where((choices==1)[:,None,None],hedged,logits))
        return {"logits":logits,"status":status,"aux":scores.mean()+F.cross_entropy(fail,torch.full((ids.size(0),),0 if known else 2,dtype=torch.long,device=ids.device)),
                "trace":{"intervals":scores.detach().cpu().tolist(),"z_f_shape":list(zf.shape),"loops":loops,"controller_action":action.detach().cpu().tolist(),"falsifier_state":zf.detach()},"memory_key":base}
    @torch.no_grad()
    def gate_span(self,text,status_id):
        if status_id==0:return {"text":text,"status":"PASS","assertive":True}
        if status_id==1:return {"text":"Talvez: "+text,"status":"HYPOTHESIS","assertive":False}
        return {"text":"UNKNOWN: falta evidência suficiente.","status":"UNKNOWN","assertive":False}

class Caucao(DynamicBuffers):
    dynamic_buffers = ("precedents", "precedent_status")
    """Claims ledger with separate support/attack accounts, stake and grounded labels."""
    def __init__(self,w=96,n=24):
        super().__init__(); self.tenor=Tenor(w); self.n=n; self.w=w
        self.propose=nn.Linear(w,n*w); self.proposal_proj=nn.Linear(w,w); self.challenge_proj=nn.Linear(w,w); self.claim_type=nn.Embedding(4,w)
        self.witness=nn.MultiheadAttention(w,4,batch_first=True)
        self.attackers=nn.ModuleList([nn.Sequential(nn.Linear(2*w,w),nn.GELU(),nn.Linear(w,1)) for _ in range(5)])
        self.stake=nn.Linear(w,1); self.maturity=nn.Linear(w,1)
        self.edge=nn.Sequential(nn.Linear(2*w,w),nn.Tanh(),nn.Linear(w,1))
        self.editor=nn.GRUCell(w,w); self.decoder=CadenceDecoder(w); self.gate=nn.Linear(w,3)
        self.register_buffer("precedents",torch.empty(0,w),persistent=True)
        self.register_buffer("precedent_status",torch.empty(0,dtype=torch.long),persistent=True)
    def grounded(self,edges,base_labels,max_iter=16):
        # Dung grounded labeling: unattacked claims IN, attacked by IN => OUT, else undecided.
        labels=torch.full_like(base_labels,2)
        attacks=edges>0.5  # edges[target, attacker]
        # Every iteration permanently labels at least one previously undecided node.
        for _ in range(max(max_iter, labels.size(1) + 1)):
            attackers_in=(attacks & (labels==0)[:,None,:]).any(-1)
            all_attackers_out=(~attacks | (labels==1)[:,None,:]).all(-1)
            nxt=torch.where(attackers_in,torch.ones_like(labels),torch.where(all_attackers_out,torch.zeros_like(labels),torch.full_like(labels,2)))
            if torch.equal(nxt,labels): break
            labels=nxt
        return labels
    def slash(self,stake,was_supported,contradicted):
        # Retroactive loss is proportional to the prior stake; unresolved claims are not consolidated.
        return torch.where(was_supported & contradicted,stake*0.5,stake)
    def forward(self,ids,proposal=None,challenge=None,max_loops=4,known=True):
        t,base=self.tenor(ids); b=base.size(0)
        if proposal is None: proposal=ids
        if challenge is None: challenge=proposal
        _,pv=self.tenor(proposal); _,cv=self.tenor(challenge)
        claims=self.propose(base+self.proposal_proj(pv)+self.challenge_proj(cv)).view(b,self.n,self.w)+self.claim_type.weight[0]
        witnesses,_=self.witness(claims,t,t,key_padding_mask=(ids==PAD),need_weights=False)
        support=torch.sigmoid((claims*witnesses).sum(-1,keepdim=True)/self.w**0.5)
        attack=torch.stack([a(torch.cat([claims,witnesses],-1)).sigmoid() for a in self.attackers],-1).amax(-1)
        stakes=self.stake(claims).sigmoid(); maturity=torch.zeros_like(stakes)
        edges=self.edge(torch.cat([claims[:,:,None,:].expand(-1,-1,self.n,-1),claims[:,None,:,:].expand(-1,self.n,-1,-1)],-1)).sigmoid().squeeze(-1)
        eye=torch.eye(self.n,device=ids.device,dtype=edges.dtype)[None]; edges=edges*(1-eye)
        for k in range(max_loops):
            challenged=attack.squeeze(-1)>0.55
            candidate=self.editor(claims.reshape(-1,self.w),witnesses.reshape(-1,self.w)).view_as(claims)
            claims=torch.where(challenged.unsqueeze(-1),candidate,claims)
            maturity=maturity+1
            witnesses,_=self.witness(claims,t,t,key_padding_mask=(ids==PAD),need_weights=False)
            support=torch.sigmoid((claims*witnesses).sum(-1,keepdim=True)/self.w**0.5)
            attack=torch.stack([a(torch.cat([claims,witnesses],-1)).sigmoid() for a in self.attackers],-1).amax(-1)
            if not challenged.any():break
        was_supported=support>0.6; contradicted=attack>0.55
        new_stakes=self.slash(stakes,was_supported,contradicted)
        slashed=(stakes-new_stakes).clamp_min(0)
        stakes=new_stakes
        edges=self.edge(torch.cat([claims[:,:,None,:].expand(-1,-1,self.n,-1),claims[:,None,:,:].expand(-1,self.n,-1,-1)],-1)).sigmoid().squeeze(-1)*(1-eye)
        labels=self.grounded(edges,torch.zeros((b,self.n),device=ids.device,dtype=torch.long))
        undecided=(labels==2); accepted=(labels==0)&(support.squeeze(-1)>attack.squeeze(-1))
        margin=(support-attack).squeeze(-1); hedge=torch.where(margin>0.7,torch.zeros_like(labels),torch.where(margin>0.25,torch.ones_like(labels),torch.full_like(labels,2)))
        licensed=accepted&(maturity.squeeze(-1)>=1)
        pooled=(claims*licensed.unsqueeze(-1)).sum(1)/licensed.sum(1,keepdim=True).clamp_min(1)
        outstatus=torch.where(undecided.any(-1),torch.full((b,),UNKNOWN,device=ids.device),torch.where(licensed.any(-1),torch.zeros(b,device=ids.device,dtype=torch.long),torch.ones(b,device=ids.device,dtype=torch.long)))
        return {"logits":self.decoder(pooled),"status":self.gate(pooled),
                "aux":(support*attack).mean()+undecided.float().mean()+F.relu(0.5-stakes).mean(),
                "trace":{"support":support.detach().cpu().squeeze(-1).tolist(),"attack":attack.detach().cpu().squeeze(-1).tolist(),"labels":labels.detach().cpu().tolist(),"maturity":maturity.detach().cpu().squeeze(-1).tolist(),"hedge":hedge.detach().cpu().tolist(),"slashed":slashed.detach().sum(-1).cpu().tolist(),"decision_status":outstatus.detach().cpu().tolist(),"consolidate_only":"IN"},"claims_state":claims,"labels_state":labels,"memory_key":base}
    @torch.no_grad()
    def consolidate(self,claims,labels):
        keep=labels==0
        if keep.any(): self.precedents=torch.cat([self.precedents,claims[keep].detach()],0)[-2048:]
        # UNDECIDED never enters persistent precedent memory.

MODELS={"cce":CCE,"notario":Notario,"cf":CF,"caucao":Caucao}

def _save(path,payload):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f:torch.save(payload,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def _json(path,payload):
    tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8");os.replace(tmp,path)

def corpus_rows(raw):
    rows=[]
    for n,line in enumerate(raw.decode("utf-8").split("\n"),1):
        if not line.strip():continue
        item=json.loads(line);q=item.get("prompt",item.get("question"));a=item.get("answer")
        if not isinstance(q,str) or not isinstance(a,str):raise ValueError(f"invalid corpus row {n}")
        for clause in clauses(a):rows.append((q,clause))
    return rows

def run_model(arch_id,job,output,deadline):
    started=time.monotonic(); output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if arch_id not in MODELS:raise ValueError(f"unknown commitment architecture: {arch_id}")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).upper():raise RuntimeError("these Colab pilots require an NVIDIA T4")
    seed=int(job.get("seed",41));random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    corpus=Path(job["corpus"]).resolve(strict=True);raw=corpus.read_bytes()
    rows=corpus_rows(raw)
    if len(rows)<20:raise ValueError("need at least 20 answer clauses")
    sig=hashlib.sha256(json.dumps({"id":arch_id,"job":job,"code":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"data":hashlib.sha256(raw).hexdigest()},sort_keys=True).encode()).hexdigest()
    model=MODELS[arch_id](int(job.get("width",96))).cuda();opt=torch.optim.AdamW(model.parameters(),lr=float(job.get("lr",3e-4)),weight_decay=.05)
    scaler=torch.amp.GradScaler("cuda",init_scale=128.);ckpt=output/"latest.pt";step=cursor=0
    if ckpt.exists():
        s=torch.load(ckpt,map_location="cpu",weights_only=True)
        if s.get("signature")!=sig:raise ValueError("resume signature mismatch")
        model.load_state_dict(s["model"]);opt.load_state_dict(s["optimizer"]);scaler.load_state_dict(s["scaler"])
        step=s["step"];cursor=s["cursor"];random.setstate(s["python_rng"]);torch.set_rng_state(s["cpu_rng"]);torch.cuda.set_rng_state(s["cuda_rng"])
    mode=job.get("training_arm","candidate_revision")
    if mode not in {"context_only", "candidate_revision"}: raise ValueError("invalid training_arm")
    steps=int(job.get("steps",512));reserve=float(job.get("finalize_reserve_seconds",900));train_deadline=deadline-reserve
    ledger=output/"mechanism_trace.jsonl"
    if ledger.exists():
        # Discard entries produced after the last durable checkpoint.
        lines=ledger.read_text(encoding="utf-8").split("\n")
        retained=[line for line in lines if line and json.loads(line)["step"]<=step]
        tmp=ledger.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(line+"\n" for line in retained),encoding="utf-8")
        os.replace(tmp,ledger)
    while step<steps and time.monotonic()<train_deadline:
        q,clause=rows[cursor%len(rows)];cursor+=1;bad,kind=mutate(clause,random.Random(seed+cursor));positive=(cursor%2==0)
        context_only=(mode=="context_only")
        context,proposal_text,challenge_text,target_text,positive=training_texts(q,clause,bad,positive,mode)
        x=torch.tensor([encode(context[-MAX_LEN*3:])],device="cuda");target=torch.tensor([encode(target_text)],device="cuda")
        proposal=torch.tensor([encode(proposal_text)],device="cuda");challenge=torch.tensor([encode(challenge_text)],device="cuda")
        status=torch.tensor([RESOLVED if positive else UNKNOWN],device="cuda")
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            out=model(x,proposal,challenge,known=positive); logits=out["logits"]
            lm=F.cross_entropy(logits.transpose(1,2).float(),target,ignore_index=PAD)
            st=out.get("status"); status_loss=F.cross_entropy(st,status) if st is not None and st.ndim==2 else lm.new_zeros(())
            loss=lm+0.2*status_loss+0.1*out["aux"].float()
            if arch_id=="cce":
                action_target=torch.tensor([ACTIONS["PASS"] if positive else ACTIONS["DEVELOP"]],device="cuda")
                loss=loss+0.1*F.cross_entropy(out["action_logits"],action_target)
        if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);old_scale=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()<old_scale:
            cursor-=1
            continue
        step+=1
        with torch.no_grad():
            if arch_id=="cce" and positive:model.consolidate(out["memory_key"].detach().mean(0),0)
            elif arch_id=="notario" and positive:model.consolidate_precedent(out["memory_key"].detach().mean(0))
            elif arch_id=="caucao":model.consolidate(out["claims_state"].detach()[0],out["labels_state"].detach()[0])
        with ledger.open("a",encoding="utf-8") as f:f.write(json.dumps({"step":step,"id":arch_id,"status":"RESOLVED" if positive else "UNKNOWN","perturbation_type":kind,"arm":"context_only" if context_only else "candidate_revision","trace":out["trace"]},ensure_ascii=False,default=lambda x:x.tolist() if torch.is_tensor(x) else str(x))+"\n")
        if step%16==0 or step==steps:
            _save(ckpt,{"signature":sig,"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"step":step,"cursor":cursor,"python_rng":random.getstate(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"job":job})
            _json(output/"progress.json",{"id":arch_id,"step":step,"target_steps":steps,"signature":sig,"status":"running"})
    if step%16 and step:
        _save(ckpt,{"signature":sig,"model":model.state_dict(),"optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"step":step,"cursor":cursor,"python_rng":random.getstate(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"job":job})
    return {"id":arch_id,"status":"partial","pilot_complete":step==steps,"step":step,"target_steps":steps,"questions_total":0,"evaluation_complete":False,"probes_complete":False,"trace_complete":False,"signature":sig,"missing":["official 1,000-question evaluation/logits/traces","architecture-specific mechanistic probes and ablations","T4 measured runtime receipt","complete multi-phase curricula specified in source hypotheses"],"seconds_elapsed":time.monotonic()-started}
