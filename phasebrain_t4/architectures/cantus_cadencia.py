"""CANTUS cadence-level reference implementation for PhaseBrain's Colab executor.

The unit predicted is one whole clause (byte slots decoded in parallel), not a
next-token stream. Training is a Phase-1 synthetic contrapuntal pilot. The
project's 1,000-question evaluator must call gate_cadence() at every emitted
clause before this job can be considered complete.
"""
from __future__ import annotations
import hashlib, json, math, os, random, re, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS, BYTE = 0, 1, 2, 3
VOCAB = BYTE + 256
STATUS = {"RESOLVED": 0, "HYPOTHESIS": 1, "UNKNOWN": 2}
CONFLICT = {"NONE": 0, "FACTUAL": 1, "LOGICAL": 2, "PRAGMATIC": 3, "SAFETY": 4}
ACTIONS = {"CONTINUE": 0, "EXTRA_ROUND": 1, "CONSULT_MOTIVE": 2,
           "CLARIFY": 3, "HYPOTHESIZE": 4, "ABSTAIN": 5}
MAX_CADENCE = 128


def encode(text: str, max_len: int = MAX_CADENCE) -> list[int]:
    raw = text.encode("utf-8", errors="replace")[:max_len-2]
    return [BOS, *[BYTE+b for b in raw], EOS] + [PAD] * max(0, max_len-len(raw)-2)


def split_cadences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()][:64]


def mutate_minimally(text: str, rng: random.Random):
    """Return one controlled falsifying edit and its conflict type."""
    nums = list(re.finditer(r"\b\d+(?:\.\d+)?\b", text))
    if nums:
        m = nums[rng.randrange(len(nums))]
        old = m.group(0); new = str(int(float(old))+1) if float(old).is_integer() else str(float(old)+1)
        return text[:m.start()] + new + text[m.end():], CONFLICT["FACTUAL"]
    pairs = [(" is ", " is not "), (" are ", " are not "), (" can ", " cannot "),
             (" will ", " will not "), (" not ", " ")]
    low = text.lower()
    for a,b in pairs:
        i=low.find(a)
        if i>=0: return text[:i]+b+text[i+len(a):], CONFLICT["LOGICAL"]
    # A one-token scope perturbation is the fallback when no numeric/negation span exists.
    words=re.findall(r"\S+",text)
    if len(words)>1:
        i=rng.randrange(len(words)); words[i]="possibly" if words[i].lower()!="possibly" else "certainly"
        return " ".join(words), CONFLICT["PRAGMATIC"]
    return text+" possibly", CONFLICT["PRAGMATIC"]


class CantusModel(nn.Module):
    """Shared spine, two role-conditioned voices, clause ledger, hard cadence gate."""
    def __init__(self, width=96, depth=4, slots=16, max_cadence=MAX_CADENCE):
        super().__init__(); self.width=width; self.depth=depth; self.slots=slots; self.max_cadence=max_cadence
        self.byte=nn.Embedding(VOCAB,width,padding_idx=PAD)
        self.spine=nn.GRU(width,width,num_layers=depth,batch_first=True)
        self.notary=nn.Linear(width,slots*width)
        self.slot_type=nn.Embedding(5,width) # entity/relation/constraint/uncertainty/permission
        # Fixed round-robin assignment is a placeholder, not semantic extraction.
        self.register_buffer("slot_type_ids", torch.arange(slots) % 5, persistent=False)
        self.firmus_update=nn.GRUCell(width,width)
        self.role=nn.Embedding(2,width) # proponent / counterproponent
        self.voice=nn.GRUCell(width,width) # same recurrent backbone for both voices
        self.cadence_pos=nn.Embedding(max_cadence,width)
        self.cadence_decoder=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,max_cadence*width))
        self.proponent_emit=nn.Linear(width,width,bias=False)
        self.counter_emit=nn.Linear(width,width,bias=False)
        self.readout=nn.Linear(width,VOCAB,bias=False); self.readout.weight=self.byte.weight
        self.interval=nn.Sequential(nn.Linear(width*3,width),nn.GELU(),nn.Linear(width,6)) # 5 types + tension
        self.status=nn.Linear(width*3,3)
        self.controller=nn.Sequential(nn.Linear(width*3+3,width),nn.Tanh(),nn.Linear(width,len(ACTIONS)))
        self.motive_query=nn.Linear(width,width,bias=False)
        self.register_buffer("motive_keys",torch.empty(0,width),persistent=True)
        self.register_buffer("motive_values",torch.empty(0,width),persistent=True)
        self.register_buffer("motive_types",torch.empty(0,dtype=torch.long),persistent=True)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Motive buffers grow during training; size fresh buffers to checkpoint.
        for name in ("motive_keys", "motive_values", "motive_types"):
            key = prefix + name
            if key in state_dict:
                setattr(self, name, torch.empty_like(state_dict[key], device=getattr(self, name).device))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def encode_context(self, ids):
        emb=self.byte(ids); states,_=self.spine(emb)
        mask=(ids!=PAD).to(states.dtype).unsqueeze(-1)
        pooled=(states*mask).sum(1)/mask.sum(1).clamp_min(1)
        # Notary writes typed slots once at the initial boundary.
        slots=self.notary(pooled).view(ids.size(0),self.slots,self.width)
        slots=slots+self.slot_type(self.slot_type_ids).unsqueeze(0)
        return pooled,slots

    def _voice_state(self, pooled, firmus, role_id, condition=None):
        # Shared cell; role vector and firmus alter the starting state, not the weights.
        x=pooled + firmus.mean(1) + self.role.weight[role_id]
        if condition is not None: x=x+condition
        return self.voice(x, torch.tanh(x))

    def decode_cadence(self, state, role_id):
        b=state.size(0); h=self.cadence_decoder(state).view(b,self.max_cadence,self.width)
        h=h+self.cadence_pos.weight.unsqueeze(0)
        emit=self.proponent_emit if role_id==0 else self.counter_emit
        return self.readout(emit(h))

    def forward_cadence(self, context_ids, proposal_ids, counter_ids, firmus=None,
                        remaining_budget=1.0, extra_rounds=0, use_motives=True):
        pooled,initial_slots=self.encode_context(context_ids)
        if firmus is None: firmus=initial_slots
        # Encode the candidate cadences with the same spine; voices alternate by cadence.
        ph,_=self.spine(self.byte(proposal_ids)); ch,_=self.spine(self.byte(counter_ids))
        pmask=(proposal_ids!=PAD).to(ph.dtype).unsqueeze(-1); cmask=(counter_ids!=PAD).to(ch.dtype).unsqueeze(-1)
        pvec=(ph*pmask).sum(1)/pmask.sum(1).clamp_min(1)
        cvec=(ch*cmask).sum(1)/cmask.sum(1).clamp_min(1)
        pstate=self._voice_state(pooled,firmus,0,pvec)
        cstate=self._voice_state(pooled,firmus,1,pstate+cvec)
        # Late interaction over resolution motifs, never document retrieval.
        motive_sim=None
        if use_motives and self.motive_keys.numel():
            q=F.normalize(self.motive_query(cstate),dim=-1)
            sims=q @ F.normalize(self.motive_keys,dim=-1).T
            idx=sims.argmax(-1); motive_sim=sims.gather(1,idx[:,None])
            cstate=cstate + torch.sigmoid(motive_sim)*self.motive_values[idx]
        joint=torch.cat([pstate,cstate,pstate-cstate],-1)
        interval=self.interval(joint); conflict_logits=interval[:,:5]; tension_logits=interval[:,5:6]; tension=tension_logits.sigmoid()
        status_logits=self.status(joint)
        control_in=torch.cat([joint,tension,torch.full_like(tension,float(remaining_budget)),
                              torch.full_like(tension,float(extra_rounds))],-1)
        action_logits=self.controller(control_in)
        return {"proposal_logits":self.decode_cadence(pstate,0),"counter_logits":self.decode_cadence(cstate,1),
                "proposal_state":pstate,"counter_state":cstate,"interval_logits":conflict_logits,
                "tension":tension,"tension_logits":tension_logits,"status_logits":status_logits,"action_logits":action_logits,
                "firmus":firmus,"motive_similarity":motive_sim}

    def close_cadence(self, firmus, resolved_state):
        """The slow invariants change only after a cadence boundary."""
        b=firmus.size(0); flat=firmus.reshape(-1,self.width)
        update=resolved_state[:,None,:].expand(-1,self.slots,-1).reshape_as(flat)
        return self.firmus_update(update,flat).view_as(firmus)

    @torch.no_grad()
    def gate_cadence(self, candidate: str, status_id: int, tension: float,
                     question: str | None = None) -> dict:
        """Hard decoder contract: no unqualified claim escapes unresolved tension."""
        if status_id==STATUS["RESOLVED"] and tension < 0.35:
            return {"text":candidate,"status":"RESOLVED","assertive":True}
        if status_id==STATUS["HYPOTHESIS"]:
            return {"text":"Hypothesis: "+candidate,"status":"HYPOTHESIS","assertive":False}
        return {"text":("Could you clarify: "+question if question else
                         "I don't have enough information to assert this."),
                "status":"UNKNOWN","assertive":False}

    @torch.no_grad()
    def consolidate_motive(self, conflict_type: int, key: torch.Tensor, resolution: torch.Tensor):
        key=F.normalize(key.detach().reshape(1,-1),dim=-1); resolution=resolution.detach().reshape(1,-1)
        self.motive_keys=torch.cat([self.motive_keys,key],0)[-4096:]
        self.motive_values=torch.cat([self.motive_values,resolution],0)[-4096:]
        types=torch.cat([self.motive_types,torch.tensor([conflict_type],device=self.motive_types.device)])
        self.motive_types=types[-4096:]


def cadence_loss(out, proposal_target, counter_target, target_status, conflict_type):
    # Whole-clause parallel decoding; padding is ignored. Tension is an explicit supervised state.
    p=F.cross_entropy(out["proposal_logits"].transpose(1,2),proposal_target,ignore_index=PAD)
    c=F.cross_entropy(out["counter_logits"].transpose(1,2),counter_target,ignore_index=PAD)
    status=F.cross_entropy(out["status_logits"],target_status)
    conflict=F.cross_entropy(out["interval_logits"],conflict_type)
    target_t=(target_status!=STATUS["RESOLVED"]).float().unsqueeze(-1)
    tension=F.binary_cross_entropy_with_logits(out["tension_logits"],target_t)
    # Controller learns continuation/extra/consult/clarify/hypothesis/abstain, not confidence alone.
    action_target=torch.where(target_status==STATUS["RESOLVED"],ACTIONS["CONTINUE"],
                  torch.where(target_status==STATUS["HYPOTHESIS"],ACTIONS["HYPOTHESIZE"],ACTIONS["ABSTAIN"]))
    control=F.cross_entropy(out["action_logits"],action_target)
    return p+c+status+conflict+tension+0.25*control


def _atomic_json(path, value):
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8"); os.replace(tmp,path)

def _atomic_save(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("wb") as f: torch.save(value,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def _load_corpus(path):
    rows=[]
    with Path(path).open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if not line.strip(): continue
            x=json.loads(line); q=x.get("prompt",x.get("question")); a=x.get("answer")
            if not isinstance(q,str) or not isinstance(a,str): raise ValueError(f"bad JSONL row {n}")
            for clause in split_cadences(a):
                if clause: rows.append((q,clause))
    if len(rows)<20: raise ValueError("need at least 20 answer cadences")
    return rows

def _reconcile_ledger(path, checkpoint_step):
    """Retain complete records through the committed checkpoint; discard crash tail."""
    if not path.exists():
        if checkpoint_step:
            raise ValueError("ledger missing for checkpoint")
        return
    retained = []
    expected = 1
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                record_step = row["step"]
            except (ValueError, KeyError, TypeError):
                if expected <= checkpoint_step:
                    raise ValueError("ledger is corrupt before checkpoint")
                break
            if record_step > checkpoint_step:
                break
            if record_step != expected:
                raise ValueError("ledger is inconsistent with checkpoint")
            retained.append(line.rstrip("\n") + "\n")
            expected += 1
    if expected != checkpoint_step + 1:
        raise ValueError("ledger is incomplete for checkpoint")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(retained), encoding="utf-8")
    os.replace(tmp, path)

def _signature(job, code_sha, data_sha):
    blob=json.dumps({"theory":"CANTUS-11.txt-v1","job":job,"code":code_sha,"data":data_sha},sort_keys=True,separators=(",",":"),ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()

def run(job, output, deadline):
    """Phase-1 CUDA pilot; returns partial until official evaluator/probes are integrated."""
    if job.get("id") != "cantus_cadencia":
        raise ValueError("expected job id cantus_cadencia")
    started=time.monotonic(); output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("CANTUS Colab pilot requires an NVIDIA T4")
    device=torch.device("cuda"); width=int(job.get("width",96)); depth=int(job.get("depth",4))
    steps=int(job.get("steps",512)); seed=int(job.get("seed",41)); lr=float(job.get("lr",3e-4))
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    corpus=Path(job["corpus"]).resolve(strict=True); raw=corpus.read_bytes(); rows=_load_corpus(corpus)
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(); data_sha=hashlib.sha256(raw).hexdigest()
    sig=_signature(job,sha,data_sha); model=CantusModel(width,depth).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.05)
    scaler=torch.amp.GradScaler("cuda",init_scale=128.0); ckpt=output/"latest.pt"; step=cursor=0; firmus_by_question={}
    if ckpt.exists():
        state=torch.load(ckpt,map_location="cpu",weights_only=True)
        if state.get("signature")!=sig: raise ValueError("checkpoint signature mismatch; refusing resume")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"]); scaler.load_state_dict(state["scaler"])
        step=state["step"]; cursor=state["cursor"]; firmus_by_question=state.get("firmus_by_question",{}); random.setstate(state["python_rng"])
        torch.set_rng_state(state["cpu_rng"]); torch.cuda.set_rng_state(state["cuda_rng"])
    order=list(range(len(rows)))  # preserve clause order so each question's slow state advances causally
    reserve=float(job.get("finalize_reserve_seconds",900)); train_deadline=deadline-reserve
    ledger=output/"dissonance_ledger.jsonl"
    # Discard records beyond the restored checkpoint (or an uncheckpointed run).
    _reconcile_ledger(ledger, step)
    while step<steps and time.monotonic()<train_deadline:
        q,clause=rows[order[cursor%len(order)]]; cursor+=1; rng=random.Random(seed+cursor)
        falsifier,ctype=mutate_minimally(clause,rng); positive=(cursor%2==0)
        candidate=clause if positive else falsifier; counter=falsifier if positive else clause
        context=q[-MAX_CADENCE*3:]
        x=torch.tensor([encode(context)],device=device); p=torch.tensor([encode(candidate)],device=device); c=torch.tensor([encode(counter)],device=device)
        ptarget=torch.tensor([encode(clause)],device=device)
        status_id=(STATUS["RESOLVED"] if positive else
                   (STATUS["HYPOTHESIS"] if ctype==CONFLICT["PRAGMATIC"] else STATUS["UNKNOWN"]))
        status=torch.tensor([status_id],device=device); ct=torch.tensor([ctype if not positive else CONFLICT["NONE"]],device=device)
        model.train(); opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.float16):
            qkey=hashlib.sha256(q.encode()).hexdigest()[:24]
            saved_firmus=firmus_by_question.get(qkey)
            out=model.forward_cadence(x,p,c,firmus=(saved_firmus.to(device) if saved_firmus is not None else None),remaining_budget=max(0.0,(deadline-time.monotonic())/max(1,deadline-started)))
            loss=cadence_loss(out,ptarget,c,status,ct)
        if not torch.isfinite(loss): raise RuntimeError("nonfinite CANTUS loss")
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        previous_scale = scaler.get_scale()
        scaler.step(opt); scaler.update()
        if scaler.get_scale() < previous_scale:
            cursor -= 1  # Retry this example after an AMP overflow.
            continue
        step+=1
        # Commit the slow invariant state only after a resolved cadence. Keep one state per question.
        if positive:
            with torch.no_grad():
                closed=model.close_cadence(out["firmus"].detach().float(),out["proposal_state"].detach().float())
            firmus_by_question[qkey]=closed.cpu()
            model.consolidate_motive(int(ctype),out["counter_state"].detach().float(),out["proposal_state"].detach().float())
        with ledger.open("a",encoding="utf-8") as f:
            f.write(json.dumps({"step":step,"cadence":clause,"counterproposal":counter,
              "conflict_type":int(ct.item()),"supervised_status":next(k for k,v in STATUS.items() if v==status_id),
              "tension":float(out["tension"].detach().mean()),"controller":int(out["action_logits"].argmax(-1).item())},ensure_ascii=False)+"\n")
        if step%16==0 or step==steps:
            _atomic_save(ckpt,{"signature":sig,"theory_sha256":hashlib.sha256(b"CANTUS-11.txt-v1").hexdigest(),
              "code_sha256":sha,"data_sha256":data_sha,"model":model.state_dict(),"optimizer":opt.state_dict(),
              "scaler":scaler.state_dict(),"step":step,"cursor":cursor,"python_rng":random.getstate(),
              "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"firmus_by_question":firmus_by_question,"job":job})
            _atomic_json(output/"progress.json",{"id":"cantus_cadencia","step":step,"target_steps":steps,"signature":sig,"status":"running"})
    # A non-multiple-of-16 boundary still gets a resumable, atomic checkpoint.
    if step%16 and step>0:
        _atomic_save(ckpt,{"signature":sig,"theory_sha256":hashlib.sha256(b"CANTUS-11.txt-v1").hexdigest(),
          "code_sha256":sha,"data_sha256":data_sha,"model":model.state_dict(),"optimizer":opt.state_dict(),
          "scaler":scaler.state_dict(),"step":step,"cursor":cursor,"python_rng":random.getstate(),
          "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"firmus_by_question":firmus_by_question,"job":job})
    return {"id":"cantus_cadencia","status":"partial","pilot_complete":step==steps,
      "step":step,"target_steps":steps,"signature":sig,
      "questions_total":0,"evaluation_complete":False,"probes_complete":False,"trace_complete":False,
      "missing":["official 1,000-question evaluation with logits/traces","AUROC and ablation probe suite",
                 "T4 measured upper-runtime receipt","Phase-2 RL and Phase-3 motive consolidation curriculum"],
      "seconds_elapsed":time.monotonic()-started}
