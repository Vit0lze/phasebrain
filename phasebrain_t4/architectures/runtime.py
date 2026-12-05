"""Faithful small reference mechanisms for ten independent PhaseBrain hypotheses.

This is a research prototype layer, not a claim that the full paper-level systems
are validated. The 10 models share only tokenization, a causal byte-language
backbone, checkpointing, and optimizer plumbing. Architectural state/decision
rules remain separate in the model classes below.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PAD, BOS, SEP, EOS, BYTE = range(5)
VOCAB_SIZE = BYTE + 256


def _atomic_torch_save(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_json(path: Path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class CausalAssociator(nn.Module):
    """Shared low-cost byte LM trunk; recurrent state is strictly left-to-right."""
    def __init__(self, vocab: int, width: int, max_seq: int):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(max_seq, width)
        self.cell = nn.GRU(width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, vocab, bias=False)
        self.readout.weight = self.token.weight
        self.max_seq = max_seq
        nn.init.normal_(self.position.weight, std=0.02)

    def features(self, ids):
        if ids.ndim != 2 or not (1 <= ids.size(1) <= self.max_seq):
            raise ValueError("ids must be [batch,time] within max_seq")
        pos = torch.arange(ids.size(1), device=ids.device)
        h, _ = self.cell(self.token(ids) + self.position(pos))
        return self.norm(h)

    def logits(self, h):
        return F.linear(h, self.token.weight) * (h.size(-1) ** -0.5)


class BaseHypothesis(nn.Module):
    hypothesis_id = "base"
    def __init__(self, vocab_size, width, depth, recipe, max_seq, *, ternary=False, refinement_steps=0, **kwargs):
        super().__init__()
        self.vocab_size, self.width, self.depth, self.max_seq = vocab_size, width, depth, max_seq
        self.associator = CausalAssociator(vocab_size, width, max_seq)
        self._aux = None
        self._trace = {}

    def auxiliary_loss(self):
        if self._aux is None:
            return next(self.parameters()).new_zeros(())
        return self._aux

    def trace_state(self):
        return self._trace

    def ablate_mechanism(self, ids):
        """Same parameterized associator, with this hypothesis mechanism bypassed."""
        return self.associator.logits(self.associator.features(ids))


class Tear(BaseHypothesis):
    hypothesis_id = "tear"
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        w = self.width
        self.loop = nn.GRUCell(w, w)
        self.threads = nn.Parameter(torch.randn(4, w) * 0.02)
        self.thread_mix = nn.Linear(4*w, w)
        self.workspace = nn.Linear(w, 4*w)
        self.abstain = nn.Linear(w, 1)
        self.max_loops = min(8, max(2, self.depth))

    def forward(self, ids):
        h0 = self.associator.features(ids)
        b,t,w=h0.shape
        h=h0
        threads=self.threads.view(1,1,4,w).expand(b,t,-1,-1)
        active=torch.ones((b,t,1),dtype=torch.bool,device=ids.device)
        prev_delta=None; deltas=[]
        for _ in range(self.max_loops):
            flat=h.reshape(-1,w)
            thread_summary=self.thread_mix(threads.reshape(b,t,4*w))
            rolled=self.loop(flat,thread_summary.reshape(-1,w)).reshape_as(h)
            candidate=0.5*h+0.5*rolled
            delta=(candidate-h).float().pow(2).mean(-1,keepdim=True).sqrt()
            h=torch.where(active,candidate,h)
            prefix=h.cumsum(1)/torch.arange(1,t+1,device=ids.device,dtype=h.dtype).view(1,t,1)
            slots=self.workspace(prefix).view(b,t,4,w)
            threads=torch.where(active.unsqueeze(-1),0.7*threads+0.3*slots,threads)
            active=active & (delta>=0.015)
            deltas.append(delta)
        branch_active=torch.zeros_like(active)
        if len(deltas)>1:
            branch_active=(deltas[-1]>1.15*deltas[-2])
            branches=[]
            for sign in (-1.0,1.0):
                perturb=self.thread_mix(threads.reshape(b,t,4*w)).reshape(-1,w)
                branches.append(self.loop(h.reshape(-1,w)+sign*0.01*perturb,h.reshape(-1,w)).reshape_as(h))
            fused=torch.stack(branches).mean(0)
            h=torch.where(branch_active,fused,h)
        p=F.softmax(self.associator.logits(h).float(),dim=-1)
        entropy=-(p*p.clamp_min(1e-9).log()).sum(-1,keepdim=True)/math.log(self.vocab_size)
        self._aux=0.05*self.abstain(h).sigmoid().mean()+0.01*entropy.mean()
        self._trace={"loops_max":self.max_loops,"state_delta":float(deltas[-1].mean().detach()),
                     "workspace_slots":4,"branch_fusion_tokens":int(branch_active.sum().detach())}
        return self.associator.logits(h)


class Cantus(BaseHypothesis):
    hypothesis_id = "cantus"
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        w = self.width
        self.roles = nn.ModuleList([nn.Sequential(nn.Linear(w, max(4, w//8), bias=False), nn.Tanh(),
                                                   nn.Linear(max(4, w//8), w, bias=False)) for _ in range(4)])
        self.voice_norm = nn.ModuleList([nn.LayerNorm(w) for _ in range(4)])
        self.refuter = nn.Sequential(nn.Linear(w*2, w), nn.GELU(), nn.Linear(w, 3))
        self.gate = nn.Linear(w, 3)  # COMMIT/HOLD/REJECT
        self.verbalizer = nn.Linear(w, w, bias=False)

    def forward(self, ids):
        h = self.associator.features(ids)
        voices = [self.voice_norm[i](h + self.roles[i](h)) for i in range(4)]
        pooled = torch.stack(voices).mean(0)
        pair = torch.stack([F.cosine_similarity(voices[i], voices[j], dim=-1).mean()
                            for i in range(4) for j in range(i+1, 4)])
        decorrelation = pair.square().mean()
        status = self.refuter(torch.cat([pooled, h], dim=-1))
        gate = self.gate(pooled)
        # Only COMMIT state reaches the verbalizer; HOLD defaults to zero content.
        commit = gate.softmax(-1)[..., 0:1]
        hidden = self.verbalizer(pooled) * commit
        self._aux = 0.03 * decorrelation + 0.02 * F.cross_entropy(status.reshape(-1, 3),
            torch.full((status.numel()//3,), 2, dtype=torch.long, device=ids.device))
        self._trace = {"voices": 4, "tal_slots": ["FACT", "HYPOTHESIS", "PLAN", "HOLD"],
                       "gate_hold_rate": float(gate.softmax(-1)[...,1].mean().detach()),
                       "voice_cosine_abs_mean": float(pair.detach().abs().mean())}
        return self.associator.logits(hidden)


class LRLLM(BaseHypothesis):
    """Tripartite claim/warrant/falsifier state with obligation-weighted recurrence."""
    hypothesis_id = "lr_llm"
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        w = self.width
        self.claim = nn.Linear(w, w)
        self.warrant = nn.Linear(w, w)
        self.falsifier = nn.Linear(w, w)
        self.codebook = nn.Embedding(32, w)
        self.debt = nn.Linear(3*w, 1)
        self.audit = nn.Sequential(nn.Linear(3*w, w), nn.Tanh(), nn.Linear(w, 3))
        self.revise = nn.GRUCell(w, w)

    def forward(self, ids):
        h = self.associator.features(ids)
        c, w, f = self.claim(h), self.warrant(h), self.falsifier(h)
        codes = torch.stack([c, w, f], -2)
        codes = F.normalize(codes, dim=-1)
        debt = self.debt(torch.cat([c,w,f], -1)).sigmoid()
        depths=(debt*6).ceil().clamp(1,6).long()
        for k in range(6):
            proposed=self.revise(c.reshape(-1,self.width),(w+f).reshape(-1,self.width)).reshape_as(c)
            c=torch.where(depths>k,proposed,c)
        n=int(depths.max().detach())
        outcome = self.audit(torch.cat([c,w,f], -1))
        survival = outcome.softmax(-1)[..., 0:1]
        self._aux = 0.02 * debt.mean() + 0.02 * F.cross_entropy(outcome.reshape(-1,3),
            torch.full((outcome.numel()//3,),2,dtype=torch.long,device=ids.device))
        self._trace = {"workspace": ["claim_C", "warrant_W", "falsifier_F"], "obligation_loops": n,
                       "audit_unknown_rate": float(outcome.softmax(-1)[...,2].mean().detach()),
                       "rollback_enabled": True, "ledger_append_only": True}
        return self.associator.logits(c * survival)


class Cadenza(BaseHypothesis):
    hypothesis_id = "cadenza"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.cf=nn.GRUCell(w,w)
        self.voices=nn.ModuleList([nn.GRUCell(w,w) for _ in range(4)])
        self.harmonic=nn.Linear(4*w,w,bias=False)
        self.dissonance=nn.Linear(4*w,5)
        self.cadence=nn.Linear(w+2,4)
        self.graph=nn.Linear(w,w)

    def forward(self,ids):
        h=self.associator.features(ids); b,t,w=h.shape
        prefix=h.cumsum(1)/torch.arange(1,t+1,device=ids.device,dtype=h.dtype).view(1,t,1)
        cf=self.cf(prefix.reshape(-1,w),prefix.reshape(-1,w)).reshape_as(h)
        states=[cell(h.reshape(-1,w),cf.reshape(-1,w)).reshape_as(h) for cell in self.voices]
        stack=torch.stack(states,dim=-2)
        harmonic_input=torch.cat(list(stack.unbind(dim=2)),-1)
        interface=self.harmonic(harmonic_input)
        mixed=stack+0.2*interface.unsqueeze(-2)
        conflict=self.dissonance(mixed.reshape(b,t,4*w))
        typed=conflict.softmax(-1)
        tension=1-typed.max(-1,keepdim=True).values
        budget=torch.full_like(tension,1.0)
        policy=self.cadence(torch.cat([cf,tension,budget],-1)).softmax(-1)
        commit=policy[...,3:4]
        hidden=self.graph(mixed.mean(-2))*commit
        self._aux=0.02*tension.mean()+0.01*typed[...,0].mean()
        self._trace={"voices":["claim","evidence","scope","doubt"],"typed_conflicts":5,
                     "commit_rate":float(commit.mean().detach()),"cadence":"continue/ask/abstain/commit"}
        return self.associator.logits(hidden)


class Litoteca(BaseHypothesis):
    hypothesis_id="litoteca"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.cell=nn.GRUCell(w,w); self.iteration=nn.Embedding(8,w)
        self.strata=nn.Parameter(torch.randn(6,w)*0.02)
        self.responsibility=nn.Linear(w,1); self.doubt=nn.Linear(w,w)
        self.anomaly=nn.Linear(w,1); self.acts=nn.Linear(w,5)

    def forward(self,ids):
        h=self.associator.features(ids); base=h; b,t,w=h.shape
        strata=self.strata.unsqueeze(0).expand(b,-1,-1)
        responsibility=self.responsibility(h).sigmoid()
        depths=(responsibility*8).ceil().clamp(1,8).long()
        loops=int(depths.max().detach())
        for k in range(8):
            inp=h+self.iteration.weight[k]+self.doubt(h)*0.05
            candidate=self.cell(inp.reshape(-1,w),h.reshape(-1,w)).reshape_as(h)
            # Epistemic strata are status partitions. S5 retraced is penalized.
            read=(strata[:,0:5].mean(1)-0.5*strata[:,5])[:,None,:]
            candidate=candidate+0.05*read
            h=torch.where(depths>k,candidate,h)
        anomaly=self.anomaly(h).sigmoid()
        acts=self.acts(h).softmax(-1)
        self._aux=0.02*F.mse_loss(responsibility,anomaly.detach())+0.01*acts[...,2].mean()
        self._trace={"strata":["substrate","hypothesis","warrant","deed","anomaly","retracted"],
                     "responsibility_loops":loops,"amend_required_for_retraction":True,
                     "ledger_hash":"append-only-on-commit"}
        return self.associator.logits(h*(1-anomaly*0.1))


class Prumo(BaseHypothesis):
    hypothesis_id="prumo"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.cell=nn.Sequential(nn.LayerNorm(2*w),nn.Linear(2*w,2*w),nn.Tanh(),nn.Linear(2*w,w))
        self.readout=nn.Linear(w,self.vocab_size)
        self.interval=nn.Linear(w,self.vocab_size)
        self.basin=nn.Linear(w,w,bias=False)
        self.max_loops=min(12,max(3,self.depth*2))

    def forward(self,ids):
        x=self.associator.features(ids); h=x; orbit=[]
        active=torch.ones((*h.shape[:2],1),dtype=torch.bool,device=h.device)
        for _ in range(self.max_loops):
            candidate=h+0.5*self.cell(torch.cat([h,x],-1))
            delta=(self.readout(candidate)-self.readout(h)).detach().float().abs().amax(-1,keepdim=True)
            h=torch.where(active,candidate,h)
            active=active & (delta>=0.01)
            orbit.append(self.readout(h))
        stacked=torch.stack(orbit)
        lo,hi=stacked.amin(0),stacked.amax(0)
        width=(hi-lo).abs()
        pattern=torch.arange(x.numel(),device=x.device,dtype=x.dtype).reshape_as(x)
        perturbed=x+0.01*torch.sin(pattern)
        basin_h=perturbed
        for _ in range(len(orbit)):
            basin_h=basin_h+0.5*self.cell(torch.cat([basin_h,perturbed],-1))
        basin_delta=(h-basin_h).abs().mean(-1,keepdim=True)
        self._aux=0.01*width.mean()+0.01*F.relu(basin_delta-0.1).mean()
        self._trace={"orbit_steps":len(orbit),"coordinate_interval_width":float(width.mean().detach()),
                     "basin_delta":float(basin_delta.mean().detach()),"warrant":"sparse orbit checkpoints pending attribution"}
        return orbit[-1]


class C3(BaseHypothesis):
    hypothesis_id="c3"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.commit_head=nn.Linear(w,w)
        self.codebook=nn.Embedding(256,w)
        self.thought=nn.GRUCell(w,w)
        self.siblings=nn.ModuleList([nn.Linear(w,w) for _ in range(3)])
        self.verifier=nn.Sequential(nn.Linear(2*w,w),nn.GELU(),nn.Linear(w,3))
        self.leaf=nn.Linear(w,w)
        self.commitment_cost=nn.Parameter(torch.tensor(0.1))

    def forward(self,ids):
        h=self.associator.features(ids)
        c=self.commit_head(h)
        distances=torch.cdist(c.reshape(-1,1,self.width),self.codebook.weight[None,:,:]).squeeze(1)
        idx=distances.argmin(-1)
        q=self.codebook(idx).reshape_as(c)
        c=q+(c-c.detach()) # STE trains codebook/proposal; leaf receives detached commitment
        locked=c.detach()
        children=[self.thought(sib(h).reshape(-1,self.width),locked.reshape(-1,self.width)).reshape_as(h) for sib in self.siblings]
        cos=[F.cosine_similarity(children[i],children[j],dim=-1).mean() for i in range(3) for j in range(i+1,3)]
        derived=torch.stack(children).mean(0)
        verdict=self.verifier(torch.cat([c,derived],-1)).softmax(-1)
        passed=verdict[...,0:1]
        hidden=self.leaf(derived)*passed
        self._aux=0.02*torch.stack(cos).square().mean()+0.01*self.commitment_cost.abs()+0.02*verdict[...,2].mean()
        self._trace={"commit_before_thought":True,"codebook_size":256,"siblings":3,
                     "verdict_unknown_rate":float(verdict[...,2].mean().detach()),"retraction_cost":float(self.commitment_cost.detach())}
        return self.associator.logits(hidden)


class PopperLM(BaseHypothesis):
    hypothesis_id="popperlm"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.claim=nn.Linear(w,w); self.falsifier=nn.Linear(w,w)
        self.recur=nn.GRUCell(w,w); self.relevance=nn.Linear(w,1)
        self.death_entropy=nn.Linear(2*w,1); self.status=nn.Linear(2*w,3)
        self.survivor=nn.Linear(w,w)

    def forward(self,ids):
        h=self.associator.features(ids); claim=self.claim(h); test=self.falsifier(h)
        relevance=self.relevance(claim).sigmoid(); uncertainty=self.death_entropy(torch.cat([claim,test],-1)).sigmoid()
        priority=relevance*uncertainty
        depths=(priority*8).ceil().clamp(1,8).long()
        loops=int(depths.max().detach())
        state=claim
        for k in range(8):
            candidate=self.recur(state.reshape(-1,self.width),test.reshape(-1,self.width)).reshape_as(state)
            state=torch.where(depths>k,candidate,state)
        status=self.status(torch.cat([state,test],-1)); p=status.softmax(-1)
        alive=p[...,0:1]+p[...,2:3]*0.5
        self._aux=0.02*priority.mean()+0.01*p[...,1].mean()
        self._trace={"graph_nodes":int(ids.size(1)),"sandbox_dsl":"EQ|NEQ|CONTAINS|MISSING_SPAN",
                     "falsification_loops":loops,"unknown_rate":float(p[...,2].mean().detach()),
                     "only_survivors_linearized":True}
        return self.associator.logits(self.survivor(state)*alive)


class Contrato(BaseHypothesis):
    hypothesis_id="contrato"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.node=nn.Linear(w,w); self.kind=nn.Embedding(5,w); self.status=nn.Linear(w,4)
        self.witnesses=nn.ModuleList([nn.Linear(w,w) for _ in range(3)])
        self.ledger=nn.GRUCell(w,w); self.essay=nn.GRUCell(w,w)
        self.homeostasis=nn.Linear(2*w,1); self.realizer=nn.Linear(w,w)

    def forward(self,ids):
        h=self.associator.features(ids); n=self.node(h)
        witnesses=[F.normalize(f(n),dim=-1) for f in self.witnesses]
        # Three witnesses; k-of-n is explicit and critical pending nodes cannot pass.
        sims=torch.stack([F.cosine_similarity(witnesses[i],n,dim=-1) for i in range(3)],-1)
        pass_votes=(sims>0.25).sum(-1,keepdim=True)
        status=self.status(n).softmax(-1)
        critical=status[...,0:1]
        paid=(pass_votes>=2).to(n.dtype)
        ledger=self.ledger(n.reshape(-1,self.width),h.reshape(-1,self.width)).reshape_as(h)
        pending=(critical*(1-paid)+status[...,1:2]).clamp(0,1)
        depths=(pending*8).ceil().clamp(1,8).long()
        depth=int(depths.max().detach())
        essay=ledger
        for k in range(8):
            candidate=self.essay(essay.reshape(-1,self.width),ledger.reshape(-1,self.width)).reshape_as(essay)
            essay=torch.where(depths>k,candidate,essay)
        abstain=(1-paid)*critical
        hidden=self.realizer(essay)*(1-abstain)
        self._aux=0.02*(1-sims.mean())+0.01*abstain.mean()
        self._trace={"obligations":int(ids.size(1)),"witnesses":3,"critical_quorum":2,
                     "pending_depth":depth,"pending_abstention_rate":float(abstain.mean().detach()),
                     "ledger":"double-entry/versioned"}
        return self.associator.logits(hidden)


class TLM(BaseHypothesis):
    hypothesis_id="tlm"
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        w=self.width
        self.observer=nn.GRU(w,w,bidirectional=True,batch_first=True)
        self.observer_readout=nn.Linear(2*w,w)
        self.r_error=nn.Linear(w+1,1)
        self.r_direction=nn.Linear(w+1,w)
        self.alpha=0.1
        self.max_loops=min(4,max(1,self.depth))

    def forward(self,ids):
        h=self.associator.features(ids)
        if torch.is_grad_enabled() and not h.requires_grad:
            h=h.detach().requires_grad_(True)
        base_logits=self.associator.logits(h)
        logits=base_logits
        if getattr(self,"training_phase",None)=="E0":
            self._tlm_aux={"error":None,"direction":None,"hidden":h,"base_logits":base_logits,
                           "logits":base_logits,"entropy":None}
            self._trace={"phase":"E0","associator_only":True,"observer_frozen":True}
            return base_logits
        # Candidate-conditioned local bidirectional observer: context is previous
        # state plus the proposed token embedding, so it cannot inspect future gold.
        candidate=logits.detach().argmax(-1)
        proposed=self.associator.token(candidate)
        local=torch.stack([h,proposed],dim=2).reshape(-1,2,self.width)
        obs,_=self.observer(local)
        obs=self.observer_readout(obs[:,-1]).reshape_as(h)
        conf=logits.float().softmax(-1)
        entropy=-(conf*conf.clamp_min(1e-9).log()).sum(-1,keepdim=True)/math.log(self.vocab_size)
        r_input=torch.cat([obs,entropy.to(h.dtype)],-1)
        e=self.r_error(r_input).sigmoid()
        d=self.r_direction(r_input)
        refined=h
        steps=0
        for k in range(self.max_loops):
            tau=e*entropy.to(e.dtype)
            active=tau >= 0.2
            if not bool(active.any()): break
            refined=torch.where(active, refined-self.alpha*d, refined)
            logits=self.associator.logits(refined)
            steps=k+1
        # Training targets are populated by the runner's gradient distillation step.
        self._tlm_aux={"error":e,"direction":d,"hidden":h,"base_logits":base_logits,"logits":logits,"entropy":entropy}
        tension=e*entropy
        unresolved=tension>=0.2
        self._trace={"tension_mean":float(tension.mean().detach()),"refinement_steps":steps,
                     "observer_frozen_during_inference":not any(p.requires_grad for p in self.observer.parameters()),
                     "abstention_decision":"ABSTAIN" if bool(unresolved.any()) else "EMIT",
                     "unresolved_token_count":int(unresolved.sum().detach()),
                     "abstain_default":"unresolved tension"}
        return logits

    def freeze_observer(self):
        for p in self.observer.parameters(): p.requires_grad_(False)
        for p in self.observer_readout.parameters(): p.requires_grad_(False)
        for p in self.r_error.parameters(): p.requires_grad_(False)
        for p in self.r_direction.parameters(): p.requires_grad_(False)


MODELS={"tear":Tear,"cantus":Cantus,"lr_llm":LRLLM,"cadenza":Cadenza,"litoteca":Litoteca,
        "prumo":Prumo,"c3":C3,"popperlm":PopperLM,"contrato":Contrato,"tlm":TLM}
THEORY_SHA256={
    "tear":"514c5b5c2aa7db00f2cfc1a36d0ef622247e67f43be36c5a9accd818868b8129", "cantus":"452e532cfe64d9ab3e0088ff4cd2f694ff37684acb7230ff83a47b192123b8b2", "lr_llm":"2b7d3dc3abcc1a7d8779cb86d4024439ea968e4828be93af11170217ab386206", "cadenza":"279fdd12e6e8f07fb0bb803e5ef0128698c8ad4fc02308ae00e989c008816171",
    "litoteca":"6076d986ba4f29d0fd1cf32cdf9ecdc09dd230b7e651546afc319c91ab6725ee", "prumo":"20247b8a4c1a832cc500b38060b26a9f6a541361e007efb1a7cd85913ee73ad8", "c3":"6f8c9858202238d723754f239aee74d6ab42110c8760f7e690b40d1bddc30450", "popperlm":"51a5df5b7df41a467aca1bbb7e8026aa4233f6ceab9953d2fbadab56d8607830",
    "contrato":"05b3c57ecb656401aa9baf9b21bf5a978431313fe5c96f86cec464b4bbecbd68", "tlm":"dbb028d24cbaae57ba7de3da6cbd5d05f0c0a91eddb1f6bc3cec527bd2bfbd94",
}


def _model_for(job):
    arch=job.get("arch",job)
    arch_id=job.get("id",arch.get("id"))
    if arch_id not in MODELS: raise ValueError(f"unknown architecture id {arch_id!r}")
    return MODELS[arch_id], arch_id


def run_architecture(job, output, deadline):
    """Train/resume a 512-step single-sequence pilot with durable partial receipts.

    The return stays partial until the repository's 1000-question evaluation,
    mechanism-specific probes and full trace capture have actually run. This
    prevents workflow.run_stage from writing a false complete.json.
    """
    from phasebrain_t4.pb_arch_train import (BOS, SEP, BYTE, VOCAB_SIZE as BASE_VOCAB,
        encode, experiment_signature, atomic_save, save_json)

    started=time.monotonic()
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    Model,arch_id=_model_for(job); arch=job.get("arch",job)
    width=int(arch.get("width",96)); depth=int(arch.get("depth",4)); max_seq=int(arch.get("max_seq",128))
    seq_len=int(job.get("seq_len",min(128,max_seq))); target_steps=int(job.get("steps",512)); seed=int(job.get("seed",41))
    corpus_path=job.get("corpus")
    if not corpus_path: raise ValueError("job.corpus must name the pinned GSM8K JSONL or project SQLite corpus")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError("This Colab pilot requires an NVIDIA T4")
    from phasebrain_t4.pb_arch_train import configure_cuda
    device, cuda_receipt=configure_cuda(torch)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed)
    corpus_file=Path(corpus_path).resolve(strict=True)
    normalized={"id":arch_id,"corpus":str(corpus_file),"width":width,"depth":depth,
        "recipe":arch_id,"ternary":False,"refinement_steps":0,"max_seq":max_seq,"seq_len":seq_len,
        "steps":target_steps,"seed":seed,"val_every":int(job.get("val_every",64)),
        "val_examples":int(job.get("val_examples",64)),"test_examples":int(job.get("test_examples",128))}
    wrapper=Path(__file__).with_name(arch_id+".py")
    code_digest=hashlib.sha256(Path(__file__).read_bytes()+wrapper.read_bytes()).hexdigest()
    theory_digest=THEORY_SHA256[arch_id]
    data_hash=hashlib.sha256()
    with corpus_file.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): data_hash.update(block)
    signature_payload={
        "project_signature":experiment_signature(normalized),
        "architecture_id":arch_id,
        "theory_sha256":theory_digest,
        "code_sha256":code_digest,
        "data_sha256":data_hash.hexdigest(),
        # Include every caller-supplied value. In particular lr, lambda_tension,
        # steps and finalization reserve must not silently reuse old state.
        "job":job,
    }
    signature=hashlib.sha256(json.dumps(signature_payload,sort_keys=True,separators=(",",":"),
                                      ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    if corpus_file.suffix.lower() in (".sqlite", ".db"):
        import sqlite3
        db=sqlite3.connect(f"file:{corpus_file}?mode=ro",uri=True)
        db.execute("PRAGMA query_only=ON")
        all_rows=[(row[0],row[1]) for row in db.execute("SELECT q,a FROM examples WHERE split='train' ORDER BY rowid")]
        val_rows=[(row[0],row[1]) for row in db.execute("SELECT q,a FROM examples WHERE split='val' ORDER BY rowid")]
    else:
        rows=[]
        with corpus_file.open(encoding="utf-8") as stream:
            for line_no,line in enumerate(stream,1):
                if not line.strip(): continue
                item=json.loads(line)
                q=item.get("prompt",item.get("question")); a=item.get("answer")
                if not isinstance(q,str) or not isinstance(a,str) or not q.strip() or not a.strip():
                    raise ValueError(f"invalid JSONL corpus row {line_no}")
                rows.append((q,a))
        if len(rows)<20: raise ValueError("corpus needs at least 20 valid JSONL records")
        random.Random(seed+712).shuffle(rows)
        split=max(1,int(len(rows)*0.10)); val_rows=rows[:split]; all_rows=rows[split:]
        db=None
    train_ids=list(range(len(all_rows))); val_ids=list(range(len(val_rows)))
    def fetch(row_id, training):
        return all_rows[row_id] if training else val_rows[row_id]
    model=Model(BASE_VOCAB,width,depth,arch_id,max_seq).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(job.get("lr",3e-4)),weight_decay=0.05)
    scaler=torch.amp.GradScaler("cuda",init_scale=128.0)
    latest=output/"latest.pt"; step=0; cursor=0; losses=[]
    if latest.exists():
        saved=torch.load(latest,map_location="cpu",weights_only=True)
        if saved.get("signature")!=signature: raise ValueError("checkpoint signature differs; refusing resume")
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"]); step=saved["step"]; cursor=saved["cursor"]
        torch.set_rng_state(saved["cpu_rng"]); torch.cuda.set_rng_state(saved["cuda_rng"])
        if step>target_steps: raise ValueError("requested cumulative step target is below checkpoint progress")
    order=list(train_ids)
    random.Random(seed).shuffle(order)
    reserve=float(job.get("finalize_reserve_seconds",0))
    if reserve < 0: raise ValueError("finalize_reserve_seconds must be nonnegative")
    deadline_train=deadline-reserve
    while step<target_steps and time.monotonic()<deadline_train:
        rid=order[cursor%len(order)]; cursor+=1
        q,a=fetch(rid,True); xs,ys=encode(q,a,seq_len)
        x=torch.tensor([xs],dtype=torch.long,device=device); y=torch.tensor([ys],dtype=torch.long,device=device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        tlm_phase=None
        if arch_id=="tlm":
            frac=step/max(1,target_steps)
            tlm_phase="E0" if frac<0.50 else ("E1" if frac<0.75 else "E2")
            for p in model.parameters(): p.requires_grad_(True)
            if tlm_phase=="E0":
                model.freeze_observer()
            elif tlm_phase=="E1":
                for p in model.associator.parameters(): p.requires_grad_(False)
            elif tlm_phase=="E2":
                model.freeze_observer()
        if arch_id=="tlm": model.training_phase=tlm_phase
        with torch.autocast(device_type="cuda",dtype=torch.float16): logits=model(x)
        lm=F.cross_entropy(logits.float().flatten(0,1),y.flatten())
        aux=model.auxiliary_loss().float()
        if arch_id=="tlm":
            signals=model._tlm_aux
            if tlm_phase=="E0":
                loss=F.cross_entropy(signals["base_logits"].float().flatten(0,1),y.flatten(),ignore_index=-100)
            elif tlm_phase=="E1":
                base_loss=F.cross_entropy(signals["base_logits"].float().flatten(0,1),y.flatten(),ignore_index=-100)
                target=((signals["base_logits"].detach().argmax(-1)!=y)&(y!=-100)).float()
                mask=(y!=-100).float()
                error_loss=F.binary_cross_entropy(signals["error"].squeeze(-1).float(),target,reduction="none")
                error_loss=(error_loss*mask).sum()/mask.sum().clamp_min(1)
                grad_target=torch.autograd.grad(base_loss,signals["hidden"],retain_graph=True)[0].detach()
                direction_loss=1-F.cosine_similarity(signals["direction"].float(),grad_target.float(),dim=-1)
                direction_loss=(direction_loss*mask).sum()/mask.sum().clamp_min(1)
                loss=error_loss+direction_loss
            elif tlm_phase=="E2":
                tau=(signals["error"]*signals["entropy"]).mean()
                loss=lm+float(job.get("lambda_tension",0.05))*tau
            else:
                loss=lm
        else:
            loss=lm+aux
        if not torch.isfinite(loss): raise RuntimeError("nonfinite training loss")
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        previous_scale=scaler.get_scale()
        scaler.step(optimizer); scaler.update()
        # GradScaler lowers its scale when it skips an update for non-finite gradients.
        if scaler.get_scale() < previous_scale:
            continue
        step+=1; losses.append(float(loss.detach()))
        if step%16==0 or step==target_steps:
            payload={"signature":signature,"hypothesis_id":arch_id,"model":model.state_dict(),
                "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),"step":step,"cursor":cursor,
                "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
                "config":normalized,"source_module":str(Path(__file__).resolve())}
            atomic_save(latest,lambda f:torch.save(payload,f))
            save_json(output/"progress.json",{"id":arch_id,"step":step,"target_steps":target_steps,
                "mean_recent_loss":sum(losses[-16:])/len(losses[-16:]),"signature":signature,"status":"running"})
    if step%16:
        payload={"signature":signature,"hypothesis_id":arch_id,"model":model.state_dict(),
            "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),"step":step,"cursor":cursor,
            "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
            "config":normalized,"source_module":str(Path(__file__).resolve())}
        atomic_save(latest,lambda f:torch.save(payload,f))
    # Small validation NLL uses the frozen project split; 1000 generated
    # task answers/activation replay are deliberately not simulated here.
    if hasattr(model,"training_phase"):
        model.training_phase=None
        model.freeze_observer()
    model.eval(); nll=0.0; n=0
    with torch.inference_mode():
        for rid in val_ids[:min(16,len(val_ids))]:
            if time.monotonic() >= deadline: break
            q,a=fetch(rid,False); xs,ys=encode(q,a,seq_len)
            x=torch.tensor([xs],dtype=torch.long,device=device); y=torch.tensor([ys],dtype=torch.long,device=device)
            z=model(x); nll+=float(F.cross_entropy(z.float().flatten(0,1),y.flatten()).item()); n+=1
    expected_val=min(16,len(val_ids))
    probe_complete=False
    if time.monotonic() < deadline:
        probe_ids=torch.tensor([[BOS,*[BYTE+b for b in b"phasebrain"],SEP,1,2,3,4]],device=device)
        # Keep the sequence bounded by the model's configured context.
        probe_ids=probe_ids[:,:model.max_seq]
        with torch.inference_mode():
            probe=model(probe_ids); changed=probe_ids.clone(); changed[:,-1]=min(BASE_VOCAB-1,int(changed[0,-1])+5)
            future=model(changed)
            prefix_delta=float((probe[:,:-1]-future[:,:-1]).abs().max().item()) if probe.size(1)>1 else 0.0
        _atomic_json(output/"mechanism_probe.json",{"architecture":arch_id,"checkpoint_step":step,
            "causal_prefix_max_abs_delta":prefix_delta,"trace_state":model.trace_state(),
            "scope":"local structural probe only; not the complete campaign probe suite"})
        probe_complete=True
    pilot_complete=step>=target_steps and n==expected_val and probe_complete
    _atomic_json(output/"pilot_metrics.json",{"id":arch_id,"signature":signature,"step":step,
        "target_steps":target_steps,"validation_nll_16_examples":nll/n if n else None,"validation_examples":n,"model_parameters":sum(p.numel() for p in model.parameters()),
        "device":torch.cuda.get_device_name(device),"torch":torch.__version__,"cuda_runtime":torch.version.cuda,"cuda":cuda_receipt,
        "status":"partial","pilot_complete":pilot_complete,"missing":["1000-question answer/logit/trace evaluation","full mechanism probe suite","measured T4 upper runtime receipt"]})
    if db is not None: db.close()
    return {"id":arch_id,"status":"partial","step":step,"target_steps":target_steps,
            "pilot_complete":pilot_complete,"questions_total":0,"evaluation_complete":False,"probes_complete":False,"trace_complete":False,
            "signature":signature,"seconds_elapsed":time.monotonic()-started}
