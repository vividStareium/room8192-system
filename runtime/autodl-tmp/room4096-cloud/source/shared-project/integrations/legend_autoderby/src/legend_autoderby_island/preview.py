"""Pure frozen-source training previews with explicit, already resolved card effects.

No DB, recognition, RNG, state mutation, strategy selection or input authority.
Failure rates reproduce an upstream rough fit; they are not verified TW rates.
See data/island/preview-source.json and docs/island-preview-port-20261031.md.
Derived from Akkarriin/UmaAi MIT code; notice: licenses/mujinto-baseline-MIT.txt.
"""
from __future__ import annotations

import math
from pathlib import Path
import json

SOURCE_COMMIT = "4cbd36d9ab1efc493156207b3e96fdd3dc4cdbbb"
SCHEMA_VERSION = 1

# Frozen GameConstants.cpp, TrainingBasicValue[training][level][six gains,vital].
TRAINING_BASIC = (
    ((12,0,1,0,0,6,-20),(13,0,1,0,0,6,-21),(14,0,1,0,0,6,-22),(15,0,2,0,0,6,-24),(16,0,3,0,0,6,-15)),
    ((0,9,0,5,0,6,-20),(0,10,0,5,0,6,-21),(0,11,0,5,0,6,-22),(0,12,0,6,0,6,-24),(0,14,0,5,0,6,-15)),
    ((0,3,11,0,0,6,-20),(0,3,12,0,0,6,-21),(0,3,13,0,0,6,-22),(0,4,14,0,0,6,-24),(0,5,15,0,0,6,-15)),
    ((2,0,2,10,0,6,-20),(2,0,2,11,0,6,-21),(2,0,2,12,0,6,-22),(3,0,2,13,0,6,-24),(5,0,4,14,0,6,-15)),
    ((5,0,0,0,8,6,5),(5,0,0,0,9,6,5),(5,0,0,0,10,6,5),(6,0,0,0,11,6,5),(6,0,0,0,12,6,5)),
)
CAMP_BASIC = (
    ((14,0,1,0,0,8,-15),(0,14,0,5,0,16,-15),(0,5,14,0,0,16,-15),(5,0,4,14,0,16,-15),(7,0,0,0,12,16,5)),
    ((14,1,1,1,1,8,-15),(2,14,2,5,2,16,-15),(2,5,14,2,2,16,-15),(5,2,4,14,2,16,-15),(7,2,2,2,12,16,5)),
)
FAIL_BASIC = ((520,524,528,532,536),(507,511,515,519,523),(516,520,524,528,532),(532,536,540,544,548),(320,321,322,323,324))
RAISES_STATUS = ((1,0,1,0,0),(0,1,0,1,0),(0,1,1,0,0),(1,0,1,1,0),(1,0,0,0,1))
STATE_KEYS = ("turn","state_revision","fiveStatus","fiveStatusLimit","fiveStatusBonus","trainLevelCount",
              "vital","maxVital","motivation","failureRateBias","mj_facilityLevel","mj_facilityJukuren",
              "mj_bonusTrainingEffect","mj_bonusPioneerPt","members")
EFFECT_KEYS = ("youQing","ganJing","xunLian","bonus","vitalBonus","failRateDrop","vitalCostDrop")


class PreviewInputError(ValueError):
    """An unsupported or incomplete explicit-preview request."""


def _exact(value, keys, name):
    if type(value) is not dict or set(value) != set(keys):
        raise PreviewInputError(f"{name}: exact keys required")


def _integer(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise PreviewInputError(f"{name}: integer in [{lo},{hi}] required")


def _number(value, lo, hi, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise PreviewInputError(f"{name}: finite number in [{lo},{hi}] required")


def _array(value, n, check, name):
    if type(value) is not list or len(value) != n:
        raise PreviewInputError(f"{name}: list length {n} required")
    for i, item in enumerate(value):
        check(item, f"{name}[{i}]")


def _bool(value, name):
    if type(value) is not bool:
        raise PreviewInputError(f"{name}: boolean required")


def _validate(request):
    _exact(request, ("schema_version","scenario_id","source_kind","state"), "request")
    if type(request["schema_version"]) is not int or request["schema_version"] != SCHEMA_VERSION:
        raise PreviewInputError("schema_version: unsupported")
    if request["scenario_id"] != "design_your_island":
        raise PreviewInputError("scenario_id: unsupported")
    if request["source_kind"] not in ("synthetic", "diagnostic_unverified"):
        raise PreviewInputError("source_kind: explicit synthetic or diagnostic_unverified required")
    s=request["state"]
    _exact(s, STATE_KEYS, "state")
    for key,lo,hi in (("turn",0,77),("state_revision",0,2**31-1),("vital",0,120),("maxVital",1,120),
                      ("motivation",1,5),("failureRateBias",-100,100),("mj_bonusTrainingEffect",0,500),("mj_bonusPioneerPt",0,500)):
        _integer(s[key],lo,hi,key)
    if s["vital"] > s["maxVital"]:
        raise PreviewInputError("vital exceeds maxVital")
    for key,n,lo,hi in (("fiveStatus",5,1,2800),("fiveStatusLimit",5,1,2800),("fiveStatusBonus",5,0,100),
                       ("trainLevelCount",5,0,16),("mj_facilityLevel",6,0,5)):
        _array(s[key],n,lambda x,name: _integer(x,lo,hi,name),key)
    if any(x>cap for x,cap in zip(s["fiveStatus"],s["fiveStatusLimit"])):
        raise PreviewInputError("fiveStatus exceeds explicit limit")
    _array(s["mj_facilityJukuren"],6,_bool,"mj_facilityJukuren")
    for i,(level,branch) in enumerate(zip(s["mj_facilityLevel"],s["mj_facilityJukuren"])):
        if (i==5 and level>3) or (branch and (i==5 or level<3)):
            raise PreviewInputError("invalid facility level/branch combination")
    members=s["members"]
    if type(members) is not list or len(members)!=5:
        raise PreviewInputError("members: five training lists required")
    seen=set()
    for tra,group in enumerate(members):
        if type(group) is not list or len(group)>5:
            raise PreviewInputError("members: at most five per training")
        for m in group:
            if type(m) is not dict:
                raise PreviewInputError("member object required")
            kind=m.get("kind")
            if kind in ("support_card","scenario_card"):
                _exact(m,("person_id","kind","card_type","friendship","effect"),"card member")
                _integer(m["person_id"],0,5,"person_id")
                _integer(m["card_type"],0,4 if kind=="support_card" else 6,"card_type")
                if kind=="scenario_card" and m["card_type"] not in (5,6):
                    raise PreviewInputError("scenario_card type must be5/6")
                _integer(m["friendship"],0,100,"friendship")
                e=m["effect"]
                _exact(e,EFFECT_KEYS,"resolved effect")
                for key in ("youQing","ganJing","xunLian"):
                    _number(e[key],0,1000,key)
                _array(e["bonus"],6,lambda x,n:_number(x,-100,100,n),"bonus")
                _integer(e["vitalBonus"],0,200,"vitalBonus")
                for key in ("failRateDrop","vitalCostDrop"):
                    _number(e[key],0,100,key)
            else:
                _exact(m,("person_id","kind"),"non-card member")
                if kind=="guest": _integer(m["person_id"],10,20,"guest id")
                elif kind=="yayoi" and type(m["person_id"]) is int and m["person_id"]==6: pass
                elif kind=="reporter" and type(m["person_id"]) is int and m["person_id"]==7: pass
                else: raise PreviewInputError("unknown non-card kind/id")
            pid=m["person_id"]
            if pid in seen:
                raise PreviewInputError("duplicate member/card across trainings")
            seen.add(pid)
    return s


def _real_gain(value, gain):
    if value+gain<=1200:
        return gain
    if gain==1:
        return 2
    return math.trunc((value+gain)/2)*2-value


def _facility_bonus(s, status):
    total=0
    for typ,(level,jukuren) in enumerate(zip(s["mj_facilityLevel"],s["mj_facilityJukuren"])):
        if level<=0: continue
        if typ==5:
            total += int(status==5)
        elif typ==status:
            total += (3 if jukuren else 7) if level==5 else (2 if jukuren else 5) if level==4 else (2 if jukuren else 3) if level==3 else 2 if level==2 else 1
        elif status==5:
            total += int(level>=4) if jukuren else 2 if level==5 else 1 if level>=3 else 0
        elif level==5 and RAISES_STATUS[typ][status] and not (typ==3 and status==0):
            total += 1
    return total


def _camp_effect(s, tra):
    level=s["mj_facilityLevel"][tra]; j=s["mj_facilityJukuren"][tra]
    if level<=0: return 0
    if tra==0:
        return (25 if j else 50) if level==5 else (15 if j else 30) if level==4 else (10 if j else 20) if level==3 else 10 if level==2 else 5
    return (30 if j else 60) if level==5 else (25 if j else 40) if level==4 else (20 if j else 30) if level==3 else 20 if level==2 else 10


def _single(s,tra,camp):
    level=4 if camp else s["trainLevelCount"][tra]//4
    table=CAMP_BASIC[int(s["mj_facilityLevel"][tra]>0)][tra] if camp else TRAINING_BASIC[tra][level]
    basic=list(table[:6]); vital_basic=-table[6]
    if camp:
        basic=[x+_facility_bonus(s,i) if x>0 else x for i,x in enumerate(basic)]
    head=shining=0
    friendship_multiplier=1.0; training=motivation=0.0; vital_multiplier=fail_multiplier=1.0
    for m in s["members"][tra]:
        if m["kind"] in ("yayoi","reporter"): continue
        head += 1
        is_shining=m["kind"]=="support_card" and m["friendship"]>=80 and m["card_type"]==tra
        shining += int(is_shining)
        if m["kind"]=="guest": continue
        e=m["effect"]
        for i in range(6):
            if basic[i]>0: basic[i]+=math.trunc(e["bonus"][i])
        if is_shining:
            friendship_multiplier*=1+0.01*e["youQing"]
            if tra==4: vital_basic-=e["vitalBonus"]
        training+=e["xunLian"]; motivation+=e["ganJing"]
        vital_multiplier*=1-0.01*e["vitalCostDrop"]
        fail_multiplier*=1-0.01*e["failRateDrop"]
    vital_change=-math.trunc(vital_basic*vital_multiplier) if vital_basic>0 else -vital_basic
    vital_change=min(vital_change,s["maxVital"]-s["vital"])
    vital_change=max(vital_change,-s["vital"])
    x0=0.1*FAIL_BASIC[tra][level]
    f=(100-s["vital"])*(x0-s["vital"])/40.0 if s["vital"]<x0 else 0.0
    f=max(0,min(99,f)); f*=fail_multiplier
    fail=max(0,min(100,math.ceil(f)+s["failureRateBias"]))
    factor=(1+0.05*head)*(1+0.01*training)*(1+0.1*(s["motivation"]-3)*(1+0.01*motivation))*friendship_multiplier
    if camp: factor*=(100+shining*(5 if s["mj_facilityLevel"][5]>0 else 0))/100.0
    upper_effect=_camp_effect(s,tra) if camp else s["mj_bonusTrainingEffect"]
    lower_values=[]; values=[]
    for i in range(6):
        growth=1+0.01*s["fiveStatusBonus"][i] if i<5 else 1
        raw=basic[i]*factor*growth+1e-4
        if not math.isfinite(raw) or not -(2**31)<=raw<2**31:
            raise PreviewInputError("source intermediate exceeds defined C++ int conversion domain")
        lower=min(100,math.trunc(raw))
        upper=min(100,math.trunc(lower*upper_effect/100))
        lower_values.append(lower)
        if i<5:
            lower=_real_gain(s["fiveStatus"][i],lower)
            upper=_real_gain(s["fiveStatus"][i]+lower,upper)
        if not -32768<=lower_values[-1]<=32767 or not -32768<=lower+upper<=32767:
            raise PreviewInputError("source preview exceeds supported int16 result domain")
        values.append(lower+upper)
    pioneer=math.trunc((60+head*6)*(100+s["mj_bonusPioneerPt"]+(20 if shining>0 else 0))/100) if 2<=s["turn"]<60 else 0
    return {"training_type":tra,"training_level":level,"camp":camp,"trainValueLower":lower_values,"trainValue":values,
            "trainVitalChange":vital_change,"failRate":fail,"trainHeadNum":head,"trainShiningNum":shining,"mj_trainPioneerPt":pioneer}


def preview_training(request):
    """Return five source-model previews or structured unsupported; never authorizes input.

    All five member lists are explicit, effects already include card unique effects.
    Gains intentionally are pre-action preview increments, not capped post-action stats.
    Unknown fields, unsupported domains and missing data fail closed, with no partial
    previews. Input is never mutated. There is no fallback to legacy engines or DB.
    """
    result={"schema_version":SCHEMA_VERSION,"status":"unsupported","source_kind":None,
            "source_commit":SOURCE_COMMIT,"real_authority":False,"input_authority":False,"engine_authority":False,
            "exact_simulator_ready":False,"targets":[],"previews":[],"tw_value_verified":False,
            "limitations":["source-equivalent formulas only; TW values unverified","failure rate is an upstream rough fit, not a verified probability",
                           "effects must be explicitly resolved; no unique-effect or DB inference","previews do not clip gains to final status caps; no transition/events simulated"]}
    try:
        s=_validate(request)
        manifest=Path(__file__).resolve().parents[2]/"data/island/preview-source.json"
        origin=json.loads(manifest.read_text(encoding="utf-8"))
        result["origin"]={"kind":"fixed_source_port_explicit_resolved_effects","commit":SOURCE_COMMIT,"files":origin["files"]}
        camp=(36<=s["turn"]<=39) or (60<=s["turn"]<=63) or s["turn"]>=72
        result.update(status="source_equivalent_TW_unverified",source_kind=request["source_kind"],state_revision=s["state_revision"],
                      previews=[_single(s,t,camp) for t in range(5)])
    except (PreviewInputError,OverflowError,ValueError,TypeError,KeyError,OSError) as exc:
        result["error"]={"code":"unsupported_preview_input","message":str(exc)}
    return result
