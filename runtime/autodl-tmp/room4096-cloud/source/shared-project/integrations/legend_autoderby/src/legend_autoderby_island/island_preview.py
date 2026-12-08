"""Offline fixed-participant Island preview, frozen UmaAi source port only.

No random house selection, DB, unique inference, state transitions or authority.
MIT source notice: licenses/mujinto-baseline-MIT.txt. Installed offline port only.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

SOURCE_COMMIT="4cbd36d9ab1efc493156207b3e96fdd3dc4cdbbb"
ISLAND_BASE=(8,6,4,4,10,7)
ISLAND_RATE=((.6,0,.4,0,0,.5),(0,.5,0,.3,0,.7),(0,.3,.6,0,0,.7),(.3,0,.3,.5,0,.7),(.45,0,0,0,1,.7),(.2,.15,.2,.15,.15,.7))
RAISES_STATUS=((1,0,1,0,0),(0,1,0,1,0),(0,1,1,0,0),(1,0,1,1,0),(1,0,0,0,1))
EFFECT_KEYS=("youQing","ganJing","xunLian","bonus","vitalBonus","failRateDrop","vitalCostDrop")
STATE_KEYS=("turn","stage","isRacing","mj_ticket","state_revision","fiveStatus","fiveStatusLimit","fiveStatusBonus", "vital","maxVital","motivation",
            "mj_facilityLevel","mj_facilityJukuren","mj_bonusTrainingEffect","mj_bonusHint","mj_bonusPioneerPt",
            "persons","personDistribution","mj_islandHouse","mj_guestNum","mj_guestType")


class IslandPreviewInputError(ValueError):pass


def _exact(value,keys,name):
    if type(value) is not dict or set(value)!=set(keys):raise IslandPreviewInputError(f"{name}: exact keys required")


def _int(value,lo,hi,name):
    if type(value) is not int or not lo<=value<=hi:raise IslandPreviewInputError(f"{name}: integer in [{lo},{hi}] required")


def _number(value,lo,hi,name):
    if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:
        raise IslandPreviewInputError(f"{name}: finite number in [{lo},{hi}] required")


def _bool(value,name):
    if type(value) is not bool:raise IslandPreviewInputError(f"{name}: bool required")


def _array(value,n,check,name):
    if type(value) is not list or len(value)!=n:raise IslandPreviewInputError(f"{name}: list length {n} required")
    for x in value:check(x,name)


def _effect(e):
    _exact(e,EFFECT_KEYS,"resolved effect")
    for k in ("youQing","ganJing","xunLian"):_number(e[k],0,1000,k)
    _array(e["bonus"],6,lambda x,n:_number(x,-100,100,n),"bonus")
    _int(e["vitalBonus"],0,200,"vitalBonus")
    for k in ("failRateDrop","vitalCostDrop"):_number(e[k],0,100,k)


def _validate(r):
    _exact(r,("schema_version","scenario_id","source_kind","mode","expected_state_revision","expected_available","state"),"request")
    if type(r["schema_version"]) is not int or r["schema_version"]!=1:raise IslandPreviewInputError("unsupported schema_version")
    if r["scenario_id"]!="design_your_island":raise IslandPreviewInputError("unsupported scenario")
    if r["source_kind"] not in ("synthetic","diagnostic_unverified"):raise IslandPreviewInputError("explicit synthetic/diagnostic_unverified source required")
    if r["mode"] not in ("available_preview","source_model_probe"):raise IslandPreviewInputError("unsupported mode")
    _bool(r["expected_available"],"expected_available");_int(r["expected_state_revision"],0,2**31-1,"expected_state_revision")
    s=r["state"];_exact(s,STATE_KEYS,"state")
    for key,lo,hi in (("turn",0,77),("stage",0,6),("mj_ticket",0,32767),("state_revision",0,2**31-1),
                      ("vital",0,120),("maxVital",1,120),("motivation",1,5),("mj_bonusTrainingEffect",0,500),("mj_bonusHint",0,1000),
                      ("mj_bonusPioneerPt",0,500),("mj_guestNum",0,11)):_int(s[key],lo,hi,key)
    _bool(s["isRacing"],"isRacing")
    if s["state_revision"]!=r["expected_state_revision"]:raise IslandPreviewInputError("state revision mismatch; stale input rejected")
    if s["vital"]>s["maxVital"]:raise IslandPreviewInputError("vital exceeds maxVital")
    for key,n,lo,hi in (("fiveStatus",5,1,2800),("fiveStatusLimit",5,1,2800),("fiveStatusBonus",5,0,100),("mj_facilityLevel",6,0,5)):
        _array(s[key],n,lambda x,name:_int(x,lo,hi,name),key)
    if any(x>cap for x,cap in zip(s["fiveStatus"],s["fiveStatusLimit"])):raise IslandPreviewInputError("status exceeds explicit cap")
    _array(s["mj_facilityJukuren"],6,_bool,"mj_facilityJukuren")
    for i,(lv,j) in enumerate(zip(s["mj_facilityLevel"],s["mj_facilityJukuren"])):
        if (i==5 and lv>3) or (j and (i==5 or lv<3)):raise IslandPreviewInputError("unsupported facility level/branch")
    _array(s["mj_guestType"],s["mj_guestNum"],lambda x,n:_int(x,0,4,n),"mj_guestType")
    if type(s["persons"]) is not list or len(s["persons"])!=6:raise IslandPreviewInputError("six explicit card summaries required")
    for p in s["persons"]:
        _exact(p,("personType","cardType","friendship","effect"),"person")
        _int(p["personType"],1,2,"personType");_int(p["cardType"],0,6,"cardType");_int(p["friendship"],0,100,"friendship")
        if (p["personType"]==2 and p["cardType"]>4) or (p["personType"]==1 and p["cardType"]<5):raise IslandPreviewInputError("card type conflicts with person type")
        _effect(p["effect"])
    distribution=s["personDistribution"]
    if type(distribution) is not list or len(distribution)!=5:raise IslandPreviewInputError("personDistribution five rows required")
    seen=set()
    def known(pid,house=False):
        _int(pid,0,20,"participant id")
        if house and pid in (6,7):raise IslandPreviewInputError("reporter/yayoi cannot be house participants")
        if not (pid<=7 or 10<=pid<10+s["mj_guestNum"]):raise IslandPreviewInputError("unknown/reserved/inactive participant id")
        if pid in seen:raise IslandPreviewInputError("duplicate participant across positions")
        seen.add(pid)
    for row in distribution:
        if type(row) is not list or len(row)!=5:raise IslandPreviewInputError("each distribution row requires five slots")
        ended=False
        for pid in row:
            _int(pid,-1,20,"distribution id")
            if pid==-1:ended=True
            else:
                if ended:raise IslandPreviewInputError("nonempty member after sentinel gap")
                known(pid)
    house=s["mj_islandHouse"]
    if type(house) is not list or len(house)>5:raise IslandPreviewInputError("explicit house list max5 required; missing is not empty")
    for pid in house:known(pid,True)
    available=s["stage"]==2 and not s["isRacing"] and s["mj_ticket"]>0 and not _camp(s["turn"])
    if r["expected_available"] is not available:raise IslandPreviewInputError("declared availability disagrees with frozen source gate")
    return s,available


def _camp(turn):return 36<=turn<=39 or 60<=turn<=63 or turn>=72


def _members(s):
    members=[];excluded=[]
    for pos,row in enumerate(s["personDistribution"]):
        for pid in row:
            if pid<0:break
            if pid in (6,7):excluded.append(pid)
            else:members.append((pid,pos))
    members.extend((pid,5) for pid in s["mj_islandHouse"])
    return members,excluded


def _shining(s,pid,pos):
    return pid<6 and pos<5 and s["persons"][pid]["personType"]==2 and s["persons"][pid]["friendship"]>=80 and s["persons"][pid]["cardType"]==pos


def _facility_base(s,status):
    total=0
    for typ,(level,j) in enumerate(zip(s["mj_facilityLevel"],s["mj_facilityJukuren"])):
        if level<=0:continue
        if typ==5:total+=int(status==5)
        elif typ==status:total+=(3 if j else 7) if level==5 else (2 if j else 5) if level==4 else (2 if j else 3) if level==3 else 2 if level==2 else 1
        elif status==5:total+=int(level>=4) if j else 2 if level==5 else 1 if level>=3 else 0
        elif level==5 and RAISES_STATUS[typ][status] and not (typ==3 and status==0):total+=1
    return total


def _island_effect(s,status):
    total=0
    for typ,(level,j) in enumerate(zip(s["mj_facilityLevel"],s["mj_facilityJukuren"])):
        if level<=0:continue
        if typ==5:total+=15 if level==3 else 10 if level==2 else 5
        elif status==5 or RAISES_STATUS[typ][status]:total+=(15 if j else 25) if level==5 else (10 if j else 15) if level==4 else (5 if j else 10) if level==3 else 5 if level==2 else 0
    return total


def _real_gain(value,gain):
    if value+gain<=1200:return gain
    if gain==1:return 2
    return math.trunc((value+gain)/2)*2-value


def _calculate(s):
    members,excluded=_members(s)
    support_facility=sum(pid<6 and pos<5 for pid,pos in members)
    guest_facility=sum(pid>=6 and pos<5 for pid,pos in members)
    support_house=sum(pid<6 and pos==5 for pid,pos in members)
    shining=[(pid,pos) for pid,pos in members if _shining(s,pid,pos)]
    friend_count=len(shining);friend_positions=len({pos for _,pos in shining})
    count_multiplier=1+0.05*support_facility+0.02*guest_facility+0.01*support_house
    house_friend_multiplier=(100+friend_count*(5 if s["mj_facilityLevel"][5]>0 else 0))/100.0
    motivation_base=0.1*(s["motivation"]-3)
    position_bonus=(80 if friend_positions>=5 else 70 if friend_positions==4 else 65 if friend_positions==3 else 25 if friend_positions==2 else 0) if s["mj_facilityLevel"][5]>0 else 0
    lower_values=[];values=[]
    for status in range(6):
        base=float(ISLAND_BASE[status]+_facility_base(s,status));friend_multiplier=1.0;ganjing=0.0;xunlian=0.0
        for pid,pos in members:
            if pid>=6:continue
            e=s["persons"][pid]["effect"];rate=ISLAND_RATE[pos][status]
            base+=math.trunc(e["bonus"][status])
            if _shining(s,pid,pos):friend_multiplier*=(100+math.trunc(e["youQing"]*rate+1e-6))/100.0
            ganjing+=math.trunc(e["ganJing"]*rate+1e-6)
            xunlian+=math.trunc(e["xunLian"]*rate+1e-6)
        growth=1+0.01*s["fiveStatusBonus"][status] if status<5 else 1
        raw=base*growth*friend_multiplier*(1+motivation_base*(1+0.01*ganjing))*(1+0.01*xunlian)*count_multiplier*house_friend_multiplier
        if not math.isfinite(raw) or not -(2**31)<=raw+0.0002<2**31:raise IslandPreviewInputError("source double-to-int conversion outside defined domain")
        lower=min(100,math.trunc(raw+0.0002))
        if not -32768<=lower<=32767:raise IslandPreviewInputError("source lower int16 storage outside supported domain")
        upper=min(100,math.trunc(lower*(position_bonus+_island_effect(s,status))/100))
        lower_values.append(lower)
        if status<5:
            lower=_real_gain(s["fiveStatus"][status],lower)
            upper=_real_gain(s["fiveStatus"][status]+lower,upper)
        if not -32768<=lower+upper<=32767:raise IslandPreviewInputError("source final int16 result outside supported domain")
        values.append(lower+upper)
    pioneer=math.trunc((60+len(members)*6)*(100+s["mj_bonusPioneerPt"]+(20 if friend_count>0 else 0))/100) if 2<=s["turn"]<60 else 0
    return {"mj_islandValueLower":lower_values,"mj_islandValue":values,"mj_islandPioneerPt":pioneer,
            "mj_islandFriendCount":friend_count,"mj_islandFriendPositions":friend_positions,
            "members":[{"person_id":pid,"position":pos} for pid,pos in members],"excluded_nonparticipants":excluded,
            "supportAtFacility":support_facility,"guestAtFacility":guest_facility,"supportAtHouse":support_house,
            "friendPositionBonus":position_bonus}


def island_training_preview(request):
    """Validate explicit fixed participants, then calculate or return unavailable.

    `source_model_probe` explicitly reproduces the upstream nullptr pure-model path
    even if unavailable; it never constitutes a legal business action or suggestion.
    """
    out={"schema_version":1,"status":"unsupported","source_commit":SOURCE_COMMIT,"source_kind":None,
         "real_authority":False,"input_authority":False,"engine_authority":False,"exact_simulator_ready":False,
         "tw_value_verified":False,"targets":[],"available":False,"model_only":True,"model":None,
         "limitations":["installed offline source formulas; TW values unverified",
                        "fixed participants only; no house/guest/card inference or random selection probabilities",
                        "resolved effects are caller-supplied; no DB/unique-effect inference",
                        "preview increments retain source rounding and are not capped post-action states",
                        "revision and expected availability are consistency checks, not verified fresh observations"]}
    try:
        s,available=_validate(request)
        manifest=json.loads((Path(__file__).resolve().parents[2]/"data/island/island-preview-source.json").read_text(encoding="utf-8"))
        if manifest["source_commit"]!=SOURCE_COMMIT:raise IslandPreviewInputError("source manifest commit mismatch")
        out.update(source_kind=request["source_kind"],state_revision=s["state_revision"],available=available,
                   mode=request["mode"],origin={"kind":"fixed_source_explicit_members_island_preview","commit":SOURCE_COMMIT,"files":manifest["files"]})
        if not available and request["mode"]=="available_preview":
            out.update(status="unavailable",reason="source island gate requires stage2, not racing, ticket>0 and not camp/URA")
            return out
        model=_calculate(s)
        out.update(status="source_equivalent_TW_unverified",model_only=(request["mode"]=="source_model_probe" or not available),model=model)
    except (IslandPreviewInputError,ValueError,TypeError,KeyError,OverflowError,OSError) as exc:
        out.update(status="unsupported",model=None,model_only=True)
        out["error"]={"code":"unsupported_island_preview_input","message":str(exc)}
    return out
