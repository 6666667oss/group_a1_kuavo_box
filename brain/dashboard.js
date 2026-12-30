"use strict";
const $=id=>document.getElementById(id);
const states={INIT:"准备",PERCEIVE_BOX:"巡架找箱",PLAN_STAND:"规划站位",APPROACH_RACK:"靠近料架",RECHECK:"近距复核",PRE_GRASP:"双臂预抱",
 GRASP_CLOSE:"建立夹持",LIFT_BOX:"抬箱",CLEAR_RACK:"退架",TRANSPORT:"持箱转运",ALIGN_PLACE:"对准工位",LOWER_BOX:"垂直下放",
 RELEASE_RETREAT:"松手撤臂",VERIFY_RESULT:"放置复核",RETURN_HOME:"空手返程",SAFE_POSTURE:"恢复站姿",DONE:"完成",FAIL_SAFE:"安全停止"};
const palette={red:"#f16962",blue:"#409ff5",green:"#1ab284"},colors={red:"红箱",blue:"蓝箱",green:"绿箱"};
const tiers={low:"下层",mid:"中层",high:"上层"};
const txt=s=>String(s??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const fmt=(v,n=2)=>Number.isFinite(v)?v.toFixed(n):"—";
const latest=(items,t)=>{let a=0,b=items.length;while(a<b){const i=(a+b)>>1;if(items[i].t<=t+.000001)a=i+1;else b=i}return a-1};
let record=JSON.parse($("record").textContent);
$("record").remove();
const live=record===null;
let following=live,playing=false,compare=false,keyOnly=false,clock=0,duration=0,focus=-1,raf=0,lastLog="",lastMarks="",lastScores="",rows=[];
const terminal=()=>!!record?.done;
const atEnd=()=>clock>=duration-.00001;
function connect(label,warn=false){
 $("connection").textContent=label;
 $("connection").classList.toggle("warn",warn);
}
function actionAllowed(){
 const last=record?.samples.at(-1);
 return live&&last&&following&&!last.reserved&&!terminal();
}
function plot(sample,n,decision,station,busy){
 const map=$("map"),racks=Object.entries(record.racks),stations=Object.entries(record.stations);
 const pts=[...racks,...stations].map(v=>v[1]).concat([sample.pose],sample.path,sample.tracks);
 const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
 const x0=Math.min(-3,...xs)-.8,x1=Math.max(4.3,...xs)+.8,y0=Math.min(-3.8,...ys)-.75,y1=Math.max(2.4,...ys)+.85;
 const m=Math.min(520/(x1-x0),348/(y1-y0)),x=u=>340+(u-(x0+x1)/2)*m,y=v=>195-(v-(y0+y1)/2)*m;
 const line=(path,color,w,dash="")=>path?.length>1?'<polyline points="'+path.map(([a,b])=>x(a)+","+y(b)).join(" ")+'" fill="none" stroke="'+color+'" stroke-linecap="round" stroke-linejoin="round" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>':"";
 const label=(a,b,s,anchor="start")=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'">'+txt(s)+'</text>';
 const rect=(a,b,w,h,fill,stroke)=>'<rect x="'+(x(a)-w*m/2)+'" y="'+(y(b)-h*m/2)+'" width="'+w*m+'" height="'+h*m+'" rx="4" fill="'+fill+'" stroke="'+stroke+'" stroke-width="1.8"/>';
 let s='<defs><pattern id="grid" x="'+x(0)+'" y="'+y(0)+'" width="'+m+'" height="'+m+'" patternUnits="userSpaceOnUse"><path d="M0 '+m+'V0H'+m+'" fill="none" stroke="#28505c" stroke-width="1.5"/></pattern></defs><rect width="680" height="390" fill="url(#grid)"/>';
 s+='<path d="M20 360v6h'+m+'v-6" fill="none" stroke="#becfd2" stroke-width="2"/><text x="20" y="353" class="scale">1 m</text>';
 // 旧回放的 ST-02 位于东侧通道，只有两工位并排时才绘制中间的传送带。
 const west=record.stations["ST-01"],east=record.stations["ST-02"];
 if(west&&east&&west[1]===east[1]&&east[0]-west[0]>.96){
   const center=(west[0]+east[0])/2;
   s+=rect(center,west[1]-.02,east[0]-west[0]-.96,.54,"#203e49","#638494");
   s+=label(x(center),y(west[1]-.02)+5,"传送带","middle");
 }
 for(const [a,b,r] of sample.tracks)s+='<circle cx="'+x(a)+'" cy="'+y(b)+'" r="'+Math.max(4,r*m)+'" fill="#f3ad4138" stroke="#ffbf60" stroke-width="2"/>';
 const options=decision?.options??[];
 $("routes").disabled=!options.some(o=>o.route?.points?.length>1);
 if(compare)for(const opt of options)s+=line(opt.route?.points,opt.id===station?"#eaf292":"#bcadff",3,"4 5");
 s+=line(record.samples.slice(0,n+1).map(q=>q.pose),"#49d7ab",3);
 if(sample.path.length)s+=line([sample.pose,...sample.path],"#79c5ff",3,"8 5");
 for(const [id,[a,b]] of racks){
   const selected=id===sample.rack;
   s+=rect(a,b,.44,1,selected?(palette[sample.color]||"#289a81"):"#476878",selected?"#dbffef":"#87acb8");
   s+=label(x(a)+.25*m+7,y(b)+5,id);
 }
 for(const [id,[a,b]] of stations){
   const used=busy.includes(id),selected=station===id,left=id==="ST-01",horizontal=b===west?.[1];
   s+=rect(a,b,horizontal?.9:.6,horizontal?.6:.9,used?"#a65534":selected?"#087864":"#426674",used?"#f6b18e":selected?"#85ffcc":"#9eb9c5");
   s+=label(x(a)+(left?-1:1)*(.5*m+5),y(b)+5,id,left?"end":"start");
 }
 const [a,b,h]=sample.pose;
 s+='<g transform="translate('+x(a)+' '+y(b)+') rotate('+(-h*180/Math.PI)+')"><circle r="14" fill="#0b2c36" stroke="#afffe3" stroke-width="2"/><path d="M11 0 -7 8 -4 0 -7 -8Z" fill="#afffe3"/></g>';
 map.innerHTML=s;
}
function scores(sample,decision,station,busy){
 const options=decision?.options??[],allowed=actionAllowed(),reserved=sample.reserved;
 $("station").textContent=station?(reserved?"已锁定 ":"当前 ")+station:"待分配";
 const stamp=[decision?.t,station,reserved,busy.join(),allowed,compare,following,terminal()].join("/");
 if(lastScores===stamp)return;
 lastScores=stamp;
 const peak=Math.max(1,...options.map(o=>o.cost??0));
 $("scores").innerHTML=Object.keys(record.stations).map(id=>{
   const o=options.find(v=>v.id===id),used=busy.includes(id),chosen=station===id;
   const width=100*(o?.cost??0)/peak;
   let reason=used?"已占用":o?.reason||(!o?"等待评分":chosen?"当前工位":"备选工位");
   if(o?.route?.length!=null)reason+="　持箱 "+fmt(o.route.length,1)+" m";
   if(o?.home?.length!=null)reason+="　返程 "+fmt(o.home.length,1)+" m";
   if(compare&&o?.route?.points?.length>1)reason+=(chosen?"　黄线":"　紫线");
   const button=live&&!terminal()?'<button data-station="'+txt(id)+'" '+(allowed?"":"disabled")+' aria-label="'+txt(id)+(used?"恢复可用":"通知占用")+'">'+(used?"恢复可用":"通知占用")+'</button>':"";
   return '<div class="score '+(chosen?"chosen ":"")+(used?"busy":"")+'"><b>'+txt(id)+'</b><i><em style="width:'+width+'%"></em></i><time>'+fmt(o?.cost)+'</time>'+button+'<small>'+txt(reason)+'</small></div>';
 }).join("");
 $("hint").textContent=(decision?fmt(decision.t)+" s 评分，代价越低越优。":"等待评估持箱和返程路线。")+
    (reserved?"已进站，工位锁定。":allowed?"通知会发送给调度器，可能触发改派。":live&&!terminal()?"回到实况可发送工位通知。":"");
}
async function notify(button){
 if(!actionAllowed())return;
 const station=button.dataset.station,available=record.busy.includes(station);
 button.disabled=true;
 $("ack").hidden=false;$("ack").textContent="正在提交 "+station+" 的状态…";
 try{
   const response=await fetch("update",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({station,available})});
   $("ack").textContent=response.ok?station+" "+(available?"恢复可用":"占用")+"通知已提交，处理结果见决策记录。":"当前无法提交，请检查工位状态。";
 }catch{$("ack").textContent="通知未发送，本机连接已断开。"}
 finally{button.disabled=!actionAllowed()}
}
function log(){
 const events=record.events;
 const stamp=[events.length,keyOnly].join("/");
 if(stamp!==lastLog){
  lastLog=stamp;
  rows=events.map((e,i)=>({...e,i})).filter(e=>!keyOnly||!["PHASE","FSM","REPLAN"].includes(e.code));
  $("eventCount").textContent=rows.length+" 条";
  $("log").innerHTML=rows.map(e=>'<button class="event" data-i="'+e.i+'"><time>'+fmt(e.t)+' s</time><b>'+txt(e.title)+'</b><span>'+txt(e.detail)+'</span></button>').join("")||'<p class="empty">等待首条决策记录</p>';
 }
 if(lastMarks!==stamp+"/"+duration){
  lastMarks=stamp+"/"+duration;
  $("marks").innerHTML=rows.filter(e=>e.t>0&&e.t<duration&&e.code!=="PHASE").map(e=>'<i style="left:'+100*e.t/duration+'%"></i>').join("");
 }
 const selected=focus>=0?rows.findIndex(e=>e.i===focus):latest(rows,clock);
 const box=$("log");
 for(const [j,node] of [...box.children].entries()){
   const changed=node.classList.contains("current")!==(selected===j);
   node.classList.toggle("current",j===selected);
   node.classList.toggle("future",j>selected);
   if(changed&&selected===j){
     const offset=node.getBoundingClientRect().top-box.getBoundingClientRect().top;
     if(offset<0||offset+node.offsetHeight>box.clientHeight)box.scrollTop+=offset-box.clientHeight*.4;
   }
 }
}
function paint(){
 if(!record)return;
 const {samples,events}=record;
 $("mission").textContent=record.mission;
 const n=latest(samples,clock),sample=samples[Math.max(0,n)];
 if(!sample){$("phase").textContent="等待采样";return}
 const seen=events.slice(0,latest(events,clock)+1);
 const decision=seen.filter(e=>e.options?.some(o=>Object.hasOwn(record.stations,o.id))).at(-1);
 const target=seen.filter(e=>e.code==="FOUND"||e.code==="RECHECK").at(-1);
 const busy=sample.busy??(atEnd()?record.busy:[]);
 const station=decision?.code==="BLOCKED"?null:sample.station??decision?.choice??(atEnd()?record.station:null);
 const done=terminal()&&atEnd(),result=$("result");
 result.hidden=!done;result.classList.toggle("fail",!record.success);
 result.textContent=record.success?"任务完成":"任务未完成";
 $("phase").textContent=states[sample.state]||sample.state;
 $("clock").textContent=fmt(clock)+" s";$("duration").textContent="共 "+fmt(duration,1)+" s";
 $("seek").max=duration;$("seek").value=clock;
 $("play").textContent=playing?"暂停":atEnd()?"重播":"播放";
 $("follow").hidden=!live||terminal();$("follow").disabled=following;
 $("prev").disabled=!events.length||clock<events[0].t;
 $("next").disabled=!events.length||clock>events.at(-1).t;
 $("progress").value=sample.progress||0;
 $("progressText").textContent=fmt($("progress").value*100,1)+"%";
 const tier=tiers[target?.tier];
 const targetText=[colors[sample.color],sample.rack,tier].filter(Boolean).join(" / ");
 $("target").innerHTML=(palette[sample.color]?'<i style="background:'+palette[sample.color]+'"></i>':"")+txt(targetText||"待识别");
 $("size").textContent=sample.size_mm?.map(v=>String(+v.toFixed(1))).join(" × ")||(sample.rack?"标称箱型":"—");
 $("forceLabel").textContent=record.force_check?"左 / 右指垫力 · N":"左 / 右手接触力 · N";
 $("force").textContent=sample.force.map(v=>fmt(v,1)).join(" / ");
 $("grip").disabled=!events.some(e=>e.code==="CONTACT");
 $("switch").disabled=!events.some(e=>e.code==="SWITCH");
 $("load").textContent=sample.load?"持箱":"空手";
 plot(sample,n,decision,station,busy);
 scores(sample,decision,station,busy);
 log();
}
function ingest(data){
 if(!data)return;
 const span=Math.max(data.samples.at(-1)?.t||0,data.events.at(-1)?.t||0);
 if(live&&((terminal()&&!data.done)||duration>span)){
   following=true;halt();clock=0;focus=-1;lastLog=lastMarks=lastScores="";$("ack").hidden=true;
 }
 record=data;duration=span;
 if(following)clock=duration;
 if(!live&&duration){
   const choice=record.events.find(e=>e.code==="SWITCH")||record.events.find(e=>e.options?.length);
   clock=choice?.t??0;
   focus=record.events.indexOf(choice);
 }
 connect(terminal()||!live?"离线回放":"实时连接");
 paint();
}
function halt(){playing=false;cancelAnimationFrame(raf)}
function seek(t,i=-1){
 halt();following=false;focus=i;
 clock=Math.max(0,Math.min(t,duration));paint();
}
function play(){
 if(!record||!duration)return;
 if(playing){halt();paint();return}
 if(atEnd())clock=0;
 following=false;playing=true;focus=-1;let last=performance.now();
 function frame(now){
   if(!playing)return;
   if(now-last>=50){
     clock=Math.min(duration,clock+(now-last)/1000*Number($("speed").value));last=now;
     if(atEnd()){halt();following=live&&!terminal()}
     paint();
   }
   if(playing)raf=requestAnimationFrame(frame);
 }
 paint();raf=requestAnimationFrame(frame);
}
function jump(delta){
 if(!rows.length)return;
 const current=focus>=0?rows.findIndex(e=>e.i===focus):latest(rows,clock);
 const j=delta<0&&current>=0&&rows[current].t<clock-.00001?current:current+delta;
 const e=rows[Math.max(0,Math.min(rows.length-1,j))];
 seek(e.t,e.i);
}
function locate(code){
 const i=record?.events.findIndex(e=>e.code===code);
 if(i>=0)seek(record.events[i].t,i);
}
$("grip").onclick=()=>locate("CONTACT");
$("switch").onclick=()=>locate("SWITCH");
$("restart").onclick=()=>{seek(0);play()};
$("play").onclick=play;
$("prev").onclick=()=>jump(-1);$("next").onclick=()=>jump(1);
$("seek").oninput=e=>seek(+e.target.value);
$("follow").onclick=()=>{halt();focus=-1;following=true;clock=duration;paint()};
$("filter").onclick=()=>{keyOnly=!keyOnly;focus=-1;$("filter").setAttribute("aria-pressed",keyOnly);paint()};
$("routes").onclick=()=>{compare=!compare;$("routes").setAttribute("aria-pressed",compare);paint()};
$("scores").onclick=e=>{const b=e.target.closest("button[data-station]");if(b)notify(b)};
$("log").onclick=e=>{const b=e.target.closest("button[data-i]");if(b)seek(record.events[+b.dataset.i].t,+b.dataset.i)};
window.addEventListener("keydown",e=>{
 if(["SELECT","INPUT","BUTTON"].includes(e.target.tagName))return;
 if(e.code==="Space"){e.preventDefault();play()}
 if(e.code==="ArrowLeft"||e.code==="ArrowRight"){e.preventDefault();jump(e.code==="ArrowLeft"?-1:1)}
});
async function poll(){
 try{
   const r=await fetch("data",{cache:"no-store"});
   if(!r.ok)throw Error();
   const packet=await r.json();
   if(packet)ingest(packet);else connect("等待采样");
 }catch{
   if(terminal())return;
   connect("等待重连",true);
 }
 setTimeout(poll,terminal()?1200:240);
}
if(live)poll();else ingest(record);
