const el=id=>document.getElementById(id);
let token, known="";
async function refresh(){
 const task=el("task").value;
 const s=await (await fetch("/status?task="+task)).json();
 if(task!==el("task").value)return;
 token=s.token;
 el("log").textContent=s.log.join("\n")||"Ready";
 el("log").scrollTop=el("log").scrollHeight;
 document.querySelectorAll("#controls button").forEach(b=>{
   b.title=s.reasons[b.dataset.step]||"";
   b.disabled=s.busy||!!b.title;
 });
 el("requirements").textContent=(task==="segthy"?"Requires labelled 3D ultrasound volumes and a SegThy manifest. ":"")+[...new Set(Object.values(s.reasons).filter(Boolean))].join(" ");
 const files=s.files.filter(f=>f.startsWith("runs/"+el("task").value));
 if(JSON.stringify(files)!==known){
   known=JSON.stringify(files);
   el("files").replaceChildren(new Option("Select an output",""),...files.map(f=>new Option(f,f)));
   el("panel").hidden=el("open").hidden=el("table").hidden=true;
 }
}
function controls(){
 const dual=el("task").value==="dual";
 el("dualHelp").hidden=!dual;
 el("controls").replaceChildren();
 for(const step of (dual?["preview","all","prepare","train","resume","compare"]:["split","inspect","train","resume","compare"])){
 const b=document.createElement("button");
 b.textContent=({preview:"Preview 10",all:"All training previews",prepare:"Prepare reviewed labels"})[step] || step[0].toUpperCase()+step.slice(1);
 b.dataset.step=step; b.disabled=true;
 b.onclick=async()=>{
   const r=await fetch("/"+el("task").value+"/"+step,{method:"POST",headers:{"X-Run":token}});
   if(!r.ok) alert("Cannot start job ("+r.status+")");
   await refresh();
 };
 el("controls").append(b);
}
}
el("files").onchange=async e=>{
 const f=e.target.value, url="/result?file="+encodeURIComponent(f);
 el("open").hidden=!f; el("open").href=url;
 el("panel").hidden=!f.endsWith(".png"); el("table").hidden=!f||!el("panel").hidden;
 if(!el("panel").hidden)el("panel").src=url;
 else if(f)el("table").textContent=await (await fetch(url)).text();
};
el("task").onchange=()=>{controls();refresh()};controls();
el("research").ontoggle=()=>{if(el("research").open)refresh()};
setInterval(()=>{if(el("research").open)refresh()},3000);

