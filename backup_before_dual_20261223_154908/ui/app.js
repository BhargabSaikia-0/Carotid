const el=id=>document.getElementById(id);
let token, known="";
async function refresh(){
 const s=await (await fetch("/status")).json();
 token=s.token;
 el("log").textContent=s.log.join("\n")||"Ready";
 el("log").scrollTop=el("log").scrollHeight;
 document.querySelectorAll("button").forEach(b=>b.disabled=s.busy);
 const files=s.files.filter(f=>f.startsWith("runs/"+el("task").value));
 if(JSON.stringify(files)!==known){
   known=JSON.stringify(files);
   el("files").replaceChildren(new Option("Select an output",""),...files.map(f=>new Option(f,f)));
   el("panel").hidden=el("open").hidden=el("table").hidden=true;
 }
}
for(const step of ["split","inspect","train","resume","compare"]){
 const b=document.createElement("button");
 b.textContent=step[0].toUpperCase()+step.slice(1);
 b.disabled=true;
 b.onclick=async()=>{
   const r=await fetch("/"+el("task").value+"/"+step,{method:"POST",headers:{"X-Run":token}});
   if(!r.ok) alert("Cannot start job ("+r.status+")");
   await refresh();
 };
 el("controls").append(b);
}
el("files").onchange=async e=>{
 const f=e.target.value, url="/result?file="+encodeURIComponent(f);
 el("open").hidden=!f; el("open").href=url;
 el("panel").hidden=!f.endsWith(".png"); el("table").hidden=!f||!el("panel").hidden;
 if(!el("panel").hidden)el("panel").src=url;
 else if(f)el("table").textContent=await (await fetch(url)).text();
};
el("task").onchange=refresh;refresh();setInterval(refresh,3000);
