let current, requestId=0;
const scan=el("scan"), image=el("image"), model=el("model");
// Lower-wall expert contours only. ESC/ESH 2018 and Mannheim consensus.
function lowerReference(lower,dy){
 if(!lower?.points?.length || !Number.isFinite(lower.mean) || lower.mean<=0 ||
    !Number.isFinite(dy) || dy<=0)return null;
 let peak=0, column;
 for(const [x,li,ma] of lower.points){
   const thickness=(ma-li)*dy;
   if(!Number.isFinite(thickness)||thickness<=0)return null;
   if(thickness>peak){peak=thickness;column=x}
 }
 // Ignore floating-point noise at exact threshold values.
 const increased=lower.mean>0.9+1e-10;
 const review=peak>1.5+1e-10;
 const meanText=increased?"Increased IMT":"At or below reference threshold";
 return {level:review?"review":increased?"increased":"below",
   title:review?"Expert review for possible focal plaque":meanText,
   detail:(review?meanText+". ":"")+"Peak "+peak.toFixed(3)+" mm at x = "+column+" px"};
}

function drawScan(){
 if(!current)return;
 const ctx=image.getContext("2d");
 ctx.drawImage(current.photo,0,0);
 if(!el("overlay").checked)return;
 ctx.save();
 for(const [key,color] of [["upper","#ffb24e"],["lower","#4be8ce"]]){
   const points=current[key]?.points;
   if(!points)continue;
   ctx.fillStyle=color;
   ctx.strokeStyle=color;
   ctx.globalAlpha=.25;
   for(const [x,a,b] of points)ctx.fillRect(x,Math.min(a,b),1,Math.abs(b-a));
   ctx.globalAlpha=1;
   for(const index of [1,2]){
     ctx.beginPath();
     let last=-2;
     for(const p of points){
       if(p[0]!==last+1)ctx.moveTo(p[0],p[index]);
       else ctx.lineTo(p[0],p[index]);
       last=p[0];
     }
     ctx.stroke();
   }
 }
 if(current.edges){
   for(const i of [1,2]){
     ctx.setLineDash(i===2?[5,4]:[]);
     ctx.strokeStyle=i===2?"white":"#ffb24e";
     ctx.beginPath();
     for(const pt of current.edges)ctx.lineTo(pt[0],pt[i]);
     ctx.stroke();
   }
 }
 ctx.restore();
}

// Revolve each lumen interval around its midpoint. Paint distant rings first.
function drawModel(){
 if(!current?.edges)return;
 const ctx=model.getContext("2d"), [dy,dx]=current.spacing;
 const points=current.edges, mid=(points[0][0]+points.at(-1)[0])/2;
 const low=Math.min(...points.map(p=>p[1])), high=Math.max(...points.map(p=>p[2]));
 const angle=Number(el("angle").value)*Math.PI/180;
 const scale=Math.min(740/(points.length*dx+(high-low)*dy),480/((high-low)*dy));
 ctx.clearRect(0,0,840,600);
 const rings=points.map(([x,u,l])=>({
   x:420+(x-mid)*dx*scale*Math.cos(angle),
   y:300+(u+l-low-high)*dy*scale/2,
   r:(l-u)*dy*scale/2
 }));
 if(angle<0)rings.reverse();
 for(const {x,y,r} of rings){
   const gradient=ctx.createLinearGradient(0,y-r,0,y+r);
   for(const [pos,color] of [[0,"#78412e"],[.14,"#ffc382"],[.35,"#da7454"],[.77,"#7d3334"],[1,"#ee9468"]])
     gradient.addColorStop(pos,color);
   ctx.fillStyle=gradient;
   ctx.beginPath();
   ctx.ellipse(x,y,Math.max(2,dx*scale,r*Math.abs(Math.sin(angle))),r,0,0,2*Math.PI);
   ctx.fill();
 }
 if(Math.abs(angle)>.04){
   const {x,y,r}=rings.at(-1);
   ctx.beginPath();
   ctx.ellipse(x,y,r*Math.abs(Math.sin(angle)),r,0,0,2*Math.PI);
   ctx.fillStyle="#361822";ctx.fill();
   ctx.strokeStyle="#ffba88";ctx.lineWidth=4;ctx.stroke();
 }
}
async function loadScan(seed){
 const id=++requestId;
 current=null;
 el("reading").replaceChildren();
 el("band").textContent=el("reference").textContent="";
 for(const key of ["upper","lower"])el(key).textContent="-";
 image.hidden=model.hidden=true;
 el("message").textContent="Tracing lumen edges…";
 try{
   const query=new URLSearchParams({case:scan.value});
   if(seed!==undefined)query.set("seed",seed);
   const data=await (await fetch("/preview?"+query)).json();
   if(data.error)throw Error(data.error);
   const photo=new Image();
   photo.src="data:image/png;base64,"+data.image;
   await photo.decode();
   if(id!==requestId)return;
   current={...data,photo};
   for(const key of ["upper","lower"]){
     const m=data[key];
     el(key).textContent=m?
       `${m.mean.toFixed(2)} mm mean | ${m.median.toFixed(2)} mm median | ${m.points.length} columns`:
       (key==="upper"?"No reliable edge pair":"Reference unavailable");
   }
   const ref=lowerReference(data.lower,data.spacing[0]);
   if(ref){
     const badge=document.createElement("strong");
     badge.className="flag "+ref.level;
     badge.textContent=ref.title;
     const detail=document.createElement("span");
     detail.className="note";
     detail.textContent=ref.detail;
     el("reading").replaceChildren(badge,detail);
   }
   const band=data.band;
   el("band").textContent=band?band.label+" of CUBS training scans":"Comparison unavailable";
   if(band)el("reference").textContent=
     `Middle 50% of lower-wall means: ${band.low.toFixed(3)} to ${band.high.toFixed(3)} mm across ${band.count.toLocaleString("en-US")} scans. No age or sex adjustment.`;
   image.width=photo.width; image.height=photo.height;
   image.hidden=false; model.hidden=!data.edges;
   el("message").textContent=data.warning||((seed===undefined?"Automatic":"Click-guided")+" image analysis | Unverified edges");
   drawScan();drawModel();
 }catch(e){
   if(id===requestId)el("message").textContent="Preview unavailable. "+e.message;
 }
}
image.onclick=e=>loadScan(Math.round(e.offsetY*image.height/image.clientHeight));
el("reset").onclick=()=>loadScan();
el("angle").oninput=drawModel;
el("overlay").onchange=drawScan;
scan.onchange=()=>loadScan();
fetch("/cases").then(r=>r.json()).then(ids=>{
 if(ids.error||!ids.length)throw Error(ids.error||"No CUBS training cases in data/cubs_split.csv.");
 scan.replaceChildren(...ids.map(id=>new Option(id,id)));
 if(ids.includes("clin_0002_L"))scan.value="clin_0002_L";
 loadScan();
}).catch(e=>{el("message").textContent=e.message});
