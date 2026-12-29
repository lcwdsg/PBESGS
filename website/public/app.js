'use strict';
const $=id=>document.getElementById(id);
const datasets={mip360:'Mip-NeRF 360',tandt:'Tanks and Temples',db:'Deep Blending',custom:'Self-captured'};
const methods={original:'3DGS',ghap:'GHAP',pup:'PUP-3DGS',refine:'REFINE',rap:'RAP',method:'PBES-GS',gt:'Ground truth',maskgaussian:'MaskGaussian',maskgaussian_pbes:'MaskGaussian+Ours'};
const scenes={garden:'Garden',truck:'Truck',bonsai:'Bonsai',drjohnson:'DrJohnson',bicycle:'Bicycle',counter:'Counter',flowers:'Flowers',kitchen:'Kitchen',room:'Room',stump:'Stump',treehill:'Treehill',train:'Train',playroom:'Playroom',desk_stilllife:'Desk',shared_ebike:'E-bike',fire_hydrant:'Hydrant'};
const data=experiments.map(([scene,ds,m,k,...v])=>({scene,ds,m,k,v}));
const group=s=>data.find(r=>r.scene===s).ds;
const sceneData=(s,m,k)=>data.find(r=>r.scene===s&&r.m===m&&r.k===k).v;
const num=n=>n.toLocaleString('en-US');
const ratios=[5,10,15,20,25];
function options(id,items,value){
 $(id).replaceChildren(...items.map(([key,label])=>new Option(label,key)));
 if(value!==undefined)$(id).value=value;
}
function tabs(id,items,current,change){
 const box=$(id);
 box.replaceChildren(...items.map(([key,name])=>{
  const b=document.createElement('button');
  b.textContent=name;b.setAttribute('aria-pressed',key===current);
  b.onclick=()=>{for(const item of box.children)item.setAttribute('aria-pressed',item===b);change(key)};
  return b;
 }));
}
// The two views are encoded together to keep each frame synchronized.
const film=document.querySelector('video');
let autoplay=!matchMedia('(prefers-reduced-motion: reduce)').matches;
function playMovie(s){
 $('film').style.aspectRatio=({truck:'1760 / 490',garden:'1760 / 570',bonsai:'1760 / 586'})[s];
 film.poster='assets/'+s+'.jpg';
 const ext=film.canPlayType('video/webm; codecs="vp9"')?'webm':'mp4';
 film.src='assets/'+s+'.'+ext+'?v=8s24';
 film.setAttribute('aria-label',scenes[s]+' synchronized comparison');
 film.muted=true;
 if(autoplay)film.play().catch(()=>playState());
 $('filmstats').innerHTML=['original','method'].map(m=>{
  const v=sceneData(s,m,m==='original'?100:10);
  return '<div><b>'+num(v[4])+' Gaussians</b><i> &nbsp;·&nbsp; </i>'+v[3].toFixed(1)+' FPS</div>';
 }).join('');
}
function playState(){
 $('play').textContent=film.paused?'▶':'Ⅱ';
 $('play').setAttribute('aria-label',film.paused?'Play video':'Pause video');
}
film.onpause=film.onplay=film.onended=playState;
$('play').onclick=()=>{autoplay=film.paused;if(!autoplay){film.pause();return}
 if(film.ended)film.currentTime=0;
 film.play().catch(playState)};
film.ontimeupdate=()=>{if(film.duration)$('seek').value=1000*film.currentTime/film.duration};
$('seek').oninput=()=>{if(film.duration)film.currentTime=film.duration*$('seek').value/1000};
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('film').requestFullscreen?$('film').requestFullscreen():film.webkitEnterFullscreen?.();
tabs('movies',['truck','garden','bonsai'].map(s=>[s,scenes[s]]),'truck',playMovie);
playMovie('truck');playState();
// Recorded Garden checkpoints, downsampled in the original log every 50 updates.
const initial=sceneData('garden','original',100)[4];
const x=t=>50+790*t/6000,y=v=>183-164*v;
const colors=['#263041','#cd7027','#007d80'];
const values=r=>[r[1],r[2],r[3]/initial];
const label=(x,y,str,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="#51616b" font-size="14">'+str+'</text>';
const trace=training.map(r=>[...r]);
trace.splice(91,0,[4501,trace[90][1],null,583479]);
let chart='<rect x="'+x(4501)+'" y="15" width="198" height="168" fill="#daeeee"/>';
for(let q=0;q<=1;q+=.25){
 chart+='<path d="M50 '+y(q)+'H840" stroke="#dae2e6"/>'+label(43,y(q)+5,Math.round(q*100)+'%','end');
}
for(let i=0;i<=6000;i+=1500)chart+=label(x(i),205,num(i));
chart+=label(x(5240),44,'Exact-K');
// Keep the wider Active line visible beneath both dashed curves.
for(const i of [2,1,0]){
 const coords=trace.filter(r=>r[1+i]!=null).map(r=>x(r[0])+','+y(values(r)[i])).join(' ');
 chart+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="'+[2.6,2.5,4.6][i]+'" stroke-linejoin="round" stroke-dasharray="'+['7 5','6 8','none'][i]+'" points="'+coords+'"/>';
}
$('plot').innerHTML=chart+'<g id="marker"></g>';
function readChart(){
 const row=trace[+$('steps').value],cx=x(row[0]);
 $('iter').textContent='Step '+num(row[0]);
 $('marker').innerHTML='<path d="M'+cx+' 15V183" stroke="#61707b"/>'+values(row).map((v,i)=>v===null?'':'<circle cx="'+cx+'" cy="'+y(v)+'" r="4.5" stroke="white" fill="'+colors[i]+'"/>').join('');
 $('reading').textContent=values(row).map((v,i)=>['Target','Expected','Active'][i]+' '+(v===null?'—':(100*v).toFixed(2)+'%')).join('   ·   ')+'   ·   '+num(row[3])+' active Gaussians';
}
$('steps').oninput=readChart;readChart();
options('scene',Object.entries(scenes),'garden');
options('base',['gt','original','ghap','pup','refine','rap','maskgaussian'].map(m=>[m,methods[m]]),'original');
let retention=10,version=0;
function showImages(){
 const s=$('scene').value,m=$('base').value,k=retention;
 const token=++version;
 const matched=m==='maskgaussian';
 const names=matched?['maskgaussian','maskgaussian_pbes']:[m+(m==='gt'?'':m==='original'?100:k),'method'+k];
 const images=names.map(name=>{const im=new Image();im.src='assets/'+s+'-'+name+'.webp';return im});
 Promise.all(images.map(im=>im.decode())).then(()=>{
  if(token!==version)return;
  $('left').src=images[0].src;$('right').src=images[1].src;
  $('lefttag').textContent=methods[m];$('righttag').textContent=matched?methods.maskgaussian_pbes:'PBES-GS · '+k+'%';
  const v=matched?sceneData(s,'maskgaussian_pbes',0):sceneData(s,'method',k);
  $('scores').innerHTML=[scenes[s],v[0].toFixed(3)+' dB',v[1].toFixed(3),v[2].toFixed(3),num(v[4])].map((val,i)=>'<div>'+[matched?methods.maskgaussian_pbes:'PBES-GS','PSNR ↑','SSIM ↑','LPIPS ↓','Gaussians'][i]+'<b>'+val+'</b></div>').join('');
 }).catch(()=>{if(token===version)$('scores').textContent='Preview unavailable for this selection.'});
}
function changeScene(){
 const custom=group($('scene').value)==='custom';
 if(custom)retention=10;
 const matched=$('base').value==='maskgaussian';
 $('ratios').previousElementSibling.textContent=matched?'Matched count':'PBES-GS retention';
 if(matched)$('ratios').textContent=num(sceneData($('scene').value,'maskgaussian',0)[4])+' Gaussians';
 else tabs('ratios',(custom?[10]:ratios).map(k=>[k,k+'%']),retention,k=>{retention=k;showImages()});
 showImages();
}
$('divider').oninput=()=>$('wipe').style.setProperty('--pos',$('divider').value+'%');
$('scene').onchange=changeScene;$('base').onchange=changeScene;changeScene();
// Average scenes equally. Matched-count variants and vanilla 3DGS never enter the five-method rankings.
const headers=['Method','PSNR ↑','SSIM ↑','LPIPS ↓','FPS ↑','Num (M)'];
const fields=['method','psnr_db','ssim','lpips','fps','gaussians'];
let sort=-1,dir=1,download=[];
function display(id,list,mode){
 const sortable=mode==='main';
 const compare=list.filter(r=>!sortable||r.m!=='original');
 const ranked=compare[0].v.map((_,j)=>[...new Set(compare.map(r=>r.v[j]).filter(v=>v!=null))].sort((a,b)=>j===2?a-b:b-a));
 const columns=mode==='ab'?['Configuration',...headers.slice(1,4)]:headers;
 const head=columns.map((name,j)=>'<th scope="col" '+(sortable&&sort===j?'aria-sort="'+(dir===1?'ascending':'descending')+'"':'')+'>'+(sortable?'<button data-index="'+j+'">'+name+(sort===j?(dir===1?' ▴':' ▾'):'')+'</button>':name)+'</th>').join('');
 if(sortable&&sort>=0)list.sort((a,b)=>dir*(sort===0?a.name.localeCompare(b.name):a.v[sort-1]-b.v[sort-1]));
 const body=list.map(r=>'<tr class="'+(r.m==='method'?'ours':'')+'"><td>'+r.name+'</td>'+r.v.map((v,j)=>{
  if(v===null)return '<td>—</td>';
  let rank=ranked[j].indexOf(v)+1;
  const color=j<4&&compare.includes(r)?(sortable?'rank'+rank:rank===1?'win':''):'';
  return '<td class="'+color+'">'+(j===4?v/1e6:v).toFixed(j===3?1:3)+'</td>';
 }).join('')+'</tr>').join('');
 $(id).innerHTML='<thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody>';
}
function table(){
 const ds=$('dataset').value,scene=$('which').value,k=+$('budget').value;
 const items=data.filter(r=>r.ds===ds&&(scene==='all'||scene===r.scene));
 const aggregate=m=>{
  const group=items.filter(r=>r.m===m&&(r.k===k||r.k===0||r.k===100));
  return {name:methods[m],m,v:group[0].v.map((_,i)=>group.some(r=>r.v[i]==null)?null:group.reduce((a,r)=>a+r.v[i],0)/group.length)};
 };
 const main=['original','ghap','pup','refine','rap','method'].map(aggregate);
 const pair=['maskgaussian','maskgaussian_pbes'].map(aggregate);
 display('resultsTable',main,'main');display('matched',pair,'pair');
 $('scope').textContent=(scene==='all'?'Equal-weight mean over '+new Set(items.map(r=>r.scene)).size+' scenes. ':'Mean quality across test views. ')+'3DGS is the unpruned reference. Num is the Gaussian count in millions.';
 download=[['dataset','scene','comparison','target_percent',...fields],...[...main,...pair].map(r=>[datasets[ds],scenes[scene]||'Mean',pair.includes(r)?'matched count':r.m==='original'?'reference':'budget',pair.includes(r)?'':r.m==='original'?100:k,r.name,...r.v])];
}
$('resultsTable').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 const j=+b.dataset.index;dir=j===sort?-dir:j===3||j===0?1:-1;sort=j;table();
};
function resetTable(){
 const d=$('dataset').value;
 options('which',[['all','Dataset mean'],...Object.entries(scenes).filter(([s])=>group(s)===d)]);
 options('budget',(d==='custom'?[10]:ratios).map(k=>[k,k+'%']),10);table();
}
options('dataset',Object.entries(datasets));$('dataset').onchange=resetTable;
$('which').onchange=$('budget').onchange=table;resetTable();
$('csv').onclick=()=>{
 const url=URL.createObjectURL(new Blob([download.map(r=>r.join(',')).join('\r\n')],{type:'text/csv'}));
 const a=document.createElement('a');a.href=url;a.download=['PBES-GS',$('dataset').value,$('which').value,$('budget').value].join('-')+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
};
const ablNames=['Without both designs','Without exact-K selection','Without progressive budgeting','PBES-GS'];
function ablate(ds){
 display('ab',ablations.filter(a=>a[0]===ds).map(([,key,...v])=>({name:ablNames[+key[1]],m:key==='A3'?'method':key,v})),'ab');
}
tabs('abtabs',Object.entries(datasets).slice(0,3),'mip360',ablate);ablate('mip360');
$('copy').onclick=async()=>{
 let done=true;
 try{await navigator.clipboard.writeText($('entry').textContent)}
 catch{const range=document.createRange();range.selectNodeContents($('entry'));getSelection().removeAllRanges();getSelection().addRange(range);done=document.execCommand('copy')}
 $('copy').textContent=done?'Copied':'Select and copy';setTimeout(()=>$('copy').textContent='Copy BibTeX',2000);
};

if($('code')&&$('source'))$('code').onclick=e=>{e.preventDefault();$('source').showModal()};
if($('close')&&$('source'))$('close').onclick=()=>$('source').close();
// Keep the original five destinations available throughout the page.
const menu=$('menu'), mast=$('mast');
const destinations=Array.from($('links').querySelectorAll('a'));
function toggleMenu(open){
  menu.setAttribute('aria-expanded',String(open));
  mast.classList.toggle('opened',open);
}
menu.onclick=()=>toggleMenu(!mast.classList.contains('opened'));
document.addEventListener('click',e=>{if(!menu.contains(e.target))toggleMenu(false)});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&mast.classList.contains('opened')){toggleMenu(false);menu.focus()}
});
function markSection(){
  const active=destinations.filter(a=>document.querySelector(a.hash).getBoundingClientRect().top<=120).pop();
  const atEnd=window.innerHeight+scrollY>=document.documentElement.scrollHeight-3;
  for(const link of destinations){
    if(link===(atEnd?destinations.at(-1):active))link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('scroll',markSection,{passive:true});
window.addEventListener('resize',markSection);
markSection();
