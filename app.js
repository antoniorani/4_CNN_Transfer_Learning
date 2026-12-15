'use strict';
const $=id=>document.getElementById(id), say=(id,s)=>$(id).textContent=s, show=(id,b)=>$(id).hidden=!b;
const names=['Gato','Perro'], acts={relu:'ReLU',sigmoid:'Sigmoide',tanh:'Tanh',linear:'Lineal',softmax:'Softmax'}, choices=[8,16,32,64,128,256,512,1024];
const D=2048, fmt=n=>Number(n).toLocaleString('es-ES'), pct=n=>Number.isFinite(n)?(100*n).toFixed(1).replace('.',',')+' %':'—', dec=n=>Number.isFinite(n)?n.toFixed(3).replace('.',','):'—';
const random=a=>a[Math.floor(Math.random()*a.length)], nav=[...document.querySelectorAll('[data-step]')], pages=[...document.querySelectorAll('[data-page]')];
let source=null,page=0,busy=false,training=false,stopped=false,trained=false,model=null,opt=null,extractor=null,modelCfg=null,checked=false;
let layers=Array.from({length:5},()=>({units:null,activation:''})), logs=[], attempts=[], totalEpochs=8, rgbPixels=null,rgbChannel='rgb',pixel=[75,75],convPixels=null, testRecord=null, groups=null,cell=null,cellIndex=0;
function fail(e){say('globalError',e instanceof Error?e.message:String(e));show('globalError',true)}
function clearError(){show('globalError',false)}
function refreshNav(){
  nav.forEach((b,i)=>{b.disabled=busy||(!source&&i>0)||(i===5&&!trained);if(i===page)b.setAttribute('aria-current','step');else b.removeAttribute('aria-current')});
  $('prev').disabled=busy||page===0;$('next').disabled=busy||page===5||(!source&&page===0)||(page===4&&!trained);show('next',page!==5);
  say('footerHint',busy?'Operación en curso…':!source?'Carga los recursos para continuar.':page===4&&!trained?'Entrena al menos una época.':page===5?'Puedes volver a experimentar.':'');
}
async function work(fn){
  if(busy)return;
  busy=true;clearError();refreshNav();
  try{await fn()}catch(e){fail(e)}finally{busy=false;refreshNav()}
}
async function goto(i){
  if(busy||i<0||i>5||(!source&&i>0)||(i===5&&!trained))return;
  if(i>=4&&!validate(false)){await goto(3);validate(true);return}
  clearError();page=i;pages.forEach((p,j)=>p.hidden=i!==j);say('stepLabel','PASO '+(i+1)+' DE 6');$('stepProgress').style.width=(i+1)*100/6+'%';
  refreshNav();window.scrollTo({top:0,behavior:'instant'});const h=pages[i].querySelector('h1');h.tabIndex=-1;h.focus({preventScroll:true});
  if(i===1&&!$('augGallery').children.length)await work(otherAug);
  if(i===2&&!convPixels)await work(otherConv);
  if(i===3)renderNetwork();
  if(i===4)renderRun();
  if(i===5&&(!testRecord||!$('testImage').getAttribute('src')))await work(otherTest);
}
nav.forEach((b,i)=>b.onclick=()=>goto(i));$('prev').onclick=()=>goto(page-1);$('next').onclick=()=>goto(page+1);
async function fetchOK(path){const r=await fetch(path);if(!r.ok)throw Error('No se pudo cargar '+path+' (HTTP '+r.status+'). Comprueba los recursos o la conexión.');return r}
function cacheGet(map,key,load){if(!map.has(key)){const p=Promise.resolve().then(load);map.set(key,p);p.catch(()=>map.delete(key))}return map.get(key)}
function validateCatalog(cat){
  if(cat.manifest.feature_dim!==D||cat.manifest.architecture!=='InceptionV3'||cat.manifest.classes.join(',')!=='gato,perro')throw Error('Los recursos no corresponden a esta práctica.');
  for(const [s,n] of Object.entries({train:6000,validation:500,test:500})){
    const rows=cat.splits[s];if(!Array.isArray(rows)||rows.length!==n||rows.some(r=>![0,1].includes(r.label)||!r.image))throw Error('Catálogo incompleto: '+s);
  }
  return cat;
}
function groupTrain(rows){const g=new Map();for(const r of rows){if(!g.has(r.source_id))g.set(r.source_id,[]);g.get(r.source_id).push(r)}
  const a=[...g.values()].map(v=>v.sort((x,y)=>x.variant-y.variant)), c=a.filter(x=>x[0].label===0), d=a.filter(x=>x[0].label===1);
  if(c.length!==1000||d.length!==1000||a.some(v=>v.length!==3||v.some((r,i)=>r.variant!==i||r.label!==v[0].label)))throw Error('El conjunto de entrenamiento no contiene las variantes esperadas.');
  return c.flatMap((x,i)=>[x,d[i]]);
}
function floats(buf,n){if(buf.byteLength!==n*4)throw Error('Longitud de características incorrecta.');return new Float32Array(buf)}
function publicProvider(cat){
  const fcache=new Map(), icache=new Map(), urls=new Map();
  function fpack(p){return cacheGet(fcache,p,async()=>floats(await (await fetchOK('./assets/'+p+'.f32')).arrayBuffer(),cat.packs[p].rows*D))}
  function ipack(p){return cacheGet(icache,p,async()=>JSZip.loadAsync(await (await fetchOK('./assets/'+p+'.zip')).arrayBuffer()))}
  return {cat,groups:groupTrain(cat.splits.train),
    async feature(r){const v=await fpack(r.pack);return v.subarray(r.offset*D,(r.offset+1)*D)},
    image(r){return cacheGet(urls,r.image,async()=>{const a=await ipack(r.pack),entry=a.file(r.image);if(!entry)throw Error('Falta una fotografía.');return URL.createObjectURL(new Blob([await entry.async('uint8array')],{type:'image/jpeg'}))})},
    async graph(){return tf.loadGraphModel('./assets/model.json')},
    async verification(name){return (await fetchOK('./assets/'+name)).arrayBuffer()}
  };
}
// The original Colab archive can also be extracted unchanged in assets/.
async function originalProvider(){
  const manifest=await (await fetchOK('./assets/manifest.json')).json();
  const splits={};
  for(const s of ['train','validation','test']){
    const rows=await (await fetchOK('./assets/features/'+s+'.json')).json();
    splits[s]=rows.map(r=>({...r,split:s}));
    if(splits[s].some(r=>!Number.isInteger(r.row)||r.row<0||r.row>=rows.length))throw Error('Índice de características inválido: '+s);
  }
  const cat=validateCatalog({manifest,splits}),fcache=new Map();
  return {cat,groups:groupTrain(splits.train),
    async feature(r){
      const v=await cacheGet(fcache,r.split,async()=>floats(await (await fetchOK('./assets/features/'+r.split+'.f32')).arrayBuffer(),splits[r.split].length*D));
      return v.subarray(r.row*D,(r.row+1)*D);
    },
    image(r){return Promise.resolve('./assets/'+r.image)},
    graph(){return tf.loadGraphModel('./assets/model/model.json')},
    async verification(name){return (await fetchOK('./assets/verification/'+name)).arrayBuffer()}
  };
}
async function setSource(provider){
  source=provider;
  try{await gallery();say('dataStatus','Imágenes cargadas. Ya puedes explorar las categorías.');show('retryBox',false)}
  catch(e){source=null;throw e}
}
async function loadPublic(){
  say('dataStatus','Cargando las imágenes…');show('retryBox',false);
  try{
    const response=await fetch('./assets/catalog.json');
    if(response.ok){
      if(!window.JSZip)throw Error('No se pudo iniciar el lector de imágenes.');
      const cat=validateCatalog(await response.json());
      await setSource(publicProvider(cat));
    }else if(response.status===404){
      await setSource(await originalProvider());
    }else throw Error('No se pudo consultar el catálogo (HTTP '+response.status+').');
  }catch(e){source=null;$('gallery').replaceChildren();$('shuffle').disabled=true;say('dataStatus','No se han podido cargar los recursos de la práctica. Comprueba tu conexión y reintenta. Si el problema continúa, avisa al docente.');show('retryBox',true);console.error(e)}
}
$('retry').onclick=()=>work(loadPublic);
function imgFrom(url){return new Promise((res,rej)=>{const img=new Image();img.onload=()=>res(img);img.onerror=()=>rej(Error('No se pudo decodificar la imagen.'));img.src=url})}
async function rgbFor(r){const img=await imgFrom(await source.image(r)),c=document.createElement('canvas');c.width=c.height=150;const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(img,0,0,150,150);return ctx.getImageData(0,0,150,150)}
function previewGroups(){return source.groups.slice(0,200)}
async function gallery(){
  const box=$('gallery');box.replaceChildren();
  const pool=previewGroups(), picked=[];
  for(let label=0;label<2;label++){const a=pool.filter(g=>g[0].label===label);for(let k=0;k<4;k++){const i=Math.floor(Math.random()*a.length);picked.push(a.splice(i,1)[0][0])}}
  const urls=await Promise.all(picked.map(r=>source.image(r)));await Promise.all(urls.map(imgFrom));
  picked.forEach((r,i)=>{const b=document.createElement('button');b.type='button';b.className='photo-tile';const img=document.createElement('img');img.alt=names[r.label];img.src=urls[i];const label=document.createElement('span');label.textContent=names[r.label];b.append(img,label);b.onclick=()=>work(()=>inspect(r));box.append(b)});
  $('shuffle').disabled=false;
}
$('shuffle').onclick=()=>work(gallery);
async function inspect(r){rgbPixels=await rgbFor(r);pixel=[75,75];rgbChannel='rgb';show('rgbPanel',true);renderRGB();$('rgbPanel').scrollIntoView({block:'nearest'})}
function renderRGB(){
  if(!rgbPixels)return;
  const data=new Uint8ClampedArray(rgbPixels.data),ch={r:0,g:1,b:2}[rgbChannel];
  if(ch!==undefined)for(let i=0;i<data.length;i+=4)for(let j=0;j<3;j++)if(j!==ch)data[i+j]=0;
  const ctx=$('rgbCanvas').getContext('2d');ctx.putImageData(new ImageData(data,150,150),0,0);
  ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.strokeRect(pixel[0]-2,pixel[1]-2,5,5);ctx.strokeStyle='#132f32';ctx.strokeRect(pixel[0]-3,pixel[1]-3,7,7);
  const idx=4*(pixel[1]*150+pixel[0]);say('pixelCoord','Fila '+(pixel[1]+1)+' · columna '+(pixel[0]+1));
  $('channels').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.channel===rgbChannel)));
  const box=$('rgbValues');box.replaceChildren();['R','G','B'].forEach((v,j)=>{const x=rgbPixels.data[idx+j],row=document.createElement('div');row.className='rgb-value';const label=document.createElement('b');label.textContent=v;const track=document.createElement('div');track.className='rgb-track';const bar=document.createElement('i');bar.style.width=x/255*100+'%';bar.style.background=['#c94a4a','#38916c','#4a71b3'][j];track.append(bar);const val=document.createElement('strong');val.textContent=x;val.title='Normalizado: '+(x/127.5-1).toFixed(3);row.append(label,track,val);box.append(row)});
}
$('channels').querySelectorAll('button').forEach(b=>b.onclick=()=>{rgbChannel=b.dataset.channel;renderRGB()});
$('rgbCanvas').onpointerdown=e=>{const r=e.target.getBoundingClientRect();pixel=[Math.max(0,Math.min(149,Math.floor((e.clientX-r.left)*150/r.width))),Math.max(0,Math.min(149,Math.floor((e.clientY-r.top)*150/r.height)))];renderRGB()};
$('rgbCanvas').onkeydown=e=>{const d={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];if(!d)return;e.preventDefault();pixel=[Math.max(0,Math.min(149,pixel[0]+d[0])),Math.max(0,Math.min(149,pixel[1]+d[1]))];renderRGB()};
const kernels={identity:[0,0,0,0,1,0,0,0,0],edge:[-1,-1,-1,-1,8,-1,-1,-1,-1],blur:Array(9).fill(1/9),sharpen:[0,-1,0,-1,5,-1,0,-1,0],sobel:[-1,0,1,-2,0,2,-1,0,1]};
function convolve(a,w,h,k){const out=new Float32Array((w-2)*(h-2));for(let y=0;y<h-2;y++)for(let x=0;x<w-2;x++){let v=0;for(let dy=0;dy<3;dy++)for(let dx=0;dx<3;dx++)v+=a[(y+dy)*w+x+dx]*k[dy*3+dx];out[y*(w-2)+x]=v}return out}
function pool(a,w,h,kind){const nw=Math.floor(w/2),nh=Math.floor(h/2),out=new Float32Array(nw*nh);for(let y=0;y<nh;y++)for(let x=0;x<nw;x++){const i=y*2*w+x*2,vals=[a[i],a[i+1],a[i+w],a[i+w+1]];out[y*nw+x]=kind==='max'?Math.max(...vals):vals.reduce((s,v)=>s+v,0)/4}return out}
function paintGray(canvas,values,min,max){const ctx=canvas.getContext('2d'),img=ctx.createImageData(canvas.width,canvas.height);for(let i=0;i<values.length;i++){const v=Math.max(0,Math.min(255,Math.round(255*(values[i]-min)/Math.max(1e-6,max-min))));img.data.set([v,v,v,255],i*4)}ctx.putImageData(img,0,0)}
function renderConv(){
  if(!convPixels)return;const k=kernels[$('kernel').value],grid=$('kernelGrid');grid.replaceChildren();
  k.forEach(v=>{const s=document.createElement('span');s.textContent=v===1/9?'1/9':v;grid.append(s)});
  const g=new Float32Array(150*150);for(let i=0;i<g.length;i++)g[i]=.299*convPixels.data[i*4]+.587*convPixels.data[i*4+1]+.114*convPixels.data[i*4+2];
  const a=convolve(g,150,150,k),p=pool(a,148,148,$('pool').value);let min=0,max=255;
  if(['edge','sobel'].includes($('kernel').value)){min=Infinity;max=-Infinity;for(const v of a){min=Math.min(min,v);max=Math.max(max,v)}}
  paintGray($('convOriginal'),g,0,255);paintGray($('convMap'),a,min,max);paintGray($('poolMap'),p,min,max);
}
async function otherConv(){convPixels=await rgbFor(random(previewGroups())[0]);renderConv()}
$('otherConv').onclick=()=>work(otherConv);$('kernel').onchange=renderConv;$('pool').onchange=renderConv;
function renderCounts(){const n=+$('trainSize').value,a=+$('augmentation').value;say('trainSizeValue',fmt(n));$('trainSize').setAttribute('aria-valuetext',fmt(n)+' imágenes originales');say('trainCount',fmt(n*(1+a)));say('trainBreakdown',fmt(n)+' originales + '+fmt(n*a)+' variantes')}
async function otherAug(){
  const g=random(source.groups.slice(0,Math.min(200,+$('trainSize').value))),urls=await Promise.all(g.map(r=>source.image(r))),box=$('augGallery');box.replaceChildren();
  g.forEach((r,i)=>{const fig=document.createElement('figure'),im=document.createElement('img');im.src=urls[i];im.alt=names[r.label]+(r.variant?' transformado':' original');const caption=document.createElement('figcaption'),b=document.createElement('b');b.textContent=r.variant?'Variante '+r.variant:'Original · '+names[r.label];caption.append(b);if(r.transform){const t=r.transform;caption.append('Rotación '+Math.round(t.theta)+'° · zoom '+Number(t.zx).toFixed(2)+'×'+(t.flip_horizontal?' · reflejo':''))}fig.append(im,caption);box.append(fig)});
}
$('otherAug').onclick=()=>work(otherAug);
function cfg(){return {size:+$('trainSize').value,aug:+$('augmentation').value,layers:layers.slice(0,+$('layerCount').value).map(x=>({...x})),out:$('outputUnits').value?+$('outputUnits').value:null,outAct:$('outputActivation').value,epochs:+$('epochs').value}}
function errors(c){
  const out=[];
  c.layers.forEach((l,i)=>{if(!choices.includes(l.units))out.push(['units-'+i,'units-error-'+i,'Selecciona el número de neuronas.']);if(!l.activation)out.push(['act-'+i,'act-error-'+i,'Selecciona una función de activación.']);else if(!['relu','sigmoid','tanh','linear'].includes(l.activation))out.push(['act-'+i,'act-error-'+i,'En esta práctica reserva la activación de clasificación para la salida.'])});
  if(c.out!==1)out.push(['outputUnits','outputUnitsError',c.out===null?'Selecciona el número de neuronas.':'Para esta clasificación binaria con sigmoide necesitas una neurona de salida.']);
  if(c.outAct!=='sigmoid')out.push(['outputActivation','outputError',!c.outAct?'Selecciona una función de activación.':'La salida debe usar Sigmoide para representar P(perro).']);
  if(!Number.isInteger(c.epochs)||c.epochs<1||c.epochs>15)out.push(['epochs',null,'Elige entre 1 y 15 épocas.']);return out;
}
function validate(display=false){const e=errors(cfg());if(display)checked=true;
  if(checked){
    const fields=[...Array.from({length:+$('layerCount').value},(_,i)=>[['units-'+i,'units-error-'+i],['act-'+i,'act-error-'+i]]).flat(),['outputUnits','outputUnitsError'],['outputActivation','outputError'],['epochs',null]];
    for(const [id,error] of fields){const el=$(id),issue=e.find(x=>x[0]===id);if(issue){el.setAttribute('aria-invalid','true');if(error)el.setAttribute('aria-describedby',error)}else{el.removeAttribute('aria-invalid');el.removeAttribute('aria-describedby')}if(error){say(error,issue?issue[2]:'');show(error,!!issue)}}
    show('configError',!!e.length);if(display&&e.length){$(e[0][0]).focus();$(e[0][0]).scrollIntoView({block:'center'})}
  }return !e.length;
}
function units(){
  const box=$('units');box.replaceChildren();
  for(let i=0;i<+$('layerCount').value;i++){
    const row=document.createElement('div');row.className='layer-card';const heading=document.createElement('div');heading.className='layer-heading';const number=document.createElement('span');number.className='layer-index';number.textContent=String(i+1).padStart(2,'0');const title=document.createElement('h3');title.textContent='Capa oculta '+(i+1);heading.append(number,title);
    const fields=document.createElement('div');fields.className='layer-fields';
    for(const [label,id,error,opts,field] of [['Neuronas','units-'+i,'units-error-'+i,choices.map(n=>[n,n]),'units'],['Función de activación','act-'+i,'act-error-'+i,Object.entries(acts),'activation']]){
      const l=document.createElement('label');l.textContent=label;const sel=document.createElement('select');sel.id=id;sel.required=true;sel.setAttribute('aria-label',label+' de la capa '+(i+1));const p=new Option('Seleccionar…','');p.disabled=true;sel.add(p);opts.forEach(([v,t])=>sel.add(new Option(t,v)));sel.value=layers[i][field]??'';
      sel.onchange=()=>{layers[i][field]=field==='units'?+sel.value:sel.value;changed()};const msg=document.createElement('small');msg.id=error;msg.className='field-error';msg.hidden=true;l.append(sel,msg);fields.append(l);
    }row.append(heading,fields);box.append(row);
  }
}
// Original Keras InceptionV3, include_top=false; all layers frozen.
const FROZEN_PARAMS=21802784;
function paramSummary(p){
  return {trainable:p,frozen:FROZEN_PARAMS,total:p===null?null:FROZEN_PARAMS+p};
}
function renderParamSummary(p){
  const n=paramSummary(p), f=v=>v===null?'—':new Intl.NumberFormat('es-ES',{useGrouping:'always'}).format(v);
  for(const id of ['baseParamCount','baseTotal','frozenTotal'])say(id,f(n.frozen));
  for(const id of ['paramCount','headTotal','trainableTotal'])say(id,f(n.trainable));
  say('allParams',f(n.total));
  say('paramExplanation',p===null?'Selecciona las neuronas de todas las capas para calcular el total de parámetros.':'Solo entrenaremos '+new Intl.NumberFormat('es-ES',{minimumFractionDigits:2,maximumFractionDigits:2}).format(100*n.trainable/n.total)+' % de los parámetros de nuestra red. El resto permanece congelado.');
}
function params(c){const sizes=[D,...c.layers.map(x=>x.units),c.out];return sizes.some(x=>!Number.isInteger(x)||x<1)?null:sizes.slice(1).reduce((a,n,i)=>a+(sizes[i]+1)*n,0)}
function svg(tag,attr,txt){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attr).forEach(([k,v])=>n.setAttribute(k,v));if(txt!==undefined)n.textContent=txt;return n}

const inceptionStages=[
 {title:'Imagen RGB',short:'Entrada',shape:[150,150,3],size:71,depth:3,note:'La fotografía de entrada tiene tres canales (rojo, verde y azul). Antes de las convoluciones, los valores se normalizan.',rows:[['Imagen de entrada','150 × 150 × 3'],['Normalización','150 × 150 × 3']]},
 {title:'Convoluciones iniciales',short:'Inicio',shape:[35,35,64],size:49,depth:7,note:'Los primeros filtros y el max pooling reducen la resolución de la imagen. Se empieza a responder a patrones visuales sencillos.',rows:[['Conv 3 × 3 · paso 2','74 × 74 × 32'],['Conv 3 × 3','72 × 72 × 32'],['Conv 3 × 3','72 × 72 × 64'],['Max pooling 3 × 3 · paso 2','35 × 35 × 64']]},
 {title:'Fin del bloque inicial',short:'Inicio (II)',shape:[16,16,192],size:37,depth:12,note:'Antes de entrar en los módulos Inception, la red vuelve a reducir el tamaño espacial y aumenta el número de canales.',rows:[['Conv 1 × 1','35 × 35 × 80'],['Conv 3 × 3','33 × 33 × 192'],['Max pooling 3 × 3 · paso 2','16 × 16 × 192']]},
 {title:'Módulos mixed0–2',short:'Inception A',shape:[16,16,288],size:37,depth:18,note:'Tres módulos que combinan varias ramas de convolución y pooling. La resolución se mantiene, pero se amplía el número de canales.',rows:[['mixed0 · 4 ramas','16 × 16 × 256'],['mixed1 · 4 ramas','16 × 16 × 288'],['mixed2 · 4 ramas','16 × 16 × 288']]},
 {title:'Módulos mixed3–7',short:'Inception B',shape:[7,7,768],size:24,depth:25,note:'mixed3 reduce la resolución; mixed4 a mixed7 mantienen el tamaño y combinan filtros, entre ellos los de 1 × 7 y 7 × 1.',rows:[['mixed3 · reducción','7 × 7 × 768'],['mixed4','7 × 7 × 768'],['mixed5','7 × 7 × 768'],['mixed6','7 × 7 × 768'],['mixed7','7 × 7 × 768']]},
 {title:'Módulos mixed8–10',short:'Inception C',shape:[3,3,2048],size:16,depth:35,note:'mixed8 reduce la resolución a 3 × 3. Los dos últimos módulos combinan ramas para alcanzar 2.048 canales.',rows:[['mixed8 · reducción','3 × 3 × 1.280'],['mixed9','3 × 3 × 2.048'],['mixed10','3 × 3 × 2.048']]},
 {title:'Global Average Pooling',short:'Promedio global',shape:[2048],size:0,depth:0,note:'Cada uno de los 2.048 canales contiene 3 × 3 valores. Calculamos un promedio por canal y obtenemos 2.048 números, que se conectan a las capas densas.',rows:[['Promedio de los 9 valores de cada canal','2.048 valores']]}
];
function inceptionShape(s){return s.length===1?fmt(s[0])+' valores':s.map(fmt).join(' × ')}
function stageGraphic(stage){
  const picture=svg('svg',{viewBox:'0 0 120 102','aria-hidden':'true'});
  if(stage.shape.length===1){
    for(let i=0;i<9;i++)picture.append(svg('rect',{x:51,y:8+i*9,width:18,height:6,rx:2,fill:'#a2afbf'}));
    picture.append(svg('text',{x:80,y:49,'font-size':15,fill:'#66798c'},'…'));return picture;
  }
  const k=stage.size,d=stage.depth,x=(120-k-d)/2,y=(102-k-d*.58)/2+d*.58,t=stage===inceptionStages[0],front=t?'#dce7ed':'#b4dcd4',side=t?'#bacbd6':'#78b6a9',top=t?'#eaf1f4':'#e0f2ed',stroke=t?'#93a8b8':'#4c9185';
  picture.append(svg('path',{d:'M'+x+' '+y+'l'+d+' '+(-d*.58)+'h'+k+'l'+(-d)+' '+(d*.58)+'z',fill:top,stroke,'stroke-width':1}),svg('path',{d:'M'+(x+k)+' '+y+'l'+d+' '+(-d*.58)+'v'+k+'l'+(-d)+' '+(d*.58)+'z',fill:side,stroke,'stroke-width':1}),svg('rect',{x,y,width:k,height:k,fill:front,stroke,'stroke-width':1,rx:1}));
  for(let i=1;i<Math.min(5,Math.round(k/8));i++){let a=k*i/Math.min(5,Math.round(k/8));picture.append(svg('path',{d:'M'+(x+a)+' '+y+'v'+k+'M'+x+' '+(y+a)+'h'+k,stroke,'stroke-width':.45,opacity:.6,fill:'none'}))}
  return picture;
}
function stageTable(rows){const t=document.createElement('table');t.className='funnel-table';const head=t.createTHead().insertRow();['Operación / bloque','Dimensión de salida'].forEach(v=>{const th=document.createElement('th');th.textContent=v;head.append(th)});const body=t.createTBody();rows.forEach(row=>{const tr=body.insertRow();row.forEach(v=>tr.insertCell().textContent=v)});return t}
function selectStage(index){
  const stage=inceptionStages[index],box=$('funnelDetail');
  $('funnelStages').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
  const title=document.createElement('h3');title.textContent=stage.title;
  const note=document.createElement('p');note.textContent=stage.note;
  box.replaceChildren(title,note,stageTable(stage.rows));
}
function initFunnel(){
  const stages=$('funnelStages');stages.replaceChildren();
  inceptionStages.forEach((stage,i)=>{const b=document.createElement('button');b.type='button';b.className='funnel-stage'+(i===0||i===6?' stage-neutral':'');b.setAttribute('aria-pressed','false');
    const title=document.createElement('strong');title.textContent=stage.short;
    const dim=document.createElement('small');dim.textContent=inceptionShape(stage.shape);
    b.append(stageGraphic(stage),title,dim);b.onclick=()=>selectStage(i);stages.append(b);
  });
  $('funnelAll').replaceChildren(stageTable(inceptionStages.flatMap(s=>s.rows)));selectStage(3);
}
function renderNetwork(){
  const c=cfg(),p=params(c),vals=[D,...c.layers.map(l=>l.units),c.out],s=$('network');s.replaceChildren();
  say('headOverview',c.layers.length===0?'Sin capas ocultas · '+(c.out?fmt(c.out)+' de salida':'salida por configurar'):c.layers.length+' '+(c.layers.length===1?'capa oculta':'capas ocultas')+' · '+(c.layers.every(l=>l.units&&l.activation)&&c.out&&c.outAct?'configuradas':'por configurar'));say('epochValue',c.epochs);renderParamSummary(p);say('architecture',vals.map(n=>n??'?').join(' → '));
  show('heavyWarning',p!==null&&p*c.size*(1+c.aug)*c.epochs>10e9);
  const cols=vals.map((n,i)=>{const k=n===null?1:Math.min(n,7);return{x:60+i*600/(vals.length-1),ys:Array.from({length:k},(_,j)=>k===1?115:48+j*134/(k-1)),n}});
  cols.slice(0,-1).forEach((a,i)=>{const b=cols[i+1];if(a.n===null||b.n===null)return;a.ys.forEach(y=>b.ys.forEach(z=>s.append(svg('line',{x1:a.x,y1:y,x2:b.x,y2:z,stroke:'#a89bc9','stroke-opacity':.38,'stroke-width':.8}))))});
  cols.forEach((a,i)=>{const input=i===0,output=i===cols.length-1,fill=input?'#94a5b6':output?'#655098':'#7868ba';
    a.ys.forEach(y=>s.append(svg('circle',{cx:a.x,cy:y,r:a.n===null?14:8,fill:a.n===null?'#f8fafb':fill,stroke:a.n===null?'#9b8cbf':'#fff','stroke-dasharray':a.n===null?'4 3':'none','stroke-width':1.3})));
    if(a.n===null)s.append(svg('text',{x:a.x,y:120,'text-anchor':'middle','font-size':15},'?'));
    s.append(svg('text',{x:a.x,y:19,'text-anchor':'middle','font-size':15,'font-weight':650},input?'Entrada':output?'Salida':'Capa '+i),svg('text',{x:a.x,y:209,'text-anchor':'middle','font-size':15,'font-weight':700},a.n===null?'—':fmt(a.n)),svg('text',{x:a.x,y:228,'text-anchor':'middle','font-size':12},input?'Promedio global':acts[output?c.outAct:c.layers[i-1].activation]??'Pendiente'));
  });
}
function describe(c){return fmt(c.size*(1+c.aug))+' ejemplos · '+(c.layers.map(l=>(l.units??'?')+' '+(acts[l.activation]??'pendiente')).join(' / ')||'Sin capas ocultas')+' · '+(c.out??'?')+' '+(acts[c.outAct]??'pendiente')}
function renderRun(){const c=cfg();say('runConfig',describe(c)+' · '+c.epochs+' épocas')}
function dispose(){if(model){try{model.dispose()}catch{}model=null}if(opt){try{opt.dispose()}catch{}opt=null}trained=false;modelCfg=null}
function resetEval(){groups=null;cell=null;testRecord=null;$('testImage').removeAttribute('src');$('testResult').replaceChildren();$('probabilities').replaceChildren();$('evalProgress').value=0;say('evalStatus','Aún no has evaluado el modelo.');show('evalResults',false);show('cellExample',false);show('photoResult',false);$('userPhoto').value='';say('photoStatus','')}
function changed(){const c=cfg();if(modelCfg&&JSON.stringify(c)!==JSON.stringify(modelCfg)){dispose();resetMetrics(c);resetEval();say('trainStatus','Configuración modificada. Entrena de nuevo.')}renderCounts();renderNetwork();renderRun();if(checked)validate();refreshNav()}
for(const id of ['trainSize','augmentation','layerCount','outputUnits','outputActivation','epochs'])$(id).addEventListener(['epochs','trainSize'].includes(id)?'input':'change',()=>{if(id==='layerCount'){for(let i=+$('layerCount').value;i<layers.length;i++)layers[i]={units:null,activation:''};units()}changed()});
function makeModel(c){const m=tf.sequential(),all=[...c.layers,{units:c.out,activation:c.outAct}];all.forEach((l,i)=>m.add(tf.layers.dense({units:l.units,activation:l.activation,...(i===0?{inputShape:[D]}:{})})));const o=tf.train.adam(.001);m.compile({optimizer:o,loss:'binaryCrossentropy',metrics:['accuracy']});return [m,o]}
function selected(c){return source.groups.slice(0,c.size).flatMap(g=>g.slice(0,c.aug+1))}
async function tensors(rows,status){
  const x=new Float32Array(rows.length*D),y=new Float32Array(rows.length);
  for(let i=0;i<rows.length;i++){const f=await source.feature(rows[i]);if(f.length!==D)throw Error('Vector de características incompleto.');x.set(f,i*D);y[i]=rows[i].label;
    if(i%200===0){if(status)say('trainStatus','Preparando datos: '+fmt(i)+' / '+fmt(rows.length));await tf.nextFrame();if(stopped&&training)throw Error('Entrenamiento detenido durante la preparación.')}
  }return [tf.tensor2d(x,[rows.length,D]),tf.tensor2d(y,[rows.length,1])];
}
function drawChart(id,keys,accuracy){
  const s=$(id);s.replaceChildren();const left=48,right=385,top=14,bottom=205,max=accuracy?1:Math.max(1,Math.ceil(Math.max(0,...logs.flatMap(h=>keys.map(k=>h[k]).filter(Number.isFinite)))*2)/2),X=i=>left+i*(right-left)/Math.max(1,totalEpochs-1),Y=v=>bottom-v/max*(bottom-top);
  for(let i=0;i<=4;i++){const v=max*i/4,y=Y(v);s.append(svg('line',{x1:left,x2:right,y1:y,y2:y,stroke:'#e1e6ed'}),svg('text',{x:left-7,y:y+4,'text-anchor':'end','font-size':11},accuracy?Math.round(v*100)+'%':Number(v.toFixed(2)).toLocaleString('es-ES')))}
  [...new Set([1,Math.ceil(totalEpochs/2),totalEpochs])].forEach(n=>s.append(svg('text',{x:X(n-1),y:221,'text-anchor':'middle','font-size':11},n)));
  s.append(svg('text',{x:216,y:237,'text-anchor':'middle','font-size':11},'Épocas'));
  if(!logs.length){s.append(svg('text',{x:216,y:110,'text-anchor':'middle','font-size':13},'Esperando entrenamiento'));return}
  keys.forEach((k,i)=>{const pts=logs.map((h,j)=>[X(j),Y(h[k])]),color=i?'#6252a3':'#106d69';s.append(svg('polyline',{points:pts.map(p=>p.join(',')).join(' '),fill:'none',stroke:color,'stroke-width':2.6,'stroke-linejoin':'round'}));pts.forEach(([x,y])=>s.append(svg('circle',{cx:x,cy:y,r:2.6,fill:color})))});
}
function charts(){drawChart('accChart',['acc','valAcc'],true);drawChart('lossChart',['loss','valLoss'],false)}
function resetMetrics(c){logs=[];totalEpochs=c.epochs;$('trainProgress').value=0;$('trainProgress').max=c.epochs;['currentEpoch','trainAcc','valAcc','valLoss'].forEach(id=>say(id,'—'));charts()}
function renderMetrics(){const h=logs.at(-1);if(!h)return;say('currentEpoch',logs.length+' / '+totalEpochs);say('trainAcc',pct(h.acc));say('valAcc',pct(h.valAcc));say('valLoss',dec(h.valLoss));charts()}
function metric(o,...ks){for(const k of ks)if(Number.isFinite(o[k]))return o[k];return NaN}
function addAttempt(c){if(!logs.length)return;attempts.unshift({c,n:logs.length,h:logs.at(-1)});attempts=attempts.slice(0,8);show('historyPanel',true);const tb=$('history');tb.replaceChildren();attempts.forEach(a=>{const row=tb.insertRow();[describe(a.c),a.n,pct(a.h.acc),pct(a.h.valAcc),dec(a.h.valLoss)].forEach(v=>row.insertCell().textContent=v)})}
async function train(){
  if(!validate(false)){await goto(3);validate(true);return}if(!window.tf)throw Error('TensorFlow.js no está disponible. Recarga la página.');
  const c=cfg();training=true;stopped=false;dispose();resetEval();resetMetrics(c);$('start').disabled=true;$('stop').disabled=false;
  let tx,ty,vx,vy;
  try{
    say('trainStatus','Preparando los datos de entrenamiento…');await tf.ready();await tf.nextFrame();
    [tx,ty]=await tensors(selected(c),true);[vx,vy]=await tensors(source.cat.splits.validation,true);
    if(stopped)throw Error('Entrenamiento detenido.');
    [model,opt]=makeModel(c);modelCfg=c;
    const batches=Math.ceil(tx.shape[0]/32);say('trainStatus','Entrenando en '+tf.getBackend()+'…');
    await model.fit(tx,ty,{epochs:c.epochs,batchSize:32,shuffle:true,validationData:[vx,vy],yieldEvery:'batch',callbacks:{
      onBatchEnd:async(b)=>{if(stopped)model.stopTraining=true;$('trainProgress').value=Math.min(c.epochs,logs.length+(b+1)/batches);if(b%5===0)say('trainStatus','Época '+(logs.length+1)+' de '+c.epochs+' · lote '+(b+1)+' / '+batches)},
      onEpochEnd:async(e,o)=>{if(stopped)return;const h={acc:metric(o,'acc','accuracy','binaryAccuracy'),valAcc:metric(o,'val_acc','val_accuracy','val_binaryAccuracy'),loss:metric(o,'loss'),valLoss:metric(o,'val_loss')};if(!Object.values(h).every(Number.isFinite))throw Error('Métricas de entrenamiento no válidas.');logs.push(h);renderMetrics();$('trainProgress').value=e+1;say('trainStatus','Época '+(e+1)+' completada.');await tf.nextFrame()}
    }});
    trained=logs.length>0;if(trained){addAttempt(c);say('trainStatus',stopped?'Entrenamiento detenido. Los pesos actuales pueden incluir una época parcial.':'Entrenamiento terminado. Ya puedes evaluar tu modelo.')}else{dispose();say('trainStatus','Detenido antes de completar una época.')}
  }catch(e){dispose();say('trainStatus',stopped?'Entrenamiento detenido.':'No se pudo completar el entrenamiento.');if(!stopped)throw e}
  finally{[tx,ty,vx,vy].forEach(t=>t?.dispose());training=false;$('start').disabled=false;$('stop').disabled=true;refreshNav()}
}
$('start').onclick=()=>work(train);$('stop').onclick=()=>{if(training){stopped=true;if(model)model.stopTraining=true;$('stop').disabled=true;say('trainStatus','Deteniendo…')}};
function probability(vector){return tf.tidy(()=>model.predict(tf.tensor2d(vector,[1,D])).dataSync()[0])}
function showProbs(id,p){const box=$(id);box.replaceChildren();[1-p,p].forEach((v,i)=>{const row=document.createElement('div');row.className='prob-row'+((p>=.5?1:0)===i?' winner':'');const name=document.createElement('span');name.textContent=names[i];const track=document.createElement('div');track.className='prob-track';const bar=document.createElement('div');bar.style.width=Math.max(0,Math.min(100,v*100))+'%';track.append(bar);const val=document.createElement('span');val.textContent=pct(v);row.append(name,track,val);box.append(row)})}
async function predictRecord(r){const [v,url]=await Promise.all([source.feature(r),source.image(r)]),p=probability(v),winner=p>=.5?1:0;testRecord=r;$('testImage').src=url;$('testImage').alt='Imagen real: '+names[r.label];say('testResult','Etiqueta real: '+names[r.label]+' · '+(winner===r.label?'✓ Acierto':'✕ Error')+' · Predicción: '+names[winner]);showProbs('probabilities',p)}
async function otherTest(){if(!trained)return;const a=source.cat.splits.test.filter(r=>r!==testRecord);await predictRecord(random(a))}
$('nextTest').onclick=()=>work(otherTest);
async function evaluate(){
  if(!trained)return;$('evalProgress').value=0;show('evalResults',false);show('cellExample',false);say('evalStatus','Evaluando las 500 imágenes…');
  const rows=source.cat.splits.test,g=[[[],[]],[[],[]]];let correct=0;
  for(let start=0;start<rows.length;start+=64){
    const subset=rows.slice(start,start+64),vs=await Promise.all(subset.map(r=>source.feature(r))),x=new Float32Array(subset.length*D);vs.forEach((v,i)=>x.set(v,i*D));
    const probs=tf.tidy(()=>Array.from(model.predict(tf.tensor2d(x,[subset.length,D])).dataSync()));subset.forEach((r,i)=>{const pred=probs[i]>=.5?1:0;if(pred===r.label)correct++;g[r.label][pred].push(r)});
    $('evalProgress').value=start+subset.length;say('evalStatus',fmt(start+subset.length)+' / 500 imágenes evaluadas.');await tf.nextFrame();
  }
  groups=g;say('testAcc',pct(correct/rows.length));say('correctCount',fmt(correct));say('wrongCount',fmt(rows.length-correct));renderMatrix();show('evalResults',true);say('evalStatus','Evaluación completada.');
}
$('evaluate').onclick=()=>work(evaluate);
function renderMatrix(){const table=document.createElement('table');table.className='matrix-table';const h=table.createTHead().insertRow();['Real ↓ / Predicción →',...names].forEach(n=>{const th=document.createElement('th');th.textContent=n;h.append(th)});const body=table.createTBody();
  groups.forEach((row,i)=>{const tr=body.insertRow();const th=document.createElement('th');th.textContent=names[i];th.scope='row';tr.append(th);row.forEach((g,j)=>{const td=tr.insertCell(),b=document.createElement('button');b.textContent=fmt(g.length);b.disabled=!g.length;const a=g.length/250;b.style.background=i===j?'rgba(16,109,105,'+(.07+a*.82)+')':'rgba(186,84,63,'+(.07+a*.82)+')';if(a>.65)b.style.color='white';b.setAttribute('aria-label',names[i]+' predicho como '+names[j]+': '+g.length);b.onclick=()=>work(async()=>{cell=[i,j];cellIndex=0;await showCell()});td.append(b)})});$('matrix').replaceChildren(table)
}
async function showCell(){if(!groups||!cell)return;const [i,j]=cell,g=groups[i][j],r=g[cellIndex%g.length];await predictRecord(r);$('cellImage').src=await source.image(r);say('matrixDetail',names[i]+' → '+names[j]+' · '+(cellIndex%g.length+1)+' de '+g.length+' imágenes.');show('cellExample',true);$('nextCell').disabled=g.length<2}
$('nextCell').onclick=()=>work(async()=>{cellIndex++;await showCell()});
async function extract(graph,raw){
  const x=tf.tensor4d(raw,[1,150,150,3],'float32');let result;
  try{result=await graph.executeAsync(x);const t=Array.isArray(result)?result[0]:result instanceof tf.Tensor?result:Object.values(result)[0];if(t.size!==D)throw Error('La CNN no produjo 2.048 características.');return new Float32Array(await t.data())}
  finally{x.dispose();if(result)tf.dispose(result)}
}
async function getExtractor(){
  if(extractor)return extractor;say('photoStatus','Cargando y comprobando InceptionV3…');
  let graph;
  try{
    graph=await source.graph();
    const [rgb,ref]=await Promise.all([source.verification('example-0.rgb'),source.verification('example-0.f32')]);
    const actual=await extract(graph,Float32Array.from(new Uint8Array(rgb))),expected=floats(ref,D);
    let max=0,dot=0,a=0,b=0;for(let i=0;i<D;i++){max=Math.max(max,Math.abs(actual[i]-expected[i]));dot+=actual[i]*expected[i];a+=actual[i]**2;b+=expected[i]**2}
    if(!Number.isFinite(max)||max>.1||dot/Math.sqrt(a*b)<.999)throw Error('La comprobación numérica de InceptionV3 no ha pasado en este dispositivo.');
    extractor=graph;return graph;
  }catch(e){graph?.dispose();throw e}
}
let ownUrl=null;
async function photo(file){
  if(!trained)return;show('photoResult',false);
  try{
    const graph=await getExtractor();say('photoStatus','Procesando la fotografía con InceptionV3…');
    if(ownUrl)URL.revokeObjectURL(ownUrl);ownUrl=URL.createObjectURL(file);const im=await imgFrom(ownUrl),canvas=document.createElement('canvas');canvas.width=canvas.height=150;const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.fillStyle='#fff';ctx.fillRect(0,0,150,150);ctx.drawImage(im,0,0,150,150);const rgba=ctx.getImageData(0,0,150,150).data,raw=new Float32Array(150*150*3);
    for(let i=0,j=0;i<rgba.length;i+=4){raw[j++]=rgba[i];raw[j++]=rgba[i+1];raw[j++]=rgba[i+2]}
    const v=await extract(graph,raw),p=probability(v);$('photoImage').src=ownUrl;showProbs('photoProbs',p);show('photoResult',true);say('photoStatus','Predicción realizada con InceptionV3 y tu clasificador.')
  }catch(e){say('photoStatus','No se pudo procesar la fotografía. Puedes reintentar o usar el conjunto de prueba.');throw e}
}
$('userPhoto').onchange=()=>{const f=$('userPhoto').files[0];if(f){$('userPhoto').value='';work(()=>photo(f))}};
units();initFunnel();renderCounts();renderNetwork();renderRun();charts();refreshNav();work(loadPublic);
