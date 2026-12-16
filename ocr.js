/* 端末内の文字認識（PaddleOCR PP-OCRv5 mobile + ONNX Runtime Web）。写真は外に送らない。 */
const OCR=(()=>{
const ORT='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/',HF='https://huggingface.co/PaddlePaddle/';
const F={det:[HF+'PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/inference.onnx',4826518],rec:[HF+'PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622/inference.onnx',16534782],yml:[HF+'PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622/inference.yml',148345],mjs:[ORT+'ort-wasm-simd-threaded.mjs',24618],wasm:[ORT+'ort-wasm-simd-threaded.wasm',11246032],js:[ORT+'ort.wasm.min.js',49026]};
const TOTAL=Object.values(F).reduce((a,f)=>a+f[1],0),BOX='ocr-v1';
let ready=null;
const open=()=>caches.open(BOX).catch(()=>null);
async function has(){const c=await open();if(!c)return false;for(const f of Object.values(F))if(!await c.match(f[0]))return false;return true}
async function grab([url,size],tick,signal){
 const c=await open(),hit=c&&await c.match(url);if(hit){tick(size);return hit.arrayBuffer()}
 const r=await fetch(url,{signal});if(!r.ok)throw{code:'model'};
 const rd=r.body.getReader(),parts=[];let n=0;for(;;){const{done,value}=await rd.read();if(done)break;parts.push(value);n+=value.length;tick(value.length)}
 if(n!==size)throw{code:'model'};
 const b=new Blob(parts);if(c)await c.put(url,new Response(b,{headers:{'content-type':/js$/.test(url)?'text/javascript':/wasm$/.test(url)?'application/wasm':'application/octet-stream'}})).catch(()=>{});return b.arrayBuffer();
}
async function load(prog,signal){
 let got=0;const tick=n=>{got+=n;prog?.(Math.min(1,got/TOTAL))},b={};
 for(const k in F)b[k]=await grab(F[k],tick,signal);
 if(!window.ort)await new Promise((ok,no)=>{const s=document.createElement('script');s.crossOrigin='anonymous';s.src=F.js[0];s.onload=ok;s.onerror=()=>no({code:'model'});document.head.append(s)});
 ort.env.wasm.numThreads=1;ort.env.wasm.wasmBinary=b.wasm;ort.env.wasm.wasmPaths=ORT;
 const o={executionProviders:['wasm']},det=await ort.InferenceSession.create(b.det,o),rec=await ort.InferenceSession.create(b.rec,o);
 const y=new TextDecoder().decode(b.yml).split('\n'),i=y.findIndex(l=>/^\s*character_dict:/.test(l)),dict=[''];
 for(let j=i+1;j<y.length;j++){const m=/^\s*- (.*)$/.exec(y[j]);if(!m)break;let v=m[1];if(/^'.*'$/.test(v))v=v.slice(1,-1).replace(/''/g,"'");else if(/^".*"$/.test(v))try{v=JSON.parse(v)}catch{}dict.push(v)}
 dict.push(' ');return{det,rec,dict};
}
const cv=(w,h)=>Object.assign(document.createElement('canvas'),{width:Math.max(1,Math.round(w)),height:Math.max(1,Math.round(h))});
const ctx=c=>c.getContext('2d',{willReadFrequently:true});
function tensor(c,mean,std){const{width:w,height:h}=c,d=ctx(c).getImageData(0,0,w,h).data,n=w*h,a=new Float32Array(n*3);for(let i=0;i<n;i++)for(let k=0;k<3;k++)a[k*n+i]=(d[i*4+2-k]/255-mean[k])/std[k];return new ort.Tensor('float32',a,[1,3,h,w])}
async function boxes(m,src){
 const k=Math.min(1,1280/Math.max(src.width,src.height)),w=Math.max(32,Math.round(src.width*k/32)*32),h=Math.max(32,Math.round(src.height*k/32)*32),c=cv(w,h);ctx(c).drawImage(src,0,0,w,h);
 const out=(await m.det.run({[m.det.inputNames[0]]:tensor(c,[.485,.456,.406],[.229,.224,.225])}))[m.det.outputNames[0]].data;
 const seen=new Uint8Array(w*h),st=new Int32Array(w*h),res=[];
 for(let s=0;s<w*h;s++){if(seen[s]||out[s]<=.3)continue;let n=0,top=0,sum=0,x0=w,x1=0,y0=h,y1=0,sx=0,sy=0,sxx=0,sxy=0;st[top++]=s;seen[s]=1;
  while(top){const p=st[--top],x=p%w,y=(p-x)/w;n++;sum+=out[p];sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
   for(const q of[x&&p-1,x<w-1&&p+1,y&&p-w,y<h-1&&p+w])if(q&&!seen[q]&&out[q]>.3){seen[q]=1;st[top++]=q}}
  const bw=x1-x0+1,bh=y1-y0+1;if(n<12||bh<4||sum/n<.6)continue;
  const v=sxx-sx*sx/n,sl=v?(sxy-sx*sy/n)/v:0,d=bw*bh*1.6/(2*(bw+bh));
  res.push({x:(x0-d)*src.width/w,y:(y0-d)*src.height/h,w:(bw+2*d)*src.width/w,h:(bh+2*d)*src.height/h,sl:sl*(src.height/h)/(src.width/w),long:bw>bh*5?bw:0});
 }
 return res;
}
async function line(m,src,b){
 const h=48,w=Math.min(1600,Math.max(48,Math.ceil(b.w*h/b.h/8)*8)),c=cv(w,h),g=ctx(c);g.fillStyle='#fff';g.fillRect(0,0,w,h);g.imageSmoothingQuality='high';g.drawImage(src,b.x,b.y,b.w,b.h,0,0,Math.min(w,b.w*h/b.h),h);
 const r=(await m.rec.run({[m.rec.inputNames[0]]:tensor(c,[.5,.5,.5],[.5,.5,.5])}))[m.rec.outputNames[0]],[,T,C]=r.dims,d=r.data;
 let last=0,t='',s=0,n=0,lo=1;for(let i=0;i<T;i++){let bi=0,bv=-1;for(let j=0,o=i*C;j<C;j++)if(d[o+j]>bv){bv=d[o+j];bi=j}if(bi&&bi!==last){t+=m.dict[bi]??'';s+=bv;n++;if(bv<lo)lo=bv}last=bi}
 return{text:t.trim(),score:n?s/n:0,lo};
}
async function read(img,{prog,step,signal}={}){
 const stop=()=>{if(signal?.aborted)throw{code:'cancelled'}};
 ready??=load(prog,signal).catch(e=>{ready=null;throw e});const m=await ready;stop();step?.(0);
 let k=Math.min(1,2600/Math.max(img.width,img.height)),src=cv(img.width*k,img.height*k);ctx(src).drawImage(img,0,0,src.width,src.height);
 let bs=await boxes(m,src);stop();
 const sl=bs.filter(b=>b.long).sort((a,b)=>a.sl-b.sl),a=sl.length?Math.atan(sl[sl.length>>1].sl):0;
 if(Math.abs(a)>.006&&Math.abs(a)<.6){const W=src.width,H=src.height,cs=Math.abs(Math.cos(a)),sn=Math.abs(Math.sin(a)),r=cv(W*cs+H*sn,W*sn+H*cs),g=ctx(r);g.fillStyle='#fff';g.fillRect(0,0,r.width,r.height);g.translate(r.width/2,r.height/2);g.rotate(-a);g.drawImage(src,-W/2,-H/2);src=r;bs=await boxes(m,src)}
 const out=[];let i=0;for(const b of bs){stop();const t=await line(m,src,b);if(t.text&&t.score>.5)out.push({...b,...t});step?.(++i/bs.length);if(i%4===0)await new Promise(r=>setTimeout(r))}
 out.sort((p,q)=>p.y-q.y);out.src=src;out.m=m;return out;
}
/* 行の並びから英単語と意味を組み合わせる */
const JP=/[ぁ-んァ-ヶ一-龠々]/,POS='動名形副前接代助他自句熟間';
const enOf=t=>{t=t.replace(/’/g,"'").replace(/^[^A-Za-z]+/,m=>/[\[/]/.test(m)?'\u0000':'').replace(/\s*[\[/(（].*$/,'').replace(/[\s·.,:;~〜～…]+$/,m=>/[.]/.test(m)?'.':'').trim();
 const w=t.split(/\s+/);return /^[A-Za-z][A-Za-z' -]*$/.test(t)&&t.length>1&&w.length<6&&!(w.length>2&&/^[A-Z]/.test(t))&&!/^(section|unit|chapter|lesson|part|page|level|step|day|week|stage|track|check|review|test)$/i.test(w[0])?t:''};
const jaOf=t=>{if(!JP.test(t)||/[。？！]/.test(t)||t.length>44)return'';
 let p;do{p=t;t=t.replace(/^[\s　·・□■●◆①-⑳\d.．]+/,'').replace(new RegExp('^[\\[【〔<〈(（]['+POS+'詞・]{1,4}[\\]】〕>〉)）]'),'').replace(new RegExp('^['+POS+'](?=[\\s　.:：~〜～])[\\s　.:：]*'),'')}while(p!==t);
 return t.replace(/[〜~]/g,'～').replace(/\s*[,，]\s*/g,'、').trim()};
/* いくつも並んだ意味から、先頭の（いちばん主な）1つだけを残す */
const mainOf=t=>{const all=t;
 t=t.replace(/[（(〔【［\[《〈][^）)〕】］\]》〉]*[）)〕】］\]》〉]/g,'').replace(/[（(〔【［\[《〈].*$/,'').replace(/^[\s①-⑳❶-❿\d.．、]+/,'');
 const n=s=>(s.match(/[ぁ-んァ-ヶ一-龠々]/g)||[]).length;let out='';
 for(const p of t.split(/([、，,；;／/。①-⑳❶-❿|｜]|\s+|[・·](?![ァ-ヶ])|\d[.．)])/)){if(/^\s+$/.test(p)?n(out)>1&&!/[をにとがはでへも]$/.test(out):n(out)&&/^([、，,；;／/。①-⑳❶-❿|｜・·]|\d[.．)])$/.test(p))break;out=/^[、，,；;／/。①-⑳❶-❿|｜・·]$|^\d[.．)]$/.test(p)?'':out+p}
 out=out.replace(/[\s\-‐‑–—−=＝:：…・·]+$/,'').replace(/^[\s\-‐‑–—−=＝:：・·]+/,'').trim();return n(out)?out:all};
function pair(L,W){
 /* ページの半分以上に「動 」などの品詞が付いていれば、すき間なく読まれた品詞も外す */
 const P=new RegExp('^['+POS+'][\\s　.:：]'),G=new RegExp('^(['+POS+'])(?=[^\\s　])'),ja=L.filter(l=>jaOf(l.text));
 if(ja.length>3&&ja.filter(l=>P.test(l.text)).length*2>=ja.length)L=L.map(l=>jaOf(l.text)?{...l,text:l.text.replace(G,'$1 ')}:l);
 const E=[],J=[];
 for(const l of L){const o={...l,cy:l.y+l.h/2},m=JP.test(l.text)&&/^([^A-Za-z]*[A-Za-z][A-Za-z'’ -]*?)\s*(?:[\[/].*?[\]/])?\s*((?:[~〜～(（【〔①-⑳]|[ぁ-んァ-ヶ一-龠]).*)$/.exec(l.text),me=m&&enOf(m[1]),mj=me&&jaOf(m[2]);
  if(mj){E.push({...o,en:me,ja:mj,ok:l.lo});continue}
  const j=jaOf(l.text);if(j){J.push({...o,t:j});continue}
  const e=!JP.test(l.text)&&enOf(l.text);if(e)E.push({...o,en:e})}
 for(const j of J){let best=null,bc=14;for(const e of E){if(e.ja)continue;const h=e.h,dx=j.x-(e.x+e.w),dy=(j.cy-e.cy)/h;let c=99;
   if(Math.abs(dy)<.75&&dx>-h*.5)c=Math.max(0,dx/h)*.3+Math.abs(dy);
   else if(dy>.4&&dy<4&&j.x>e.x-2*h&&j.x<e.x+Math.max(e.w,4*h))c=dy+Math.abs(j.x-e.x)/h*.3+.5;
   if(c<bc){bc=c;best=e}}
  if(best)(best.c??=[]).push([bc,j])}
 for(const e of E)if(e.c){e.c.sort((a,b)=>a[0]-b[0]);let j=e.c[0][1],t=j.t;e.ok=Math.min(e.lo,j.lo);
  for(;;){const n=e.c.map(x=>x[1]).find(k=>k.y>j.y+j.h*.5&&k.y<j.y+j.h*1.7&&Math.abs(k.x-j.x)<j.h&&k.h>j.h*.8&&k.h<j.h*1.25&&!L.some(l=>l.cy!==0&&l.y>j.y+3&&l.y<k.y-3&&Math.abs(l.x-j.x)<j.h*2));if(!n)break;t+=(/[、,]$/.test(t)?'':'、')+n.t;e.ok=Math.min(e.ok,n.lo);j=n}e.ja=t}
 const hs=E.filter(e=>e.ja).map(e=>e.h).sort((a,b)=>a-b),mh=hs[hs.length>>1]||0;
 const R=E.filter(e=>e.ja?e.h>mh*.6:mh&&e.h>mh*.88);
 const xs=R.map(e=>e.x).sort((a,b)=>a-b);let cut=1e9,g=W*.22;for(let i=2;i<=xs.length-2;i++)if(xs[i]-xs[i-1]>g){g=xs[i]-xs[i-1];cut=(xs[i]+xs[i-1])/2}
 return R.sort((a,b)=>(a.x>cut)-(b.x>cut)||a.y-b.y).map(e=>({en:e.en,ja:mainOf(e.ja||''),low:!e.ja||e.ok<.7}));
}
async function prep(prog,signal){let g=0;for(const k in F)await grab(F[k],n=>{g+=n;prog(Math.min(1,g/TOTAL))},signal);const ok=await has();if(!ok)throw{code:'model'}}
/* 赤い文字だけを黒、ほかを白にした画像を作る。照明の色と明るさは、場所ごとの紙の色を基準に打ち消す */
function redOnly(src){
 const w=src.width,h=src.height,d=ctx(src).getImageData(0,0,w,h).data,B=48,gw=Math.ceil(w/B),gh=Math.ceil(h/B),pr=new Float32Array(gw*gh),pk=new Float32Array(gw*gh);
 for(let y=0;y<gh;y++)for(let x=0;x<gw;x++){const v=[];for(let j=Math.max(0,(y-1)*B);j<Math.min(h,(y+2)*B);j+=6)for(let i=Math.max(0,(x-1)*B);i<Math.min(w,(x+2)*B);i+=6){const p=(j*w+i)*4;if(d[p]<254||d[p+2]<254)v.push([d[p],d[p]/Math.max(1,d[p+1])])}
  if(!v.length){pr[y*gw+x]=255;pk[y*gw+x]=1;continue}v.sort((a,b)=>a[0]-b[0]);pr[y*gw+x]=v[v.length*.8|0][0];const u=v.slice(v.length>>1).map(a=>a[1]).sort((a,b)=>a-b);pk[y*gw+x]=u[u.length>>1]}
 const red=new Float32Array(w*h),out=cv(w,h),g=ctx(out),im=g.createImageData(w,h);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=y*w+x,p=i*4,c=(y/B|0)*gw+(x/B|0),R=d[p],G=d[p+1]*pk[c],q=Math.max(0,Math.min(1,(R-G)/(pr[c]*.45)))*(R>G*1.25?1:0);red[i]=q;const t=255-Math.round(235*Math.min(1,q*1.15));im.data[p]=im.data[p+1]=im.data[p+2]=t;im.data[p+3]=255}
 g.putImageData(im,0,0);return{red,can:out,w,h};
}
/* いつもの単語帳（左の青い枠に英単語、右の段に赤字の意味）専用の読み取り */
async function book(L,signal){
 const{src,m}=L,num=L.filter(l=>/^\D{0,2}\d{3,4}$/.test(l.text));
 let H=L.filter(l=>!JP.test(l.text)&&!/[\[\]/]/.test(l.text)).map(l=>({...l,en:enOf(l.text),cy:l.y+l.h/2})).filter(l=>l.en&&num.some(n=>n.y<l.y&&l.y-n.y<l.h*2&&n.x<l.x+l.w&&n.x+n.w>l.x-l.h));
 if(!H.length)return null;
 const med=a=>a.sort((x,y)=>x-y)[a.length>>1],hh=med(H.map(l=>l.h)),hx=med(H.map(l=>l.x));H=L.filter(l=>!JP.test(l.text)).map(l=>H.find(q=>q.x===l.x&&q.y===l.y)||{...l,en:enOf(l.text),cy:l.y+l.h/2}).filter(l=>l.en&&l.h>hh*.7&&(num.some(n=>n.y<l.y&&l.y-n.y<l.h*2&&n.x<l.x+l.w&&n.x+n.w>l.x-l.h)||Math.abs(l.x-hx)<hh));
 H.sort((a,b)=>a.y-b.y);const gaps=H.slice(1).map((l,i)=>l.y-H[i].y).filter(g=>g>hh),row=gaps.length?med(gaps):hh*3.2,ch=hh*.62;
 const{red,can,w,h}=redOnly(src),seen=new Uint8Array(w*h),st=[],C=[];
 for(let s=0;s<w*h;s++){if(seen[s]||red[s]<.45)continue;let n=0,x0=w,x1=0,y0=h,y1=0;st.push(s);seen[s]=1;
  while(st.length){const p=st.pop(),x=p%w,y=(p-x)/w;n++;if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;for(const q of[x&&p-1,x<w-1&&p+1,y&&p-w,y<h-1&&p+w])if(q&&!seen[q]&&red[q]>=.45){seen[q]=1;st.push(q)}}
  if(n>ch*ch*.012&&y1-y0<ch*2&&x1-x0<ch*9)C.push({x0,x1:x1+1,y0,y1:y1+1,n})}
 C.sort((a,b)=>a.x0-b.x0);const S=[];
 for(const c of C){const s=S.filter(s=>c.x0-s.x1<ch*.85&&c.y0<s.ey+ch*.35&&c.y1>s.ey-ch*.35).sort((a,b)=>b.x1-a.x1)[0];
  if(s){s.x1=Math.max(s.x1,c.x1);s.y0=Math.min(s.y0,c.y0);s.y1=Math.max(s.y1,c.y1);s.p.push(c)}else S.push(s0(c))
  const t=s||S[S.length-1],q=t.p.filter(k=>k.x1>t.x1-ch*1.6);t.ey=(Math.min(...q.map(k=>k.y0))+Math.max(...q.map(k=>k.y1)))/2}
 function s0(c){return{...c,p:[c],ey:(c.y0+c.y1)/2}}
 for(let i=0;i<S.length;i++)for(let j=S.length-1;j>i;j--){const a=S[i],b=S[j];if(b.x0<a.x1+ch*.3&&b.x1>a.x0-ch*.3&&b.y0<a.y1&&b.y1>a.y0){a.x0=Math.min(a.x0,b.x0);a.x1=Math.max(a.x1,b.x1);a.y0=Math.min(a.y0,b.y0);a.y1=Math.max(a.y1,b.y1);a.p.push(...b.p);S.splice(j,1);j=S.length}}
 const R=[];
 for(const s of S){const sw=s.x1-s.x0,sh=s.y1-s.y0;if(sh<ch*.62&&sw<ch*.75||sw<ch*.3||sh<ch*.3)continue; /* ▶ などの小さな印 */
  const cy=(s.p[0].y0+s.p[0].y1)/2,e=H.filter(l=>l.x+l.w*.3<s.x0&&l.y-hh*.95<cy&&cy-l.y<row*.85).sort((a,b)=>b.y-a.y||b.x-a.x)[0];if(e)R.push({s,e,sw,sh})}
 if(!R.length)return null;
 for(const t of R){if(signal?.aborted)throw{code:'cancelled'};const{s}=t;let a=0;
  if(t.sw>ch*2.5){let n=0,X=0,Y=0,XX=0,XY=0;for(let y=s.y0;y<s.y1;y++)for(let x=s.x0;x<s.x1;x++)if(red[y*w+x]>=.45){n++;X+=x;Y+=y;XX+=x*x;XY+=x*y}const v=XX-X*X/n;a=v?Math.atan((XY-X*Y/n)/v):0;if(Math.abs(a)>.2)a=0}
  const th=Math.max(ch*.8,t.sh-Math.abs(Math.sin(a))*t.sw),pad=th*.22,c=cv(t.sw+pad*2,th+pad*2),g=ctx(c);g.fillStyle='#fff';g.fillRect(0,0,c.width,c.height);g.translate(c.width/2,c.height/2);g.rotate(-a);
  g.beginPath();g.rect(-t.sw,-t.sh/2-pad,t.sw*2,t.sh+pad*2);g.clip();g.drawImage(can,-(s.x0+s.x1)/2,-(s.y0+s.y1)/2);
  Object.assign(t,await line(m,c,{x:0,y:0,w:c.width,h:c.height}));t.text=t.text.replace(/[〜~]/g,'～').replace(/[\s、，,。.:：;；▶►・·\-]+$/,'').replace(/^[\s、，,。.:：;；▶►・·\-]+/,'')}
 return H.map(e=>{const a=R.filter(t=>t.e===e&&t.text).sort((p,q)=>p.s.y0-q.s.y0>ch?1:q.s.y0-p.s.y0>ch?-1:p.s.x0-q.s.x0);let ja='';a.forEach((t,i)=>{ja+=(i?/^[をにがはのとへで]{1,2}$/.test(a[i-1].text)?'～':'、':'')+t.text});
  return{en:e.en,ja,low:!ja||Math.min(e.lo,...a.map(t=>t.lo))<.6}});
}
async function words(img,o){const l=await read(img,o),b=await book(l,o?.signal);if(b)return b;return pair(l,Math.max(...l.map(b=>b.x+b.w),1))}
return{has,prep,read,pair,mainOf,redOnly,book,words,size:TOTAL};
})();
