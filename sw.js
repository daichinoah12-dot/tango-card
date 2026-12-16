const V='cards-ca4ef0d71b',F=['./','manifest.webmanifest','icon-512.png','ocr.js'];
addEventListener('install',e=>e.waitUntil(caches.open(V).then(c=>c.addAll(F.map(f=>new Request(f,{cache:'reload'})))).then(()=>skipWaiting())));
addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('cards-')&&x!==V).map(x=>caches.delete(x)))).then(()=>clients.claim())));
addEventListener('fetch',e=>{if(e.request.method!=='GET')return;
 if(e.request.url.startsWith('https://cdn.jsdelivr.net/npm/onnxruntime-web@'))return e.respondWith(caches.open('ocr-v1').then(c=>c.match(e.request.url)).then(r=>r||fetch(e.request)));
 if(new URL(e.request.url).origin!==location.origin)return;
 e.respondWith(caches.open(V).then(c=>c.match(e.request.mode==='navigate'?'./':e.request)).then(r=>r||fetch(e.request)))});
