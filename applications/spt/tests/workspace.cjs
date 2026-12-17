/** Chrome tests exercise the built modules, real HTTP sessions, UI controls and native journal. */
const {chromium}=require("playwright");
const assert=require("node:assert/strict"), path=require("node:path"), fs=require("node:fs");
const [url,root,stage]=process.argv.slice(2);
async function engine(page){
  const report=await page.evaluate(async()=>{
    const {defaults,SnapIndex,atPoint}=await import("/js/spt/src/client/snap.js");
    const shape=(x,y,id="target",width=100,height=100,rotation=0)=>({id,kind:"shape",bounds:{x,y,width,height},
      transform:{rotation,scale_x:1,scale_y:1,skew_x:0,skew_y:0},style:{},payload:{shape:"rectangle"}});
    const make=(commands,settings={},guides=[],margins=null,omit=[])=>new SnapIndex(
      {commands,canvas:{width:960,height:540}},margins,guides,{...defaults,grid:false,...settings},omit);
    const point=(idx,x,y,unit=1,free=false)=>idx.resolve({box:atPoint({x,y}),handle:{x,y},free},unit);
    const result={};
    const check=(name,got,wanted)=>{
      if(Math.abs(got-wanted)>.001||!Number.isFinite(got))throw Error(name+": got "+got+", wanted "+wanted);
      result[name]=got;
    };
    const a=shape(200,100),b=shape(600,100,"b");
    check("edge to edge",make([a]).resolve({box:shape(96,120,"moving").bounds},1).dx,4);
    check("edge to center",make([a]).resolve({box:shape(154,120,"moving").bounds},1).dx,-4);
    check("center to center",make([a]).resolve({box:shape(198,107,"moving",104).bounds},1).dx,0);
    check("exclude",point(make([a],{},[],null,["target"]),199,135).dx,0);
    check("Alt",point(make([a]),203,110,1,true).dx,0);
    check("master",point(make([a],{master:false}),203,110).dx,0);
    check("zoom 25%",point(make([a]),180,135,4).dx,20);
    check("zoom 200%",point(make([a]),196,135,.5).dx,0);
    check("zoom 200% near",point(make([a]),198,135,.5).dx,2);
    const line=at=>({id:String(at),position:at,axis:"x",visible:true,snap:true});
    const index=make([],{slide:false},[line(220),line(226)]);
    check("tie",point(index,223,45).dx,-3);
    check("sticky",point(index,224,45).dx,-4);
    check("release",point(index,230,45).dx,-4);
    check("guide priority",point(make([a],{},[line(206)]),203,45).dx,3);
    check("hidden",point(make([],{},[{...line(206),visible:false}]),203,45).dx,0);
    check("margin",point(make([],{},[],{left:60,right:20,top:25,bottom:25,visible:true}),57,87).dx,3);
    check("grid",point(make([],{grid:true}),101,86).dx,3);
    check("between",make([a,b]).resolve({box:shape(403,125,"m").bounds},1).dx,-3);
    check("same gap",make([a,shape(350,100,"b")]).resolve({box:shape(497,100,"m").bounds},1).dx,3);
    check("same dimension",make([a]).resolve({box:atPoint({x:403,y:390}),handle:{x:403,y:390},
      anchor:{x:300,y:390},resize:true},1).dx,-3);
    const rotated=shape(180,120,"r",100,60,45);
    check("rotated segment",point(make([rotated]),207,143).dx,-2);
    check("rotated corner",point(make([rotated]),251,192).dx,180+100/Math.sqrt(2)-251);
    const geo={closed:false,vertices:[{x:0,y:0},{x:1,y:.6}]};
    const vector={...a,kind:"sdrw",payload:{view:{outline:geo}}};
    check("SDRW midpoint",point(make([vector]),252,131).dy,-1);
    check("open edge",point(make([vector]),224,117).dy, (24+17*.6)/1.36*.6-17);
    const txt={...a,kind:"text",style:{font_size:20,line_spacing:1},payload:{paragraphs:[{}]}};
    check("text baseline",point(make([txt]),156,117).dy,-.6);
    check("independent x",point(make([a]),198,151).dx,2);
    const times=[];
    for(const n of [50,250,1000]){
      const commands=Array.from({length:n},(_,i)=>shape((i%40)*24,Math.floor(i/40)*22,String(i),19,15,i%3?0:30));
      const begin=performance.now(),index=make(commands,{},[],null,["0"]),built=performance.now()-begin;
      const samples=[];
      for(let j=0;j<110;j++){
        const start=performance.now();
        for(let i=0;i<20;i++){
          const x=(j*31+i*11)%925,y=(j*17+i*23)%505;
          index.resolve({box:{x,y,width:19,height:15},ids:["0"],move:{x,y}},1);
        }
        if(j>=10)samples.push((performance.now()-start)/20);
      }
      samples.sort((a,b)=>a-b);
      times.push({n,build_ms:+built.toFixed(2),median_ms:+samples[49].toFixed(4),p95_ms:+samples[94].toFixed(4)});
    }
    return {checked:Object.keys(result).length,times};
  });
  console.log("Snap assertions and 2,000 warm queries per scene",JSON.stringify(report));
}

(async()=>{
  const browser=await chromium.launch({channel:process.env.SPT_BROWSER||"chrome",headless:true});
  const page=await browser.newPage({viewport:{width:1540,height:1000},acceptDownloads:true});
  const problems=[];
  page.on("pageerror",err=>problems.push(String(err)));
  page.on("response",r=>{if(r.status()>=400&&r.url().includes("/api/"))problems.push(r.status()+" "+r.url());});
  page.setDefaultTimeout(7500);
  const el=s=>page.locator(s),click=id=>el("#"+id).click(),button=name=>page.getByRole("button",{name,exact:true});
  const ribbon=name=>el('[aria-controls="tab'+name+'"]').click();
  const active=()=>page.evaluate(()=>document.querySelector('.deck-item.active')?.dataset.sid);
  const state=()=>page.evaluate(async()=> (await (await fetch("/api/document")).json()).data);
  const layout=()=>page.evaluate(async()=> (await (await fetch("/api/workspace")).json()).data);
  const tab=i=>el(".deck-tab").nth(i);
  const until=async yes=>{const end=Date.now()+9500;while(!await yes()){
    if(Date.now()>end)throw Error("Timed out: "+yes.toString());
    await new Promise(resolve=>setTimeout(resolve,35));
  }};
  const edit=async work=>{const before=await state();await work();await until(async()=>{
    const s=await state();return s.generation===before.generation&&s.revision>before.revision;
  });};
  const move=async(x,y,xx,yy)=>{
    const pts=await page.evaluate(a=>a.map(([x,y])=>{
      const p=new DOMPoint(x,y).matrixTransform(document.querySelector("#canvas").getScreenCTM());return [p.x,p.y];
    }),[[x,y],[xx,yy]]);
    await page.mouse.move(...pts[0]);await page.mouse.down();await page.mouse.move(...pts[1],{steps:6});await page.mouse.up();
  };
  const zoom=async n=>el("#zoom").evaluate((z,n)=>{z.value=String(n);z.dispatchEvent(new Event("input"));},n);
  const menu=async name=>{await click("menu");await page.getByText(name,{exact:true}).filter({visible:true}).first().click();};
  try{
    await page.goto(url);
    await el(".deck-item.active").waitFor();
    if(await el("#home").isVisible())await el("#homeBtn").click();     // Home is the start page; these stages are about editing
    if(stage==="restart"){
      assert.equal(await el(".deck-item").count(),4);
      assert.equal((await state()).title,"Layout lab");
      assert.equal((await state()).guides.length,2);
      assert.equal(await el("#zoom").inputValue(),"150");
      assert.equal((await layout()).tabs[0].name,"Map.spt");
      console.log("Restart restored order, active presentation, guides, zoom and slide");
      return;
    }
    const guideCommand=async name=>{await click("guidesMenu");await page.getByRole("menuitem",{name}).click();};
    await engine(page);
    const original=await active();
    await ribbon("View");
    await edit(()=>guideCommand("Add vertical guide"));
    await el("#guideScope").selectOption("slide");
    await edit(()=>guideCommand("Add horizontal guide"));
    assert.deepEqual((await state()).guides.map(g=>g.scope),["deck",(await state()).slide.id]);
    await edit(()=>move(480,80,352,80));
    assert.ok(Math.abs((await state()).guides[0].position-350)<.01);
    await guideCommand("Manage guides…");
    const row=el(".guide-row").first();
    await row.locator("input[type=text]").fill("Column");
    await row.locator("input[type=number]").fill("390.25");
    await row.getByText("Lock",{exact:true}).click();
    await edit(()=>button("Apply").click());
    assert.equal((await state()).guides[0].locked,true);
    await guideCommand("Manage guides…");
    await button("Duplicate").click();
    await edit(()=>button("Apply").click());
    assert.equal((await state()).guides.length,3);
    await edit(()=>guideCommand("Delete selected guide"));
    await el("#showGuides").uncheck();assert.equal(await el(".custom-guide").count(),0);
    await el("#showGuides").check();
    await edit(()=>move(150,133,302,135));
    assert.ok(Math.abs((await state()).slide.elements[0].bounds.x-250)<.01);
    assert.equal(await el(".snap-guides").count(),0);
    console.log("Guide scope, drag, exact position, lock, duplicate, delete and physical edge snap passed");
    const box=(await state()).slide.elements[0].bounds;
    await edit(()=>move(box.x+box.width,box.y+box.height/2,448,box.y+box.height/2));
    assert.ok(Math.abs((await state()).slide.elements[0].bounds.width-200)<.1);
    await edit(()=>click("undo"));
    await click("snapOptions");await el("#snap-spacing").uncheck();await button("Apply").click();
    assert.equal(await page.evaluate(()=>JSON.parse(localStorage.getItem("spt.snap.1")).spacing),false);
    await ribbon("Home");
    await click("duplicateSlide");
    await until(async()=> (await state()).slides.length===3);
    await until(async()=>await el("#position").innerText()==="Slide 2 of 3");
    await el("#canvas [data-object]").first().click();
    await click("openTimeline");
    await el("#timeValue").fill("1.5");await el("#timeValue").press("Tab");
    await zoom(150);
    await el(".canvas-wrap").evaluate(el=>{el.scrollLeft=100;el.scrollTop=25;});
    const firstView=await el("#slidePick").inputValue();
    await click("newDeck");
    await until(async()=>await active()!==original);
    const other=await active();
    assert.equal(await el("#zoom").inputValue(),"100");
    assert.equal(await el(".custom-guide").count(),0);
    assert.equal(await el("#undo").isDisabled(),true);
    await edit(()=>click("insertShape"));
    await tab(0).click();await until(async()=>await active()===original);
    assert.equal(await el("#slidePick").inputValue(),firstView);
    assert.equal(await el("#zoom").inputValue(),"150");
    assert.equal(await el("#timeValue").inputValue(),"1.5");
    assert.equal(await el("#count").innerText(),"1 selected");
    assert.ok(await el(".canvas-wrap").evaluate(el=>el.scrollLeft>30));
    await click("timeClose");
    await edit(()=>click("undo"));
    assert.equal((await state()).slides.length,2);
    await el("#canvas [data-object]").first().click();
    await click("copyObjects");
    await until(async()=>!!(await state()).clipboard);
    await tab(1).click();await until(async()=>await active()===other);
    await edit(()=>click("paste"));assert.equal((await state()).slide.elements.length,2);
    await edit(()=>click("undo"));assert.equal((await state()).slide.elements.length,1);
    const copies=[];page.on("download",d=>copies.push(d));
    await menu("Save all");
    await until(()=>copies.length===2);
    await until(async()=> (await layout()).tabs.every(t=>!t.dirty));
    for(const file of copies)assert.ok(fs.statSync(await file.path()).size>0);
    const saved=await layout();
    assert.equal(new Set(saved.tabs.map(t=>t.generation)).size,2);
    console.log("Independent revision history, selection, zoom, timeline, clipboard and Save all passed");
    await edit(()=>click("insertShape"));
    await el(".deck-close").nth(1).click();await button("Cancel").click();
    assert.equal(await el(".deck-item").count(),2);
    await el(".deck-close").nth(1).click();await button("Discard changes").click();
    await until(async()=>await active()===original);
    await menu("Reopen last closed");
    await until(async()=>await el(".deck-tab").count()===2);
    assert.equal((await state()).slide.elements.length,1);
    await el("#fileOpen").setInputFiles(["Map","Model"].map(n=>path.join(root,n+".spt")));
    await until(async()=>await el(".deck-tab").count()===4);
    const map=await el(".deck-item").nth(2).getAttribute("data-sid");
    await el("#fileOpen").setInputFiles(path.join(root,"Map.spt"));
    await until(async()=>await active()===map);
    assert.equal(await el(".deck-tab").count(),4);
    await tab(2).focus();await page.keyboard.press("ArrowRight");
    await until(async()=>await active()!==map);
    await tab(2).dragTo(tab(0));await until(async()=> (await layout()).tabs[0].name==="Map.spt");
    // Chromium sometimes swallows the first click after a synthetic drag; press again until the tab takes it
    for(let tries=0;tries<4&&await active()!==original;tries++){await tab(1).click();await new Promise(r=>setTimeout(r,600));}
    await until(async()=>await active()===original);
    const drop=await page.evaluateHandle(({name,data})=>{
      const transfer=new DataTransfer();
      transfer.items.add(new File([Uint8Array.from(atob(data),c=>c.charCodeAt(0))],name));
      return transfer;
    },{name:"Dropped.spt",data:fs.readFileSync(path.join(root,"Map.spt")).toString("base64")});
    await el("#deckStrip").dispatchEvent("drop",{dataTransfer:drop});
    await until(async()=>await el(".deck-tab").count()===5);
    await until(async()=>await el(".active .deck-tab").innerText()==="Dropped.spt");
    await page.keyboard.press("Control+Shift+s");
    const saveDialog=page.getByRole("dialog",{name:"Save As"});
    await saveDialog.getByRole("textbox").fill("Separate.spt");
    const copy=page.waitForEvent("download");
    await saveDialog.getByRole("button",{name:"Download",exact:true}).click();
    assert.equal((await copy).suggestedFilename(),"Separate.spt");
    await until(async()=>await el(".active .deck-tab").innerText()==="Separate.spt");
    await tab(4).click({button:"middle"});
    await until(async()=>await el(".deck-tab").count()===4);
    await tab(1).click();await until(async()=>await active()===original);
    const timing=await page.evaluate(async()=>{
      performance.clearResourceTimings();
      const list=document.querySelector("#deckTabs"),samples=[];
      let documentGets=0;
      const burst=Array.from({length:24},(_,i)=>i%2);
      const measure=i=>new Promise((resolve,reject)=>{
        const item=list.querySelectorAll(".deck-item")[i],id=item.dataset.sid,begin=performance.now();
        const timer=setTimeout(()=>{observer.disconnect();reject(Error("Switch timed out"));},4000);
        const observer=new MutationObserver(()=>{
          if(list.querySelector(".active")?.dataset.sid!==id)return;
          observer.disconnect();clearTimeout(timer);
          requestAnimationFrame(()=>resolve(performance.now()-begin));
        });
        observer.observe(list,{childList:true});
        item.querySelector(".deck-tab").click();
      });
      const before=performance.getEntriesByType("resource").length;
      for(const i of burst)samples.push(await measure(i));
      documentGets=performance.getEntriesByType("resource").slice(before).filter(r=>r.name.includes("/document")).length;
      samples.sort((a,b)=>a-b);
      return {median_ms:+samples[11].toFixed(1),p95_ms:+samples[22].toFixed(1),document_gets:documentGets};
    });
    console.log("24 cached tab switches to animation frame",JSON.stringify(timing));
    assert.equal(timing.document_gets,0);
    assert.equal(await active(),original);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.setViewportSize({width:1540,height:1000});
    await ribbon("Assistant");
    let release,held;
    const wait=new Promise(resolve=>{held=resolve;}),gate=new Promise(resolve=>{release=resolve;});
    await page.route("**/api/docs/*/assistant/slides",async route=>{
      const response=await route.fetch();held();await gate;await route.fulfill({response});
    },{times:1});
    await click("slideChecks");await wait;
    await tab(0).click();await until(async()=>await active()!==original);
    release();
    assert.equal(await el('#assistantOutput [data-check="slides"]').count(),0);
    await tab(1).click();await until(async()=>await active()===original);
    await button("Check again").waitFor();
    await ribbon("Show");
    const popup=page.waitForEvent("popup");await click("presentWindow");
    const show=await popup;await show.locator("#screen [data-object]").first().waitFor();
    await tab(0).click();await until(async()=>await active()!==original);
    assert.equal(await show.locator(".custom-guide").count(),0);
    assert.ok(show.url().includes(original));
    await show.close();
    await tab(1).click({button:"right"});await page.getByText("End slide show",{exact:true}).click();
    await until(async()=>!(await layout()).tabs[1].presenting);
    await tab(1).click();await until(async()=>await active()===original);
    await ribbon("View");
    await edit(()=>guideCommand("Add vertical guide"));await edit(()=>click("undo"));
    await click("saveState");await el("#restoreWorkspace").check();await button("Apply").click();
    await until(async()=> (await layout()).tabs[0].save.settings.restore);
    await zoom(150);
    await until(async()=> (await layout()).tabs[1].view.zoom===150);
    if(process.env.SPT_SCREENSHOT)await page.screenshot({path:process.env.SPT_SCREENSHOT});
    console.log("Close confirmation, reopen, file picker, reorder, late review and separate show passed");
  }catch(e){
    console.log("Editor",await el("#status").textContent(),await el(".deck-tab").allTextContents(),problems);
    if(process.env.SPT_SCREENSHOT)await page.screenshot({path:process.env.SPT_SCREENSHOT});
    throw e;
  }finally{await browser.close();assert.deepEqual(problems,[]);}
})().catch(err=>{console.error(err);process.exitCode=1;});
