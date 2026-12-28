'use strict';
const $ = id => document.getElementById(id);
const state = {token:'', runs:[], selected:null, events:[], controller:null, generation:0, hasMore:false, refreshing:false, connected:false, submitting:false, approvals:[], actionBusy:false};
const labels = {queued:'排队中',running:'执行中',waiting_approval:'等待审批',succeeded:'已完成',failed:'执行失败',cancelled:'已取消',unknown:'结果未知'};
const terminal = run => run && ['succeeded','failed','cancelled','unknown'].includes(run.status);
const printable = value => typeof value === 'string' ? value : JSON.stringify(value,null,2) ?? '—';
const date = value => value ? new Date(value).toLocaleString('zh-CN',{hour12:false}) : '—';
const title = run => printable(run.input?.query??run.input).replace(/\s+/g,' ').slice(0,90) || '未命名任务';
function node(tag, className, text){const e=document.createElement(tag);if(className)e.className=className;if(text!==undefined)e.textContent=text;return e;}
function notice(message){$('notice').hidden=!message;$('notice').textContent=message||'';}
function badge(status){return node('span','badge '+status,labels[status]||status);}
function headers(){return state.token ? {Authorization:'Bearer '+state.token} : {};}
async function api(path, options={}){
 const response=await fetch(path,{...options,headers:{...headers(),...(options.body?{'Content-Type':'application/json'}:{}),...options.headers}});
 if(!response.ok){let message;try{message=printable((await response.json()).detail);}catch{message=response.statusText;}throw new Error(response.status===401?'需要访问令牌，请在「连接设置」中填写。':`${response.status} · ${message}`);}
 return response;
}
async function json(path,options){return (await api(path,options)).json();}
function setConnection(ok){state.connected=ok;$('connection').textContent=ok?'● 服务已连接':'● 连接不可用';$('connection').classList.toggle('offline',!ok);}
function renderList(){
 const query=$('search').value.trim().toLowerCase(), filter=$('filter').value;
 const filtered=state.runs.filter(r=>(title(r)+' '+r.id).toLowerCase().includes(query)&&(filter==='all'||(filter==='active'?['queued','running'].includes(r.status):r.status===filter)));
 $('task-list').replaceChildren();
 if(!filtered.length)$('task-list').append(node('div','list-empty',state.connected?(query||filter!=='all'?'没有匹配的任务':'还没有任务，点击「新建任务」开始。'):'等待连接执行服务…'));
 for(const run of filtered){const row=node('button','task-row'+(run.id===state.selected?.id?' selected':''));row.type='button';row.setAttribute('aria-pressed',String(run.id===state.selected?.id));row.append(node('h3','',title(run)));const meta=node('div','row-meta');meta.append(badge(run.status),node('span','mono',run.id.slice(0,8)),node('span','',new Date(run.created_at).toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})));row.append(meta);row.onclick=()=>selectRun(run.id);$('task-list').append(row);}
 $('metric-total').textContent=state.runs.length;$('metric-active').textContent=state.runs.filter(r=>['queued','running'].includes(r.status)).length;$('metric-approval').textContent=state.runs.filter(r=>r.status==='waiting_approval').length;$('metric-done').textContent=state.runs.filter(r=>r.status==='succeeded').length;$('nav-count').textContent=state.runs.length;$('list-count').textContent=filtered.length;$('load-more').hidden=!state.hasMore;
}
function renderDetail(){const run=state.selected;if(!run)return;
 $('empty-state').hidden=true;$('trace-view').hidden=$('tab-result').classList.contains('active');$('run-title').textContent=title(run);$('run-input').textContent=printable(run.input?.query??run.input);$('meta-status').replaceChildren(badge(run.status));$('meta-id').textContent=run.id;$('meta-created').textContent=date(run.created_at);$('meta-started').textContent=date(run.started_at);$('meta-finished').textContent=date(run.finished_at);$('raw-run').textContent=printable(run);$('cancel').disabled=terminal(run)||state.actionBusy;
 $('result').textContent=run.error ? '执行异常\n\n'+run.error : run.result!==null&&run.result!==undefined?printable(run.result?.content??run.result):terminal(run)?'任务已结束，没有返回结果。':'执行尚未完成，结果将在此显示。';$('copy-result').disabled=run.result==null&&!run.error;
 duration();
}
function duration(){const run=state.selected;$('meta-duration').textContent=run?.started_at?Math.max(0,((new Date(run.finished_at||Date.now())-new Date(run.started_at))/1000)).toFixed(1)+' s':'—';}
function renderEvents(){
 $('events').replaceChildren();$('event-count').textContent=state.events.length;
 if(!state.events.length)$('events').append(node('p','muted','等待执行事件…'));
 for(const event of state.events){const item=node('article','event');const head=node('div','event-top');head.append(node('span','',labels[event.type.replace('run.','')]||({'approval.requested':'请求人工审批','approval.decided':'审批已处理','run.cancel_requested':'已请求停止'})[event.type]||event.type),node('time','',new Date(event.created_at).toLocaleTimeString('zh-CN',{hour12:false})));item.append(head,node('code','',String(event.seq).padStart(3,'0')+' / '+event.type));const details=node('details');details.append(node('summary','','查看事件数据'),node('pre','',printable(event.payload)));item.append(details);$('events').append(item);}
}
function renderApprovals(){
 $('approvals').replaceChildren();for(const approval of state.approvals.filter(a=>a.status==='pending')){const card=node('div','approval');card.append(node('h3','','◇ 此操作需要你的审批'),node('pre','',printable(approval.request)));for(const [decision,label] of [['approve','批准执行'],['reject','拒绝']]){const button=node('button',decision==='approve'?'primary':'secondary',label);button.disabled=state.actionBusy||terminal(state.selected);button.onclick=()=>decide(approval.approval_id,decision);card.append(button);}$('approvals').append(card);}
}
async function refreshApprovals(id,generation){const data=await json('/runs/'+encodeURIComponent(id)+'/approvals');if(state.generation!==generation)return;state.approvals=data.approvals;renderApprovals();}
async function refresh(more=false){
 if(state.refreshing)return;state.refreshing=true;const generation=state.generation;
 try{const offset=more?state.runs.length:0;const limit=more?100:Math.max(100,Math.min(200,state.runs.length));const data=await json(`/runs?limit=${limit}&offset=${offset}`);if(generation!==state.generation)return;
 state.runs=more?[...state.runs,...data.runs.filter(r=>!state.runs.some(old=>old.id===r.id))]:[...data.runs,...state.runs.filter(r=>!data.runs.some(newRun=>newRun.id===r.id))];state.hasMore=data.runs.length===limit;setConnection(true);renderList();if(typeof refreshApprovalBadge==='function')refreshApprovalBadge();$('last-sync').textContent='同步于 '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
 if(state.selected){const run=await json('/runs/'+encodeURIComponent(state.selected.id));if(generation!==state.generation)return;state.selected=run;renderDetail();await refreshApprovals(run.id,generation);}else if(state.runs.length){selectRun(state.runs[0].id);}
 }catch(error){if(generation===state.generation){setConnection(false);notice(error.message);}}finally{state.refreshing=false;}
}
async function selectRun(id){
 state.controller?.abort();const generation=++state.generation;state.controller=new AbortController();state.events=[];state.approvals=[];renderEvents();renderApprovals();notice('');$('stream-state').textContent='正在连接事件流';
 try{const run=await json('/runs/'+encodeURIComponent(id));if(generation!==state.generation)return;state.selected=run;renderDetail();renderList();switchTab('trace');refreshApprovals(id,generation).catch(error=>{if(generation===state.generation)notice(error.message);});stream(id,generation,state.controller.signal);}catch(error){if(generation===state.generation)notice(error.message);}
}
function processFrame(frame,generation){if(generation!==state.generation)return;const data=frame.split('\n').filter(line=>line.startsWith('data:')).map(line=>line.slice(5).trimStart()).join('\n');if(!data)return;const event=JSON.parse(data);if(!Number.isInteger(event.seq)||event.seq<1)return;if(state.events.some(e=>e.seq===event.seq))return;state.events.push(event);renderEvents();if(event.status&&labels[event.status]){state.selected={...state.selected,status:event.status};renderDetail();}refresh();}
function pause(signal){return new Promise(resolve=>{if(signal.aborted)return resolve();const done=()=>{clearTimeout(timer);signal.removeEventListener('abort',done);resolve();};const timer=setTimeout(done,2000);signal.addEventListener('abort',done,{once:true});});}
async function stream(id,generation,signal){let cursor=0;while(!signal.aborted&&generation===state.generation){let reader;
 try{const response=await api('/runs/'+encodeURIComponent(id)+'/events?after='+cursor,{signal});reader=response.body.getReader();const decoder=new TextDecoder();let buffer='';$('stream-state').textContent='● 实时事件流';
 while(true){const {done,value}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});buffer=buffer.replace(/\r\n/g,'\n');let boundary;while((boundary=buffer.indexOf('\n\n'))!==-1){processFrame(buffer.slice(0,boundary),generation);buffer=buffer.slice(boundary+2);if(generation!==state.generation)return;cursor=state.events.at(-1)?.seq||cursor;}}
 if(generation!==state.generation||signal.aborted)return;await refresh();if(terminal(state.selected)){$('stream-state').textContent='✓ 事件记录已同步';return;}throw new Error('事件流已断开，正在重连');
 }catch(error){if(signal.aborted||generation!==state.generation)return;$('stream-state').textContent='↻ 事件流重连中';if(error.message.startsWith('410')){$('stream-state').textContent='事件记录已过期';notice('历史事件已过期，任务状态和结果仍可查看。');return;}notice(error.message);await pause(signal);}finally{if(reader){await reader.cancel().catch(()=>{});reader.releaseLock();}}}}
function switchTab(tab){$('tab-trace').classList.toggle('active',tab==='trace');$('tab-result').classList.toggle('active',tab==='result');$('tab-trace').setAttribute('aria-selected',String(tab==='trace'));$('tab-result').setAttribute('aria-selected',String(tab==='result'));$('trace-view').hidden=!state.selected||tab!=='trace';$('result-view').hidden=tab!=='result';$('empty-state').hidden=!!state.selected||tab==='result';}
async function decide(approvalId,decision){if(state.actionBusy)return;state.actionBusy=true;renderApprovals();const id=state.selected.id,generation=state.generation;try{await json('/runs/'+encodeURIComponent(id)+'/approvals/'+encodeURIComponent(approvalId),{method:'POST',body:JSON.stringify({decision})});if(generation===state.generation){notice('');await refreshApprovals(id,generation);await refresh();if(typeof refreshApprovalBadge==='function')refreshApprovalBadge();}}catch(error){notice(error.message);}finally{state.actionBusy=false;renderApprovals();}}
function openCreate(){if(!$('create-dialog').open){$('create-dialog').showModal();$('task-input').focus();}}
$('new-run').onclick=openCreate;$('empty-new').onclick=openCreate;$('search').oninput=renderList;$('filter').onchange=renderList;$('refresh').onclick=()=>{notice('');refresh();};$('load-more').onclick=()=>refresh(true);$('nav-runs').onclick=()=>{$('filter').value='all';$('search').value='';renderList();};$('tab-trace').onclick=()=>switchTab('trace');$('tab-result').onclick=()=>switchTab('result');
$('settings').onclick=()=>$('settings-dialog').showModal();document.querySelectorAll('.close-dialog').forEach(button=>button.onclick=()=>button.closest('dialog').close());
$('settings-form').onsubmit=async event=>{event.preventDefault();state.controller?.abort();state.generation++;state.token=$('token').value.trim();$('token').value='';state.runs=[];state.selected=null;state.events=[];state.approvals=[];renderList();renderEvents();renderApprovals();$('run-title').textContent='等待选择任务';$('run-input').textContent='';$('raw-run').textContent='—';$('result').textContent='尚无结果';for(const id of ['meta-status','meta-id','meta-created','meta-started','meta-duration','meta-finished'])$(id).textContent='—';$('cancel').disabled=true;switchTab('trace');$('settings-dialog').close();notice('');await refresh();};
let submissionKey=null;
$('create-form').onsubmit=async event=>{event.preventDefault();if(state.submitting)return;const input=$('task-input').value.trim();if(!input){$('task-input').focus();return;}state.submitting=true;$('submit-run').disabled=true;submissionKey??=(globalThis.crypto?.randomUUID?.()||Date.now()+'-'+Math.random());try{const run=await json('/runs',{method:'POST',headers:{'Idempotency-Key':submissionKey},body:JSON.stringify({input})});submissionKey=null;$('create-dialog').close();$('task-input').value='';state.runs=[run,...state.runs.filter(r=>r.id!==run.id)];notice('');await selectRun(run.id);renderList();}catch(error){notice(error.message);$('create-dialog').close();}finally{state.submitting=false;$('submit-run').disabled=false;}};
$('task-input').addEventListener('input',()=>{submissionKey=null;});
$('cancel').onclick=async()=>{if(!state.selected||state.actionBusy)return;const id=state.selected.id,generation=state.generation;state.actionBusy=true;renderDetail();try{const run=await json('/runs/'+encodeURIComponent(id)+'/cancel',{method:'POST'});if(generation===state.generation){state.selected=run;renderDetail();notice('');await refresh();}}catch(error){notice(error.message);}finally{state.actionBusy=false;renderDetail();}};
$('copy-result').onclick=async()=>{try{await navigator.clipboard.writeText($('result').textContent);$('copy-result').textContent='已复制';setTimeout(()=>$('copy-result').textContent='复制结果',1600);}catch{notice('无法访问剪贴板，请选择结果文字手动复制。');}};
document.addEventListener('keydown',event=>{if(event.key.toLowerCase()==='n'&&!event.ctrlKey&&!event.metaKey&&!event.altKey&&!['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName)&&!document.querySelector('dialog[open]')){event.preventDefault();launch();}});
window.addEventListener('beforeunload',()=>state.controller?.abort());
renderList();refresh();setInterval(()=>{if(!document.hidden)refresh();},5000);setInterval(duration,1000);
