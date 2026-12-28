'use strict';
const platform = {section:'runs', data:null, editor:null, launch:{mode:'agent'}, loading:false, tests:{}};
const sections = {
 agents:['◎','Agent 管理','配置角色、模型、能力和执行预算，绑定模型连接后可启动任务。'],
 models:['◈','模型连接','管理 OpenAI 兼容模型连接，密钥只保留在后台，不随任务数据返回。'],
 skills:['✧','工具与 Skills','查看实际发现的技能与工具，在 Agent 配置中选择需要启用的能力。'],
 mcp:['⌘','MCP 集成','连接 SSE 或 Streamable HTTP 工具服务，外部调用遵循现有审批边界。'],
 sessions:['▣','会话与检查点','持久化上下文、创建检查点、回放事件，并从已有会话创建分支。'],
 memory:['◌','记忆空间','管理明确写入的记忆；启用记忆的 Agent 会检索这些记录作为上下文。'],
 workflows:['⌥','工作流编排','用多个 Agent 构建依赖图，节点经过依赖校验后由 LightFlow 实际执行。'],
 evaluations:['✓','评测中心','配置固定用例，对输出内容与工具行为执行真实回归评测。'],
 approvals:['◇','审批中心','集中检查等待人工确认的操作，批准或拒绝都写入执行记录。'],
 observability:['⌁','观测与审计','检查执行耗时、模型 usage、工具调用和结构化追踪，支持下载任务记录。'],
 security:['⬡','安全与预算','检查服务鉴权、执行隔离、审批策略，以及各 Agent 的真实运行预算。'],
 capabilities:['▦','能力地图','按源码能力展示当前接入状态，可选扩展缺失时明确标明。']
};
const button=(text,handler,cls='secondary')=>{const b=node('button',cls,text);b.type='button';b.onclick=handler;return b;};
function card(titleText,subtitle){const c=node('article','feature-card');c.append(node('h3','',titleText));if(subtitle)c.append(node('p','card-description',subtitle));return c;}
function pills(c,items){const row=node('div','pills');for(const item of items.filter(Boolean)){const text=Array.isArray(item)?item[0]:item,cls=Array.isArray(item)?item[1]:'';row.append(node('span','feature-pill'+(cls?' '+cls:''),text));}c.append(row);}
function actions(c,buttons){const a=node('div','card-actions');a.append(...buttons);c.append(a);}
function field(name,labelText,type='text',value='',options=[]){const label=node('label','config-field',labelText);let input;
 if(type==='textarea'){input=node('textarea');input.rows=4;input.value=value??'';}else if(type==='select'||type==='multiple'){input=node('select');if(type==='multiple')input.multiple=true;for(const [v,text,disabled] of options){const opt=node('option','',text);opt.value=v;if(disabled)opt.disabled=true;if(type==='multiple')opt.selected=(value||[]).includes(v);input.append(opt);}if(type==='select'){const opts=[...input.options];const wanted=opts.find(o=>o.value===String(value??''));opts.forEach(o=>{o.selected=false;});const chosen=wanted||opts.find(o=>!o.disabled);if(chosen)chosen.selected=true;}}else{input=node('input');input.type=type;if(type==='checkbox')input.checked=!!value;else input.value=value??'';}
 input.name=name;input.id='field-'+name;label.htmlFor=input.id;label.append(input);return label;}
function boundModel(agent){return (platform.data?.models||[]).find(m=>m.id===agent?.model_id)||null;}
function agentById(id){return (platform.data?.agents||[]).find(a=>a.id===id)||null;}
function formatNumber(value){return typeof value==='number'&&Number.isFinite(value)?value.toLocaleString('zh-CN'):'—';}
const METRICS_EMPTY_TEXT='尚未生成指标报告，在项目根运行 python scripts/run_metrics.py --out metrics-report.json 后刷新';
function formatPercent(rate){return typeof rate==='number'&&Number.isFinite(rate)?(rate*100).toFixed(1)+'%':'—';}
function formatCountPair(passed,total){return typeof passed==='number'&&Number.isFinite(passed)&&typeof total==='number'&&Number.isFinite(total)?formatNumber(passed)+'/'+formatNumber(total):'—';}
function formatMs(value){return typeof value==='number'&&Number.isFinite(value)?formatNumber(value)+' ms':'—';}
function boolText(value){return typeof value==='boolean'?(value?'是':'否'):'—';}
function generatedAtText(value){if(!value)return '—';const time=new Date(value);return Number.isFinite(time.getTime())?time.toLocaleString('zh-CN',{hour12:false}):String(value);}
function quantHeader(payload,showGenerated){const head=node('div','quant-head');const titleWrap=node('div','quant-title');titleWrap.append(node('h2','','平台量化指标'),node('span','section-label','PLATFORM METRICS'));head.append(titleWrap);if(showGenerated)head.append(node('span','quant-generated','报告生成时间：'+generatedAtText(payload?.generated_at)));return head;}
function quantCard(titleText,subtitle,valueText,valueUnit,rows){const c=node('article','quant-card');const head=node('div','quant-card-head');head.append(node('span','quant-card-label',titleText),node('small','quant-card-sub',subtitle));c.append(head);const value=node('div','quant-card-value');value.append(node('strong','',valueText));if(valueUnit)value.append(node('span','quant-card-unit',valueUnit));c.append(value);const list=node('dl','quant-card-rows');for(const [labelText,text] of rows){const row=node('div','quant-row');row.append(node('dt','',labelText),node('dd','',text));list.append(row);}c.append(list);return c;}
function quantScenarios(fault){const scenarios=Array.isArray(fault?.scenarios)?fault.scenarios:[];const details=node('details','quant-scenarios');details.append(node('summary','','故障注入场景（'+scenarios.length+'）'));if(!scenarios.length){details.append(node('p','quant-scenario-empty','暂无场景明细。'));return details;}const list=node('ul','quant-scenario-list');for(const scenario of scenarios){const item=node('li','quant-scenario');const head=node('div','quant-scenario-head');const passed=scenario?.passed;const pill=node('span','quant-scenario-pill'+(passed===true?' ok':passed===false?' fail':''),passed===true?'通过':passed===false?'失败':'—');head.append(pill,node('strong','quant-scenario-name',String(scenario?.name??'未命名场景')));item.append(head);const detail=scenario?.detail;item.append(node('p','quant-scenario-detail',detail!==undefined&&detail!==null&&String(detail).length?String(detail):'—'));list.append(item);}details.append(list);return details;}
function renderMetricsEmpty(container){const section=node('section','quant-metrics');section.setAttribute('aria-label','平台量化指标');section.append(quantHeader(null,false));const empty=node('div','quant-empty');empty.append(node('p','',METRICS_EMPTY_TEXT));section.append(empty);container.replaceChildren(section);}
function renderMetrics(container,payload){const section=node('section','quant-metrics');section.setAttribute('aria-label','平台量化指标');section.append(quantHeader(payload,true));const grid=node('div','quant-grid');const fault=payload?.fault_injection||{};const concurrency=payload?.concurrency||{};const evaluation=payload?.evaluation||{};const faultCard=quantCard('故障注入通过率','FAULT INJECTION',formatPercent(fault?.rate),'',[['通过 / 总数',formatCountPair(fault?.passed,fault?.total)]]);faultCard.append(quantScenarios(fault));grid.append(faultCard);const tasksUnit=typeof concurrency?.tasks==='number'&&Number.isFinite(concurrency.tasks)?'个任务':'';grid.append(quantCard('并发一致性','CONCURRENCY',formatNumber(concurrency?.tasks),tasksUnit,[['全部终态',boolText(concurrency?.all_terminal)],['结果一致',boolText(concurrency?.consistent)],['P50 延迟',formatMs(concurrency?.p50_ms)],['P95 延迟',formatMs(concurrency?.p95_ms)]]));grid.append(quantCard('评测成功率','EVALUATION',formatPercent(evaluation?.rate),'',[['通过 / 总数',formatCountPair(evaluation?.passed,evaluation?.total)]]));section.append(grid);container.replaceChildren(section);}
async function loadPlatformMetrics(container){try{const payload=await json('/platform/metrics');if(!container.isConnected)return;if(payload&&payload.available===true)renderMetrics(container,payload);else renderMetricsEmpty(container);}catch{if(container.isConnected)renderMetricsEmpty(container);}}
function runUsage(run){const usage=run?.result?.usage;const pick=key=>usage&&typeof usage[key]==='number'&&Number.isFinite(usage[key])?usage[key]:null;return {prompt:pick('prompt_tokens'),completion:pick('completion_tokens'),total:pick('total_tokens')};}
function runAgent(run){return agentById(run?.input?.console?.agent_id);}
function runDuration(run){if(!run?.started_at||!run?.finished_at)return null;const ms=new Date(run.finished_at)-new Date(run.started_at);return Number.isFinite(ms)?Math.max(0,ms)/1000:null;}
function loadedAgentUsage(agentId){let matched=0,reported=0,total=0;if(!agentId)return {matched,reported,total:null};for(const run of state.runs){if(run?.input?.console?.agent_id!==agentId)continue;matched++;const usage=runUsage(run);if(usage.total!==null){reported++;total+=usage.total;}}return {matched,reported,total:reported?total:null};}
function setApprovalBadge(count){const el=$('approval-nav-count');if(!el)return;if(typeof count==='number'&&Number.isFinite(count)&&count>0){el.textContent=formatNumber(count);el.hidden=false;}else{el.textContent='';el.hidden=true;}}
async function refreshApprovalBadge(){try{const result=await json('/platform/approvals');const list=Array.isArray(result?.approvals)?result.approvals:[];setApprovalBadge(list.length);return list;}catch{setApprovalBadge(null);return null;}}
function modelCount(data=platform.data){const n=data?.health?.models_configured;return typeof n==='number'?n:(data?.models?.length||0);}
function agentCount(data=platform.data){const n=data?.health?.agents_configured;return typeof n==='number'?n:(data?.agents?.length||0);}
function selectOptions(kind,placeholder){const items=(platform.data?.[kind]||[]).map(x=>[x.id,x.name]);return placeholder===undefined?items:[['',placeholder],...items];}
function agentOptions(placeholder){const options=[];if(placeholder!==undefined)options.push(['',placeholder]);for(const agent of platform.data?.agents||[]){const bound=!!boundModel(agent);options.push([agent.id,bound?agent.name:agent.name+'（未绑定模型）',!bound]);}return options;}
function selected(name){return [...$('editor-form').querySelectorAll('input[name="'+name+'"]:checked')].map(input=>input.value);}
function optionalChoices(name,labelText,values,options){
 const wrapper=node('details','option-picker');
 const summary=node('summary');
 const update=()=>{summary.textContent=labelText+'（可选，已选 '+wrapper.querySelectorAll('input:checked').length+' 项）';};
 wrapper.append(summary);
 if(!options.length)wrapper.append(node('p','form-note','暂无可选项'));
 for(const [value,text] of options){
  const label=node('label','option-choice');
  const input=node('input');
  input.type='checkbox';
  input.name=name;
  input.value=value;
  input.checked=values.includes(value);
  label.append(input,node('span','',text));
  wrapper.append(label);
 }
 wrapper.addEventListener('change',update);
 update();
 return wrapper;
}
function showViewer(titleText,content){$('viewer-title').textContent=titleText;$('viewer-content').replaceChildren(typeof content==='string'?node('pre','viewer-pre',content):content);$('viewer-dialog').showModal();}
function testKey(kind,item){return kind+':'+item.id;}
function deleteButton(kind,item){const b=button('删除',()=>removeConfig(kind,item,b),'danger');return b;}
function testButton(kind,item,c){const b=button('测试连接',()=>testConnection(kind,item,b,c));b.classList.add('test-button');return b;}
function mcpToolsButton(item,tools){const b=button('查看工具（'+tools.length+'）',()=>showMcpTools(item,tools));b.classList.add('mcp-tools-button');return b;}
function showMcpTools(item,tools){const wrap=node('div','tool-list');if(!tools.length)wrap.append(node('p','form-note','该 MCP 服务未发现任何工具。'));for(const tool of tools){const entry=node('div','tool-item');entry.append(node('strong','',String(tool?.name??'未命名工具')));if(tool?.description)entry.append(node('p','',String(tool.description)));wrap.append(entry);}showViewer((item.name||'MCP')+' · 工具列表',wrap);}
function renderTestStatus(c,kind,item){const result=platform.tests[testKey(kind,item)];let row=c.querySelector('.test-status');if(!result){if(row)row.remove();return;}if(!row){row=node('div','test-status');const actionsEl=c.querySelector('.card-actions');c.insertBefore(row,actionsEl||null);}row.replaceChildren(node('span','feature-pill test-pill '+(result.ok?'ok':'fail'),result.text));}
function syncMcpToolsButton(c,item){const result=platform.tests[testKey('mcp',item)],actionsEl=c.querySelector('.card-actions');if(!actionsEl)return;let btn=actionsEl.querySelector('.mcp-tools-button');if(!result?.ok||!Array.isArray(result.tools)){if(btn)btn.remove();return;}if(!btn){btn=mcpToolsButton(item,result.tools);const testBtn=actionsEl.querySelector('.test-button');if(testBtn&&testBtn.nextSibling)actionsEl.insertBefore(btn,testBtn.nextSibling);else if(testBtn)actionsEl.append(btn);else{const danger=actionsEl.querySelector('.danger');actionsEl.insertBefore(btn,danger||null);}}else{btn.textContent='查看工具（'+result.tools.length+'）';btn.onclick=()=>showMcpTools(item,result.tools);}}
function applyTestResult(kind,item,state,c){platform.tests[testKey(kind,item)]=state;renderTestStatus(c,kind,item);if(kind==='mcp')syncMcpToolsButton(c,item);}
async function testConnection(kind,item,btn,c){if(btn.disabled)return;const label=kind==='models'?'模型连接':'MCP 集成',name=item.name||item.id,original=btn.textContent;btn.disabled=true;btn.textContent='测试中…';
 try{const result=await json('/platform/'+kind+'/'+encodeURIComponent(item.id)+'/test',{method:'POST'});let state;
  if(kind==='models'){if(result?.ok)state={ok:true,text:result.model_found?'连接正常 · 模型可用':'连接正常 · 未找到该模型'};else state={ok:false,text:String(result?.message||'连接测试失败')};}
  else{const tools=Array.isArray(result?.tools)?result.tools:[];if(result?.ok){const count=typeof result.count==='number'?result.count:tools.length;state={ok:true,text:'连接正常 · 发现 '+count+' 个工具',tools};}else state={ok:false,text:String(result?.message||'连接测试失败')};}
  applyTestResult(kind,item,state,c);notice(label+'「'+name+'」'+(state.ok?'：':'测试失败：')+state.text);
 }catch(error){const state={ok:false,text:String(error?.message||'连接测试失败')};applyTestResult(kind,item,state,c);notice(label+'「'+name+'」测试失败：'+state.text);}
 finally{btn.disabled=false;btn.textContent=original;}}
async function removeConfig(kind,item,btn){const label=({models:'模型连接',agents:'Agent',mcp:'MCP 集成',workflows:'工作流',evaluations:'评测',memory:'记忆'})[kind]||kind,name=item.name||item.id;if(!confirm('确定删除'+label+'「'+name+'」？删除后不可恢复。'))return;btn.disabled=true;try{await json('/platform/'+kind+'/'+encodeURIComponent(item.id),{method:'DELETE'});delete platform.tests[testKey(kind,item)];await platformLoad();notice(label+'「'+name+'」已删除。');}catch(error){notice(error.message);}finally{btn.disabled=false;}}
async function platformLoad(){if(platform.loading)return;platform.loading=true;try{platform.data=await json('/platform/state');if(platform.section!=='approvals')refreshApprovalBadge();if(platform.section!=='runs')await renderPlatform();populateLaunch();syncLaunchState();}catch(error){setApprovalBadge(null);notice(error.message);}finally{platform.loading=false;}}
async function navigate(section){platform.section=section;notice('');document.querySelector('.metrics').hidden=section!=='runs';document.querySelector('.workbench').hidden=section!=='runs';$('platform-view').hidden=section==='runs';$('nav-runs').classList.toggle('active',section==='runs');document.querySelectorAll('[data-section]').forEach(b=>b.classList.toggle('active',b.dataset.section===section));$('page-title').textContent=section==='runs'?'执行工作台':sections[section][1];$('page-description').textContent=section==='runs'?'从任务到结果，让每一步执行清晰可见。':sections[section][2];if(section!=='runs')await platformLoad();}
function createToolbar(kind,labelText='新建配置'){const bar=node('div','platform-toolbar');bar.append(node('span','section-label','CONFIGURE · RUN · OBSERVE'));if(kind)bar.append(button('＋ '+labelText,()=>edit(kind), 'primary'));bar.append(button('↻ 刷新',platformLoad));return bar;}
async function renderPlatform(){const data=platform.data,section=platform.section,view=$('platform-view');if(!data)return;view.replaceChildren();const grids=['agents','models','mcp','workflows','evaluations','memory'];
 if(grids.includes(section)){view.append(createToolbar(section,({agents:'新建 Agent',models:'添加模型',mcp:'添加 MCP',workflows:'编排工作流',evaluations:'新建评测',memory:'写入记忆'})[section]));
 if(section==='evaluations'){const metricsHost=node('div','platform-metrics-host');metricsHost.id='platform-metrics';metricsHost.append(node('p','quant-loading','正在加载平台指标…'));view.append(metricsHost);loadPlatformMetrics(metricsHost);}
 const grid=node('div','feature-grid');
 for(const item of data[section]){const c=card(item.name,section==='models'?item.model:section==='agents'?(item.instructions||'未设置系统指令'):section==='mcp'?item.url:section==='memory'?item.content:section==='workflows'?`${item.steps.length} 个执行节点`:`${item.cases.length} 个回归用例`);
 if(section==='models'){pills(c,[item.base_url,item.api_key_env,item.has_key?'密钥已配置':'密钥未配置']);}
 if(section==='agents'){const model=boundModel(item);pills(c,[model?model.name:'未绑定模型 · 不可执行',item.tools.length+' 工具',item.skills.length+' Skills',item.mcp_ids.length+' MCP',item.memory?'记忆已启用':'']);const start=button('启动任务 ↗',()=>launch({mode:'agent',agent_id:item.id}),'primary');if(!model)start.disabled=true;actions(c,[start,button('编辑',()=>edit(section,item)),deleteButton(section,item)]);}
 else if(section==='workflows'){const graph=node('div','flow-preview');for(const step of item.steps)graph.append(node('span','flow-node',(step.depends_on.length?'↳ ':'◉ ')+step.name));c.append(graph);actions(c,[button('运行工作流 ↗',()=>launch({mode:'workflow',workflow_id:item.id}),'primary'),button('编辑',()=>edit(section,item)),deleteButton(section,item)]);}
 else if(section==='evaluations'){actions(c,[button('执行评测 ↗',()=>executeEvaluation(item),'primary'),button('编辑',()=>edit(section,item)),deleteButton(section,item)]);}
 else{if(section==='mcp')pills(c,[item.transport,item.has_key?'Bearer 已配置':'无额外令牌',data.health.mcp_available?'SDK 已安装':'缺少 MCP SDK']);const canTest=section==='models'||section==='mcp';const btns=[];if(canTest)btns.push(testButton(section,item,c));if(section==='mcp'){const savedTest=platform.tests[testKey(section,item)];if(savedTest?.ok&&Array.isArray(savedTest.tools))btns.push(mcpToolsButton(item,savedTest.tools));}btns.push(button('编辑',()=>edit(section,item)),button('查看详情',()=>showViewer(item.name,printable(item))),deleteButton(section,item));actions(c,btns);if(canTest)renderTestStatus(c,section,item);}
 grid.append(c);}
 if(!data[section].length){
  if(section==='models'){const empty=card('还没有模型连接','必须添加模型连接后才能创建 Agent 和执行任务，系统不提供默认模型。');actions(empty,[button('＋ 添加模型',()=>edit('models'),'primary')]);grid.append(empty);}
  else if(section==='agents'){const hasModels=data.models.length>0;const empty=card('还没有 Agent',hasModels?'点击「新建 Agent」并选择模型连接后即可启动任务。':'请先在「模型连接」添加模型，再创建并绑定 Agent。');actions(empty,[hasModels?button('＋ 新建 Agent',()=>edit('agents'),'primary'):button('前往模型连接',()=>navigate('models'),'primary')]);grid.append(empty);}
  else grid.append(card('从这里建立你的'+sections[section][1],'点击上方新建按钮，保存后即可在主网页使用。'));
 }
 view.append(grid);return;}
 if(section==='skills'){view.append(createToolbar(null));const grid=node('div','feature-grid');const safe=card('safe_expression','内置安全表达式工具。计算受限数据表达式，不访问文件、网络或进程。');pills(safe,['read_only','已注册白名单']);actions(safe,[button('配置到 Agent',()=>navigate('agents'))]);grid.append(safe);for(const skill of data.skills){const c=card(skill.name,skill.description);pills(c,[skill.has_scripts?'包含脚本':'指令技能',skill.has_references?'含参考资料':'']);actions(c,[button('阅读技能',async()=>{try{showViewer(skill.name,(await json('/platform/skills/'+encodeURIComponent(skill.id))).content);}catch(e){notice(e.message);}}),button('配置到 Agent',()=>navigate('agents'))]);grid.append(c);}view.append(grid);return;}
 if(section==='sessions'){const bar=createToolbar(null);bar.prepend(button('＋ 新建会话',async()=>{try{await json('/platform/sessions',{method:'POST'});await platformLoad();}catch(e){notice(e.message);}},'primary'));view.append(bar);const grid=node('div','feature-grid');for(const session of data.sessions){const c=card(session.name,`${session.events} 条持久事件 · ${date(session.updated_at)}`);pills(c,[session.id.slice(0,12)]);actions(c,[button('继续对话',()=>launch({mode:'agent',session_id:session.id}),'primary'),button('回放',()=>sessionAction(session,'replay')),button('检查点',()=>sessionAction(session,'checkpoint')),button('创建分支',()=>sessionAction(session,'fork')),button('查看事件',async()=>{try{showViewer(session.name,printable(await json('/platform/sessions/'+encodeURIComponent(session.id))));}catch(e){notice(e.message);}})]);grid.append(c);}if(!data.sessions.length)grid.append(card('还没有会话','新建会话后发送任务，或运行 Agent 后返回查看自动保存的事件。'));view.append(grid);return;}
 if(section==='approvals'){view.append(createToolbar(null));let approvals=[],loadError=null;try{const result=await json('/platform/approvals');approvals=Array.isArray(result?.approvals)?result.approvals:[];}catch(error){loadError=error;}setApprovalBadge(loadError?null:approvals.length);const summary=node('div','page-summary');summary.append(node('span','','待审批操作'),node('strong','',loadError?'—':formatNumber(approvals.length)),node('span','','项'));view.append(summary);const grid=node('div','feature-grid');if(loadError){grid.append(card('审批列表加载失败',String(loadError?.message||'无法获取待审批操作，请稍后重试。')));}else{for(const item of approvals){const c=card('待审批操作',item.run_id);c.append(node('pre','approval-data',printable(item.request)));actions(c,[button('批准',()=>reviewApproval(item,'approve'),'primary'),button('拒绝',()=>reviewApproval(item,'reject')),button('查看执行',async()=>{await navigate('runs');await selectRun(item.run_id);})]);grid.append(c);}if(!approvals.length)grid.append(card('暂无待审批操作','当前没有等待人工确认的操作。工具或外部操作触发审批时，会自动出现在这里。'));}view.append(grid);return;}
 if(section==='observability'){view.append(createToolbar(null));const usageList=state.runs.map(runUsage),reported=usageList.filter(u=>u.total!==null),totalTokens=reported.length?reported.reduce((sum,u)=>sum+u.total,0):null;const succeeded=state.runs.filter(run=>run.status==='succeeded').length,failed=state.runs.filter(run=>run.status==='failed').length;const summary=node('div','audit-summary');for(const [labelText,value] of [['已加载任务',formatNumber(state.runs.length)],['成功',formatNumber(succeeded)],['失败',formatNumber(failed)],['总 Token',formatNumber(totalTokens)]]){const item=node('div','summary-item');item.append(node('span','',labelText),node('strong','',value));summary.append(item);}summary.append(node('p','summary-note','基于已加载任务（共 '+formatNumber(state.runs.length)+' 条，其中 '+formatNumber(reported.length)+' 条报告 usage），仅反映当前已加载数据，不代表全量。'));view.append(summary);const table=node('div','audit-table');for(const run of state.runs){const row=node('div','audit-row'),agent=runAgent(run),usage=runUsage(run),seconds=runDuration(run);const main=node('div','audit-main');main.append(node('span','audit-title',title(run)));const meta=node('div','audit-meta');meta.append(badge(run.status),node('span','audit-agent','Agent：'+(agent?agent.name:'—')),node('span','mono','耗时 '+(seconds===null?'—':seconds.toFixed(1)+' s')));main.append(meta);const usageWrap=node('div','audit-usage');for(const [labelText,value] of [['Prompt',usage.prompt],['Completion',usage.completion],['Total',usage.total]]){const chip=node('span','usage-chip');chip.append(node('span','',labelText+' '),node('strong','',formatNumber(value)));usageWrap.append(chip);}const rowActions=node('div','audit-actions');rowActions.append(button('检查追踪',async()=>{try{const detail=await json('/runs/'+encodeURIComponent(run.id));const trace=detail.result?.trace||[];const wrapper=node('div');pills(wrapper,[trace.length+' 条 trace',detail.result?.trace_id||'']);wrapper.append(node('h3','','Usage'),node('pre','viewer-pre',printable(detail.result?.usage??'执行器未报告 usage')),node('h3','','结构化执行追踪'),node('pre','viewer-pre',printable(trace)));actions(wrapper,[button('打开执行轨迹',async()=>{$('viewer-dialog').close();await navigate('runs');await selectRun(run.id);}),button('下载任务 JSON',()=>downloadRun(detail))]);showViewer(title(run),wrapper);}catch(e){notice(e.message);}}));row.append(main,usageWrap,rowActions);table.append(row);}if(!state.runs.length)table.append(card('尚无执行记录','运行任务后可在此检查 usage、trace 与执行结果。'));view.append(table);return;}
 if(section==='security'){view.append(createToolbar(null));const grid=node('div','feature-grid');for(const [name,desc,tags] of [['身份与隔离',data.health.auth_mode==='token'?'Bearer 身份鉴权已启用，配置、会话与执行按身份隔离。':'本机 dev 模式，使用本地工作空间身份。',['当前模式：'+data.health.auth_mode]],['操作审批','非只读工具沿用服务的人工审批边界，决策绑定实际任务。',['审批中心可操作']],['安全工具','旧任意 Python 执行器不开放给模型。网页只允许白名单工具与已配置的 MCP 集成。',['fail closed']],['重试与幂等','提交带有唯一幂等键；Agent 重试次数和执行预算可在对应配置中设置。',['持久化任务','游标续传']]]){const c=card(name,desc);pills(c,tags);grid.append(c);}const modelTotal=modelCount(data),agentTotal=agentCount(data);const binding=card('模型连接与 Agent 配置',`已配置 ${modelTotal} 个模型连接、${agentTotal} 个 Agent。系统不提供默认模型，创建 Agent 前必须先添加模型连接并绑定，执行时必须选择已绑定模型的 Agent。`);pills(binding,['模型连接 '+modelTotal,'Agent '+agentTotal]);grid.append(binding);for(const agent of data.agents){const model=boundModel(agent),usage=loadedAgentUsage(agent.id),capText=formatNumber(agent.tokens),ratioText=usage.total!==null&&typeof agent.tokens==='number'&&agent.tokens>0?((usage.total/agent.tokens)*100).toFixed(1)+'%':'—';const c=card(agent.name+' · 执行预算',model?'已绑定模型连接：'+model.name+'，可以启动任务。':'未绑定模型连接 · 不可执行，请先在「Agent 管理」为该 Agent 绑定模型。');if(!model)c.classList.add('card-danger');pills(c,[[model?'已绑定模型：'+model.name:'未绑定模型 · 不可执行',model?'':'danger'],['模型调用上限 '+formatNumber(agent.model_calls)],['工具调用上限 '+formatNumber(agent.tool_calls)],['Token 上限 '+capText],['执行秒数上限 '+formatNumber(agent.seconds)],['最大重试 '+formatNumber(agent.max_retry)],agent.blocked_terms?'已配置输入规则':'未配置输入规则']);const usageLine=node('p','budget-usage');usageLine.append(node('span','','已加载任务 Token 用量合计：'),node('strong','',formatNumber(usage.total)),node('span','',' / Token 上限 '+capText+'（占上限 '+ratioText+'）'));c.append(usageLine,node('p','budget-scope','统计范围：基于已加载任务中该 Agent 关联的 '+formatNumber(usage.matched)+' 条记录（其中 '+formatNumber(usage.reported)+' 条报告 usage），仅反映当前已加载范围，不代表全量账单。'));actions(c,[button('编辑预算和策略',()=>edit('agents',agent))]);grid.append(c);}view.append(grid);return;}
 if(section==='capabilities'){view.append(createToolbar(null));const grid=node('div','feature-grid');const capabilities=[['Agent Loop / 模型 / 工具','已接入','agents',`独立 Agent、系统指令、安全表达式、结构化输出与 hooks 事件；系统不提供默认模型，必须先添加模型连接并绑定到 Agent 才能执行；模型连接支持添加、编辑、测试连接与删除，Agent 配置支持删除。当前已配置 ${modelCount(data)} 个模型连接、${agentCount(data)} 个 Agent。`],['Skills / MCP','已接入','skills','实际扫描项目技能；配置 MCP 后可测试连接并发现工具列表，外部操作仍需人工审批；MCP 配置支持编辑、测试连接与删除。'],['会话 / 上下文 / Checkpoint','已接入','sessions','持久化 SessionStore、上下文延续、检查点保存、事件回放与会话分支。'],['记忆 / 自我学习','部分接入','memory','仅接入显式记忆检索：手动写入记忆，启用记忆的 Agent 在任务中检索这些记录，记忆记录支持删除；外部 Mem0 未接入，自我学习/反思候选晋升未接入，需单独适配。'],['LightFlow / 多 Agent','已接入','workflows','通过 Agent 节点和依赖图由 LightFlow 执行确定性多步骤任务，保存时校验节点引用与依赖循环，工作流配置支持删除。'],['LightEvaluator / Trace','已接入','evaluations','LightEvaluator 对固定用例检查输出内容与工具断言，记录 trace、usage，并支持下载任务 JSON；评测配置支持删除。'],['策略 / 预算 / 审批 / 重试','已接入','security','沿用现有副作用边界、取消与人工审批，支持 Agent 执行预算（模型/工具调用、Token、秒数）、重试与幂等键。'],['动态 LightDAG / Provider / 研究扩展','尚未接入当前执行服务','capabilities',data.health.research_available?'研究扩展可被导入，但其宿主与工作目录授权仍需独立配置。':'当前未安装 LightResearch；不能通过网页启动研究扩展。'],['外部 Codex / 进程 / Docker 后端','尚未接入当前执行服务','capabilities','需要显式宿主 Provider 与受授权工作目录，当前网页不声称这些能力可运行。']];for(const [name,status,target,description] of capabilities){const c=card(name,description);pills(c,[status]);if(target!=='capabilities')actions(c,[button('进入功能区 ↗',()=>navigate(target))]);grid.append(c);}view.append(grid);}
}
async function sessionAction(session,action){try{const result=await json('/platform/sessions/'+encodeURIComponent(session.id)+'/'+action,{method:'POST'});showViewer(({replay:'会话回放',checkpoint:'检查点已保存',fork:'分支已创建'})[action],printable(result));await platformLoad();}catch(e){notice(e.message);}}
async function reviewApproval(item,decision){try{await json('/runs/'+encodeURIComponent(item.run_id)+'/approvals/'+encodeURIComponent(item.approval_id),{method:'POST',body:JSON.stringify({decision})});await renderPlatform();refresh();}catch(e){notice(e.message);refreshApprovalBadge();}}
function downloadRun(run){const blob=new Blob([printable(run)],{type:'application/json'});const url=URL.createObjectURL(blob),a=node('a');a.href=url;a.download='harness-'+run.id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function launchGuide(message,actionLabel,section){
 const guide=$('launch-guide');guide.replaceChildren();guide.hidden=!message;
 if(!message)return;
 guide.append(node('span','',message));
 if(actionLabel&&section)guide.append(button(actionLabel,()=>{$('create-dialog').close();navigate(section);},'primary'));
}
function missingWorkflowAgents(workflow){return (workflow?.steps||[]).filter(step=>!boundModel(agentById(step.agent_id)));}
function syncLaunchState(){
 const data=platform.data,mode=platform.launch?.mode||'agent',agentSelect=$('launch-agent'),submit=$('submit-run');
 let blocked=false;
 if(mode==='workflow'){
  const workflow=(data?.workflows||[]).find(w=>w.id===platform.launch.workflow_id);
  if(!workflow){launchGuide('未找到要运行的工作流，请刷新后重试。');blocked=true;}
  else{const missing=missingWorkflowAgents(workflow);if(missing.length){launchGuide('工作流引用了未绑定模型的 Agent（节点：'+missing.map(step=>step.name||'未命名节点').join('、')+'），请先在「Agent 管理」为对应 Agent 绑定模型后再启动。','前往 Agent 管理','agents');blocked=true;}else launchGuide('');}
 }else{
  const models=data?.models||[],agents=data?.agents||[];
  if(!data){launchGuide('正在加载配置，请稍候…');blocked=true;}
  else if(!models.length){launchGuide('请先在「模型连接」添加模型，再创建并绑定 Agent','前往模型连接','models');blocked=true;}
  else if(!agents.some(agent=>boundModel(agent))){launchGuide('还没有可用的 Agent，请先在「Agent 管理」创建并绑定模型。','前往 Agent 管理','agents');blocked=true;}
  else{launchGuide('');const selected=agentById(agentSelect.value);if(agentSelect.value&&!boundModel(selected)){launchGuide('请选择已绑定模型的 Agent 后再启动执行。');blocked=true;}}
 }
 agentSelect.required=mode==='agent';
 agentSelect.disabled=mode!=='agent';
 submit.disabled=blocked||state.submitting;
 return !blocked;
}
function populateLaunch(){
 const agentSelect=$('launch-agent'),sessionSelect=$('launch-session'),agentValue=agentSelect.value,sessionValue=sessionSelect.value;
 agentSelect.replaceChildren();
 const placeholder=node('option','','请选择已绑定模型的 Agent');placeholder.value='';agentSelect.append(placeholder);
 for(const agent of platform.data?.agents||[]){const bound=!!boundModel(agent);const option=node('option','',bound?agent.name:agent.name+'（未绑定模型）');option.value=agent.id;option.disabled=!bound;agentSelect.append(option);}
 agentSelect.value=[...agentSelect.options].some(option=>option.value===agentValue&&!option.disabled)?agentValue:'';
 sessionSelect.replaceChildren();
 for(const [value,text] of selectOptions('sessions','新会话（自动保存）')){const option=node('option','',text);option.value=value;sessionSelect.append(option);}
 sessionSelect.value=[...sessionSelect.options].some(option=>option.value===sessionValue)?sessionValue:'';
}
function launch(options={mode:'agent'}){
 platform.launch={mode:'agent',...options};
 populateLaunch();
 const mode=platform.launch.mode;
 const chosenAgent=mode==='agent'&&options.agent_id&&boundModel(agentById(options.agent_id));
 $('launch-agent').value=chosenAgent?options.agent_id:'';
 $('launch-session').value=options.session_id||'';
 $('execution-config').hidden=mode!=='agent';
 $('launch-context').hidden=mode==='agent';
 const workflow=mode==='workflow'?(platform.data?.workflows||[]).find(w=>w.id===options.workflow_id):null;
 $('launch-context').textContent=mode==='workflow'?'运行工作流：'+(workflow?.name||'未找到工作流'):'';
 syncLaunchState();
 if(mode==='agent'&&options.agent_id&&!chosenAgent&&platform.data&&(platform.data.models||[]).length&&(platform.data.agents||[]).some(agent=>boundModel(agent)))launchGuide('所选 Agent 未绑定模型，请选择已绑定模型的 Agent。');
 openCreate();
}
async function executeEvaluation(config){if(state.submitting)return;const targetAgent=agentById(config.agent_id);if(!boundModel(targetAgent)){notice('评测「'+config.name+'」引用的 Agent 未绑定模型，请先在「Agent 管理」绑定模型后再执行。');return;}state.submitting=true;try{const run=await json('/platform/execute',{method:'POST',body:JSON.stringify({query:'评测：'+config.name,mode:'evaluation',evaluation_id:config.id,idempotency_key:crypto.randomUUID()})});state.runs=[run,...state.runs.filter(r=>r.id!==run.id)];await navigate('runs');await selectRun(run.id);}catch(e){notice(e.message);}finally{state.submitting=false;}}
function edit(kind,item={}){platform.editor={kind,item};$('editor-title').textContent=(item.id?'编辑':'新建')+sections[kind][1];$('editor-fields').replaceChildren();$('editor-error').hidden=true;$('editor-submit').textContent='保存配置';$('editor-submit').disabled=false;const fields=$('editor-fields');fields.append(field('name','名称','text',item.name||''));
 if(kind==='models'){
  const bailianUrl='https://dashscope.aliyuncs.com/compatible-mode/v1';
  const urlField=field('base_url','兼容 API 地址','url',item.base_url||bailianUrl);
  const sourceField=field('api_key_source','API Key 来源','select',item.api_key_source||'manual',[
   ['manual','手动填写'],['env','从环境变量读取'],
  ]);
  const variables=new Map((platform.data?.model_key_variables||[]).map(entry=>[entry.name,entry.base_url]));
  if(item.api_key_env&&!variables.has(item.api_key_env))variables.set(item.api_key_env,item.base_url);
  const options=[['','请选择环境变量'],...[...variables].map(([name,endpoint])=>[
   name,endpoint?name:name+'（未绑定 API 地址）',!endpoint,
  ])];
  const envField=field('api_key_env','本地环境变量','select',item.api_key_env||'',options);
  if(variables.size===0)envField.append(node('span','form-note','未发现可用的模型环境变量。设置后重启控制台。'));
  const hasManualKey=item.has_key&&item.api_key_source!=='env';
  const keyField=field('api_key',hasManualKey?'API Key（留空保留原密钥）':'API Key（必填）','password','');
  const url=urlField.querySelector('input'),source=sourceField.querySelector('select');
  const env=envField.querySelector('select');
  const key=keyField.querySelector('input');
  let manualUrl=url.value;
  function updateKeySource(){
   const useEnvironment=source.value==='env';
   if(useEnvironment){if(!url.readOnly)manualUrl=url.value;url.value=variables.get(env.value)||'';}
   else if(url.readOnly)url.value=manualUrl;
   url.readOnly=useEnvironment;
   keyField.style.display=useEnvironment?'none':'';
   envField.style.display=useEnvironment?'':'none';
   env.disabled=!useEnvironment;
   env.required=useEnvironment;
   key.disabled=useEnvironment;
   key.required=!useEnvironment&&!hasManualKey;
  }
  source.addEventListener('change',updateKeySource);
  env.addEventListener('change',updateKeySource);
  updateKeySource();
  fields.append(field('model','模型标识','text',item.model||''),sourceField,envField,urlField,keyField);
 }
 if(kind==='mcp'){fields.append(field('url','服务地址','url',item.url||''),field('transport','传输协议','select',item.transport||'streamable-http',[['streamable-http','Streamable HTTP'],['sse','SSE']]),field('api_key',item.has_key?'Bearer 令牌（留空保留）':'Bearer 令牌（可选）','password',''));}
 if(kind==='agents'){const modelField=field('model_id','模型连接','select',item.model_id||'',selectOptions('models','请选择模型连接'));modelField.querySelector('select').required=true;fields.append(modelField,field('instructions','系统指令 / 角色','textarea',item.instructions||''),optionalChoices('tools','工具',item.tools||[],[['safe_expression','安全表达式 safe_expression']]),optionalChoices('skills','Skills',item.skills||[],platform.data.skills.map(s=>[s.id,s.name])),optionalChoices('mcp_ids','MCP 集成',item.mcp_ids||[],platform.data.mcp.map(m=>[m.id,m.name])),field('memory','启用已审核记忆检索','checkbox',item.memory||false),field('tree_of_thought','启用思维树（增加模型调用）','checkbox',item.tree_of_thought||false));const budgets=node('div','form-grid');for(const [key,labelText,def,max] of [['max_retry','最大重试',3,10],['model_calls','模型调用预算',20,100],['tool_calls','工具调用预算',30,200],['tokens','Token 预算',32000,1000000],['seconds','执行秒数预算',300,3600]]){const f=field(key,labelText,'number',item[key]??def);f.querySelector('input').min=key==='tool_calls'?'0':'1';f.querySelector('input').max=String(max);budgets.append(f);}fields.append(budgets,field('blocked_terms','输入拦截词（每行一条）','textarea',item.blocked_terms||''));if(!(platform.data?.models||[]).length){fields.append(node('p','form-note','还没有模型连接，请先在「模型连接」添加模型，再创建并绑定 Agent。'));fields.append(button('前往模型连接',()=>{$('editor-dialog').close();navigate('models');},'primary'));}}
 if(kind==='memory')fields.append(field('content','记忆内容（供 Agent 检索）','textarea',item.content||''));
 if(kind==='workflows'){fields.append(node('p','form-note','节点可以选择不同 Agent，执行 Agent 必选且必须已绑定模型。依赖节点以名称匹配，保存时检查引用和循环。'));const rows=node('div','builder-rows');rows.id='builder-rows';fields.append(rows);for(const step of item.steps||[{name:'分析',agent_id:'',instruction:'分析任务并制定方案',depends_on:[],max_retry:1},{name:'执行',agent_id:'',instruction:'根据前序方案完成任务',depends_on:['分析'],max_retry:1}])addFlowRow(step);fields.append(button('＋ 添加节点',()=>addFlowRow({name:'步骤 '+($('builder-rows').children.length+1)})));if(!(platform.data?.agents||[]).some(agent=>boundModel(agent)))fields.append(node('p','form-note','还没有已绑定模型的 Agent，请先到「Agent 管理」创建并绑定模型。'));}
 if(kind==='evaluations'){const agentField=field('agent_id','被评测 Agent','select',item.agent_id||'',agentOptions());agentField.querySelector('select').required=true;fields.append(agentField,node('p','form-note','输出断言区分大小写；工具名称使用实际注册名称。'));const rows=node('div','builder-rows');rows.id='builder-rows';fields.append(rows);for(const c of item.cases||[{name:'算术回归',query:'计算 17 + 25，只输出答案。',expected:'42'}])addCaseRow(c);fields.append(button('＋ 添加用例',()=>addCaseRow({name:'用例 '+($('builder-rows').children.length+1)})));if(!(platform.data?.agents||[]).some(agent=>boundModel(agent)))fields.append(node('p','form-note','还没有已绑定模型的 Agent，请先到「Agent 管理」创建并绑定模型。'));}
 for(const input of fields.querySelectorAll('input[type=text],input[type=url]')){if(input.name==='name'||['model','base_url','url'].includes(input.name))input.required=true;}
 if(kind==='agents'&&!(platform.data?.models||[]).length)$('editor-submit').disabled=true;
 $('editor-dialog').showModal();}
function builderField(row,key,labelText,type,value,options){const f=field(key,labelText,type,value,options);const input=f.querySelector('input,textarea,select');input.removeAttribute('id');input.dataset.key=key;f.removeAttribute('for');row.append(f);return input;}
function addFlowRow(step){const row=node('div','builder-row');builderField(row,'name','节点名称','text',step.name||'');const agentField=builderField(row,'agent_id','执行 Agent','select',step.agent_id||'',agentOptions());agentField.required=true;builderField(row,'depends_on','依赖节点名称（逗号分隔）','text',(step.depends_on||[]).join(', '));builderField(row,'instruction','节点指令','textarea',step.instruction||'');builderField(row,'max_retry','最大重试','number',step.max_retry||1);row.append(button('移除此节点',()=>row.remove()));$('builder-rows').append(row);}
function addCaseRow(c){const row=node('div','builder-row');for(const [key,labelText,type,value] of [['name','用例名称','text',c.name||''],['query','测试输入','textarea',c.query||''],['expected','输出应包含','text',c.expected||''],['expected_tools','必须调用工具（逗号分隔）','text',(c.expected_tools||[]).join(', ')],['forbidden_tools','禁止调用工具（逗号分隔）','text',(c.forbidden_tools||[]).join(', ')]])builderField(row,key,labelText,type,value);row.append(button('移除此用例',()=>row.remove()));$('builder-rows').append(row);}
function readBuilder(){return [...$('builder-rows').children].map(row=>Object.fromEntries([...row.querySelectorAll('[data-key]')].map(e=>{let value=e.value;if(['depends_on','expected_tools','forbidden_tools'].includes(e.dataset.key))value=value.split(/[,，]/).map(s=>s.trim()).filter(Boolean);if(e.type==='number')value=Number(value);return [e.dataset.key,value];})));}
$('editor-form').onsubmit=async event=>{event.preventDefault();const {kind,item}=platform.editor,form=$('editor-form');const get=name=>form.elements.namedItem(name)?.value;const value={name:get('name')};if(item.id)value.id=item.id;
 if(kind==='models')Object.assign(value,{model:get('model'),base_url:get('base_url'),api_key_source:get('api_key_source'),api_key_env:get('api_key_env'),api_key:get('api_key_source')==='manual'?get('api_key'):''});if(kind==='mcp')Object.assign(value,{url:get('url'),transport:get('transport'),api_key:get('api_key')});if(kind==='memory')value.content=get('content');
 if(kind==='agents'){for(const key of ['model_id','instructions','blocked_terms'])value[key]=get(key);for(const key of ['tools','skills','mcp_ids'])value[key]=selected(key);for(const key of ['memory','tree_of_thought'])value[key]=form.elements.namedItem(key).checked;for(const key of ['max_retry','model_calls','tool_calls','tokens','seconds'])value[key]=Number(get(key));}
 if(kind==='agents'){
  if(!(platform.data?.models||[]).length){$('editor-error').textContent='请先在「模型连接」添加模型，再创建并保存 Agent。';$('editor-error').hidden=false;return;}
  if(!(platform.data?.models||[]).some(m=>m.id===value.model_id)){$('editor-error').textContent='请选择有效的模型连接。';$('editor-error').hidden=false;return;}
 }
 if(kind==='workflows'){
  value.steps=readBuilder();
  const missing=value.steps.filter(step=>!step.agent_id||!agentById(step.agent_id));
  if(missing.length){$('editor-error').textContent='工作流每个节点都必须选择执行 Agent。';$('editor-error').hidden=false;return;}
 }
 if(kind==='evaluations'){
  value.agent_id=get('agent_id');
  value.cases=readBuilder();
  if(!agentById(value.agent_id)){$('editor-error').textContent='请选择被评测 Agent。';$('editor-error').hidden=false;return;}
 }
 $('editor-submit').disabled=true;$('editor-error').hidden=true;try{await json('/platform/'+kind,{method:'POST',body:JSON.stringify(value)});for(const e of form.querySelectorAll('input[type=password]'))e.value='';$('editor-dialog').close();await platformLoad();}catch(error){$('editor-error').textContent=error.message;$('editor-error').hidden=false;}finally{$('editor-submit').disabled=platform.editor?.kind==='agents'&&!(platform.data?.models||[]).length;}};
$('editor-close').onclick=()=>$('editor-dialog').close();$('editor-cancel').onclick=()=>$('editor-dialog').close();$('viewer-close').onclick=()=>$('viewer-dialog').close();
for(const [key,[icon,labelText]] of Object.entries(sections)){const b=button('',()=>navigate(key),'nav');b.dataset.section=key;b.append(node('span','',icon),node('span','',labelText));if(key==='approvals'){const count=node('span','nav-count','');count.id='approval-nav-count';count.hidden=true;b.append(count);}$('platform-nav').append(b);}
$('launch-agent').addEventListener('change',()=>{if((platform.launch?.mode||'agent')==='agent')syncLaunchState();});
$('nav-runs').onclick=()=>navigate('runs');$('new-run').onclick=()=>launch();$('empty-new').onclick=()=>launch();
$('create-form').onsubmit=async event=>{event.preventDefault();if(state.submitting)return;const query=$('task-input').value.trim();if(!query){$('task-input').focus();return;}if(!syncLaunchState())return;const options={...platform.launch};if(options.mode==='agent'){if(!boundModel(agentById($('launch-agent').value))){launchGuide('请选择已绑定模型的 Agent 后再启动执行。');$('launch-agent').focus();return;}options.agent_id=$('launch-agent').value;options.session_id=$('launch-session').value;}if(options.mode==='workflow'){const workflow=(platform.data?.workflows||[]).find(w=>w.id===options.workflow_id);if(!workflow||missingWorkflowAgents(workflow).length){syncLaunchState();return;}}state.submitting=true;$('submit-run').disabled=true;submissionKey??=crypto.randomUUID();try{const run=await json('/platform/execute',{method:'POST',body:JSON.stringify({query,...options,idempotency_key:submissionKey})});submissionKey=null;$('create-dialog').close();$('task-input').value='';state.runs=[run,...state.runs.filter(r=>r.id!==run.id)];await navigate('runs');await selectRun(run.id);renderList();}catch(error){notice(error.message);$('create-dialog').close();}finally{state.submitting=false;$('submit-run').disabled=false;}};
const originalSettings=$('settings-form').onsubmit;$('settings-form').onsubmit=async event=>{platform.data=null;$('platform-view').replaceChildren();await originalSettings(event);await platformLoad();};
platformLoad();
