const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.join(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'index.html'), 'utf8').replace(/\r\n/g, '\n');
const start = html.indexOf('function renderResearchEvidence(');
const source = html.slice(start, html.indexOf('\nfunction renderMarketScan(', start));
function fixture() {
  const element = {innerHTML:'', textContent:''};
  const ctx = {document:{getElementById:()=>element}, currentUser:{id:'test'},
    currentBrokerConnection:{id:'test',updated_at:'test'}, authSession:{access_token:'test'},
    renderEvidenceScorecard:()=>'', esc:String, fmtOrderTime:String, Date};
  vm.createContext(ctx); vm.runInContext(source, ctx);
  return {element, render:payload=>ctx.renderResearchEvidence(payload), ctx};
}
function payload(count) {
  return {account_marks:Array.from({length:count}, (_,i)=>({equity:100,
    observed_at:i===0?'2026-12-24T17:45:00Z':'2026-12-01T15:00:00Z'}))};
}
test('account equity labels the received sample and conservatively discloses the history cap',()=>{
  const {element,render}=fixture();
  for (const count of [999,1000,1001]) {
    render(payload(count));
    assert.ok(element.innerHTML.includes('Received account marks: '+count.toLocaleString()));
    assert.equal(element.innerHTML.includes('earlier marks may be omitted'),count>=1000);
    assert.ok(element.innerHTML.includes('2026-12-24T17:45:00Z'));
    assert.ok(element.innerHTML.includes('2026-12-01T15:00:00Z'));
    assert.ok(element.innerHTML.includes('manual activity and cash transfers'));
    assert.ok(element.innerHTML.includes('not a verified strategy return'));
    assert.ok(element.innerHTML.includes('Fees are unverified'));
  }
  render(payload(999));
  assert.ok(!element.innerHTML.includes('earlier marks may be omitted'));
});
test('empty and signed-out evidence preserve their existing states',()=>{
  const {element,render,ctx}=fixture();
  render(payload(0));
  assert.ok(element.innerHTML.includes('No forward account marks yet'));
  assert.ok(!element.innerHTML.includes('earlier marks may be omitted'));
  render(null);
  assert.ok(element.textContent.includes('Sign in and verify a Paper broker'));
  assert.equal(ctx.currentEvidenceReport,null);
  assert.equal(ctx.currentEvidenceScope,null);
});
test('both shipped workspace HTML copies use the same history disclosure',()=>{
  assert.equal(html,fs.readFileSync(path.join(root,'dashboard_app/index.html'),'utf8').replace(/\r\n/g,'\n'));
});
