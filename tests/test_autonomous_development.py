import io
import json
from pathlib import Path
import urllib.error
import urllib.request

import pytest

from autonomy.coordinator import guard, load, operate, save
from scripts.read_query import read_query


class Clock:
    value=0
    def now(self):return self.value
    def sleep(self,n):self.value+=n


def request():
    return urllib.request.Request('https://example.test/query',data=b'{"query":"select 1"}',headers={'Authorization':'Bearer test-secret'})


def transport(outcomes, clock=None, duration=0):
    calls=[]
    def open_(req,timeout):
        calls.append((req,timeout))
        if clock:clock.value+=duration
        result=outcomes.pop(0)
        if isinstance(result,Exception):raise result
        return io.BytesIO(result)
    return open_,calls


def http(code,headers=None):return urllib.error.HTTPError('https://example.test',code,'diagnostic error',headers or {},None)


def test_retry_recovers_with_same_request_and_bounded_timeouts():
    c=Clock();req=request();op,calls=transport([http(544),b'{"ok":true}'])
    assert read_query(req,'status',opener=op,monotonic=c.now,sleep=c.sleep)=={'ok':True}
    assert len(calls)==2 and all(r is req and t<=20 for r,t in calls) and c.value==1


@pytest.mark.parametrize('action',['deploy-db','deploy-api','restart-worker','train-candidate','verify-audit','verify-scheduler','verify-research','verify-daily-risk','verify-scanner','unknown'])
def test_mutations_and_fixture_actions_are_never_retried(action):
    op,calls=transport([http(544),b'{}'])
    with pytest.raises(urllib.error.HTTPError):read_query(request(),action,opener=op)
    assert len(calls)==1 and calls[0][1]==45


@pytest.mark.parametrize('code',[400,401,403])
def test_auth_and_validation_fail_without_retry_or_secret_output(code,capsys):
    op,calls=transport([http(code),b'{}'])
    with pytest.raises(urllib.error.HTTPError):read_query(request(),'status',opener=op)
    assert len(calls)==1 and 'test-secret' not in str(capsys.readouterr())


def test_retry_limits_deadline_and_retry_after():
    c=Clock();op,calls=transport([http(544)]*3)
    with pytest.raises(urllib.error.HTTPError):read_query(request(),'performance',opener=op,monotonic=c.now,sleep=c.sleep)
    assert len(calls)==3 and c.value==3
    c=Clock();op,calls=transport([http(544)]*3,c,20)
    with pytest.raises((TimeoutError,urllib.error.HTTPError)):read_query(request(),'status',opener=op,monotonic=c.now,sleep=c.sleep)
    assert len(calls)<=3 and calls[-1][1]<=12
    c=Clock();op,calls=transport([http(429,{'Retry-After':'120'}),b'{}'])
    with pytest.raises(TimeoutError):read_query(request(),'status',opener=op,monotonic=c.now,sleep=c.sleep)
    assert len(calls)==1 and c.value==0


def test_timeout_reads_recover_but_invalid_json_and_network_errors_do_not():
    c=Clock();op,calls=transport([TimeoutError(),b'{}'])
    assert read_query(request(),'audit-research',opener=op,monotonic=c.now,sleep=c.sleep)=={}
    op,calls=transport([b'not json',b'{}'])
    with pytest.raises(json.JSONDecodeError):read_query(request(),'status',opener=op)
    assert len(calls)==1


def test_http_error_bodies_close_and_short_retry_after_is_respected():
    body=io.BytesIO(b'not logged')
    error=urllib.error.HTTPError('https://example.test',403,'denied',{},body)
    op,calls=transport([error])
    with pytest.raises(urllib.error.HTTPError):read_query(request(),'status',opener=op)
    assert body.closed
    c=Clock();op,calls=transport([http(429,{'Retry-After':'2'}),b'{}'])
    assert read_query(request(),'status',opener=op,monotonic=c.now,sleep=c.sleep)=={}
    assert c.value==2 and len(calls)==2
    op,calls=transport([urllib.error.URLError('bad certificate'),b'{}'])
    with pytest.raises(urllib.error.URLError):read_query(request(),'status',opener=op)
    assert len(calls)==1


def test_single_claim_owner_fencing_and_expiry_requires_reconciliation(tmp_path):
    p=tmp_path/'state.json';t='2026-12-21T10:00:00Z'
    assert operate(p,'claim',owner='one',task='fix-reads',now=t)['status']=='saved'
    assert operate(p,'claim',owner='two',task='other',now=t)['status']=='busy'
    with pytest.raises(ValueError):operate(p,'phase',owner='two',phase='review',now=t)
    assert operate(p,'claim',owner='two',task='other',now='2026-12-21T12:00:00Z')['status']=='reconcile_required'
    with pytest.raises(ValueError):operate(p,'reconcile',owner='two',evidence={},now='2026-12-21T12:00:00Z')
    e={'no_active_writer':True,'remote_state_checked':True,'prior_work_reconciled':True,'details':'No active writer; no remote commit; original run stopped.'}
    s=operate(p,'reconcile',owner='two',evidence=e,now='2026-12-21T12:00:00Z')
    assert s['active'] is None and s['history'][0]['outcome']=='reconciled'
    assert operate(p,'claim',owner='two',task='fix-reads',now='2026-12-21T12:01:00Z')['status']=='saved'


def test_success_requires_reviews_ci_and_preserves_attempt_success_and_memory(tmp_path):
    p=tmp_path/'s.json';now='2026-12-21T10:00:00Z'
    operate(p,'claim',owner='one',task='fix-reads',now=now)
    with pytest.raises(ValueError):operate(p,'finish',owner='one',outcome='completed',evidence={'summary':'not done'},now=now)
    e={'summary':'tested published change','tests_passed':True,'ci':'success','commit':'a'*40,
       'ci_commit':'a'*40,'ci_run':1,'published':True,'head_lease_verified':True,'diff_sha256':'b'*64,
       'reviews':[{'role':r,'agent_id':r,'decision':'approve','reviewed_diff_sha256':'b'*64} for r in ['research','critic']]}
    from copy import deepcopy
    for field,value in [('ci_commit','c'*40),('commit','abc'),('published',False)]:
        bad=deepcopy(e);bad[field]=value
        with pytest.raises(ValueError):operate(p,'finish',owner='one',outcome='completed',evidence=bad,now=now)
    bad=deepcopy(e);bad['reviews'][1]['reviewed_diff_sha256']='c'*64
    with pytest.raises(ValueError):operate(p,'finish',owner='one',outcome='completed',evidence=bad,now=now)
    bad=deepcopy(e);bad['reviews'][1]['agent_id']='research'
    with pytest.raises(ValueError):operate(p,'finish',owner='one',outcome='completed',evidence=bad,now=now)
    s=operate(p,'finish',owner='one',outcome='completed',evidence=e,now=now)
    assert s['last_attempt']==s['last_success'] and s['active'] is None
    assert operate(p,'claim',owner='two',task='other',now=now)['status']=='not_due'
    assert operate(p,'claim',owner='two',task='fix-reads',now='2026-12-21T15:00:00Z')['status']=='no_new_evidence'
    assert operate(p,'claim',owner='two',task='fix-reads',evidence_key='new data',now='2026-12-21T15:00:00Z')['status']=='saved'


def test_separate_checkout_invocations_share_an_explicit_canonical_state(tmp_path):
    import subprocess,sys
    script=Path(__file__).resolve().parents[1]/'scripts/autonomy_cycle.py'
    state=tmp_path/'canonical'/'state.json'
    first=tmp_path/'checkout-a';second=tmp_path/'checkout-b';first.mkdir();second.mkdir()
    def call(cwd,owner):
        r=subprocess.run([sys.executable,str(script),'claim','--state',str(state),'--owner',owner,'--task','work'],cwd=cwd,capture_output=True,text=True,check=True)
        return json.loads(r.stdout)['status']
    assert call(first,'first')=='saved'
    assert call(second,'second')=='busy'


def test_atomic_state_and_os_lock_protect_existing_history(tmp_path):
    p=tmp_path/'s.json'
    operate(p,'claim',owner='one',task='item',now='2026-12-21T10:00:00Z')
    before=p.read_bytes()
    with pytest.raises(ValueError):save(p,{'bad':float('nan')})
    assert p.read_bytes()==before
    with guard(p):
        with pytest.raises(OSError):operate(p,'status')
    assert load(p)['active']['owner']=='one'
