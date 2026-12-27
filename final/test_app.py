import csv,json,os,subprocess,sys,time,urllib.request
from pathlib import Path
from playwright.sync_api import expect, sync_playwright
root=Path(__file__).parent
url='http://127.0.0.1:8766'
env=dict(os.environ,PORT='8766')
server=subprocess.Popen([sys.executable,'server.py'],cwd=root,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 for _ in range(60):
  try:urllib.request.urlopen(url+'/api/evidence',timeout=1);break
  except Exception:time.sleep(.3)
 else:raise RuntimeError('Server did not start')
 with sync_playwright() as p:
  # Prefer Playwright's Chromium, falling back to installed Chrome.
  channel = None if Path(p.chromium.executable_path).is_file() else 'chrome'
  b = p.chromium.launch(headless=True, channel=channel)
  print('Browser:', channel or 'chromium', b.version)
  page=b.new_page(viewport={'width':1440,'height':1000},accept_downloads=True)
  errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  page.goto(url);page.get_by_role('heading',name='Quality intelligence, grounded in evidence').wait_for();assert page.get_by_text('89.74%').count()>0
  (root/'screenshots').mkdir(exist_ok=True)
  page.screenshot(path=str(root/'screenshots/overview.png'),full_page=True)
  page.get_by_role('button',name='Dataset explorer').click();expect(page.locator('#pager')).to_contain_text('10,885 rows');page.locator('#records table').wait_for()
  page.locator('#project').select_option('cm1');expect(page.locator('#pager')).to_contain_text('498 rows')
  page.screenshot(path=str(root/'screenshots/dataset.png'),full_page=True)
  page.get_by_role('button',name='Model laboratory').click();page.get_by_role('heading',name='Operating policy comparison').wait_for();page.screenshot(path=str(root/'screenshots/models.png'),full_page=True)
  page.get_by_role('button',name='Defect predictor').click();page.locator('#sample').click();page.get_by_text('Loaded CM1 module').wait_for();page.get_by_role('button',name='Analyze module').click();page.get_by_role('heading',name='Model review score').wait_for();page.screenshot(path=str(root/'screenshots/predict.png'),full_page=True)
  page.get_by_role('button',name='Batch analysis').click();page.locator('#file').set_input_files(str(root/'data/cm1.csv'));page.locator('#batchBtn').click();page.get_by_role('heading',name='498 modules scored').wait_for();page.screenshot(path=str(root/'screenshots/batch.png'),full_page=True)
  with page.expect_download() as d:page.locator('#export').click()
  assert d.value.suggested_filename=='defectiq_ranked_results.csv'
  with d.value.path().open(encoding='utf-8-sig', newline='') as exported:
   assert len(list(csv.DictReader(exported))) == 498, 'Incomplete CM1 export'
  page.get_by_role('button',name='Evidence & reports').click();page.get_by_role('heading',name='External CM1 benchmark').wait_for();page.screenshot(path=str(root/'screenshots/evidence.png'),full_page=True)
  page.locator('#theme').click();assert 'light' in page.locator('body').get_attribute('class')
  page.set_viewport_size({'width':390,'height':844});page.get_by_role('button',name='Overview').click();assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
  assert not errors,errors
  b.close()
 # API rejection; no fake values or random scores.
 req=urllib.request.Request(url+'/api/predict',data=json.dumps({'metrics':{'loc':1}}).encode(),headers={'Content-Type':'application/json'})
 try:urllib.request.urlopen(req);raise AssertionError('Invalid request accepted')
 except urllib.error.HTTPError as e:assert e.code==400
 print('PASS: 6 views, sample inference, batch analysis, CSV export, theme, mobile overflow, invalid input rejection; zero JS errors')
finally:server.terminate();server.wait(timeout=10)
