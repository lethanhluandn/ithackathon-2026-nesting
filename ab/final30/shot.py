import time
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(headless=True)
    pg=b.new_page(viewport={'width':1600,'height':900})
    pg.goto('http://127.0.0.1:8765'); pg.wait_for_timeout(1500)
    pg.locator('input[type=number]').first.fill('667')
    pg.get_by_role('button',name='Load',exact=True).click(); pg.wait_for_timeout(1500)
    r=pg.locator('input[type=range]').first
    r.evaluate("(e)=>{const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;s.call(e,'120');e.dispatchEvent(new Event('input',{bubbles:true}));e.dispatchEvent(new Event('change',{bubbles:true}))}")
    pg.wait_for_timeout(500)
    pg.screenshot(path='ab/final30/shots/pre.png')
    t0=time.time(); pg.get_by_role('button',name='Solve').click()
    while time.time()-t0<22: time.sleep(0.2)
    pg.screenshot(path='ab/final30/shots/run.png')
    while time.time()-t0<150:
        if pg.get_by_role('button',name='Stop').is_disabled() and time.time()-t0>10: break
        time.sleep(1)
    pg.wait_for_timeout(2500)
    pg.screenshot(path='ab/final30/shots/done.png')
    print('wall',time.time()-t0)
    b.close()
