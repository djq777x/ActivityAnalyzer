import { chromium } from 'playwright';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import fs from 'node:fs/promises';
const browser=await chromium.launch({channel:'msedge',headless:true});
try{
 const page=await browser.newPage({viewport:{width:1440,height:960}});
 let failed=[];
 page.on('pageerror',e=>failed.push(e.message));
 await page.goto(pathToFileURL(resolve('private/index.html')).href);
 if(await page.locator('nav button').count()!==75)throw Error('selection');
 await page.waitForFunction(()=>document.querySelector('#player').readyState>=2);
 await page.locator('#priority').click();
 if(await page.locator('nav button').count()!==10)throw Error('priority');
 await page.locator('nav button').filter({hasText:'D16-26'}).click();
 await page.waitForFunction(()=>document.querySelectorAll('video').length===2&&Array.from(document.querySelectorAll('video')).every(x=>x.readyState>=2));
 await page.locator('#seek').click();
 await page.waitForFunction(()=>document.querySelector('#player').currentTime>8);
 await page.screenshot({path:'private/browser.png'});
 await page.locator('#clear').click();
 await page.selectOption('#cam','D16');
 await page.selectOption('#q','卧躺');
 await page.selectOption('#k','卧躺与标注冲突');
 if(await page.locator('nav button').count()!==10)throw Error('filters');
 if(failed.length)throw Error(failed.join(' '));
 console.log('PASS 75 items / 10 priorities / D16-26 main and zoom / seek / 10 lying cases');
}finally{await browser.close()}
