// Films the engine doing real work: the command line, then its own page.
//   node demo/record.mjs <work folder> <film kit folder> <song.wav> <models folder>      (demo/serve.py must be running on port 8000)
// SPDX-License-Identifier: MIT | Copyright (c) 2026 MASH
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { execFileSync } from 'node:child_process'; import { fileURLToPath, pathToFileURL } from 'node:url';
const [out, kit, song, models] = process.argv.slice(2), here = path.dirname(fileURLToPath(import.meta.url)), { Recorder, launch } = await import(pathToFileURL(path.resolve(kit, 'record.mjs')));
const web = http.createServer((q, r) => { const f = q.url.startsWith('/font/') ? path.join(path.resolve(kit), path.basename(q.url)) : path.join(here, 'terminal.html'); r.end(fs.readFileSync(f)); }).listen(8126, '127.0.0.1');
const W = 1440, H = 810, b = await launch(), page = await b.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 2, colorScheme: 'light' }), r = new Recorder(page, out, { w: W, h: H });
// The command really runs, and what it prints is what the film shows.
const run = (args) => execFileSync('python3', [path.join(here, 'serve.py'), models, '--cli', ...args], { cwd: path.dirname(song), encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] });
async function cmd(shown, args, { big, keep = (s) => s, hold = 1.4 } = {}) {
  for (let i = 1; i <= shown.length; i += 2) { await page.evaluate((s) => { document.querySelector('#cmd').textContent = s; }, shown.slice(0, i + 1)); r.t += 0.055; await r.snap(); }
  const text = keep(run(args)).trim(); r.t += 0.3; await page.evaluate(([c, o, g]) => window.out(c, o, g), [shown, text, big]); await r.snap(); r.hold(hold); return text;
}
await page.goto('http://localhost:8126/'); await page.waitForTimeout(500); await page.evaluate(() => document.fonts.ready); r.pos = [1500, 900];
r.chapter('terminal'); r.cap('It reads numbers in Bangla.'); await r.snap(); r.hold(0.4); await cmd('mash-mix text numbers 2026', ['text', 'numbers', '2026'], { big: true });
r.cap('It writes Bangla from English letters.'); await cmd('mash-mix text translit "ami tomake bhalobashi"', ['text', 'translit', 'ami tomake bhalobashi'], { big: true, hold: 1.7 });
r.cap('And it turns a song into lyrics.'); const said = await cmd(`mash-mix lyrics ${path.basename(song)} --lang bn-BD --print`, ['lyrics', path.basename(song), '-o', 'out', '--lang', 'bn-BD', '--print'], { big: true, keep: (s) => s.split('\n').filter((l) => /[\u0980-\u09ff]/.test(l)).join('\n'), hold: 2.6 });
r.chapter('page'); await page.goto('http://localhost:8000/'); await page.waitForTimeout(900); r.cap('Prefer buttons? It has a page too.'); await r.snap(); r.hold(0.8);
const chooser = page.waitForEvent('filechooser', { timeout: 15000 }); await r.click('#drop', { wait: 100 }); await (await chooser).setFiles(song); await page.waitForFunction(() => /\d/.test(document.querySelector('#fcSpeedValue').textContent), null, { timeout: 40000 }); r.t += 0.5; await r.snap(0.3);
r.cap('Key, tempo and loudness first.'); await r.zoom('#fcMeasure', 1.7, 0.9); r.hold(2.2); await r.snap(); await r.zoom(null, 1, 0.8);
await r.click('#go', { wait: 60 }); r.cap('Then the words, with their times.'); for (let i = 0; i < 60; i++) { await r.live(0.5, 4); if (await page.locator('#result').isVisible()) break; } await page.waitForTimeout(400); await r.snap(0.3);
await r.move('#lines', 0.9); await r.zoom('#lines', 1.6, 0.9); r.hold(2.6); await r.snap(); await r.zoom(null, 1, 0.8); await r.move('#dl', 0.7); r.cap('Take the files.'); r.hold(1.8); await r.snap(); r.chapter('done');
r.save({ said }); await b.close(); process.exit(0);
