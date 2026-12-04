const fs = require('node:fs');
const { chromium } = require('playwright-core');

async function main() {
  const [pageUrl, manifestPath] = process.argv.slice(2);
  const index = JSON.parse(fs.readFileSync(manifestPath));
  const mesh = new Set(index.tiles.map(([x, z]) => x + '_' + z));
  const network = index.net.filter(key => mesh.has(key)).map(key => key.split('_').map(Number));
  if (!network.length) throw new Error('No tiles contain both meshes and road profiles');
  const extremes = [
    (a, b) => a[0] - b[0],
    (a, b) => b[0] - a[0],
    (a, b) => a[1] - b[1],
    (a, b) => b[1] - a[1]
  ];
  const samples = new Set(extremes.map(compare => network.reduce((a, b) => compare(a, b) < 0 ? a : b).join('_')));
  const browser = await chromium.launch({channel: 'chrome', args: ['--enable-unsafe-swiftshader']});
  try {
    for (const key of samples) {
      const [x, z] = key.split('_').map(Number);
      const lon = index.lon0 + (x + 0.5) * index.T / index.kx;
      const lat = index.lat0 - (z + 0.5) * index.T / index.ky;
      const url = new URL(pageUrl);
      url.searchParams.set('at', lat + ',' + lon);
      const page = await browser.newPage();
      try {
        const meshResponse = page.waitForResponse(r => r.ok() && r.url().endsWith('/t/' + key + '.bin.gz'), {timeout: 60000});
        const networkResponse = page.waitForResponse(r => r.ok() && r.url().endsWith('/n/' + key + '.json.gz'), {timeout: 60000});
        await Promise.all([meshResponse, networkResponse, page.goto(url.href, {waitUntil: 'domcontentloaded'})]);
        await page.locator('#load').waitFor({state: 'detached', timeout: 60000});
        await page.locator('#bStats').click();
        await page.waitForFunction(() => {
          const stats = document.getElementById('stats').innerText;
          const counts = stats.match(/Required tiles: (\d+)\/(\d+)/);
          return counts && Number(counts[1]) > 0 && counts[1] === counts[2] &&
            /mesh errors: 0/.test(stats) && /[1-9]\d* roads/.test(stats);
        }, null, {timeout: 60000});
        console.log('Rendered mesh and loaded tracking network for', key);
      } finally {
        await page.close();
      }
    }
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
