// Builds report/report.pdf and report/slides.pdf from their HTML sources with headless Chromium.
// Usage (from the project root): node report/build_pdf.js   (needs: npm install playwright)
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  for (const [src, out, opts] of [
    ['report.html', 'report.pdf', { format: 'Letter', displayHeaderFooter: true, headerTemplate: '<span></span>',
      footerTemplate: '<div style="font:9px Times New Roman,serif;width:100%;text-align:center"><span class="pageNumber"></span></div>',
      margin: { top: '0.75in', bottom: '0.8in', left: '0.62in', right: '0.62in' } }],
    ['slides.html', 'slides.pdf', { width: '13.333in', height: '7.5in', printBackground: true }],
  ]) {
    await page.goto('file://' + path.join(__dirname, src), { waitUntil: 'networkidle' });
    await page.pdf({ path: path.join(__dirname, out), preferCSSPageSize: false, ...opts });
    console.log('wrote', out);
  }
  await browser.close();
})();
