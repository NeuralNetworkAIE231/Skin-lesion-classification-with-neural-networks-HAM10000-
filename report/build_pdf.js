// Builds report/report.pdf from report/report.html with headless Chromium. The slides are report/slides.pptx.
// Usage (from the project root): node report/build_pdf.js   (needs: npm install playwright)
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  for (const [src, out, opts] of [
    ['report.html', 'report.pdf', { format: 'Letter', displayHeaderFooter: true, headerTemplate: '<span></span>',
      footerTemplate: '<div style="font:7.5px Arial,sans-serif;color:#16374a;width:100%;padding:0 0.62in;display:flex;justify-content:space-between;-webkit-print-color-adjust:exact"><span>Skin Lesion Classification on HAM10000</span><span class="pageNumber"></span></div>',
      margin: { top: '0.75in', bottom: '0.8in', left: '0.62in', right: '0.62in' } }],
  ]) {
    await page.goto('file://' + path.join(__dirname, src), { waitUntil: 'networkidle' });
    await page.pdf({ path: path.join(__dirname, out), preferCSSPageSize: false, ...opts });
    console.log('wrote', out);
  }
  await browser.close();
})();
