const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

function setup() {
  const handlers = {}, pendingImages = [], downloads = [], pdfs = [];
  const button = { disabled: true, addEventListener: (name, fn) => { handlers[name] = fn; } };
  const status = { textContent: '' };
  const document = {
    addEventListener: (name, fn) => { handlers[name] = fn; },
    getElementById: id => id === 'download-report' ? button : status,
    body: { append() {} },
    createElement: tag => tag === 'canvas' ? {
      getContext: () => ({ fillRect() {}, drawImage() {} }),
      toBlob: callback => callback(new Blob([new Uint8Array([255, 216, 255, 217])], { type: 'image/jpeg' }))
    } : { click() { downloads.push(this.download); }, remove() {} }
  };
  class Image {
    constructor() { this.naturalWidth = 100; this.naturalHeight = 100; }
    set src(value) { pendingImages.push(this); }
  }
  const URL = {
    createObjectURL(blob) { if (blob.type === 'application/pdf') pdfs.push(blob); return 'blob:test'; },
    revokeObjectURL() {}
  };
  const window = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../docs/prediction-report.js'), 'utf8'),
    { window, document, Image, URL, Blob, TextEncoder, Intl, setTimeout() {} });
  handlers.DOMContentLoaded();
  return { api: window.PredictionReport, button, handlers, pendingImages, downloads, pdfs };
}
const result = { category: 'Fully Ripe', confidence: .75, elapsed: 12.3, probs: [0, .25, .75, 0, 0] };
const image = new Blob(['test image'], { type: 'image/jpeg' });

test('only a current, complete prediction enables export', () => {
  const s = setup(), first = s.api.begin('first');
  s.api.complete(first, image, result);
  assert.equal(s.button.disabled, false);
  const second = s.api.begin('second');
  assert.equal(s.button.disabled, true);
  s.api.complete(first, image, result);
  s.api.complete(second, image, { ...result, probs: [0] });
  assert.equal(s.button.disabled, true);
  s.api.complete(second, image, result);
  assert.equal(s.button.disabled, false);
  s.api.begin();
  assert.equal(s.button.disabled, true);
});

test('an input change during PDF preparation cancels the old download', async () => {
  const s = setup(), id = s.api.begin('first');
  s.api.complete(id, image, result);
  const preparing = s.handlers.click();
  assert.equal(s.button.disabled, true);
  s.api.begin('new input');
  s.pendingImages[0].onload();
  await preparing;
  assert.equal(s.downloads.length, 0);
  assert.equal(s.pdfs.length, 0);
  assert.equal(s.button.disabled, true);
});

test('a current prediction generates a PDF with the displayed values', async () => {
  const s = setup(), id = s.api.begin('Test source');
  s.api.complete(id, image, result);
  const preparing = s.handlers.click();
  s.pendingImages[0].onload();
  await preparing;
  assert.equal(s.downloads.length, 1);
  const pdf = await s.pdfs[0].text();
  for (const value of ['%PDF-1.4', 'Fully Ripe', '75.0%', '25.0%', '12.3 ms', 'ResNet50', 'Test source']) {
    assert.ok(pdf.includes(value), value);
  }
});
