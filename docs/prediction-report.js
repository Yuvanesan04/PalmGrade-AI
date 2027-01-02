/* Local, single-page A4 PDF export. No image or prediction leaves the browser. */
(() => {
  'use strict';
  const labels = ['Immature', 'Partially Ripe', 'Fully Ripe', 'Overripe', 'Decayed'];
  const dataset = 'Kamal et al. (2024), Mendeley Data v1, CC BY 4.0. https://data.mendeley.com/datasets/424y96m6sw/1';
  const encoder = new TextEncoder();
  const mm = 72 / 25.4, width = 210 * mm, height = 297 * mm;
  let generation = 0, current = null, source = '', downloading = false;
  const button = () => document.getElementById('download-report');
  const message = text => { document.getElementById('report-status').textContent = text; };
  function begin(attribution = '') {
    generation++;
    current = null;
    source = attribution;
    downloading = false;
    button().disabled = true;
    message('');
    return generation;
  }
  function complete(id, image, result) {
    if (id !== generation || !(image instanceof Blob) || !result ||
        !labels.includes(result.category) || !Number.isFinite(result.elapsed) || result.elapsed < 0 ||
        !Number.isFinite(result.confidence) || result.confidence < 0 || result.confidence > 1 ||
        !Array.isArray(result.probs) || result.probs.length !== 5 ||
        !result.probs.every(p => Number.isFinite(p) && p >= 0 && p <= 1)) return;
    current = { id, image, category: result.category, elapsed: result.elapsed,
      probs: [...result.probs], confidence: result.confidence, date: new Date(), source };
    button().disabled = false;
    message('');
  }
  function ascii(value) {
    return String(value).normalize('NFKD').replace(/[\u0300-\u036f]/g, '')
      .replace(/[\u2013\u2014]/g, '-').replace(/[\u2018\u2019]/g, "'")
      .replace(/[^\x20-\x7e]/g, ' ');
  }
  function pdfString(value) { return ascii(value).replace(/([\\()])/g, '\\$1'); }
  function join(parts) {
    const length = parts.reduce((n, p) => n + p.length, 0), out = new Uint8Array(length);
    let offset = 0;
    for (const part of parts) { out.set(part, offset); offset += part.length; }
    return out;
  }
  async function jpeg(blob) {
    const url = URL.createObjectURL(blob);
    try {
      const image = new Image();
      await new Promise((resolve, reject) => {
        image.onload = resolve;
        image.onerror = () => reject(Error('The prediction image could not be read.'));
        image.src = url;
      });
      const scale = Math.min(1, 1400 / Math.max(image.naturalWidth, image.naturalHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      const encoded = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .9));
      if (!encoded) throw Error('Image conversion failed.');
      return { bytes: new Uint8Array(await encoded.arrayBuffer()), w: canvas.width, h: canvas.height };
    } finally { URL.revokeObjectURL(url); }
  }
  function makePdf(report, image) {
    const ops = [];
    const n = v => Number(v.toFixed(3));
    const rgb = c => c.map(v => n(v / 255)).join(' ');
    const green = [13, 51, 34], gold = [184, 117, 38], ink = [32, 46, 36], muted = [76, 92, 80];
    function rect(x, y, w, h, color) {
      ops.push(`${rgb(color)} rg ${n(x*mm)} ${n(height-(y+h)*mm)} ${n(w*mm)} ${n(h*mm)} re f`);
    }
    function text(x, y, size, value, color = ink, bold = false) {
      ops.push(`BT /${bold ? 'F2' : 'F1'} ${size} Tf ${rgb(color)} rg 1 0 0 1 ${n(x*mm)} ${n(height-y*mm)} Tm (${pdfString(value)}) Tj ET`);
    }
    rect(16, 13, 178, 1.2, gold);
    text(16, 27, 27, 'PalmGrade AI', green, true);
    text(16, 35, 10, 'Prediction report | Developed by Yuvanesan Vijayan', muted);
    text(16, 43, 9, 'Predicted: ' + report.date.toLocaleString() + ' ' + Intl.DateTimeFormat().resolvedOptions().timeZone, muted);
    rect(16, 49, 178, .35, [205, 215, 205]);
    rect(16, 56, 79, 67, [242, 246, 240]);
    const scale = Math.min(75 / image.w, 63 / image.h);
    const iw = image.w * scale, ih = image.h * scale;
    const ix = 16 + (79-iw)/2, iy = 56 + (67-ih)/2;
    ops.push(`q ${n(iw*mm)} 0 0 ${n(ih*mm)} ${n(ix*mm)} ${n(height-(iy+ih)*mm)} cm /Im1 Do Q`);
    text(103, 63, 9, 'PREDICTED RIPENESS', muted, true);
    text(103, 74, 19, report.category, green, true);
    text(103, 85, 11, 'Confidence: ' + (report.confidence*100).toFixed(1) + '%', ink);
    text(103, 94, 11, 'Grader time: ' + report.elapsed.toFixed(1) + ' ms', ink);
    text(103, 103, 11, 'Architecture: ResNet50', ink);
    text(103, 113, 9, 'Validator: MobileNetV2', muted);
    text(16, 137, 15, 'Class probabilities', green, true);
    report.probs.forEach((p, i) => {
      const y = 145 + 12*i;
      text(16, y+3.6, 10, labels[i], ink, i === labels.indexOf(report.category));
      rect(57, y, 105, 4.5, [229, 236, 226]);
      if (p > 0) rect(57, y, 105*p, 4.5, i === labels.indexOf(report.category) ? gold : [48, 105, 65]);
      text(168, y+3.6, 10, (100*p).toFixed(1) + '%', green, true);
    });
    rect(16, 207, 178, .35, [205, 215, 205]);
    text(16, 216, 10, 'Image attribution', green, true);
    const words = ascii(report.source || 'User-provided image. Attribution not supplied.').split(/\s+/);
    const lines = []; let line = '';
    for (const word of words) {
      if (line && (line + ' ' + word).length > 92) { lines.push(line); line = ''; }
      line += (line ? ' ' : '') + word;
    }
    if (line) lines.push(line);
    lines.slice(0, 5).forEach((l, i) => text(16, 223 + i*5, 9, l, muted));
    text(16, 258, 9, 'Decision-support output. Verify uncertain grades with a human reviewer.', muted);
    rect(16, 274, 178, .5, gold);
    text(16, 282, 9, 'PalmGrade AI | Agricultural Quality Lab', green, true);
    text(185, 282, 9, '1 / 1', muted);
    const content = encoder.encode(ops.join('\n'));
    const objects = [
      '<< /Type /Catalog /Pages 2 0 R >>',
      '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${n(width)} ${n(height)}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> /XObject << /Im1 6 0 R >> >> /Contents 7 0 R >>`,
      '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
      '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
      join([encoder.encode(`<< /Type /XObject /Subtype /Image /Width ${image.w} /Height ${image.h} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${image.bytes.length} >>\nstream\n`), image.bytes, encoder.encode('\nendstream')]),
      join([encoder.encode(`<< /Length ${content.length} >>\nstream\n`), content, encoder.encode('\nendstream')]),
      `<< /Title (PalmGrade AI Prediction Report) /Author (Yuvanesan Vijayan) >>`
    ];
    const parts = [encoder.encode('%PDF-1.4\n')], offsets = [0];
    let size = parts[0].length;
    objects.forEach((obj, i) => {
      offsets.push(size);
      const part = join([encoder.encode(`${i+1} 0 obj\n`), typeof obj === 'string' ? encoder.encode(obj) : obj, encoder.encode('\nendobj\n')]);
      parts.push(part); size += part.length;
    });
    const xref = 'xref\n0 9\n0000000000 65535 f \n' + offsets.slice(1).map(o => String(o).padStart(10, '0') + ' 00000 n \n').join('');
    parts.push(encoder.encode(xref + `trailer\n<< /Size 9 /Root 1 0 R /Info 8 0 R >>\nstartxref\n${size}\n%%EOF\n`));
    return new Blob(parts, { type: 'application/pdf' });
  }
  document.addEventListener('DOMContentLoaded', () => {
    button().addEventListener('click', async () => {
      if (!current || downloading) return;
      const report = current;
      downloading = true; button().disabled = true; message('Preparing PDF…');
      try {
        const image = await jpeg(report.image);
        if (current !== report || generation !== report.id) return;
        const url = URL.createObjectURL(makePdf(report, image));
        const link = document.createElement('a');
        link.href = url;
        link.download = `PalmGrade-${report.category.replace(/ /g, '-')}-${report.date.toISOString().slice(0, 10)}.pdf`;
        document.body.append(link); link.click(); link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
        message('PDF ready. Check your browser downloads.');
      } catch (error) {
        if (current === report) message('PDF could not be generated. Please try again.');
      } finally {
        if (current === report) { downloading = false; button().disabled = false; }
      }
    });
  });
  window.PredictionReport = { begin, complete, dataset };
})();
