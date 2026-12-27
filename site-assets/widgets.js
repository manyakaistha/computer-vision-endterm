/* Try-it-yourself calculators. Each <div class="widget" data-w="name"> is filled in place. */
(() => {
  'use strict';
  const K = s => (typeof katex !== 'undefined' ? katex.renderToString(s, { throwOnError: false }) : `<code>${s}</code>`);
  const f = (n, d = 4) => {
    if (!Number.isFinite(n)) return 'n/a';
    const r = +n.toFixed(d);
    return String(Object.is(r, -0) ? 0 : r);
  };
  const fm = (n, d = 4) => {
    if (!Number.isFinite(n)) return 'n/a';
    if (Math.abs(n) >= 1e7 || (Math.abs(n) > 0 && Math.abs(n) < 1e-4)) return n.toExponential(3);
    return f(n, d);
  };
  const int = n => Number.isFinite(n) ? Math.round(n).toLocaleString('en-IN') : 'n/a';
  const kt = n => int(n).replace(/,/g, '{,}');
  const isInt = n => Number.isFinite(n) && Math.floor(n) === n;
  const fld = (n, l, v, a = '') => `<label>${l}<input type="number" name="${n}" value="${v}" ${a}></label>`;
  const txt = (n, l, v, a = '') => `<label>${l}<input type="text" name="${n}" value="${v}" ${a}></label>`;
  const sel = (n, l, os) => `<label>${l}<select name="${n}">${os.map(([v, t, s]) => `<option value="${v}"${s ? ' selected' : ''}>${t}</option>`).join('')}</select></label>`;
  const err = m => `<p class="w-err" role="alert">${m}</p>`;
  const vec = s => {
    const t = String(s ?? '').trim();
    if (!t) return [];
    return t.split(/[,\s]+/).filter(Boolean).map(x => {
      const n = Number(x);
      return x === '' || !Number.isFinite(n) ? NaN : n;
    });
  };
  const mat = s => {
    const t = String(s ?? '').trim();
    if (!t) return [];
    return t.split(';').map(r => vec(r));
  };
  const lse = z => {
    const m = Math.max(...z);
    return m + Math.log(z.reduce((s, x) => s + Math.exp(x - m), 0));
  };
  const softmax = z => {
    const m = Math.max(...z);
    const e = z.map(x => Math.exp(x - m));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map(x => x / s);
  };
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const vs = (v, d = 4) => '[' + v.map(x => f(x, d)).join(', ') + ']';
  const numLit = (n, d = 4) => {
    const s = f(n, d);
    return n < 0 ? `(${s})` : s;
  };
  const eq = s => `<div class="w-eq">${K(s)}</div>`;
  const grid3 = (prefix, vals, label) =>
    `<div class="w-grid-wrap"><span class="w-sublab">${label}</span><div class="w-grid3">` +
    vals.map((v, i) => `<input type="number" name="${prefix}${i}" value="${v}" step="any" aria-label="${label} row ${Math.floor(i / 3) + 1} col ${(i % 3) + 1}">`).join('') +
    `</div></div>`;
  const matTex = rows => `\\begin{bmatrix}${rows.map(r => r.map(x => f(x, 2)).join(' & ')).join(' \\\\ ')}\\end{bmatrix}`;

  const FILTER_PRESETS = {
    mean: { d: 9, k: [1, 1, 1, 1, 1, 1, 1, 1, 1], label: 'Mean (1/9)' },
    gauss: { d: 16, k: [1, 2, 1, 2, 4, 2, 1, 2, 1], label: 'Gaussian (1/16)' },
    sobelx: { d: 1, k: [-1, 0, 1, -2, 0, 2, -1, 0, 1], label: 'Sobel x' },
    sobely: { d: 1, k: [-1, -2, -1, 0, 0, 0, 1, 2, 1], label: 'Sobel y' },
    laplacian: { d: 1, k: [0, 1, 0, 1, -4, 1, 0, 1, 0], label: 'Laplacian' },
    median: { d: 1, k: [0, 0, 0, 0, 0, 0, 0, 0, 0], label: 'Median (non-linear)' }
  };

  const W = {
    conv: {
      t: 'Convolution size, parameters and MACs',
      d: `Compares a standard 2D convolution against a depthwise-separable pair (depthwise + ${K('1 \\times 1')} pointwise) with the same input and output shapes.`,
      h: fld('H', `Input ${K('H')}`, 24, 'min=1 step=1') +
        fld('W', `Input ${K('W')}`, 24, 'min=1 step=1') +
        fld('Cin', `Channels ${K('C_{\\text{in}}')}`, 8, 'min=1 step=1') +
        fld('k', `Kernel ${K('k')}`, 3, 'min=1 step=1') +
        fld('s', `Stride ${K('s')}`, 1, 'min=1 step=1') +
        fld('p', `Padding ${K('p')}`, 1, 'min=0 step=1') +
        fld('d', `Dilation ${K('d')}`, 1, 'min=1 step=1') +
        fld('Cout', `Filters ${K('C_{\\text{out}}')}`, 12, 'min=1 step=1') +
        sel('b', 'Bias', [['1', 'Yes', 1], ['0', 'No', 0]]),
      run(v) {
        const { H, W: Wi, Cin, k, s, p, d, Cout } = v;
        const b = +v.b;
        if ([H, Wi, Cin, k, s, p, d, Cout].some(x => !isInt(x))) return err('Enter whole numbers in every field.');
        if (H < 1 || Wi < 1 || Cin < 1 || k < 1 || s < 1 || d < 1 || Cout < 1 || p < 0) return err('Sizes, kernel, stride, dilation and filters must be at least 1. Padding must be 0 or more.');
        const keff = d * (k - 1) + 1;
        const hx = (H + 2 * p - keff) / s;
        const wx = (Wi + 2 * p - keff) / s;
        const Ho = Math.floor(hx) + 1;
        const Wo = Math.floor(wx) + 1;
        if (Ho < 1 || Wo < 1) return err(`The effective kernel (${K(`${keff} \\times ${keff}`)}) does not fit in the padded input (${K(`${H + 2 * p} \\times ${Wi + 2 * p}`)}).`);
        const stdP = Cout * (k * k * Cin + b);
        const stdM = Ho * Wo * Cout * k * k * Cin;
        const dwP = Cin * (k * k + b);
        const pwP = Cout * (Cin + b);
        const sepP = dwP + pwP;
        const dwM = Ho * Wo * Cin * k * k;
        const pwM = Ho * Wo * Cin * Cout;
        const sepM = dwM + pwM;
        const pRatio = sepP / stdP;
        const mRatio = sepM / stdM;
        const floored = !Number.isInteger(hx) || !Number.isInteger(wx);
        const keffLine = d > 1 ? eq(`k_{\\text{eff}} = ${d}(${k}-1)+1 = ${keff}`) : '';
        return (
          `Output size: <span class="big">${K(`${Ho} \\times ${Wo} \\times ${Cout}`)}</span>` +
          keffLine +
          eq(`H_{\\text{out}} = \\left\\lfloor\\frac{${H}+2(${p})-${keff}}{${s}}\\right\\rfloor + 1 = ${Ho},\\quad W_{\\text{out}} = \\left\\lfloor\\frac{${Wi}+2(${p})-${keff}}{${s}}\\right\\rfloor + 1 = ${Wo}`) +
          (floored ? '<p class="w-note">Non-integer division is rounded down with floor.</p>' : '') +
          `<div class="table"><table><tr><th>Layer</th><th>Parameters</th><th>MACs (multiplications)</th></tr>` +
          `<tr><td>Standard (${K(`${k} \\times ${k}`)})</td><td class="num"><b>${int(stdP)}</b></td><td class="num"><b>${int(stdM)}</b></td></tr>` +
          `<tr><td>Depthwise (${K(`${k} \\times ${k}`)})</td><td class="num">${int(dwP)}</td><td class="num">${int(dwM)}</td></tr>` +
          `<tr><td>Pointwise (${K('1 \\times 1')})</td><td class="num">${int(pwP)}</td><td class="num">${int(pwM)}</td></tr>` +
          `<tr><td>DW + PW total</td><td class="num"><b>${int(sepP)}</b></td><td class="num"><b>${int(sepM)}</b></td></tr>` +
          `<tr><td>Ratio (DW+PW / Std)</td><td class="num">${f(pRatio, 4)} (${K(`${f(stdP / sepP, 2)}\\times`)} fewer)</td><td class="num">${f(mRatio, 4)} (${K(`${f(stdM / sepM, 2)}\\times`)} fewer)</td></tr></table></div>` +
          eq(`\\text{Std params} = ${Cout}\\times(${k}\\times${k}\\times${Cin}${b ? '+1' : ''}) = ${kt(stdP)}`) +
          eq(`\\text{DW params} = ${Cin}\\times(${k}\\times${k}${b ? '+1' : ''}) = ${kt(dwP)},\\quad \\text{PW params} = ${Cout}\\times(${Cin}${b ? '+1' : ''}) = ${kt(pwP)}`) +
          eq(`\\text{Std MACs} = ${Ho}\\times${Wo}\\times${Cout}\\times${k}\\times${k}\\times${Cin} = ${kt(stdM)}`) +
          eq(`\\text{DW MACs} = ${Ho}\\times${Wo}\\times${Cin}\\times${k}\\times${k} = ${kt(dwM)},\\quad \\text{PW MACs} = ${Ho}\\times${Wo}\\times${Cin}\\times${Cout} = ${kt(pwM)}`) +
          `<p class="w-note">MACs count weight multiplications only (bias adds are excluded). Check the theoretical ratio ${K(`1/C_{\\text{out}} + 1/k^2 = ${f(1 / Cout + 1 / (k * k), 4)}`)}.</p>`
        );
      }
    },

    filter: {
      t: `${K('3 \\times 3')} image filter (correlation vs convolution)`,
      d: `Edit the ${K('3 \\times 3')} patch and kernel, or choose a preset. Convolution flips the kernel 180 degrees before multiplying.`,
      h: `<div class="w-top">` +
        sel('preset', 'Preset', [
          ['gauss', 'Gaussian (1/16)', 1],
          ['mean', 'Mean (1/9)', 0],
          ['sobelx', 'Sobel x', 0],
          ['sobely', 'Sobel y', 0],
          ['laplacian', 'Laplacian', 0],
          ['median', 'Median (3x3)', 0],
          ['custom', 'Custom', 0]
        ]) +
        sel('mode', 'Operation', [['corr', 'Correlation (no flip)', 1], ['conv', 'Convolution (flip 180°)', 0]]) +
        fld('div', 'Divide sum by', 16, 'step=any') +
        `</div>` +
        `<div class="w-grids">` +
        grid3('p', [10, 20, 30, 40, 50, 60, 20, 40, 10], 'Image patch') +
        grid3('k', [1, 2, 1, 2, 4, 2, 1, 2, 1], 'Kernel') +
        `</div>`,
      init(fm) {
        const applyPreset = name => {
          const isMed = name === 'median';
          fm.elements.div.disabled = isMed;
          for (let i = 0; i < 9; i++) fm.elements['k' + i].disabled = isMed;
          const pr = FILTER_PRESETS[name];
          if (!pr) return;
          fm.elements.div.value = String(pr.d);
          pr.k.forEach((val, i) => { fm.elements['k' + i].value = String(val); });
        };
        fm.elements.preset.addEventListener('change', () => applyPreset(fm.elements.preset.value));
        fm.addEventListener('input', e => {
          if (e.target.name && (e.target.name.startsWith('k') || e.target.name === 'div')) {
            fm.elements.preset.value = 'custom';
          }
        });
      },
      run(v) {
        const patch = [];
        for (let i = 0; i < 9; i++) patch.push(v['p' + i]);
        if (patch.some(x => !Number.isFinite(x))) return err('Enter a number in all 9 image patch cells.');
        if (v.preset === 'median') {
          const sorted = [...patch].sort((a, b) => a - b);
          const med = sorted[4];
          return (
            `Centre output (median): <span class="big">${f(med, 4)}</span>` +
            `<p class="w-line">Sorted patch values: ${sorted.map((x, i) => i === 4 ? `<b>[${f(x, 4)}]</b>` : f(x, 4)).join(', ')}</p>` +
            '<p class="w-note">The median is non-linear and picks the 5th value of 9 after sorting. Correlation and convolution give the same answer.</p>'
          );
        }
        const kern = [];
        for (let i = 0; i < 9; i++) kern.push(v['k' + i]);
        if (kern.some(x => !Number.isFinite(x))) return err('Enter a number in all 9 kernel cells.');
        if (!Number.isFinite(v.div) || v.div === 0) return err('The divisor must be a non-zero number.');
        const isConv = v.mode === 'conv';
        const used = isConv ? [...kern].reverse() : kern;
        const prods = patch.map((p, i) => p * used[i]);
        const sum = prods.reduce((a, b) => a + b, 0);
        const out = sum / v.div;
        const terms = patch.map((p, i) => `${numLit(p, 2)}\\cdot${numLit(used[i], 2)}`);
        const r1 = terms.slice(0, 3).join(' + ');
        const r2 = terms.slice(3, 6).join(' + ');
        const r3 = terms.slice(6, 9).join(' + ');
        const uMat = [used.slice(0, 3), used.slice(3, 6), used.slice(6, 9)];
        const pMat = [patch.slice(0, 3), patch.slice(3, 6), patch.slice(6, 9)];
        const kMat = [kern.slice(0, 3), kern.slice(3, 6), kern.slice(6, 9)];
        return (
          `Centre output: <span class="big">${f(out, 4)}</span>` +
          (isConv
            ? eq(`\\text{Flipped } h = ${matTex(kMat)} \\xrightarrow{180^\\circ} ${matTex(uMat)}`)
            : eq(`I = ${matTex(pMat)},\\quad h = ${matTex(uMat)}`)) +
          `<div class="w-arith">${K(`S = ${r1}`)}<br>${K(`\\quad + ${r2}`)}<br>${K(`\\quad + ${r3}`)}<br>${K(`S = ${prods.map(x => numLit(x, 3)).join(' + ')} = ${f(sum, 4)}`)}</div>` +
          (v.div === 1
            ? eq(`\\text{output} = ${f(out, 4)}`)
            : eq(`\\text{output} = \\frac{${f(sum, 4)}}{${f(v.div, 4)}} = ${f(out, 4)}`)) +
          `<p class="w-note">${isConv ? 'Convolution reverses both rows and columns of the kernel (a 180° flip). Symmetric kernels give the same result as cross-correlation.' : 'Cross-correlation multiplies the patch and kernel element-wise with no flip (what PyTorch Conv2d computes).'}</p>`
        );
      }
    },

    receptive: {
      t: 'Receptive field and jump across layers',
      d: 'Stack up to 5 convolution or pooling layers. Layers set to Off are skipped. Assumes dilation 1.',
      h: `<div class="w-layers">` +
        [
          ['conv', 3, 1],
          ['pool', 2, 2],
          ['conv', 3, 1],
          ['off', 3, 1],
          ['off', 2, 2]
        ].map(([t, k, s], i) => {
          const n = i + 1;
          return `<div class="w-layer"><span class="w-lnum">L${n}</span>` +
            sel(`t${n}`, 'Type', [['off', 'Off', t === 'off'], ['conv', 'Conv', t === 'conv'], ['pool', 'Pool', t === 'pool']]) +
            fld(`k${n}`, `Kernel ${K('k')}`, k, 'min=1 step=1') +
            fld(`s${n}`, `Stride ${K('s')}`, s, 'min=1 step=1') +
            `</div>`;
        }).join('') +
        `</div>`,
      run(v) {
        const layers = [];
        for (let n = 1; n <= 5; n++) {
          const t = v['t' + n];
          if (t === 'off') continue;
          const k = v['k' + n], s = v['s' + n];
          if (!isInt(k) || !isInt(s) || k < 1 || s < 1) return err(`Layer ${n}: kernel and stride must be whole numbers of at least 1.`);
          layers.push({ n, t: t === 'conv' ? 'Conv' : 'Pool', k, s });
        }
        if (!layers.length) return err('Turn on at least one layer.');
        let r = 1, j = 1;
        const rows = [`<tr><td>Input</td><td>-</td><td class="num">-</td><td class="num">1</td><td class="num">1</td></tr>`];
        for (const L of layers) {
          const rPrev = r, jPrev = j;
          r = rPrev + (L.k - 1) * jPrev;
          j = jPrev * L.s;
          rows.push(
            `<tr><td>L${L.n}</td><td>${L.t}</td><td class="num">${L.k}, ${L.s}</td>` +
            `<td class="num">${K(`${rPrev} + (${L.k}-1)\\times${jPrev} = \\mathbf{${r}}`)}</td>` +
            `<td class="num">${K(`${jPrev}\\times${L.s} = \\mathbf{${j}}`)}</td></tr>`
          );
        }
        return (
          `Final receptive field: <span class="big">${K(`${r} \\times ${r}`)}</span> &nbsp; Final jump: <span class="big">${j}</span>` +
          eq(`r_\\ell = r_{\\ell-1} + (k_\\ell - 1)\\,j_{\\ell-1}, \\qquad j_\\ell = j_{\\ell-1}\\,s_\\ell`) +
          `<div class="table"><table><tr><th>Layer</th><th>Type</th><th>${K('k, s')}</th><th>Receptive field ${K('r')}</th><th>Jump ${K('j')}</th></tr>${rows.join('')}</table></div>` +
          `<p class="w-note">Starting values are ${K('r_0 = 1')} and ${K('j_0 = 1')}. Padding shifts box centers but does not change ${K('r')} or ${K('j')}.</p>`
        );
      }
    },

    iou: {
      t: 'Bounding-box IoU',
      d: `Enter top-left ${K('(x_1, y_1)')} and bottom-right ${K('(x_2, y_2)')} corners. Standard continuous area is shown first; inclusive integer pixels are noted below.`,
      h: `<div class="w-boxes">` +
        `<div class="w-box"><span class="w-sublab w-a">Box A</span><div class="w-boxgrid">` +
        fld('ax1', K('x_1'), 1, 'step=any') + fld('ay1', K('y_1'), 1, 'step=any') +
        fld('ax2', K('x_2'), 7, 'step=any') + fld('ay2', K('y_2'), 6, 'step=any') +
        `</div></div>` +
        `<div class="w-box"><span class="w-sublab w-b">Box B</span><div class="w-boxgrid">` +
        fld('bx1', K('x_1'), 4, 'step=any') + fld('by1', K('y_1'), 3, 'step=any') +
        fld('bx2', K('x_2'), 10, 'step=any') + fld('by2', K('y_2'), 9, 'step=any') +
        `</div></div></div>`,
      run(v) {
        const { ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 } = v;
        if ([ax1, ay1, ax2, ay2, bx1, by1, bx2, by2].some(x => !Number.isFinite(x))) return err('Enter all 8 corner coordinates.');
        if (ax2 <= ax1 || ay2 <= ay1) return err(`Box A must have ${K('x_2 > x_1')} and ${K('y_2 > y_1')}.`);
        if (bx2 <= bx1 || by2 <= by1) return err(`Box B must have ${K('x_2 > x_1')} and ${K('y_2 > y_1')}.`);
        const areaA = (ax2 - ax1) * (ay2 - ay1);
        const areaB = (bx2 - bx1) * (by2 - by1);
        const ix1 = Math.max(ax1, bx1), iy1 = Math.max(ay1, by1);
        const ix2 = Math.min(ax2, bx2), iy2 = Math.min(ay2, by2);
        const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
        const inter = iw * ih;
        const union = areaA + areaB - inter;
        const iou = inter / union;

        const allInt = [ax1, ay1, ax2, ay2, bx1, by1, bx2, by2].every(isInt);
        const incA = (ax2 - ax1 + 1) * (ay2 - ay1 + 1);
        const incB = (bx2 - bx1 + 1) * (by2 - by1 + 1);
        const incW = Math.max(0, ix2 - ix1 + 1);
        const incH = Math.max(0, iy2 - iy1 + 1);
        const incI = incW * incH;
        const incU = incA + incB - incI;
        const incIoU = incI / incU;

        const minX = Math.min(ax1, bx1), maxX = Math.max(ax2, bx2);
        const minY = Math.min(ay1, by1), maxY = Math.max(ay2, by2);
        const span = Math.max(maxX - minX, maxY - minY, 1);
        const pad = span * 0.14;
        const vx1 = minX - pad, vy1 = minY - pad;
        const vw = (maxX - minX) + 2 * pad, vh = (maxY - minY) + 2 * pad;
        const scale = Math.max(vw, vh);
        const sw = scale * 0.008;
        const fs = scale * 0.048;
        const svg =
          `<svg class="w-svg" viewBox="${f(vx1, 3)} ${f(vy1, 3)} ${f(vw, 3)} ${f(vh, 3)}" role="img" aria-label="Box A, Box B and intersection drawn to scale">` +
          `<rect x="${f(vx1, 3)}" y="${f(vy1, 3)}" width="${f(vw, 3)}" height="${f(vh, 3)}" fill="var(--bg)" rx="${f(scale * 0.015, 3)}"/>` +
          `<rect x="${ax1}" y="${ay1}" width="${ax2 - ax1}" height="${ay2 - ay1}" fill="var(--acc)" fill-opacity="0.16" stroke="var(--acc)" stroke-width="${f(sw * 1.4, 4)}"/>` +
          `<rect x="${bx1}" y="${by1}" width="${bx2 - bx1}" height="${by2 - by1}" fill="var(--sec)" fill-opacity="0.16" stroke="var(--sec)" stroke-width="${f(sw * 1.4, 4)}"/>` +
          (inter > 0 ? `<rect x="${ix1}" y="${iy1}" width="${iw}" height="${ih}" fill="var(--good)" fill-opacity="0.34" stroke="var(--good)" stroke-width="${f(sw * 1.1, 4)}" stroke-dasharray="${f(sw * 2.5, 4)} ${f(sw * 1.5, 4)}"/>` : '') +
          `<text x="${f(ax1 + fs * 0.25, 3)}" y="${f(ay1 + fs * 1.05, 3)}" fill="var(--acc)" font-size="${f(fs, 3)}" font-weight="700">A</text>` +
          `<text x="${f(bx2 - fs * 0.85, 3)}" y="${f(by2 - fs * 0.35, 3)}" fill="var(--sec)" font-size="${f(fs, 3)}" font-weight="700">B</text>` +
          (inter > 0 ? `<text x="${f(ix1 + iw / 2, 3)}" y="${f(iy1 + ih / 2 + fs * 0.35, 3)}" fill="var(--ink)" font-size="${f(fs * 0.85, 3)}" font-weight="700" text-anchor="middle">I</text>` : '') +
          `</svg>`;

        return (
          svg +
          `IoU: <span class="big">${f(iou, 4)}</span>` +
          `<div class="table"><table><tr><th>Quantity</th><th>Value</th></tr>` +
          `<tr><td>Area(A)</td><td class="num">${K(`(${ax2} - ${ax1}) \\times (${ay2} - ${ay1}) = ${f(areaA, 4)}`)}</td></tr>` +
          `<tr><td>Area(B)</td><td class="num">${K(`(${bx2} - ${bx1}) \\times (${by2} - ${by1}) = ${f(areaB, 4)}`)}</td></tr>` +
          `<tr><td>Intersection box</td><td class="num">${inter > 0 ? `(${f(ix1, 3)}, ${f(iy1, 3)}) to (${f(ix2, 3)}, ${f(iy2, 3)})` : 'none (disjoint)'}</td></tr>` +
          `<tr><td>Intersection area</td><td class="num">${K(`${f(iw, 4)} \\times ${f(ih, 4)} = \\mathbf{${f(inter, 4)}}`)}</td></tr>` +
          `<tr><td>Union area</td><td class="num">${K(`${f(areaA, 4)} + ${f(areaB, 4)} - ${f(inter, 4)} = \\mathbf{${f(union, 4)}}`)}</td></tr></table></div>` +
          eq(`\\text{IoU} = \\frac{${f(inter, 4)}}{${f(union, 4)}} = ${f(iou, 4)}`) +
          `<p class="w-note"><b>Inclusive-pixel convention (+1 per side):</b> ` +
          (allInt
            ? `${K(`A = ${incA}`)}, ${K(`B = ${incB}`)}, ${K(`I = ${incI}`)}, ${K(`U = ${incU}`)}, ${K(`\\text{IoU} = ${incI}/${incU} = ${f(incIoU, 4)}`)}.`
            : 'applies only to integer pixel coordinates (rounded boxes).') +
          '</p>'
        );
      }
    },

    attention: {
      t: 'Attention, one query at a time',
      d: 'Keys and values: one row per token, rows separated by a semicolon.',
      h: txt('q', `Query ${K('q')}`, '1, 2') +
        txt('K', 'Keys (rows ;)', '1, 3; 1, 1; 3, 2') +
        txt('V', 'Values (rows ;)', '3, 2; 1, 2; 2, 1') +
        sel('sc', `Scale by ${K('\\sqrt{d_k}')}`, [['1', 'Yes', 1], ['0', 'No', 0]]),
      run(v) {
        const q = vec(v.q), Krows = mat(v.K), Vrows = mat(v.V);
        if (!q.length || q.some(Number.isNaN)) return err('Enter the query as numbers separated by commas.');
        if (!Krows.length || Krows.some(r => !r.length || r.length !== q.length || r.some(Number.isNaN))) {
          return err(`Each key row needs exactly ${q.length} numbers, separated by commas, with rows separated by semicolons.`);
        }
        if (Vrows.length !== Krows.length || !Vrows[0].length || Vrows.some(r => r.length !== Vrows[0].length || r.some(Number.isNaN))) {
          return err(`Provide ${Krows.length} value rows, all with the same number of entries.`);
        }
        const dk = q.length;
        const scores = Krows.map(r => dot(q, r));
        const scaled = +v.sc ? scores.map(x => x / Math.sqrt(dk)) : scores;
        const alpha = softmax(scaled);
        const out = Vrows[0].map((_, j) => Vrows.reduce((t, r, i) => t + alpha[i] * r[j], 0));
        const scoreExpr = Krows.map((r, i) => `s_${i + 1} = ${r.map((x, j) => `${numLit(q[j], 2)}\\cdot${numLit(x, 2)}`).join('+')} = ${f(scores[i], 4)}`).join(',\\; ');
        const rows = Krows.map((_, i) =>
          `<tr><td>${i + 1}</td><td class="num">${f(scores[i], 4)}</td>` +
          (+v.sc ? `<td class="num">${f(scaled[i], 4)}</td>` : '') +
          `<td class="num"><b>${f(alpha[i], 4)}</b></td></tr>`
        ).join('');
        return (
          `Weights: <span class="big">${alpha.map(x => f(x, 4)).join(', ')}</span><br>` +
          `Output: <span class="big">${vs(out, 4)}</span>` +
          eq(scoreExpr) +
          (+v.sc
            ? eq(`z_j = \\frac{s_j}{\\sqrt{${dk}}} = \\frac{s_j}{${f(Math.sqrt(dk), 4)}} \\Rightarrow ${vs(scaled, 4)}`)
            : `<p class="w-note">No scaling applied (${K('z_j = s_j')}).</p>`) +
          eq(`\\alpha_j = \\frac{e^{z_j}}{\\sum_m e^{z_m}}, \\quad o = \\sum_j \\alpha_j v_j = ${vs(out, 4)}`) +
          `<div class="table"><table><tr><th>Key ${K('j')}</th><th>Score ${K('s_j')}</th>${+v.sc ? `<th>Scaled ${K('z_j')}</th>` : ''}<th>Weight ${K('\\alpha_j')}</th></tr>${rows}</table></div>`
        );
      }
    },

    recurrent: {
      t: 'RNN, GRU and LSTM parameter counter',
      d: 'Counts weights in one recurrent layer from input size and hidden size. Sequence length never changes the count.',
      h: fld('x', `Input size ${K('x')}`, 6, 'min=1 step=1') +
        fld('h', `Hidden size ${K('h')}`, 4, 'min=1 step=1') +
        sel('b', 'Bias', [['1', 'On', 1], ['0', 'Off', 0]]),
      run(v) {
        const { x, h } = v;
        const b = +v.b;
        if (!isInt(x) || !isInt(h) || x < 1 || h < 1) return err('Input size and hidden size must be whole numbers of at least 1.');
        const gate = h * (x + h + b);
        const rnn = gate, gru = 3 * gate, lstm = 4 * gate;
        return (
          eq(`\\text{One gate} = h(x + h${b ? ' + 1' : ''}) = ${h}(${x} + ${h}${b ? ' + 1' : ''}) = ${gate}`) +
          `<div class="table"><table><tr><th>Cell</th><th>Gates</th><th>Formula filled in</th><th>Parameters</th></tr>` +
          `<tr><td>Vanilla RNN</td><td class="num">1</td><td>${K(`1 \\times ${h}(${x}+${h}${b ? '+1' : ''})`)}</td><td class="num"><b>${int(rnn)}</b></td></tr>` +
          `<tr><td>GRU</td><td class="num">3</td><td>${K(`3 \\times ${h}(${x}+${h}${b ? '+1' : ''})`)}</td><td class="num"><b>${int(gru)}</b></td></tr>` +
          `<tr><td>LSTM</td><td class="num">4</td><td>${K(`4 \\times ${h}(${x}+${h}${b ? '+1' : ''})`)}</td><td class="num"><b>${int(lstm)}</b></td></tr></table></div>` +
          `<p class="w-note">Uses one bias vector per gate (standard exam convention). PyTorch stores two biases per gate (${K('b_{\\text{ih}}')} and ${K('b_{\\text{hh}}')}), adding ${int(h)} for RNN, ${int(3 * h)} for GRU, and ${int(4 * h)} for LSTM.</p>`
        );
      }
    },

    optimizer: {
      t: 'One-parameter SGD, momentum and Adam',
      d: `Enter one gradient per step (comma-separated). Momentum uses ${K('v = \\gamma v + \\eta g')}; ${K('\\theta = \\theta - v')}.`,
      h: fld('theta', `Start ${K('\\theta_0')}`, 1, 'step=any') +
        txt('grads', `Gradients ${K('g_1, g_2, \\dots')}`, '0.4, 0.4, -0.2, 0.1') +
        fld('lr', `Learning rate ${K('\\eta')}`, 0.2, 'step=any min=0.0001') +
        fld('gamma', `Momentum ${K('\\gamma')}`, 0.9, 'step=0.05 min=0 max=1') +
        fld('v0', `Start velocity ${K('v_0')}`, 0, 'step=any'),
      run(v) {
        const g = vec(v.grads);
        if (!Number.isFinite(v.theta) || !Number.isFinite(v.lr) || !Number.isFinite(v.gamma) || !Number.isFinite(v.v0)) {
          return err(`Enter valid numbers for start ${K('\\theta_0')}, learning rate, momentum and start velocity.`);
        }
        if (v.lr <= 0) return err('Learning rate must be greater than 0.');
        if (v.gamma < 0 || v.gamma > 1) return err(`Momentum ${K('\\gamma')} must be between 0 and 1.`);
        if (!g.length || g.some(Number.isNaN)) return err('Enter at least one gradient, separated by commas.');
        if (g.length > 20) return err('Enter 20 gradients or fewer.');
        const b1 = 0.9, b2 = 0.999, eps = 1e-8;
        let tS = v.theta, tM = v.theta, vel = v.v0;
        let tA = v.theta, m = 0, s = 0;
        const rows = [];
        let s1 = '';
        for (let i = 0; i < g.length; i++) {
          const t = i + 1, gt = g[i];
          const prevS = tS, prevM = tM, prevV = vel, prevA = tA;
          tS = prevS - v.lr * gt;
          vel = v.gamma * prevV + v.lr * gt;
          tM = prevM - vel;
          m = b1 * m + (1 - b1) * gt;
          s = b2 * s + (1 - b2) * gt * gt;
          const mHat = m / (1 - b1 ** t);
          const sHat = s / (1 - b2 ** t);
          tA = prevA - v.lr * mHat / (Math.sqrt(sHat) + eps);
          if (t === 1) {
            s1 =
              eq(`\\text{Step 1 SGD: } \\theta_1 = ${f(prevS, 4)} - ${f(v.lr, 4)}\\cdot${numLit(gt, 4)} = ${f(tS, 4)}`) +
              eq(`\\text{Step 1 Mom: } v_1 = ${f(v.gamma, 4)}\\cdot${numLit(prevV, 4)} + ${f(v.lr, 4)}\\cdot${numLit(gt, 4)} = ${f(vel, 4)},\\quad \\theta_1 = ${f(prevM, 4)} - ${numLit(vel, 4)} = ${f(tM, 4)}`) +
              eq(`\\text{Step 1 Adam: } \\hat m_1 = ${f(mHat, 4)},\\; \\hat s_1 = ${f(sHat, 4)},\\; \\theta_1 = ${f(tA, 4)}`);
          }
          rows.push(
            `<tr><td class="num">${t}</td><td class="num">${f(gt, 4)}</td>` +
            `<td class="num">${f(tS, 4)}</td><td class="num">${f(vel, 4)}</td>` +
            `<td class="num"><b>${f(tM, 4)}</b></td><td class="num">${f(tA, 4)}</td></tr>`
          );
        }
        return (
          `After ${g.length} ${g.length === 1 ? 'step' : 'steps'}: ` +
          `SGD <span class="big">${f(tS, 4)}</span> &nbsp; Mom <span class="big">${f(tM, 4)}</span> &nbsp; Adam <span class="big">${f(tA, 4)}</span>` +
          eq(`v_t = \\gamma v_{t-1} + \\eta g_t, \\qquad \\theta_t = \\theta_{t-1} - v_t`) +
          s1 +
          `<div class="table"><table><tr><th>${K('t')}</th><th>${K('g_t')}</th><th>SGD ${K('\\theta_t')}</th><th>${K('v_t')}</th><th>Mom ${K('\\theta_t')}</th><th>Adam ${K('\\theta_t')}</th></tr>${rows.join('')}</table></div>` +
          `<p class="w-note">Adam uses standard defaults ${K('\\beta_1 = 0.9')}, ${K('\\beta_2 = 0.999')}, ${K('\\epsilon = 10^{-8}')} and starts from ${K('m_0 = 0')}, ${K('s_0 = 0')}. For step 1 with ${K('g_1 \\neq 0')}, ${K('\\hat m / \\sqrt{\\hat s}')} is simply ${K('\\operatorname{sign}(g_1)')}.</p>`
        );
      }
    },

    vae: {
      t: 'VAE KL divergence and reparameterisation',
      d: `Compute ${K('\\text{KL}(q(z\\mid x) \\parallel \\mathcal{N}(0, I))')} per dimension and total, plus the sampled latent ${K('z = \\mu + \\sigma \\odot \\epsilon')}.`,
      h: sel('mode', 'Spread input', [['sigma', 'σ (std)', 1], ['logvar', 'log(σ²)', 0]]) +
        txt('mu', `Mean ${K('\\mu')}`, '0.4, -0.2') +
        txt('sc', `${K('\\sigma')} or ${K('\\log\\sigma^2')}`, '1.2, 0.6') +
        txt('eps', `Noise ${K('\\epsilon')}`, '0.5, -1'),
      run(v) {
        const mu = vec(v.mu), sc = vec(v.sc), eps = vec(v.eps);
        if (!mu.length || mu.some(Number.isNaN) || sc.length !== mu.length || sc.some(Number.isNaN) || eps.length !== mu.length || eps.some(Number.isNaN)) {
          return err(`Enter ${K('\\mu')}, spread and ${K('\\epsilon')} as comma-separated lists of the same length.`);
        }
        const sig = [], varr = [], lv = [], kl = [], z = [];
        for (let i = 0; i < mu.length; i++) {
          let s2, sd, l;
          if (v.mode === 'sigma') {
            if (sc[i] <= 0) return err(`Every ${K('\\sigma')} must be greater than 0.`);
            sd = sc[i];
            s2 = sd * sd;
            l = Math.log(s2);
          } else {
            l = sc[i];
            s2 = Math.exp(l);
            sd = Math.exp(0.5 * l);
            if (!Number.isFinite(s2) || !Number.isFinite(sd) || s2 === 0) return err(`${K('\\log\\sigma^2')} is too extreme to compute in float64.`);
          }
          sig.push(sd);
          varr.push(s2);
          lv.push(l);
          kl.push(0.5 * (mu[i] * mu[i] + s2 - l - 1));
          z.push(mu[i] + sd * eps[i]);
        }
        const totKL = kl.reduce((a, b) => a + b, 0);
        const rows = mu.map((_, i) =>
          `<tr><td class="num">${i + 1}</td><td class="num">${f(mu[i], 4)}</td><td class="num">${f(sig[i], 4)}</td>` +
          `<td class="num">${f(varr[i], 4)}</td><td class="num">${f(lv[i], 4)}</td><td class="num"><b>${f(kl[i], 4)}</b></td>` +
          `<td class="num">${f(eps[i], 4)}</td><td class="num"><b>${f(z[i], 4)}</b></td></tr>`
        ).join('');
        const firstSub = `D_{\\text{KL},1} = \\tfrac{1}{2}\\left(${numLit(mu[0], 4)}^2 + ${f(varr[0], 4)} - ${numLit(lv[0], 4)} - 1\\right) = ${f(kl[0], 4)}`;
        const firstZ = `z_1 = ${f(mu[0], 4)} + ${f(sig[0], 4)}\\cdot${numLit(eps[0], 4)} = ${f(z[0], 4)}`;
        return (
          `Total KL: <span class="big">${f(totKL, 4)}</span> &nbsp; Latent z: <span class="big">${vs(z, 4)}</span>` +
          eq(`D_{\\text{KL}} = \\tfrac{1}{2}\\sum_i \\left(\\mu_i^2 + \\sigma_i^2 - \\ln\\sigma_i^2 - 1\\right) = ${f(totKL, 4)}`) +
          eq(firstSub) +
          eq(firstZ) +
          `<div class="table"><table><tr><th>Dim</th><th>${K('\\mu')}</th><th>${K('\\sigma')}</th><th>${K('\\sigma^2')}</th><th>${K('\\ln\\sigma^2')}</th><th>${K('\\text{KL}_i')}</th><th>${K('\\epsilon')}</th><th>${K('z_i')}</th></tr>${rows}</table></div>` +
          `<p class="w-note">KL is always ${K('\\ge 0')}, and equals 0 only when ${K('\\mu = 0')} and ${K('\\sigma = 1')} (log variance = 0).</p>`
        );
      }
    },

    ddpm: {
      t: 'DDPM forward schedule and classifier-free guidance',
      d: `Enter noise variances ${K('\\beta_1, \\beta_2, \\dots')} (each strictly between 0 and 1). Also computes CFG noise blending.`,
      h: txt('betas', 'Betas (list)', '0.05, 0.1, 0.2') +
        fld('x0', `Clean ${K('x_0')}`, 1.5, 'step=any') +
        fld('eps', `Noise ${K('\\epsilon')}`, 0.5, 'step=any') +
        fld('eu', `CFG uncond ${K('\\epsilon_u')}`, 0.2, 'step=any') +
        fld('ec', `CFG cond ${K('\\epsilon_c')}`, 1, 'step=any') +
        fld('g', `Guidance scale ${K('g')}`, 2.5, 'step=0.1'),
      run(v) {
        const betas = vec(v.betas);
        if (!betas.length || betas.some(Number.isNaN)) return err(`Enter at least one ${K('\\beta')} value, separated by commas.`);
        if (betas.length > 30) return err(`Enter 30 ${K('\\beta')} values or fewer.`);
        if (betas.some(b => b <= 0 || b >= 1)) return err(`Every ${K('\\beta')} must be strictly between 0 and 1.`);
        if ([v.x0, v.eps, v.eu, v.ec, v.g].some(x => !Number.isFinite(x))) return err(`Enter valid numbers for ${K('x_0')}, ${K('\\epsilon')}, ${K('\\epsilon_u')}, ${K('\\epsilon_c')} and ${K('g')}.`);
        let ab = 1, sumB = 0;
        const rows = [];
        let last = null;
        for (let i = 0; i < betas.length; i++) {
          const t = i + 1, beta = betas[i], alpha = 1 - beta;
          ab *= alpha;
          sumB += beta;
          const meanF = Math.sqrt(ab);
          const noiseF = Math.sqrt(1 - ab);
          const xt = meanF * v.x0 + noiseF * v.eps;
          last = { t, beta, alpha, ab, meanF, noiseF, xt };
          rows.push(
            `<tr><td class="num">${t}</td><td class="num">${f(beta, 4)}</td><td class="num">${f(alpha, 4)}</td>` +
            `<td class="num">${f(ab, 4)}</td><td class="num">${f(meanF, 4)}</td><td class="num">${f(noiseF, 4)}</td><td class="num"><b>${f(xt, 4)}</b></td></tr>`
          );
        }
        const cfg = v.eu + v.g * (v.ec - v.eu);
        const cfgNote = v.g === 0 ? `${K('g = 0')} ignores the condition.` : v.g === 1 ? `${K('g = 1')} gives the plain conditional prediction.` : v.g > 1 ? `${K('g > 1')} extrapolates beyond the conditional prediction.` : '';
        return (
          `At ${K(`t = ${last.t}`)}: ${K('x_t')} = <span class="big">${f(last.xt, 4)}</span> &nbsp; CFG ${K('\\tilde\\epsilon')} = <span class="big">${f(cfg, 4)}</span>` +
          eq(`\\alpha_t = 1 - \\beta_t,\\quad \\bar\\alpha_t = \\prod_{i=1}^t \\alpha_i,\\quad x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1 - \\bar\\alpha_t}\\,\\epsilon`) +
          eq(`x_{${last.t}} = \\sqrt{${f(last.ab, 4)}}\\cdot${numLit(v.x0, 4)} + \\sqrt{${f(1 - last.ab, 4)}}\\cdot${numLit(v.eps, 4)} = ${f(last.meanF, 4)}\\cdot${numLit(v.x0, 4)} + ${f(last.noiseF, 4)}\\cdot${numLit(v.eps, 4)} = ${f(last.xt, 4)}`) +
          `<div class="table"><table><tr><th>${K('t')}</th><th>${K('\\beta_t')}</th><th>${K('\\alpha_t')}</th><th>${K('\\bar\\alpha_t')}</th><th>${K('\\sqrt{\\bar\\alpha_t}')}</th><th>${K('\\sqrt{1-\\bar\\alpha_t}')}</th><th>${K('x_t')}</th></tr>${rows.join('')}</table></div>` +
          `<p class="w-note">Sum of betas: ${f(sumB, 4)}. As ${K('t')} grows, mean factor drops toward 0 and noise factor rises toward 1.</p>` +
          eq(`\\tilde\\epsilon = \\epsilon_u + g(\\epsilon_c - \\epsilon_u) = ${f(v.eu, 4)} + ${numLit(v.g, 4)}(${f(v.ec, 4)} - ${numLit(v.eu, 4)}) = ${f(cfg, 4)}`) +
          (cfgNote ? `<p class="w-note">${cfgNote}</p>` : '')
        );
      }
    },

    infonce: {
      t: 'InfoNCE contrastive loss',
      d: `Enter the positive similarity, negative similarities, and temperature ${K('\\tau')}. Uses natural log.`,
      h: fld('pos', `Positive similarity ${K('s^+')}`, 1.6, 'step=any') +
        txt('neg', 'Negative similarities', '0.8, -0.2, 0.4') +
        fld('tau', `Temperature ${K('\\tau')}`, 1, 'step=0.1 min=0.01'),
      run(v) {
        const neg = vec(v.neg);
        if (!Number.isFinite(v.pos) || !Number.isFinite(v.tau)) return err(`Enter valid numbers for ${K('s^+')} and temperature.`);
        if (v.tau <= 0) return err(`Temperature ${K('\\tau')} must be greater than 0.`);
        if (!neg.length || neg.some(Number.isNaN)) return err('Enter at least one negative similarity, separated by commas.');
        const all = [v.pos, ...neg];
        const scaled = all.map(x => x / v.tau);
        const logDenom = lse(scaled);
        const loss = logDenom - scaled[0];
        const probs = scaled.map(z => Math.exp(z - logDenom));
        const pPos = probs[0];
        const rawSafe = scaled.every(z => z < 700 && z > -700);
        const rawExp = rawSafe ? scaled.map(z => Math.exp(z)) : null;
        const rows = all.map((s, i) =>
          `<tr><td>${i === 0 ? '<b>Positive</b>' : `Neg ${i}`}</td><td class="num">${f(s, 4)}</td>` +
          `<td class="num">${f(scaled[i], 4)}</td>` +
          (rawExp ? `<td class="num">${fm(rawExp[i], 4)}</td>` : '') +
          `<td class="num">${i === 0 ? `<b>${fm(probs[i], 4)}</b>` : fm(probs[i], 4)}</td></tr>`
        ).join('');
        const denomStr = rawExp ? rawExp.map(x => fm(x, 3)).join(' + ') : '\\sum_k e^{s_k/\\tau}';
        const numStr = rawExp ? fm(rawExp[0], 3) : `e^{${f(scaled[0], 3)}}`;
        return (
          `Positive probability: <span class="big">${fm(pPos, 4)}</span> &nbsp; Loss: <span class="big">${f(loss, 4)}</span>` +
          eq(`p^+ = \\frac{\\exp(s^+/\\tau)}{\\exp(s^+/\\tau) + \\sum_j \\exp(s_j^-/\\tau)} = \\frac{${numStr}}{${denomStr}} = ${fm(pPos, 4)}`) +
          eq(`\\mathcal{L} = -\\ln(p^+) = ${f(loss, 4)}`) +
          `<div class="table"><table><tr><th>Pair</th><th>Similarity ${K('s')}</th><th>${K('s / \\tau')}</th>${rawExp ? `<th>${K('\\exp(s / \\tau)')}</th>` : ''}<th>Softmax ${K('p')}</th></tr>${rows}</table></div>` +
          '<p class="w-note">Lower temperature sharpens the distribution (harder negatives dominate). Computed via log-sum-exp so extreme ratios stay finite.</p>'
        );
      }
    }
  };

  function mount(el) {
    const w = W[el.dataset.w];
    if (!w) return;
    const id = 'w' + Math.random().toString(36).slice(2, 7);
    el.innerHTML = `<h3>${w.t}</h3><p class="soft" style="margin:0">${w.d}</p><form class="fields" id="${id}">${w.h}</form><output for="${id}"></output>`;
    const fm = el.querySelector('form'), out = el.querySelector('output');
    if (w.init) w.init(fm, el);
    const go = () => {
      const v = {};
      for (const i of fm.elements) {
        if (!i.name) continue;
        v[i.name] = i.type === 'number' ? (i.value.trim() === '' ? NaN : Number(i.value)) : i.value;
      }
      out.innerHTML = w.run(v, el);
    };
    fm.addEventListener('input', go);
    fm.addEventListener('change', go);
    fm.addEventListener('submit', e => e.preventDefault());
    go();
  }
  document.querySelectorAll('.widget[data-w]').forEach(mount);
})();
