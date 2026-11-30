// Drawing kit for the training diagrams of the post
// "What do vision foundation models see?".
//
// Every diagram is a portrait card, 360 units wide, drawn top to bottom from
// the same small set of parts, so that two cards can be compared part by part:
//
//   grid     a picture of an image as a grid of patches (or of what is left of
//            it after cropping, masking or noising)
//   net      a network; its colour says how its weights are updated
//   strip    the tokens a network gives out, one glyph per token
//   loss     a loss term, drawn where it lands: bridged onto the tokens it
//            compares
//   link     a connection; solid where gradients flow back, dashed where
//            they do not
//
// Coordinates are given by hand in each card (see cards/). The kit only makes
// sure that the same thing looks the same everywhere. Styling is by class and
// lives in style.css.

export const W = 360;
export const TOKEN = 11; // side of one token glyph
export const PITCH = 14; // distance between neighbouring tokens

const esc = (s) =>
  String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const n = (v) => Math.round(v * 100) / 100;
const cls = (...names) => names.filter(Boolean).join(' ');

/** Rough width of a string, for sizing pills. Good to about 10%. */
export function textWidth(text, size, mono = false) {
  const s = String(text);
  if (mono) return s.length * size * 0.6;
  let units = 0;
  for (const ch of s) {
    if (" .,:;'|!ijl·".includes(ch)) units += 0.3;
    else if ('ftrI()-–'.includes(ch)) units += 0.4;
    else if ('mwMW'.includes(ch)) units += 0.86;
    else if (ch >= 'A' && ch <= 'Z') units += 0.68;
    else if (ch >= '0' && ch <= '9') units += 0.6;
    else units += 0.56;
  }
  return units * size;
}

/** Width of the small capitals that sit on the edge of a box. */
const tagWidth = (text) =>
  text ? textWidth(text, 8.6, true) + text.length * 0.7 + 8 : 0;

export class Card {
  /**
   * @param {object} o
   * @param {string} o.id      file name and id prefix
   * @param {string} o.title   model name
   * @param {string} o.meta    one line under the name
   * @param {number} o.h       height of the card
   * @param {string} o.alt     the diagram in words, for screen readers
   * @param {string} [o.name]  its name for screen readers, if not "How … is trained"
   */
  constructor({ id, title, meta, h, alt, name }) {
    Object.assign(this, { id, title, meta, h, alt });
    // What a screen reader calls the drawing.
    this.name = name ?? `How ${title} is trained`;
    this.layers = { back: [], edges: [], nodes: [], marks: [], text: [] };
    this.boxes = new Map();
    this.header();
  }

  add(layer, markup) {
    this.layers[layer].push(markup);
    return this;
  }

  // ---- anchors -----------------------------------------------------------

  /** Register a named rectangle so that links can attach to it. */
  reg(id, x, y, w, h) {
    this.boxes.set(id, { x, y, w, h });
    return { x, y, w, h };
  }

  /**
   * A point. Either [x, y], or 'id.side' with side one of t b l r c, optionally
   * followed by '@' and a fraction along that side ('student.b@0.25'), or
   * 'id.side' shifted by dx, dy. Tokens of a strip are 'strip#3.r'.
   */
  at(ref, dx = 0, dy = 0) {
    if (Array.isArray(ref)) return [ref[0] + dx, ref[1] + dy];
    const [, id, side, frac] =
      /^(.+)\.([tblrc])(?:@([\d.]+))?$/.exec(ref) ?? [];
    const box = this.boxes.get(id);
    if (!box) throw new Error(`${this.id}: no anchor '${ref}'`);
    const f = frac === undefined ? 0.5 : Number(frac);
    const { x, y, w, h } = box;
    const point = {
      t: [x + w * f, y],
      b: [x + w * f, y + h],
      l: [x, y + h * f],
      r: [x + w, y + h * f],
      c: [x + w / 2, y + h / 2],
    }[side];
    return [point[0] + dx, point[1] + dy];
  }

  // ---- text --------------------------------------------------------------

  /**
   * Text. `lines` is a string or an array of strings. Kinds: label (names),
   * sub (details, monospace), note (running remarks), tag (small capitals).
   */
  text(
    x,
    y,
    lines,
    { kind = 'note', anchor = 'start', lh, layer = 'text', tone } = {},
  ) {
    const list = Array.isArray(lines) ? lines : [lines];
    const step =
      lh ??
      { label: 13.5, sub: 12, note: 12.5, tag: 12, fact: 12.5 }[kind] ??
      12.5;
    const spans = list
      .map(
        (line, i) =>
          `<tspan x="${n(x)}" dy="${i ? step : 0}">${esc(line)}</tspan>`,
      )
      .join('');
    return this.add(
      layer,
      `<text class="${cls('dg-t', `dg-t--${kind}`, tone && `dg-tone-${tone}`)}" x="${n(x)}" y="${n(y)}" text-anchor="${anchor}">${spans}</text>`,
    );
  }

  header() {
    this.text(18, 34, this.title, { kind: 'title' });
    if (this.meta) this.text(18, 51, this.meta, { kind: 'tag' });
  }

  /** A heading for one training stage, numbered when there are several. */
  stage(y, number, title) {
    this.add(
      'back',
      `<line class="dg-rule" x1="18" y1="${n(y)}" x2="${W - 18}" y2="${n(y)}"/>`,
    );
    if (number == null) {
      // A card with a single stage has nothing to count.
      this.add(
        'marks',
        `<circle class="dg-step" cx="22" cy="${n(y + 18)}" r="3.5"/>`,
      );
      return this.text(32, y + 22, title, { kind: 'label' });
    }
    this.add(
      'marks',
      `<circle class="dg-step" cx="26" cy="${n(y + 18)}" r="8"/>` +
        `<text class="dg-t dg-t--step" x="26" y="${n(y + 21.4)}" text-anchor="middle">${number}</text>`,
    );
    return this.text(40, y + 22, title, { kind: 'label' });
  }

  /**
   * Rows of label and value. They sit at the foot of the card, so that they
   * line up across cards of the same height.
   */
  facts(rows) {
    const lines = rows.reduce(
      (sum, [, value]) => sum + (Array.isArray(value) ? value.length : 1),
      0,
    );
    const height = 19 + lines * 12.5 + (rows.length - 1) * 5 + 12;
    const y = this.h - height;
    this.add(
      'back',
      `<line class="dg-rule" x1="18" y1="${n(y)}" x2="${W - 18}" y2="${n(y)}"/>`,
    );
    let line = y + 19;
    for (const [label, value] of rows) {
      const list = Array.isArray(value) ? value : [value];
      this.text(18, line, label, { kind: 'tag' });
      this.text(84, line, list, { kind: 'fact' });
      line += 12.5 * list.length + 5;
    }
    return this;
  }

  // ---- pictures of the input ---------------------------------------------

  /**
   * An image as a grid of patches.
   * `cells` marks single patches: m masked (replaced by a mask token),
   * x removed (the network never sees it), n noised. Given as a string read
   * row by row, with '.' for an ordinary patch, e.g. '.m..' + 'm...' + ...
   */
  grid(
    id,
    x,
    y,
    {
      cols = 4,
      rows = cols,
      cell = 7,
      gap = 1.6,
      cells = '',
      kind = 'image',
      line,
    } = {},
  ) {
    const w = cols * cell + (cols - 1) * gap;
    const h = rows * cell + (rows - 1) * gap;
    const parts = [];
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const state = cells[r * cols + c] ?? '.';
        const px = x + c * (cell + gap);
        const py = y + r * (cell + gap);
        parts.push(this.cell(px, py, cell, state, kind));
      }
    }
    if (line) {
      const [[u1, v1], [u2, v2]] = line;
      parts.push(
        `<path class="dg-boundary" d="M${n(x + u1 * w)} ${n(y + v1 * h)}L${n(x + u2 * w)} ${n(y + v2 * h)}"/>`,
      );
    }
    this.add('nodes', `<g class="dg-grid">${parts.join('')}</g>`);
    return this.reg(id, x - 3, y - 3, w + 6, h + 6);
  }

  cell(x, y, s, state, kind) {
    const base = `x="${n(x)}" y="${n(y)}" width="${n(s)}" height="${n(s)}" rx="${n(s * 0.14)}"`;
    if (state === 'x') return `<rect class="dg-cell dg-cell--gone" ${base}/>`;
    if (state === 'm')
      return (
        `<rect class="dg-cell dg-cell--mask" ${base}/>` + this.hatch(x, y, s)
      );
    if (state === 'n')
      return (
        `<rect class="dg-cell dg-cell--noise" ${base}/>` + this.speckle(x, y, s)
      );
    return `<rect class="${cls('dg-cell', kind === 'pixels' && 'dg-cell--pixels')}" ${base}/>`;
  }

  hatch(x, y, s) {
    const a = `M${n(x)} ${n(y + s * 0.5)}L${n(x + s * 0.5)} ${n(y)}`;
    const b = `M${n(x)} ${n(y + s)}L${n(x + s)} ${n(y)}`;
    const c = `M${n(x + s * 0.5)} ${n(y + s)}L${n(x + s)} ${n(y + s * 0.5)}`;
    return `<path class="dg-hatch" d="${a}${b}${c}"/>`;
  }

  speckle(x, y, s) {
    const dots = [
      [0.25, 0.3],
      [0.7, 0.22],
      [0.5, 0.62],
      [0.2, 0.78],
      [0.8, 0.75],
    ];
    return dots
      .map(
        ([u, v]) =>
          `<circle class="dg-speck" cx="${n(x + u * s)}" cy="${n(y + v * s)}" r="${n(s * 0.09)}"/>`,
      )
      .join('');
  }

  /**
   * A row of grids centred on cx, each with an optional count ('×2') after
   * it. Items take the options of grid() plus `times`.
   */
  pictos(id, cx, y, items) {
    const sizes = items.map(
      ({ cols = 4, rows = cols, cell = 6, gap = 1.4, times }) => ({
        w: cols * cell + (cols - 1) * gap,
        h: rows * cell + (rows - 1) * gap,
        label: times ? textWidth(times, 9.2, true) + 4 : 0,
      }),
    );
    const spacing = 9;
    const total =
      sizes.reduce((sum, s) => sum + s.w + s.label, 0) +
      spacing * (items.length - 1);
    const tallest = Math.max(...sizes.map((s) => s.h));
    let x = cx - total / 2;
    items.forEach((item, i) => {
      const { w, h, label } = sizes[i];
      const top = y + (tallest - h) / 2;
      this.grid(`${id}:${i}`, x, top, { cell: 6, gap: 1.4, ...item });
      if (item.times)
        this.text(x + w + 4, y + tallest / 2 + 3.2, item.times, {
          kind: 'sub',
        });
      x += w + label + spacing;
    });
    return this.reg(id, cx - total / 2 - 3, y - 3, total + 6, tallest + 6);
  }

  /**
   * Nested prefixes of one token vector, as bars of doubling length: the
   * picture of a Matryoshka head.
   */
  nest(x, y, width, levels = 5) {
    const bars = [];
    for (let i = 0; i < levels; i += 1) {
      const w = width / 2 ** (levels - 1 - i);
      bars.push(
        `<rect class="dg-nest" x="${n(x)}" y="${n(y + i * 6.5)}" width="${n(w)}" height="4" rx="1"/>`,
      );
    }
    return this.add('nodes', bars.join(''));
  }

  /** A caption: a short quoted line of text in a box. */
  caption(id, x, y, w, text) {
    this.add(
      'nodes',
      `<rect class="dg-caption" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="22" rx="4"/>`,
    );
    this.text(x + w / 2, y + 14.6, text, { kind: 'quote', anchor: 'middle' });
    return this.reg(id, x, y, w, 22);
  }

  /** A label, mask set or other annotation that comes with the image. */
  chip(id, x, y, w, text, { tone } = {}) {
    this.add(
      'nodes',
      `<rect class="${cls('dg-chip', tone && `dg-chip--${tone}`)}" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="20" rx="10"/>`,
    );
    this.text(x + w / 2, y + 13.6, text, {
      kind: 'sub',
      anchor: 'middle',
      tone: 'bright',
    });
    return this.reg(id, x, y, w, 20);
  }

  // ---- networks ----------------------------------------------------------

  /**
   * A network. role: trained | ema | frozen. `kept` marks the weights the post
   * uses. The role is written on the top edge, so it does not rely on colour.
   */
  net(
    id,
    x,
    y,
    w,
    h,
    { role = 'trained', label, sub, kept = false, tag, quiet = false } = {},
  ) {
    const roleText =
      tag ?? { trained: 'trained', ema: 'EMA', frozen: 'frozen' }[role];
    this.add(
      'nodes',
      `<rect class="${cls('dg-net', `dg-net--${role}`, kept && 'dg-net--kept', quiet && 'dg-net--quiet')}" x="${n(x)}" y="${n(y)}" width="${n(w)}" height="${n(h)}" rx="6"/>`,
    );
    if (roleText) this.edgeTag(x + 9, y, roleText, role);
    if (kept) {
      const room = w - 18 - tagWidth(roleText ?? '') - tagWidth('★ kept');
      this.edgeTag(x + w - 9, room >= 10 ? y : y + h, '★ kept', 'kept', 'end');
    }
    const lines = [label, ...(Array.isArray(sub) ? sub : sub ? [sub] : [])];
    const block = 13.5 + (lines.length - 1) * 12;
    let line = y + h / 2 - block / 2 + 11.5;
    this.text(x + w / 2, line, label, { kind: 'label', anchor: 'middle' });
    for (const text of lines.slice(1)) {
      line += 12;
      this.text(x + w / 2, line, text, { kind: 'sub', anchor: 'middle' });
    }
    return this.reg(id, x, y, w, h);
  }

  /** Small capitals sitting on the top edge of a box. */
  edgeTag(x, y, text, tone, anchor = 'start') {
    const w = tagWidth(text);
    const left = anchor === 'end' ? x - w : x;
    this.add(
      'marks',
      `<rect class="dg-tagback" x="${n(left)}" y="${n(y - 6)}" width="${n(w)}" height="12"/>`,
    );
    this.add(
      'marks',
      `<text class="${cls('dg-t', 'dg-t--edge', `dg-tone-${tone}`)}" x="${n(left + 4)}" y="${n(y + 3.2)}">${esc(text)}</text>`,
    );
  }

  /** A small step that is not a network: masking, pooling, adding noise. */
  op(id, cx, cy, text, { w, tone } = {}) {
    const width = w ?? textWidth(text, 9.5, true) + 16;
    this.add(
      'nodes',
      `<rect class="${cls('dg-op', tone && `dg-op--${tone}`)}" x="${n(cx - width / 2)}" y="${n(cy - 9)}" width="${n(width)}" height="18" rx="4"/>`,
    );
    this.text(cx, cy + 3.3, text, {
      kind: 'sub',
      anchor: 'middle',
      tone: 'bright',
    });
    return this.reg(id, cx - width / 2, cy - 9, width, 18);
  }

  // ---- tokens ------------------------------------------------------------

  /**
   * The tokens a network gives out, as a strip of glyphs.
   * One character per token:
   *   c class or summary token      r register token
   *   p patch token                 m patch that the network saw masked
   *   x patch the network never saw (drawn as an empty place)
   *   i patch of pixels             w word of text
   *   q query token                 b masked patch that a boundary crosses
   *   . a gap
   * A capital letter marks a token that a loss lands on.
   * dir 'v' draws the strip downwards from (x, y) with x its centre line;
   * dir 'h' draws it to the right from (x, y) with y its centre line.
   */
  strip(id, x, y, tokens, { dir = 'v' } = {}) {
    const list = [...tokens.replace(/\s+/g, '')];
    let offset = 0;
    let index = 0;
    const parts = [];
    for (const ch of list) {
      if (ch === '.') {
        offset += PITCH * 0.5;
        continue;
      }
      const cx = dir === 'v' ? x : x + offset + TOKEN / 2;
      const cy = dir === 'v' ? y + offset + TOKEN / 2 : y;
      parts.push(this.token(cx, cy, ch));
      this.reg(`${id}#${index}`, cx - TOKEN / 2, cy - TOKEN / 2, TOKEN, TOKEN);
      index += 1;
      offset += PITCH;
    }
    const length = offset - (PITCH - TOKEN);
    this.add('nodes', `<g class="dg-strip">${parts.join('')}</g>`);
    return dir === 'v'
      ? this.reg(id, x - TOKEN / 2, y, TOKEN, length)
      : this.reg(id, x, y - TOKEN / 2, length, TOKEN);
  }

  token(cx, cy, ch) {
    const kind = ch.toLowerCase();
    const hit = ch !== kind && 'dg-tok--hit';
    const h = TOKEN / 2;
    const square = (extra) =>
      `<rect class="${cls('dg-tok', extra, hit)}" x="${n(cx - h)}" y="${n(cy - h)}" width="${TOKEN}" height="${TOKEN}" rx="1.6"/>`;
    switch (kind) {
      case 'c':
        return `<circle class="${cls('dg-tok', 'dg-tok--class', hit)}" cx="${n(cx)}" cy="${n(cy)}" r="${n(h)}"/>`;
      case 'r':
        return `<path class="${cls('dg-tok', 'dg-tok--register', hit)}" d="M${n(cx)} ${n(cy - h - 0.6)}L${n(cx + h + 0.6)} ${n(cy)}L${n(cx)} ${n(cy + h + 0.6)}L${n(cx - h - 0.6)} ${n(cy)}Z"/>`;
      case 'q':
        return `<path class="${cls('dg-tok', 'dg-tok--query', hit)}" d="M${n(cx)} ${n(cy - h - 0.4)}L${n(cx + h + 0.4)} ${n(cy + h)}L${n(cx - h - 0.4)} ${n(cy + h)}Z"/>`;
      case 'm':
        return (
          square('dg-tok--mask') +
          this.hatch(cx - h, cy - h, TOKEN).replace(
            'dg-hatch',
            cls('dg-hatch', hit && 'dg-hatch--hit'),
          )
        );
      case 'b':
        return (
          square('dg-tok--mask') +
          `<path class="${cls('dg-boundary', hit && 'dg-boundary--hit')}" d="M${n(cx - h + 1.5)} ${n(cy + h - 1.5)}L${n(cx + h - 1.5)} ${n(cy - h + 1.5)}"/>`
        );
      case 'x':
        return `<rect class="dg-tok dg-tok--gone" x="${n(cx - h)}" y="${n(cy - h)}" width="${TOKEN}" height="${TOKEN}" rx="1.6"/>`;
      case 'i': {
        const q = TOKEN / 2 - 0.6;
        const quads = [
          [cx - h, cy - h],
          [cx + 0.6, cy - h],
          [cx - h, cy + 0.6],
          [cx + 0.6, cy + 0.6],
        ];
        return `<g class="${cls('dg-tok', 'dg-tok--pixels', hit)}">${quads
          .map(
            ([qx, qy]) =>
              `<rect x="${n(qx)}" y="${n(qy)}" width="${n(q)}" height="${n(q)}" rx="0.8"/>`,
          )
          .join('')}</g>`;
      }
      case 'w':
        return `<rect class="${cls('dg-tok', 'dg-tok--word', hit)}" x="${n(cx - h - 1.5)}" y="${n(cy - 3.2)}" width="${TOKEN + 3}" height="6.4" rx="3.2"/>`;
      default:
        return square();
    }
  }

  /**
   * Gather several tokens of a strip onto one rail beside it, and return the
   * point on the rail from which a link can leave.
   * `side` is the side of the strip the rail runs on (l or r for a vertical
   * strip, t or b for a horizontal one); `depth` its distance from the tokens.
   */
  comb(strip, indices, side, { depth = 7, kind = 'loss', at } = {}) {
    const points = indices.map((i) => this.at(`${strip}#${i}.${side}`));
    const vertical = side === 'l' || side === 'r';
    const sign = side === 'l' || side === 't' ? -1 : 1;
    const rail = vertical
      ? points[0][0] + sign * depth
      : points[0][1] + sign * depth;
    const along = points.map((p) => (vertical ? p[1] : p[0]));
    const lo = Math.min(...along);
    const hi = Math.max(...along);
    const d = points
      .map((p) =>
        vertical
          ? `M${n(p[0])} ${n(p[1])}H${n(rail)}`
          : `M${n(p[0])} ${n(p[1])}V${n(rail)}`,
      )
      .join('');
    const spine = vertical
      ? `M${n(rail)} ${n(lo)}V${n(hi)}`
      : `M${n(lo)} ${n(rail)}H${n(hi)}`;
    this.add(
      'edges',
      `<path class="${cls('dg-e', `dg-e--${kind}`)}" d="${d}${spine}"/>`,
    );
    const where = at ?? (lo + hi) / 2;
    return vertical ? [rail, where] : [where, rail];
  }

  // ---- losses ------------------------------------------------------------

  /** A loss term: its name, and under it the form it takes. */
  loss(id, cx, cy, label, sub, { w } = {}) {
    const lines = sub ? (Array.isArray(sub) ? sub : [sub]) : [];
    const width =
      w ??
      Math.max(
        textWidth(label, 11.5) + 22,
        ...lines.map((l) => textWidth(l, 9, true) + 20),
        54,
      );
    const height = 21 + lines.length * 11.5;
    const x = cx - width / 2;
    const y = cy - height / 2;
    this.add(
      'nodes',
      `<rect class="dg-loss" x="${n(x)}" y="${n(y)}" width="${n(width)}" height="${n(height)}" rx="${lines.length ? 9 : 10.5}"/>`,
    );
    this.text(cx, y + 14.4, label, { kind: 'loss', anchor: 'middle' });
    lines.forEach((line, i) =>
      this.text(cx, y + 26 + i * 11.5, line, {
        kind: 'sub',
        anchor: 'middle',
        tone: 'loss',
      }),
    );
    return this.reg(id, x, y, width, height);
  }

  // ---- connections -------------------------------------------------------

  /**
   * A connection from one anchor to another.
   * kind:  flow    activations forward, gradients back (solid)
   *        target  activations forward, no gradient back (dashed)
   *        ema     weights copied as a moving average (dotted)
   *        init    weights copied once (dotted, grey)
   *        loss    what a loss compares, on the trained side (solid, loss colour)
   *        aim     what a loss compares, on the target side (dashed, loss colour)
   * route: v, h (straight), vh, hv (one corner), vhv, hvh (two corners, `mid`
   *        gives the position of the middle run), or `via` with corner points.
   */
  link(
    from,
    to,
    {
      kind = 'flow',
      route,
      mid,
      via,
      head = true,
      label,
      labelAt,
      labelSide,
    } = {},
  ) {
    const a = this.at(from);
    const b = this.at(to);
    let points;
    if (via) points = [a, ...via, b];
    else {
      const r =
        route ??
        (Math.abs(a[0] - b[0]) < 0.6
          ? 'v'
          : Math.abs(a[1] - b[1]) < 0.6
            ? 'h'
            : 'vhv');
      if (r === 'v' || r === 'h') points = [a, b];
      else if (r === 'vh') points = [a, [a[0], b[1]], b];
      else if (r === 'hv') points = [a, [b[0], a[1]], b];
      else if (r === 'vhv') {
        const m = mid ?? (a[1] + b[1]) / 2;
        points = [a, [a[0], m], [b[0], m], b];
      } else if (r === 'hvh') {
        const m = mid ?? (a[0] + b[0]) / 2;
        points = [a, [m, a[1]], [m, b[1]], b];
      } else throw new Error(`${this.id}: unknown route '${r}'`);
    }
    points = points.filter(
      (p, i) =>
        i === 0 ||
        Math.hypot(p[0] - points[i - 1][0], p[1] - points[i - 1][1]) > 0.3,
    );
    const last = points[points.length - 1];
    const before = points[points.length - 2];
    const length = Math.hypot(last[0] - before[0], last[1] - before[1]);
    const ux = (last[0] - before[0]) / length;
    const uy = (last[1] - before[1]) / length;
    const line = points.map((p) => [...p]);
    if (head) line[line.length - 1] = [last[0] - ux * 4.5, last[1] - uy * 4.5];
    this.add(
      'edges',
      `<path class="${cls('dg-e', `dg-e--${kind}`)}" d="${roundedPath(line, 5)}"/>`,
    );
    if (head) {
      const tip = last;
      const base = [tip[0] - ux * 6.5, tip[1] - uy * 6.5];
      const left = [base[0] - uy * 3.1, base[1] + ux * 3.1];
      const right = [base[0] + uy * 3.1, base[1] - ux * 3.1];
      this.add(
        'edges',
        `<path class="${cls('dg-head', `dg-head--${kind}`)}" d="M${n(tip[0])} ${n(tip[1])}L${n(left[0])} ${n(left[1])}L${n(right[0])} ${n(right[1])}Z"/>`,
      );
    }
    if (label) {
      const [lx, ly] = labelAt ?? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const tone = { ema: 'ema', init: 'frozen', loss: 'loss', aim: 'loss' }[
        kind
      ];
      this.text(lx, ly, label, {
        kind: 'sub',
        anchor: labelSide ?? 'middle',
        tone,
      });
    }
    return this;
  }

  // ---- output ------------------------------------------------------------

  svg({ style = '' } = {}) {
    const { back, edges, nodes, marks, text } = this.layers;
    const titleId = `dg-${this.id}-title`;
    const descId = `dg-${this.id}-desc`;
    return [
      `<svg xmlns="http://www.w3.org/2000/svg" class="dg" viewBox="0 0 ${W} ${this.h}" width="${W}" height="${this.h}" role="img" aria-labelledby="${titleId} ${descId}">`,
      `<title id="${titleId}">${esc(this.name)}</title>`,
      `<desc id="${descId}">${esc(this.alt)}</desc>`,
      style && `<style>${style}</style>`,
      `<rect class="dg-card" width="${W}" height="${this.h}" rx="6"/>`,
      ...back,
      ...edges,
      ...nodes,
      ...marks,
      ...text,
      '</svg>',
    ]
      .filter(Boolean)
      .join('\n');
  }
}

/** A path through the points with rounded corners. */
function roundedPath(points, radius) {
  if (points.length < 3)
    return `M${n(points[0][0])} ${n(points[0][1])}L${n(points[1][0])} ${n(points[1][1])}`;
  let d = `M${n(points[0][0])} ${n(points[0][1])}`;
  for (let i = 1; i < points.length - 1; i += 1) {
    const [px, py] = points[i - 1];
    const [cx, cy] = points[i];
    const [nx, ny] = points[i + 1];
    const inLen = Math.hypot(cx - px, cy - py);
    const outLen = Math.hypot(nx - cx, ny - cy);
    const r = Math.min(radius, inLen / 2, outLen / 2);
    const sx = cx - ((cx - px) / inLen) * r;
    const sy = cy - ((cy - py) / inLen) * r;
    const ex = cx + ((nx - cx) / outLen) * r;
    const ey = cy + ((ny - cy) / outLen) * r;
    d += `L${n(sx)} ${n(sy)}Q${n(cx)} ${n(cy)} ${n(ex)} ${n(ey)}`;
  }
  const end = points[points.length - 1];
  return `${d}L${n(end[0])} ${n(end[1])}`;
}
