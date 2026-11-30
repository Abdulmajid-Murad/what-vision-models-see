// Positions and blocks that several cards share, so that the same thing sits
// in the same place on each of them.

/** Centre lines of the two lanes of a two-network card. */
export const LEFT = 98;
export const RIGHT = 262;

/** Rows of a card whose first stage has a heading. */
export const ROW = {
  heading: 64,
  viewsLabel: 108,
  pictos: 130,
  viewsText: 176,
  nets: 224,
  strips: 288,
};

/** Rows of a card that starts from an image and its caption. */
export const PAIR = { label: 108, pictos: 124, nets: 176, strips: 240 };

/**
 * An image and its caption, side by side, each above the network that reads
 * it. `dy` moves the block down from its usual place under the first heading.
 * Returns nothing; the anchors are 'img' and 'cap'.
 */
export function pair(
  c,
  {
    label = 'an image and its caption',
    quote = '“two dogs on a beach”',
    dy = 0,
  } = {},
) {
  c.text(180, PAIR.label + dy, label, { kind: 'note', anchor: 'middle' });
  c.grid('img', LEFT - 14.1, PAIR.pictos + dy, { cell: 6, gap: 1.4 });
  c.caption('cap', 198, PAIR.pictos + dy + 3, 128, quote);
}

/**
 * "Views of one image": the line of text and the two branches that lead to
 * what each network sees.
 */
export function views(
  c,
  { label = 'views of one image', left = LEFT, right = RIGHT, extra = [] } = {},
) {
  c.text(180, ROW.viewsLabel, label, { kind: 'note', anchor: 'middle' });
  for (const x of [left, right, ...extra]) {
    c.link([180, ROW.viewsLabel + 5], [x, ROW.pictos - 4], {
      route: 'vhv',
      mid: ROW.viewsLabel + 12,
      kind: x === left ? 'flow' : 'target',
      head: false,
    });
  }
}

/**
 * A second stage in which a smaller student is distilled from the finished
 * large model. `kept` says which copy is released: 'ema' draws the running
 * average of the student under it, 'student' marks the student itself.
 * Returns the y at which the block ends.
 */
export function distil(
  c,
  y,
  number,
  title,
  { student, teacher, loss, kept = 'ema', average = 'its average' },
) {
  c.stage(y, number, title);
  const top = y + 40;
  c.net('s2', 18, top, 104, 46, {
    role: 'trained',
    label: 'student',
    sub: student,
    kept: kept === 'student',
  });
  c.net('t2', 238, top, 104, 46, {
    role: 'frozen',
    label: teacher,
    sub: 'from step 1',
  });
  c.loss('l2', 180, top + 23, loss[0], loss.slice(1), { w: 88 });
  c.link('s2.r', 'l2.l', { kind: 'loss' });
  c.link('t2.l', 'l2.r', { kind: 'aim' });
  if (kept !== 'ema') return top + 46;
  c.net('k2', 18, top + 68, 104, 46, {
    role: 'ema',
    label: average,
    sub: student,
    kept: true,
  });
  c.link('s2.b', 'k2.t', { kind: 'ema' });
  return top + 114;
}
