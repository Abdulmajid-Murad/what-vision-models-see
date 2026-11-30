import { Card } from '../kit.mjs';

// The key to the other cards, drawn with the same parts so that it cannot
// drift from them.

const TEXT = 78;

export function legendTokens() {
  const c = new Card({
    id: 'legend-tokens',
    title: 'What the shapes mean',
    meta: 'How to read the diagrams, 1 of 2',
    name: 'Key to the training diagrams: inputs and tokens',
    h: 476,
    alt:
      'A grid of squares is an image cut into patches. A hatched square is a patch hidden from the network, with a ' +
      'placeholder in its place. A faint square is a patch that was removed. Among tokens, a circle is a class token or ' +
      'another summary of the whole image, a diamond is a register token, a square is a patch token, a hatched square is ' +
      'the token of a hidden patch, a dotted square is a place the network never saw, a square made of four is a patch of ' +
      'pixels, a short bar is a word of text and a triangle is an object query. A token drawn in orange is one that a ' +
      'loss lands on.',
  });

  let y = 78;
  const row = (draw, lines, step = 30) => {
    draw(y);
    const list = Array.isArray(lines) ? lines : [lines];
    c.text(TEXT, y + (list.length > 1 ? -2.5 : 3.6), list, {
      kind: 'fact',
      tone: 'bright',
    });
    y += step;
  };

  c.text(18, y, 'what a network is shown', { kind: 'tag' });
  y += 26;
  row(
    (at) => c.grid('g1', 24, at - 14, { cell: 6, gap: 1.4 }),
    'an image, cut into patches',
    40,
  );
  row(
    (at) =>
      c.grid('g2', 24, at - 14, {
        cell: 6,
        gap: 1.4,
        cells: '.mm.' + '.mm.' + '....' + '...m',
      }),
    ['hatched: hidden from the network,', 'which gets a placeholder instead'],
    40,
  );
  row(
    (at) =>
      c.grid('g3', 24, at - 14, {
        cell: 6,
        gap: 1.4,
        cells: 'x.xx' + 'xxx.' + '.xxx' + 'xx.x',
      }),
    ['faint: removed, the network', 'gets nothing for it'],
    44,
  );

  c.text(18, y, 'what comes out: tokens', { kind: 'tag' });
  y += 24;
  const token = (ch) => (at) =>
    c.strip(`t${ch}${at}`, 32, at, ch, { dir: 'h' });
  row(
    token('c'),
    ['class token, or another single', 'summary of the whole image'],
    32,
  );
  row(token('r'), 'register token: spare room, read by nothing', 24);
  row(token('p'), 'patch token, one for every patch', 24);
  row(token('m'), 'token at a hidden patch', 24);
  row(token('x'), 'a place the network never saw', 24);
  row(token('i'), 'patch of pixels', 24);
  row(token('w'), 'word of text', 24);
  row(token('q'), 'query for one object', 28);
  row(
    (at) => c.strip(`hit${at}`, 25, at, 'C P', { dir: 'h' }),
    'orange: a loss lands on this token',
    20,
  );
  return c;
}

export function legendNetworks() {
  const c = new Card({
    id: 'legend-networks',
    title: 'What the lines mean',
    meta: 'How to read the diagrams, 2 of 2',
    name: 'Key to the training diagrams: networks, connections and losses',
    h: 476,
    alt:
      'A box is a network. Green and marked trained: its weights are updated by gradient descent. Blue and marked EMA: its ' +
      'weights are a slow moving average of a trained network. Gray and marked frozen: it was trained earlier and is not ' +
      'changed. A star and the word kept mark the weights that the post uses; everything else is dropped after training. ' +
      'A solid line carries data forward and gradients back. A dashed line carries data forward only, which makes it a ' +
      'target. A dotted line copies weights. An orange box is a loss, with a solid line from the side that learns and a ' +
      'dashed line from its target. A small dark box is a fixed step that is not a network.',
  });

  let y = 78;
  c.text(18, y, 'networks', { kind: 'tag' });
  y += 22;
  const X = 104;
  const net = (role, kept, lines) => {
    c.net(`n${y}`, 18, y, 72, 28, { role, kept, label: '' });
    c.text(X, y + (lines.length > 1 ? 11 : 17.6), lines, {
      kind: 'fact',
      tone: 'bright',
    });
    y += 44;
  };
  net('trained', false, ['its weights are updated by', 'gradient descent']);
  net('ema', false, [
    'its weights are a slow moving',
    'average of a trained network',
  ]);
  net('frozen', false, ['trained earlier, not changed here']);
  net('trained', true, [
    'the weights the post uses; all',
    'else is dropped after training',
  ]);

  y += 16;
  c.text(18, y, 'connections', { kind: 'tag' });
  y += 20;
  const line = (kind, lines) => {
    c.link([20, y], [88, y], { kind });
    c.text(X, y + (lines.length > 1 ? -2.5 : 3.6), lines, {
      kind: 'fact',
      tone: 'bright',
    });
    y += lines.length > 1 ? 30 : 24;
  };
  line('flow', ['data forward, gradients back']);
  line('target', ['data forward only: a target']);
  line('ema', ['weights copied, as a moving average']);
  line('init', ['weights copied once']);

  y += 12;
  c.loss('l', 54, y, 'loss');
  c.link([4, y], 'l.l', { kind: 'loss' });
  c.link([104, y], 'l.r', { kind: 'aim' });
  c.text(
    X + 8,
    y - 2.5,
    ['solid from the side that learns,', 'dashed from its target'],
    { kind: 'fact', tone: 'bright' },
  );
  y += 36;
  c.op('o', 54, y, 'step', { w: 60 });
  c.text(X + 8, y + 3.6, 'a fixed step, not a network', {
    kind: 'fact',
    tone: 'bright',
  });
  return c;
}
