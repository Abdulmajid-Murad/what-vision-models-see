import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW, views } from './shared.mjs';

// An 8 by 8 picture of an image with three quarters of its patches removed.
const QUARTER_LEFT =
  'x.xxx.xx' +
  'xxx.xxxx' +
  '.xxxxx.x' +
  'xxxx.xxx' +
  'x.xxxxx.' +
  'xxx.xxxx' +
  'xx.xxx.x' +
  '.xxxx.xx';

/**
 * The masked-autoencoder block: an encoder that sees a quarter of the image,
 * a decoder that paints the rest, and a loss on the pixels of what was hidden.
 * Returns the y at which the block ends.
 */
export function autoencoder(
  c,
  { cells, seen, encoder, tokens, decoder, kept },
) {
  views(c, { label: 'one image' });
  c.pictos('sv', LEFT, ROW.pictos - 2, [
    { cols: 8, cell: 3.4, gap: 0.8, cells },
  ]);
  c.pictos('tv', RIGHT, ROW.pictos - 2, [{ cols: 8, cell: 3.4, gap: 0.8 }]);
  c.text(LEFT, ROW.viewsText + 2, seen, { anchor: 'middle' });
  c.text(
    RIGHT,
    ROW.viewsText + 2,
    ['all of it: its pixels,', 'normalized patch by patch,', 'are the target'],
    { anchor: 'middle' },
  );

  c.net('enc', 34, ROW.nets, 128, 46, {
    role: 'trained',
    label: 'encoder',
    sub: encoder,
    kept,
  });
  c.link([LEFT, ROW.nets - 15], 'enc.t');
  const strip = c.strip('e', LEFT, ROW.strips, tokens);
  c.link('enc.b', 'e#0.t', { head: false });
  c.text(
    LEFT + 18,
    ROW.strips + 48,
    ['only the patches', 'it was shown', 'come out'],
    { tone: 'bright', kind: 'note' },
  );

  const dec = strip.y + strip.h + 20;
  c.net('dec', 34, dec, 128, 42, {
    role: 'trained',
    label: 'decoder',
    sub: decoder,
  });
  c.link('e.b', 'dec.t');
  c.text(LEFT + 78, dec + 18, ['mask tokens', 'fill the gaps'], {
    kind: 'note',
  });

  const row = dec + 64;
  c.strip('o', 44, row, 'i I I I i I I I', { dir: 'h' });
  c.strip('g', 208, row, 'i i i i i i i i', { dir: 'h' });
  c.link('dec.b', [LEFT, row - 6.5], { head: false });
  c.link([RIGHT, ROW.nets - 9], [RIGHT, row - 6.5], {
    kind: 'target',
    head: false,
  });
  c.text(LEFT, row + 46, ['patches of pixels,', 'painted'], {
    anchor: 'middle',
  });
  c.text(RIGHT, row + 46, ['patches of pixels,', 'from the image'], {
    anchor: 'middle',
  });

  c.loss('rec', 180, row + 26, 'L2', null, { w: 44 });
  const hidden = [1, 2, 3, 5, 6, 7];
  c.link(c.comb('o', hidden, 'b', { at: LEFT }), 'rec.l', {
    kind: 'loss',
    route: 'vh',
  });
  c.link(c.comb('g', hidden, 'b', { kind: 'aim', at: RIGHT }), 'rec.r', {
    kind: 'aim',
    route: 'vh',
  });
  return row + 62;
}

export default function mae() {
  const c = new Card({
    id: 'mae',
    title: 'MAE',
    meta: 'ViT-L/16 · Meta, 2021',
    h: 668,
    alt:
      'One stage. Three quarters of the patches of an image are removed at random. The encoder, a ViT-L, sees only the ' +
      'remaining quarter and a class token. Mask tokens are put in the place of the removed patches, and a small decoder ' +
      'of 8 blocks paints the pixels of every patch. The loss is the squared error between the painted pixels and the ' +
      'pixels of the image, normalized patch by patch, on the removed patches only. The encoder is the released model and the decoder is dropped.',
  });

  c.stage(ROW.heading, null, 'Painting back the patches that were hidden');
  autoencoder(c, {
    cells: QUARTER_LEFT,
    seen: ['a random quarter', 'of its patches'],
    encoder: 'ViT-L/16',
    tokens: 'c p x x x p x x x',
    decoder: '8 blocks, width 512',
    kept: true,
  });

  c.facts([
    ['data', '1.3M images (ImageNet-1k), labels unused'],
    ['input', '224 px, 16 px patches'],
    [
      'encoder',
      ['24 blocks, width 1024, fixed sine-cosine', 'positions, 1 class token'],
    ],
  ]);
  return c;
}
