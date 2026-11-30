import { Card } from '../kit.mjs';
import { LEFT, RIGHT, ROW } from './shared.mjs';

const NOISE = 'n'.repeat(16);

export default function cleandift() {
  const c = new Card({
    id: 'cleandift',
    title: 'CleanDIFT',
    meta: 'U-Net of Stable Diffusion 2.1 · CompVis, 2024',
    h: 774,
    alt:
      'Two stages. First, Stable Diffusion 2.1: a frozen autoencoder turns an image into a latent, noise is mixed in at a ' +
      'random step, and a U-Net that attends to the caption through a frozen text encoder is trained to predict what ' +
      'was mixed in, with a squared error: the noise at first, and in the final 768-pixel model a blend of noise and ' +
      'image. Second, CleanDIFT: a trainable copy of the U-Net is given the clean latent, the frozen ' +
      'U-Net the noised latent and its step. Through small projection heads that are told the step, the features of the ' +
      'copy are aligned to the features of the frozen U-Net with a cosine loss, at 11 places in the network. The copy is ' +
      'the released model.',
  });

  c.stage(ROW.heading, 1, 'Stable Diffusion 2.1 learns to remove noise');
  c.text(180, ROW.viewsLabel, 'an image and its caption', { anchor: 'middle' });
  c.grid('img', LEFT - 14.1, 122, { cell: 6, gap: 1.4 });
  c.caption('cap', 198, 125, 128, '“two dogs on a beach”');

  c.net('vae', 34, 168, 128, 38, {
    role: 'frozen',
    label: 'autoencoder',
    sub: 'to a small latent',
  });
  c.net('text', 198, 168, 128, 38, {
    role: 'frozen',
    label: 'text encoder',
    sub: 'OpenCLIP ViT-H',
  });
  c.link('img.b', 'vae.t', { kind: 'target' });
  c.link('cap.b', 'text.t', { kind: 'target' });

  c.op('mix', LEFT, 226, '+ noise, random step', { w: 124 });
  c.link('vae.b', 'mix.t', { kind: 'target', head: false });
  c.net('unet', 34, 250, 128, 46, {
    role: 'trained',
    label: 'U-Net',
    sub: 'attends to the text',
  });
  c.link('mix.b', 'unet.t');
  c.link('text.b', 'unet.r', { kind: 'target', route: 'vh' });

  c.loss('den', 180, 322, 'L2', null, { w: 44 });
  c.link('unet.b', 'den.l', { kind: 'loss', route: 'vh' });
  c.grid('eps', 238, 308, { cell: 6, gap: 1.4, cells: NOISE });
  c.link('eps.l', 'den.r', { kind: 'aim' });
  c.text(274, 314, ['the noise,', 'later a blend', 'with the image']);
  c.text(LEFT - 8, 340, 'what it predicts', { anchor: 'middle' });

  const y = 360;
  c.stage(y, 2, 'CleanDIFT: the same features, without noise');
  c.grid('clean', LEFT - 14.1, y + 40, { cell: 6, gap: 1.4 });
  c.grid('noisy', RIGHT - 14.1, y + 40, { cell: 6, gap: 1.4, cells: NOISE });
  c.text(LEFT, y + 84, 'the clean latent', { anchor: 'middle' });
  c.text(RIGHT, y + 84, 'the noised latent and its step', { anchor: 'middle' });

  const nets = y + 106;
  c.net('copy', 34, nets, 128, 46, {
    role: 'trained',
    label: 'copy of the U-Net',
    sub: 'no noise to remove',
    kept: true,
  });
  c.net('orig', 198, nets, 128, 46, {
    role: 'frozen',
    label: 'U-Net',
    sub: 'from step 1',
  });
  c.link([LEFT, nets - 15], 'copy.t');
  c.link([RIGHT, nets - 15], 'orig.t', { kind: 'target' });
  c.link('orig.l', 'copy.r', { kind: 'init' });

  const strips = nets + 64;
  c.strip('f', LEFT, strips, 'P P P P P P');
  c.strip('n', RIGHT, strips, 'p p p p p p');
  c.link('copy.b', 'f#0.t', { head: false });
  c.link('orig.b', 'n#0.t', { head: false, kind: 'target' });
  const mid = strips + 39;
  c.loss('align', 180, mid, 'cosine', ['heads that', 'know the step'], {
    w: 96,
  });
  const all = [0, 1, 2, 3, 4, 5];
  c.link(c.comb('f', all, 'r', { at: mid }), 'align.l', { kind: 'loss' });
  c.link(c.comb('n', all, 'l', { kind: 'aim', at: mid }), 'align.r', {
    kind: 'aim',
  });

  c.text(
    180,
    strips + 106,
    [
      'Features are matched at 11 places in the U-Net, for 400',
      'training steps. I read the second of its four up blocks.',
    ],
    { anchor: 'middle' },
  );

  c.facts([
    [
      'data',
      [
        'image–caption pairs: LAION for step 1,',
        'a small part of COYO-700M for step 2',
      ],
    ],
    ['input', '768 px images, latents 8 times smaller'],
    ['encoder', 'convolutions and attention, in a U shape'],
  ]);
  return c;
}
