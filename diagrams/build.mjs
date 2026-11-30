// Draws the training diagrams of the post and writes them as SVG files to
// out/what-vision-foundation-models-see/training/ (VFM_OUT moves out/).
//
//   node diagrams/build.mjs            every card
//   node diagrams/build.mjs clip mae   some of them
//   node diagrams/build.mjs --preview DIR
//       also writes DIR/index.html, a page with every card on it (run
//       `npm install` first for its fonts)
//
// Each file carries its own copy of the stylesheet (style.css), so it can be
// opened by itself.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { cards } from './cards/index.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');
const out = join(
  process.env.VFM_OUT ?? join(root, 'out'),
  'what-vision-foundation-models-see',
  'training',
);
const css = readFileSync(join(here, 'style.css'), 'utf8');
const style = css
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')
  .trim();

const args = process.argv.slice(2);
const previewAt = args.indexOf('--preview');
const previewDir = previewAt >= 0 ? args.splice(previewAt, 2)[1] : null;
const wanted = args.length ? args : Object.keys(cards);

mkdirSync(out, { recursive: true });
const drawn = [];
for (const key of wanted) {
  if (!cards[key])
    throw new Error(
      `No card called '${key}'. There are: ${Object.keys(cards).join(', ')}`,
    );
  const card = cards[key]();
  writeFileSync(join(out, `${key}.svg`), `${card.svg({ style })}\n`);
  drawn.push({ key, card });
  console.log(`${key}.svg  ${card.h} high`);
}

if (previewDir) {
  mkdirSync(previewDir, { recursive: true });
  const fonts = [
    '@fontsource-variable/manrope/index.css',
    '@fontsource-variable/fraunces/opsz.css',
    '@fontsource-variable/fraunces/opsz-italic.css',
    '@fontsource/ibm-plex-mono/400.css',
    '@fontsource/ibm-plex-mono/500.css',
  ]
    .map(
      (file) =>
        `<link rel="stylesheet" href="file://${join(root, 'node_modules', file)}">`,
    )
    .join('\n');
  const page = `<!doctype html><meta charset="utf-8"><title>Training diagrams</title>
${fonts}
<style>
  body { margin: 0; padding: 24px; background: #101715; }
  .wall { display: grid; grid-template-columns: repeat(var(--cols, 3), 400px); gap: 20px; align-items: start; }
  ${css}
</style>
<div class="wall">
${drawn.map(({ key, card }) => `<div id="${key}">${card.svg()}</div>`).join('\n')}
</div>`;
  writeFileSync(join(previewDir, 'index.html'), page);
  console.log(`preview: ${join(previewDir, 'index.html')}`);
}
