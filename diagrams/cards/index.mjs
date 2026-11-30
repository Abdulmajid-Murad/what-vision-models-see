// Every card, in the order of the post.
import { legendNetworks, legendTokens } from './legend.mjs';
import dinov2 from './dinov2.mjs';
import dinov3 from './dinov3.mjs';
import franca from './franca.mjs';
import lingbot from './lingbot.mjs';
import mae from './mae.mjs';
import cleandift from './cleandift.mjs';
import clip from './clip.mjs';
import siglip2 from './siglip2.mjs';
import aimv2 from './aimv2.mjs';
import peCore from './pe-core.mjs';
import peSpatial from './pe-spatial.mjs';
import tipsv2 from './tipsv2.mjs';
import deit3 from './deit3.mjs';
import sam3 from './sam3.mjs';
import cradio from './cradio.mjs';
import dune from './dune.mjs';
import vjepa2 from './vjepa2.mjs';
import vjepa21 from './vjepa21.mjs';
import mimo from './mimo.mjs';
import inkling2 from './inkling2.mjs';

export const cards = {
  'legend-tokens': legendTokens,
  'legend-networks': legendNetworks,
  dinov2,
  dinov3,
  franca,
  lingbot,
  mae,
  cleandift,
  clip,
  siglip2,
  aimv2,
  'pe-core': peCore,
  'pe-spatial': peSpatial,
  tipsv2,
  deit3,
  sam3,
  cradio,
  dune,
  vjepa2,
  vjepa21,
  mimo,
  inkling2,
};
