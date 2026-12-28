/**
 * Generates the extension's PNG icons without external dependencies.
 * Run with: npm run icons
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateSync } from 'node:zlib';

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const outputDir = resolve(rootDir, 'public', 'icons');
const sizes = [16, 32, 48, 128];

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let index = 0; index < 256; index += 1) {
    let value = index;
    for (let bit = 0; bit < 8; bit += 1) {
      value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    }
    table[index] = value >>> 0;
  }
  return table;
})();

function crc32(buffer) {
  let crc = 0xffffffff;
  for (const byte of buffer) {
    crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length, 0);
  const typeBuffer = Buffer.from(type, 'ascii');
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBuffer, data])), 0);
  return Buffer.concat([length, typeBuffer, data, crc]);
}

function encodePng(width, height, rgba) {
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0; // filter: none
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }

  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', deflateSync(raw, { level: 9 })),
    pngChunk('IEND', Buffer.alloc(0))
  ]);
}

function clamp01(value) {
  return Math.max(0, Math.min(1, value));
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function mixRgb(c1, c2, t) {
  return [mix(c1[0], c2[0], t), mix(c1[1], c2[1], t), mix(c1[2], c2[2], t)];
}

function blendOver(dst, src, alpha) {
  const a = clamp01(alpha);
  return [
    mix(dst[0], src[0], a),
    mix(dst[1], src[1], a),
    mix(dst[2], src[2], a)
  ];
}

/** Signed distance to a rounded box in normalized [0..1] coordinates. */
function sdRoundedBox(px, py, x0, y0, x1, y1, radius) {
  const cx = (x0 + x1) * 0.5;
  const cy = (y0 + y1) * 0.5;
  const hw = (x1 - x0) * 0.5;
  const hh = (y1 - y0) * 0.5;
  const qx = Math.abs(px - cx) - (hw - radius);
  const qy = Math.abs(py - cy) - (hh - radius);
  const outDist = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
  const inDist = Math.min(Math.max(qx, qy), 0);
  return outDist + inDist - radius;
}

/** Signed distance to an angular bracket ([ or ]) composed of 3 rounded strokes. */
function sdBracket(px, py, isRight, xOuter, xInner, yTop, yBottom, thickness) {
  const r = thickness * 0.48;
  const xStart = isRight ? xInner : xOuter;
  const xEnd = isRight ? xOuter : xInner;
  const vX0 = isRight ? xOuter - thickness : xOuter;
  const vX1 = isRight ? xOuter : xOuter + thickness;

  const dVert = sdRoundedBox(px, py, vX0, yTop, vX1, yBottom, r);
  const dTop = sdRoundedBox(px, py, xStart, yTop, xEnd, yTop + thickness, r);
  const dBot = sdRoundedBox(px, py, xStart, yBottom - thickness, xEnd, yBottom, r);
  return Math.min(dVert, dTop, dBot);
}

const BG_TOP_LEFT = [34, 28, 76];      // deep editorial indigo
const BG_BOTTOM_RIGHT = [69, 53, 148]; // rich royal violet
const BG_GLOW = [115, 92, 232];        // subtle radial violet sheen
const MUTED_PILL = [226, 224, 255];    // cool lavender-white context chunks
const AMBER_LIGHT = [255, 236, 158];   // warm highlight start
const AMBER_DEEP = [255, 198, 66];     // rich amber highlight end
const BRACKET_INK = [255, 252, 245];   // crisp warm-white focus brackets

function samplePixel(u, v, size) {
  const pad = size <= 24 ? 0.015 : 0.03;
  const outerRadius = 0.235;
  const aa = 0.35 / size;

  const dOuter = sdRoundedBox(u, v, pad, pad, 1 - pad, 1 - pad, outerRadius);
  if (dOuter > aa) return [0, 0, 0, 0];

  const outerAlpha = clamp01(0.5 - dOuter / aa);

  // Diagonal indigo-violet base gradient + subtle upper-center glow.
  const diag = clamp01(u * 0.45 + v * 0.55);
  let rgb = mixRgb(BG_TOP_LEFT, BG_BOTTOM_RIGHT, diag);

  const glowDist = Math.hypot((u - 0.44) * 1.15, (v - 0.36) * 1.15);
  const glowStrength = Math.pow(clamp01(1 - glowDist / 0.72), 2) * 0.38;
  rgb = blendOver(rgb, BG_GLOW, glowStrength);

  // Crisp subtle top inner bevel rim.
  const rimWidth = Math.max(0.014, 1.3 / size);
  if (dOuter > -rimWidth) {
    const rimT = clamp01(1 + dOuter / rimWidth);
    const topBias = clamp01(1.15 - v * 1.35);
    rgb = blendOver(rgb, [255, 255, 255], rimT * (0.08 + 0.16 * topBias));
  }

  // Context chunk rows (spotlight-dimmed surrounding phrases).
  const contextAlpha = size <= 24 ? 0.48 : 0.36;
  const contextBars = [
    { x0: 0.19, x1: 0.45, y0: 0.205, y1: 0.295 },
    { x0: 0.51, x1: 0.81, y0: 0.205, y1: 0.295 },
    { x0: 0.19, x1: 0.54, y0: 0.705, y1: 0.795 },
    { x0: 0.60, x1: 0.81, y0: 0.705, y1: 0.795 }
  ];

  for (const bar of contextBars) {
    const r = (bar.y1 - bar.y0) * 0.5;
    const d = sdRoundedBox(u, v, bar.x0, bar.y0, bar.x1, bar.y1, r);
    if (d < aa) {
      const cov = clamp01(0.5 - d / aa);
      rgb = blendOver(rgb, MUTED_PILL, cov * contextAlpha);
    }
  }

  // Soft golden ambient halo around the hero active chunk.
  const heroX0 = 0.265;
  const heroX1 = 0.735;
  const heroY0 = 0.42;
  const heroY1 = 0.58;
  const dHero = sdRoundedBox(u, v, heroX0, heroY0, heroX1, heroY1, (heroY1 - heroY0) * 0.45);
  if (dHero > 0 && dHero < 0.14) {
    const halo = Math.pow(clamp01(1 - dHero / 0.14), 2.2) * 0.26;
    rgb = blendOver(rgb, AMBER_DEEP, halo);
  }

  // Hero active chunk pill in warm highlighter amber with smooth vertical sheen.
  if (dHero < aa) {
    const cov = clamp01(0.5 - dHero / aa);
    const pillV = clamp01((v - heroY0) / (heroY1 - heroY0));
    const pillU = clamp01((u - heroX0) / (heroX1 - heroX0));
    let amber = mixRgb(AMBER_LIGHT, AMBER_DEEP, pillU * 0.35 + pillV * 0.65);
    const sheen = Math.pow(clamp01(1 - pillV * 1.45), 1.6) * 0.22;
    amber = blendOver(amber, [255, 255, 255], sheen);
    rgb = blendOver(rgb, amber, cov);
  }

  // Syntactic chunk brackets [ ] framing the active phrase.
  const bracketThickness = size <= 20 ? 0.068 : 0.056;
  const dLeftBracket = sdBracket(u, v, false, 0.135, 0.245, 0.375, 0.625, bracketThickness);
  const dRightBracket = sdBracket(u, v, true, 0.865, 0.755, 0.375, 0.625, bracketThickness);
  const dBrackets = Math.min(dLeftBracket, dRightBracket);
  if (dBrackets < aa) {
    const cov = clamp01(0.5 - dBrackets / aa);
    rgb = blendOver(rgb, BRACKET_INK, cov * 0.96);
  }

  return [rgb[0], rgb[1], rgb[2], outerAlpha * 255];
}

function drawIcon(size) {
  const supersample = size <= 32 ? 6 : 4;
  const output = Buffer.alloc(size * size * 4);
  const samples = supersample * supersample;

  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      let red = 0;
      let green = 0;
      let blue = 0;
      let alpha = 0;

      for (let subY = 0; subY < supersample; subY += 1) {
        for (let subX = 0; subX < supersample; subX += 1) {
          const u = (x + (subX + 0.5) / supersample) / size;
          const v = (y + (subY + 0.5) / supersample) / size;
          const [r, g, b, a] = samplePixel(u, v, size);
          if (a > 0) {
            red += r * a;
            green += g * a;
            blue += b * a;
            alpha += a;
          }
        }
      }

      const offset = (y * size + x) * 4;
      if (alpha > 0) {
        output[offset] = Math.round(clamp01(red / alpha / 255) * 255);
        output[offset + 1] = Math.round(clamp01(green / alpha / 255) * 255);
        output[offset + 2] = Math.round(clamp01(blue / alpha / 255) * 255);
        output[offset + 3] = Math.round(clamp01(alpha / samples / 255) * 255);
      } else {
        output[offset] = 0;
        output[offset + 1] = 0;
        output[offset + 2] = 0;
        output[offset + 3] = 0;
      }
    }
  }

  return encodePng(size, size, output);
}

mkdirSync(outputDir, { recursive: true });

for (const size of sizes) {
  const filePath = resolve(outputDir, `icon${size}.png`);
  writeFileSync(filePath, drawIcon(size));
  console.log(`Wrote ${filePath}`);
}
