// Encode the frames written by capture.mjs as a GIF. Unchanged pixels are stored as transparent.
// usage: node encode.mjs <frames dir> <out.gif>
import fs from "node:fs";
import path from "node:path";
import { PNG } from "pngjs";
import gifenc from "gifenc";
const { GIFEncoder, quantize, applyPalette } = gifenc;

const [dir, out] = process.argv.slice(2);
const frames = JSON.parse(fs.readFileSync(path.join(dir, "frames.json")));
const read = f => PNG.sync.read(fs.readFileSync(path.join(dir, path.basename(f))));

// one palette for the whole clip, from the hold frames (they contain every node and highlight)
const holds = frames.filter(f => f.delay > 200).map(f => read(f.file));
const { width, height } = holds[0];
const sample = new Uint8Array(holds.length * width * height * 4);
holds.forEach((p, i) => sample.set(p.data, i * width * height * 4));
// the diagram's flat colours get their own palette entries, so that near-white fills stay distinct:
// white, ink, gray, plum (2), rust, rust tint, indigo, indigo tint, frozen fill, rule, and the three halos
const FLAT = ["FFFFFF", "2E2E2E", "8C8C8C", "A8327A", "862862", "C4502F", "FBECE6", "4B44B0", "EEEDF8", "F4F4F4",
  "E3DAD5", "F1D5CD", "D0CEEA", "ECD2E2"].map(h => [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)));
const palette = [...quantize(sample, 255 - FLAT.length, { format: "rgb565" }), ...FLAT];
const T = palette.length;            // transparent index
const pal = [...palette, [0, 0, 0]];

const gif = GIFEncoder();
let prev = null;
for (const f of frames) {
  const png = read(f.file);
  const index = applyPalette(png.data, palette, "rgb565");
  if (prev) {
    const a = new Uint32Array(png.data.buffer, png.data.byteOffset, width * height);
    const b = new Uint32Array(prev.buffer, prev.byteOffset, width * height);
    for (let i = 0; i < a.length; i++) if (a[i] === b[i]) index[i] = T;
    gif.writeFrame(index, width, height, { palette: pal, delay: f.delay, transparent: true, transparentIndex: T, dispose: 1 });
  } else {
    gif.writeFrame(index, width, height, { palette: pal, delay: f.delay, dispose: 1, repeat: 0 });
  }
  prev = png.data;
}
gif.finish();
fs.writeFileSync(out, gif.bytes());
console.log(out, width, "x", height, frames.length, "frames", (gif.bytes().length / 1e6).toFixed(2), "MB");
