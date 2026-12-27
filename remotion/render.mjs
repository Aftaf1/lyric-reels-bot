import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const out = {
    entry: "src/index.ts",
    composition: "LyricReel",
    props: path.resolve(scriptDir, "../output/remotion_props.json"),
    output: path.resolve(scriptDir, "../output/reel.mp4"),
    gl: process.env.REMOTION_GL || "angle",
  };
  for (let i = 0; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === "--props" && argv[i + 1]) out.props = argv[++i];
    else if (a.startsWith("--props=")) out.props = a.slice(8);
    else if (a === "--output" && argv[i + 1]) out.output = argv[++i];
    else if (a.startsWith("--output=")) out.output = a.slice(9);
    else if (a === "--composition" && argv[i + 1]) out.composition = argv[++i];
    else if (a.startsWith("--composition=")) out.composition = a.slice(14);
    else if (a === "--gl" && argv[i + 1]) out.gl = argv[++i];
    else if (a.startsWith("--gl=")) out.gl = a.slice(5);
  }
  return out;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const propsPath = path.resolve(process.cwd(), args.props);
  const outPath = path.resolve(process.cwd(), args.output);
  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  const inputProps = fs.existsSync(propsPath)
    ? JSON.parse(fs.readFileSync(propsPath, "utf-8"))
    : {};

  const serveUrl = await bundle({
    entryPoint: path.resolve(scriptDir, args.entry),
    publicDir: path.join(scriptDir, "public"),
    onProgress: (p) => {
      if (p % 25 === 0) console.log(`[remotion] Bundling ${p}%`);
    },
  });

  const chromiumOptions = {
    gl: args.gl,
    flags: {
      "enable-unsafe-swiftshader": true,
    },
  };

  const composition = await selectComposition({
    serveUrl,
    id: args.composition,
    inputProps,
    chromiumOptions,
  });

  let lastLogged = -10;
  await renderMedia({
    composition,
    serveUrl,
    codec: "h264",
    pixelFormat: "yuv420p",
    crf: 22,
    audioCodec: "aac",
    audioBitrate: "128k",
    outputLocation: outPath,
    inputProps,
    chromiumOptions,
    timeoutInMilliseconds: 180000,
    onProgress: ({ progress, renderedFrames, encodedFrames }) => {
      const pct = Math.floor(progress * 100);
      if (pct >= lastLogged + 15 || pct === 100) {
        lastLogged = pct;
        console.log(`[remotion] Rendering ${pct}% (rendered=${renderedFrames}, encoded=${encodedFrames})`);
      }
    },
  });

  console.log(`[remotion] Rendered ${args.composition} -> ${outPath}`);
}

main().catch((err) => {
  console.error("[remotion] Render failed:", err);
  process.exit(1);
});
