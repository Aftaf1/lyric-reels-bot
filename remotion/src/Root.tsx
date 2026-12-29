import React from "react";
import { Composition } from "remotion";
import { LyricReel } from "./LyricReel";
import type { LyricReelProps } from "./types";

const DEFAULT_PROPS: LyricReelProps = {
  fps: 30,
  hookDurationSec: 12,
  outroDurationSec: 1.5,
  crossDissolveSec: 0.6,
  aspectRatioMode: "full_9_16",
  showRotateIcon: false,
  audioSrc: "",
  songTitle: "Untitled",
  artist: "Artist",
  brandHandle: "lyrisongs",
  brandingMode: "minimal_watermark",
  microHookText: "pov: it hits harder at 2am",
  microHookDurationSec: 1.9,
  palette: {
    bg: "#0D0B0E",
    primary: "#B8944A",
    secondary: "#5B212A",
    text: "#F8F3EA",
    accent: "#E3C070",
  },
  fontPairing: {
    display_font: "Cormorant Garamond",
    display_weight: "700",
    display_condensed_font: "Bodoni Moda",
    script_font: "Pinyon Script",
    body_font: "Plus Jakarta Sans",
    body_weight: "500",
  },
  grainStrength: 0.06,
  vignetteStrength: 0.44,
  assetMode: "collage_editorial",
  paperTextureSrc: "",
  paperTextureOpacity: 0.2,
  frameStyle: "ornate_gold",
  enableCollageFrames: true,
  beats: [0, 0.5, 1.0, 1.5, 2.0],
  scenes: [],
  phrases: [],
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="LyricReel"
      component={LyricReel as unknown as React.FC<Record<string, unknown>>}
      durationInFrames={405}
      fps={30}
      width={1080}
      height={1920}
      defaultProps={DEFAULT_PROPS as unknown as Record<string, unknown>}
      calculateMetadata={({ props }) => {
        const p = props as unknown as LyricReelProps;
        const fps = Math.max(24, Math.min(60, Number(p.fps) || 30));
        const totalSec = Math.max(2, (Number(p.hookDurationSec) || 12) + (Number(p.outroDurationSec) || 1.5));
        return {
          fps,
          durationInFrames: Math.ceil(totalSec * fps),
          width: 1080,
          height: 1920,
        };
      }}
    />
  );
};
