export type AspectRatioMode = "full_9_16" | "letterbox_16_9" | "rotated_16_9";
export type CutoutShape = "arch" | "polaroid" | "torn_paper" | "oval_frame" | "editorial_rect";
export type FrameStyle = "ornate_gold" | "thin_editorial" | "double_museum" | "film_border" | "none";
export type AssetMode = "collage_editorial" | "dropin_clips" | "artwork";

export interface WordTimestamp {
  word: string;
  start: number;
  end: number;
  probability?: number;
}

export interface LyricPhrase {
  index: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  text: string;
  words: WordTimestamp[];
}

export interface SceneAsset {
  index: number;
  kind: "image" | "video";
  src: string; // path relative to remotion/public/
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  camera_motion: "zoom_in" | "zoom_out" | "pan_left" | "pan_right" | "tilt_up" | "drift_diagonal" | string;
  foregroundSrc?: string; // optional midground framed/cutout archival insert relative to remotion/public/
  cutoutShape?: CutoutShape | string;
  frameStyle?: FrameStyle | string;
  parallaxFactor?: number;
  accentLabel?: string;
  assetSource?: string;
}

export interface ColorPalette {
  bg: string;
  primary: string;
  secondary: string;
  text: string;
  accent: string;
}

export interface FontPairing {
  display_font: string;
  display_weight?: string;
  display_condensed_font?: string;
  script_font?: string;
  body_font: string;
  body_weight?: string;
  native_script_font?: string;
  animation_style?: string;
}

export interface LyricReelProps {
  fps: number;
  hookDurationSec: number;
  outroDurationSec: number;
  crossDissolveSec: number;
  aspectRatioMode: AspectRatioMode;
  showRotateIcon: boolean;
  audioSrc: string;
  songTitle: string;
  artist: string;
  brandHandle: string;
  brandingMode: "minimal_watermark" | "watermark_plus_credit" | string;
  microHookText: string;
  microHookDurationSec: number;
  palette: ColorPalette;
  fontPairing: FontPairing;
  grainStrength: number;
  vignetteStrength: number;
  glowIntensity?: number;
  lightLeakOpacity?: number;
  scrimOpacity?: number;
  fontSizeScale?: number;
  wordGapEm?: number;
  activeWordScale?: number;
  kenBurnsZoom?: number;
  particleCount?: number;
  assetMode?: AssetMode | string;
  paperTextureSrc?: string;
  paperTextureOpacity?: number;
  frameStyle?: FrameStyle | string;
  enableCollageFrames?: boolean;
  beats: number[];
  scenes: SceneAsset[];
  phrases: LyricPhrase[];
}
