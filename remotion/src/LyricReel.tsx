import React, { useEffect, useMemo, useState } from "react";
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  OffthreadVideo,
  Sequence,
  continueRender,
  delayRender,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { LyricPhrase, LyricReelProps, SceneAsset } from "./types";

const OUT_W = 1080;
const OUT_H = 1920;
const LETTERBOX_H = 608;
const ROT_W = 1920;
const ROT_H = 1080;

function hexToRgba(hex: string, alpha: number): string {
  const clean = (hex || "#E3C070").replace("#", "").trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return `rgba(227, 192, 112, ${alpha})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function buildGoogleFontsUrl(
  displayFont: string,
  bodyFont: string,
  nativeFont?: string,
  scriptFont?: string,
  displayCondensedFont?: string,
): string {
  const families = new Set<string>();
  const add = (name: string | undefined, spec: string) => {
    const clean = (name || "").trim();
    if (!clean) return;
    families.add(`family=${encodeURIComponent(clean).replace(/%20/g, "+")}${spec}`);
  };
  add(displayFont, ":ital,wght@0,400;0,600;0,700;1,400");
  if (displayCondensedFont && displayCondensedFont.trim().toLowerCase() !== displayFont.trim().toLowerCase()) {
    add(displayCondensedFont, ":ital,wght@0,600;0,700;1,400");
  }
  if (scriptFont) {
    add(scriptFont, ":wght@400");
  }
  add(bodyFont, ":wght@400;500;600");
  if (nativeFont) add(nativeFont, ":wght@400;600;700");
  return `https://fonts.googleapis.com/css2?${Array.from(families).join("&")}&display=swap`;
}

function hasNonLatinScript(text: string): boolean {
  return /[\u0600-\u06FF\u0900-\u0DFF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF]/.test(text || "");
}

function pickScriptAccentIndices(words: { word: string }[], phraseIdx: number): Set<number> {
  const accents = new Set<number>();
  if (words.length === 0) return accents;
  if (words.length === 1) {
    accents.add(0);
    return accents;
  }
  const scored = words.map((w, idx) => {
    const clean = (w.word || "").replace(/[^a-zA-Z]/g, "");
    const len = clean.length;
    const isContent = len >= 4;
    const positionBias = idx === words.length - 1 ? 1.4 : idx > 0 ? 1.0 : 0.4;
    return { idx, score: (isContent ? len : len * 0.4) * positionBias };
  });
  scored.sort((a, b) => b.score - a.score);
  accents.add(scored[0].idx);
  // Pair a second flowing script word only on longer phrases so contrast stays sharp
  if (words.length >= 5) {
    const second = scored.find((s) => Math.abs(s.idx - scored[0].idx) >= 2 && s.score >= 3.2);
    if (second) accents.add(second.idx);
  }
  // Alternate slight editorial variety if all words are short
  if (accents.size === 0) accents.add(phraseIdx % words.length);
  return accents;
}

function nearestBeatPulse(t: number, beats: number[]): number {
  if (!beats || beats.length === 0) return 0;
  let minD = 999;
  for (let i = 0; i < beats.length; i += 1) {
    const d = Math.abs(beats[i] - t);
    if (d < minD) minD = d;
  }
  if (minD >= 0.18) return 0;
  const x = 1 - minD / 0.18;
  return x * x;
}

function sampleCurve(curve: number[] | undefined, t: number, totalDur: number, fallback: number): number {
  if (!curve || curve.length === 0) return fallback;
  if (curve.length === 1) return Number.isFinite(curve[0]) ? curve[0] : fallback;
  const norm = Math.max(0, Math.min(1, t / Math.max(0.2, totalDur)));
  const pos = norm * (curve.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(curve.length - 1, lo + 1);
  const frac = pos - lo;
  const a = Number.isFinite(curve[lo]) ? curve[lo] : fallback;
  const b = Number.isFinite(curve[hi]) ? curve[hi] : a;
  return a + (b - a) * frac;
}

function sampleNormalizedCurve(curve: number[] | undefined, t: number, totalDur: number, fallback = 0.5): number {
  if (!curve || curve.length < 2) return fallback;
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < curve.length; i += 1) {
    const v = curve[i];
    if (!Number.isFinite(v)) continue;
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
  if (!Number.isFinite(minV) || !Number.isFinite(maxV) || maxV - minV < 1e-4) return fallback;
  const raw = sampleCurve(curve, t, totalDur, minV);
  return Math.max(0, Math.min(1, (raw - minV) / (maxV - minV)));
}

function computeEnergyWarpedProgress(
  curve: number[] | undefined,
  tStart: number,
  tEnd: number,
  tCurr: number,
  totalDur: number,
  steps = 24,
): number {
  const span = Math.max(0.05, tEnd - tStart);
  const clamped = Math.max(tStart, Math.min(tEnd, tCurr));
  if (!curve || curve.length < 2) {
    return (clamped - tStart) / span;
  }
  const nSteps = Math.max(8, steps);
  const dt = span / nSteps;
  let totalWeight = 0;
  let accumWeight = 0;
  for (let i = 0; i < nSteps; i += 1) {
    const mid = tStart + (i + 0.5) * dt;
    const ne = sampleNormalizedCurve(curve, mid, totalDur, 0.5);
    const w = 0.14 + 1.86 * Math.pow(ne, 1.45);
    totalWeight += w * dt;
    const segLo = tStart + i * dt;
    const segHi = segLo + dt;
    if (clamped >= segHi) {
      accumWeight += w * dt;
    } else if (clamped > segLo) {
      accumWeight += w * (clamped - segLo);
    }
  }
  return totalWeight > 1e-6 ? Math.max(0, Math.min(1, accumWeight / totalWeight)) : (clamped - tStart) / span;
}

function nearestCutImpulse(t: number, cutTimestamps: number[] | undefined): number {
  if (!cutTimestamps || cutTimestamps.length === 0) return 0;
  let best = 0;
  for (let i = 0; i < cutTimestamps.length; i += 1) {
    const dist = Math.abs(t - cutTimestamps[i]);
    if (dist < 0.22) {
      const x = 1 - dist / 0.22;
      if (x * x > best) best = x * x;
    }
  }
  return best;
}

const ParticleField: React.FC<{ accent: string; frame: number; fps: number; count: number }> = ({
  accent,
  frame,
  fps,
  count,
}) => {
  const t = frame / fps;
  const particles = useMemo(() => {
    const safeCount = Math.max(0, Math.min(40, Math.round(count || 18)));
    return Array.from({ length: safeCount }, (_, i) => {
      const seed = (i + 1) * 97.31;
      const x = ((Math.sin(seed) * 0.5 + 0.5) * 92 + 4);
      const baseY = ((Math.cos(seed * 1.7) * 0.5 + 0.5) * 100);
      const speed = 2.2 + (i % 5) * 0.7;
      const size = 2.2 + (i % 4) * 1.5;
      const sway = 8 + (i % 3) * 6;
      const opacity = 0.11 + (i % 4) * 0.05;
      return { x, baseY, speed, size, sway, opacity, phase: i * 1.13 };
    });
  }, [count]);

  return (
    <AbsoluteFill style={{ pointerEvents: "none", overflow: "hidden" }}>
      {particles.map((p, idx) => {
        const y = ((p.baseY - t * p.speed) % 108 + 108) % 108 - 4;
        const x = p.x + Math.sin(t * 0.8 + p.phase) * (p.sway * 0.12);
        const pulse = 0.72 + 0.28 * Math.sin(t * 1.8 + p.phase);
        return (
          <div
            key={idx}
            style={{
              position: "absolute",
              left: `${x}%`,
              top: `${y}%`,
              width: p.size,
              height: p.size,
              borderRadius: "50%",
              background: accent,
              opacity: p.opacity * pulse,
              boxShadow: `0 0 ${p.size * 4}px ${hexToRgba(accent, 0.5)}`,
              filter: "blur(0.45px)",
            }}
          />
        );
      })}
    </AbsoluteFill>
  );
};

const CollageInsertPlane: React.FC<{
  scene: SceneAsset;
  localNorm: number;
  beatPulse: number;
  accent: string;
  textColor: string;
  bodyFontFamily: string;
  stageW: number;
  stageH: number;
  energyGain?: number;
}> = ({ scene, localNorm, beatPulse, accent, textColor, bodyFontFamily, stageW, stageH, energyGain = 1 }) => {
  const resolvedForeground = scene.foregroundSrc || scene.src;
  if (!resolvedForeground) return null;

  const isLandscape = stageW > stageH;
  const shape = scene.cutoutShape || "editorial_rect";
  const pf = Math.max(1.45, Math.min(2.25, (scene.parallaxFactor || 1.42) * 1.35));
  const idx = scene.index || 1;
  const dirSign = idx % 2 === 0 ? 1 : -1;
  const eg = Math.max(0.25, Math.min(2.5, energyGain * 1.25));

  // Differential counter-parallax & scale breathing strictly modulated by Drive motion energy curve
  const breathWave = Math.sin(localNorm * Math.PI * 2) * 0.088 * eg;
  const pScale = interpolate(localNorm, [0, 1], [1.0 - 0.12 * eg, 1.0 + (0.22 + 0.14 * pf) * eg]) + breathWave + beatPulse * 0.05 * eg;
  const pTx = interpolate(localNorm, [0, 1], [-88 * dirSign * pf * eg, 88 * dirSign * pf * eg]);
  const pTy = interpolate(localNorm, [0, 1], [64 * pf * eg, -68 * pf * eg]);
  const baseTilt = shape === "polaroid" ? dirSign * 4.4 : shape === "torn_paper" ? dirSign * -3.6 : dirSign * 2.2;
  const tilt = baseTilt + interpolate(localNorm, [0, 1], [-3.8 * dirSign * eg, 3.8 * dirSign * eg]);

  const cardW = Math.round(
    stageW * (isLandscape ? (shape === "oval_frame" ? 0.27 : 0.28) : shape === "oval_frame" ? 0.54 : 0.62),
  );
  const cardH = Math.round(
    shape === "arch"
      ? cardW * 1.32
      : shape === "polaroid"
        ? cardW * 1.14
        : shape === "oval_frame"
          ? cardW * 1.24
          : cardW * 1.22,
  );

  // Harmonious upper-mid editorial placement (subtle L/C/R offset across scenes)
  const horizOffset = isLandscape ? dirSign * Math.round(stageW * 0.22) : dirSign * Math.round(stageW * (idx % 3 === 0 ? 0 : 0.065));
  const vertOffset = isLandscape ? 0 : -Math.round(stageH * 0.065);

  const isArch = shape === "arch";
  const isOval = shape === "oval_frame";
  const isTorn = shape === "torn_paper";
  const isPolaroid = shape === "polaroid";

  const borderRadius = isArch
    ? `${Math.round(cardW * 0.5)}px ${Math.round(cardW * 0.5)}px 10px 10px`
    : isOval
      ? "50%"
      : isPolaroid
        ? "4px"
        : "6px";

  const tornPolygon =
    "polygon(1% 3%, 8% 1%, 17% 2.5%, 29% 0.8%, 42% 2%, 55% 0.6%, 68% 2.3%, 81% 1%, 94% 2.6%, 99% 1.2%, " +
    "98.5% 15%, 99.6% 31%, 98.2% 48%, 99.5% 66%, 98.4% 84%, 99.2% 97%, " +
    "88% 99%, 73% 97.4%, 59% 99.2%, 44% 97.6%, 29% 99%, 14% 97.5%, 2% 98.8%, " +
    "1.4% 82%, 0.4% 64%, 1.6% 45%, 0.5% 27%)";

  const matPadding = isPolaroid ? "16px 16px 52px 16px" : isTorn ? "10px" : isOval ? "12px" : "10px";
  const matBg = isPolaroid || isTorn ? "rgba(241, 234, 219, 0.90)" : "rgba(18, 15, 20, 0.46)";
  const borderCol = hexToRgba(accent, isPolaroid || isTorn ? 0.35 : 0.62);

  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          position: "relative",
          width: cardW,
          height: cardH,
          transform: `translate3d(${(horizOffset + pTx).toFixed(1)}px, ${(vertOffset + pTy).toFixed(1)}px, 0) scale(${pScale.toFixed(4)}) rotate(${tilt.toFixed(2)}deg)`,
          transformOrigin: "center center",
          opacity: 0.88,
        }}
      >
        {/* Offset backing plate for physical collage depth */}
        <div
          style={{
            position: "absolute",
            inset: 0,
            transform: `translate3d(${dirSign * 14}px, 16px, 0)`,
            borderRadius,
            clipPath: isTorn ? tornPolygon : undefined,
            border: `1px solid ${hexToRgba(accent, 0.32)}`,
            background: "rgba(0, 0, 0, 0.34)",
            filter: "blur(1.5px)",
          }}
        />

        {/* Framed archival cutout plate */}
        <div
          style={{
            position: "relative",
            width: "100%",
            height: "100%",
            padding: matPadding,
            boxSizing: "border-box",
            borderRadius,
            clipPath: isTorn ? tornPolygon : undefined,
            background: matBg,
            border: isTorn ? "none" : `1.5px solid ${borderCol}`,
            boxShadow: `0 26px 68px rgba(0, 0, 0, 0.58), inset 0 0 0 1px ${hexToRgba(textColor, 0.14)}`,
            overflow: "hidden",
          }}
        >
          <div
            style={{
              width: "100%",
              height: "100%",
              overflow: "hidden",
              borderRadius: isArch
                ? `${Math.round(cardW * 0.48)}px ${Math.round(cardW * 0.48)}px 4px 4px`
                : isOval
                  ? "50%"
                  : "2px",
              position: "relative",
            }}
          >
            <Img
              src={staticFile(resolvedForeground)}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                filter: "contrast(1.12) brightness(0.82) saturate(0.86)",
              }}
            />
            <div
              style={{
                position: "absolute",
                inset: 0,
                background: `radial-gradient(ellipse at center, rgba(0,0,0,0) 42%, rgba(0,0,0,0.44) 100%)`,
              }}
            />
          </div>

          {scene.accentLabel && !isOval ? (
            <div
              style={{
                position: "absolute",
                bottom: isPolaroid ? 14 : 18,
                left: 0,
                right: 0,
                textAlign: "center",
                fontFamily: bodyFontFamily,
                fontSize: isLandscape ? 13 : 15,
                letterSpacing: "0.32em",
                color: isPolaroid || isTorn ? "rgba(38, 30, 24, 0.85)" : hexToRgba(accent, 0.92),
                textTransform: "uppercase",
                textShadow: `0 0 12px ${hexToRgba(accent, 0.6)}`,
              }}
            >
              {scene.accentLabel}
            </div>
          ) : null}
        </div>
      </div>
    </AbsoluteFill>
  );
};

const EditorialFrameOverlay: React.FC<{
  frameStyle: string;
  accent: string;
  textColor: string;
  stageW: number;
  stageH: number;
  opacity: number;
}> = ({ frameStyle, accent, textColor, stageW, stageH, opacity }) => {
  if (frameStyle === "none" || opacity <= 0.01) return null;

  const isLandscape = stageW > stageH;
  const insetX = isLandscape ? 40 : 34;
  const insetY = isLandscape ? 32 : 44;
  const lineCol = hexToRgba(accent, 0.48);
  const hairlineCol = hexToRgba(textColor, 0.22);

  if (frameStyle === "film_border") {
    const holeCount = isLandscape ? 7 : 11;
    return (
      <AbsoluteFill style={{ pointerEvents: "none", opacity }}>
        <div
          style={{
            position: "absolute",
            left: insetX,
            right: insetX,
            top: insetY,
            bottom: insetY,
            border: `1.5px solid ${hexToRgba(textColor, 0.24)}`,
            boxShadow: `inset 0 0 0 10px rgba(0, 0, 0, 0.20)`,
          }}
        />
        {Array.from({ length: holeCount }, (_, i) => {
          const topPct = 8 + (i * 84) / Math.max(1, holeCount - 1);
          return (
            <React.Fragment key={i}>
              <div
                style={{
                  position: "absolute",
                  left: 12,
                  top: `${topPct}%`,
                  width: 10,
                  height: 18,
                  borderRadius: 2,
                  border: `1px solid ${hexToRgba(accent, 0.30)}`,
                }}
              />
              <div
                style={{
                  position: "absolute",
                  right: 12,
                  top: `${topPct}%`,
                  width: 10,
                  height: 18,
                  borderRadius: 2,
                  border: `1px solid ${hexToRgba(accent, 0.30)}`,
                }}
              />
            </React.Fragment>
          );
        })}
      </AbsoluteFill>
    );
  }

  const cornerSize = isLandscape ? 58 : 74;
  const isOrnate = frameStyle === "ornate_gold";
  const isDouble = frameStyle === "double_museum" || isOrnate;

  const renderCorner = (corner: "tl" | "tr" | "bl" | "br") => {
    const rot = corner === "tl" ? 0 : corner === "tr" ? 90 : corner === "br" ? 180 : 270;
    const pos: React.CSSProperties = {
      position: "absolute",
      top: corner.startsWith("t") ? insetY - 6 : undefined,
      bottom: corner.startsWith("b") ? insetY - 6 : undefined,
      left: corner.endsWith("l") ? insetX - 6 : undefined,
      right: corner.endsWith("r") ? insetX - 6 : undefined,
      transform: `rotate(${rot}deg)`,
    };
    return (
      <svg key={corner} width={cornerSize} height={cornerSize} viewBox="0 0 80 80" style={pos}>
        {isOrnate ? (
          <g fill="none" stroke={hexToRgba(accent, 0.72)} strokeWidth="1.6" strokeLinecap="round">
            <path d="M 4 72 L 4 14 Q 4 4 14 4 L 72 4" />
            <path d="M 12 52 L 12 20 Q 12 12 20 12 L 52 12" strokeWidth="1.1" opacity="0.78" />
            <path d="M 4 30 Q 22 30 22 12 Q 22 4 30 4" strokeWidth="1.1" />
            <circle cx="14" cy="14" r="3" fill={hexToRgba(accent, 0.72)} />
            <path d="M 28 28 L 33 23 L 38 28 L 33 33 Z" strokeWidth="1.0" opacity="0.72" />
          </g>
        ) : (
          <g fill="none" stroke={hexToRgba(accent, 0.62)} strokeWidth="1.4">
            <path d="M 2 28 L 2 2 L 28 2" />
            <circle cx="8" cy="8" r="1.8" fill={hexToRgba(accent, 0.62)} />
          </g>
        )}
      </svg>
    );
  };

  return (
    <AbsoluteFill style={{ pointerEvents: "none", opacity }}>
      {/* Outer hairline border */}
      <div
        style={{
          position: "absolute",
          left: insetX,
          right: insetX,
          top: insetY,
          bottom: insetY,
          border: `1px solid ${lineCol}`,
        }}
      />
      {/* Inner museum mat hairline */}
      {isDouble ? (
        <div
          style={{
            position: "absolute",
            left: insetX + 10,
            right: insetX + 10,
            top: insetY + 10,
            bottom: insetY + 10,
            border: `1px solid ${hairlineCol}`,
          }}
        />
      ) : null}
      {(["tl", "tr", "bl", "br"] as const).map(renderCorner)}
    </AbsoluteFill>
  );
};

const MultiPlaneCollageScene: React.FC<{
  scene: SceneAsset;
  localNorm: number;
  beatPulse: number;
  cutImpulse: number;
  accent: string;
  textColor: string;
  bodyFontFamily: string;
  stageW: number;
  stageH: number;
  hasInsert: boolean;
  parallaxSpeed: number;
  energyGain?: number;
}> = ({
  scene,
  localNorm,
  beatPulse,
  cutImpulse,
  accent,
  textColor,
  bodyFontFamily,
  stageW,
  stageH,
  hasInsert,
  parallaxSpeed,
  energyGain = 1,
}) => {
  const dirSign = (scene.index || 1) % 2 === 0 ? -1 : 1;
  const eg = Math.max(0.18, Math.min(2.1, energyGain));
  const pAmp = Math.max(0.32, Math.min(2.9, (1.15 + parallaxSpeed * 2.2) * eg));
  const cutTx = interpolate(localNorm, [0, 1], [-72 * dirSign * pAmp, 72 * dirSign * pAmp]);
  const cutTy = interpolate(localNorm, [0, 1], [38 * pAmp, -42 * pAmp]);
  const cutScale =
    interpolate(localNorm, [0, 1], [1.0 - 0.08 * eg, 1.0 + (0.20 + parallaxSpeed * 0.14) * eg]) +
    Math.sin(localNorm * Math.PI) * 0.06 * eg +
    beatPulse * 0.032 * eg;
  const cutRot = interpolate(localNorm, [0, 1], [-5.5 * dirSign * eg, 5.5 * dirSign * eg]);
  const isLandscape = stageW > stageH;
  const cutoutW = Math.round(stageW * (isLandscape ? 0.28 : 0.52));

  return (
    <>
      {hasInsert ? (
        <CollageInsertPlane
          scene={scene}
          localNorm={localNorm}
          beatPulse={beatPulse + cutImpulse * 0.55 * eg}
          accent={accent}
          textColor={textColor}
          bodyFontFamily={bodyFontFamily}
          stageW={stageW}
          stageH={stageH}
          energyGain={eg}
        />
      ) : null}
      {scene.cutoutSrc ? (
        <AbsoluteFill style={{ justifyContent: "flex-end", alignItems: dirSign > 0 ? "flex-end" : "flex-start", pointerEvents: "none" }}>
          <Img
            src={staticFile(scene.cutoutSrc)}
            style={{
              width: cutoutW,
              height: "auto",
              maxHeight: Math.round(stageH * 0.60),
              objectFit: "contain",
              marginBottom: isLandscape ? 28 : 112,
              marginLeft: dirSign < 0 ? (isLandscape ? 54 : 26) : 0,
              marginRight: dirSign > 0 ? (isLandscape ? 54 : 26) : 0,
              opacity: 0.90,
              filter: "drop-shadow(0 22px 40px rgba(0,0,0,0.68))",
              transform: `translate3d(${cutTx.toFixed(1)}px, ${cutTy.toFixed(1)}px, 0) scale(${cutScale.toFixed(4)}) rotate(${cutRot.toFixed(2)}deg)`,
            }}
          />
        </AbsoluteFill>
      ) : null}
    </>
  );
};

const EditorialTitleSlam: React.FC<{
  accent: string;
  textColor: string;
  entryProgress: number;
  stageW: number;
  stageH: number;
  energyGain?: number;
}> = ({ accent, textColor, entryProgress, stageW, stageH, energyGain = 1 }) => {
  const eg = Math.max(0.25, Math.min(1.6, energyGain));
  const slamOpacity = interpolate(entryProgress, [0, 0.25, 1], [Math.min(0.98, 0.62 * eg + 0.25), 0.55 * Math.min(1.3, eg), 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const ruleW = interpolate(entryProgress, [0, 0.62], [Math.round(stageW * 0.12), Math.round(stageW * 0.86)], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.cubic),
  });
  const burstScale = interpolate(entryProgress, [0, 1], [0.85, 1.38], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  if (slamOpacity <= 0.01) return null;
  return (
    <AbsoluteFill style={{ pointerEvents: "none", justifyContent: "center", alignItems: "center", opacity: slamOpacity }}>
      <div
        style={{
          position: "absolute",
          top: Math.round(stageH * 0.15),
          width: ruleW,
          height: 3,
          background: `linear-gradient(90deg, transparent, ${hexToRgba(accent, 0.95)}, transparent)`,
        }}
      />
      <div
        style={{
          position: "absolute",
          bottom: Math.round(stageH * 0.15),
          width: ruleW,
          height: 3,
          background: `linear-gradient(90deg, transparent, ${hexToRgba(textColor, 0.72)}, transparent)`,
        }}
      />
      <AbsoluteFill
        style={{
          background: `radial-gradient(circle at center, ${hexToRgba(textColor, 0.42)} 0%, ${hexToRgba(accent, 0.22)} 34%, transparent 66%)`,
          transform: `scale(${burstScale.toFixed(3)})`,
          mixBlendMode: "screen",
        }}
      />
    </AbsoluteFill>
  );
};

const AtmosphericDepthScene: React.FC<{
  accent: string;
  localNorm: number;
  scaleBreath: number;
  energyGain?: number;
}> = ({ accent, localNorm, scaleBreath, energyGain = 1 }) => {
  const eg = Math.max(0.18, Math.min(2.0, energyGain));
  const driftX = 50 + interpolate(localNorm, [0, 1], [-38 * Math.min(1.2, eg), 38 * Math.min(1.2, eg)]);
  const driftY = 50 + interpolate(localNorm, [0, 1], [-16 * Math.min(1.2, eg), 16 * Math.min(1.2, eg)]);
  const breath = Math.abs(Math.sin(localNorm * Math.PI * 2)) * 0.14 * eg;
  const hazeAlpha = Math.max(0.06, Math.min(0.42, (0.14 + Math.abs(scaleBreath) * 0.28) * eg + breath));
  const shaftScale = 0.92 + Math.sin(localNorm * Math.PI) * 0.26 * eg;
  return (
    <AbsoluteFill
      style={{
        pointerEvents: "none",
        transform: `scale(${shaftScale.toFixed(3)})`,
        background: `radial-gradient(ellipse 68% 42% at ${driftX.toFixed(1)}% ${driftY.toFixed(1)}%, ${hexToRgba(accent, hazeAlpha)} 0%, rgba(0,0,0,0) 68%)`,
        mixBlendMode: "screen",
      }}
    />
  );
};

const SceneLayer: React.FC<{
  scene: SceneAsset;
  frame: number;
  fps: number;
  crossDissolveSec: number;
  paletteBg: string;
  accent: string;
  textColor: string;
  bodyFontFamily: string;
  stageW: number;
  stageH: number;
  enableCollageFrames: boolean;
  isFirst: boolean;
  isLast: boolean;
  beatPulse: number;
  kenBurnsZoom: number;
  motionBoost?: number;
  cutImpulse?: number;
  lumaFactor?: number;
  parallaxSpeed?: number;
  scaleBreath?: number;
  hardCutMode?: boolean;
  motionCurve?: number[];
  hookDurationSec?: number;
}> = ({
  scene,
  frame,
  fps,
  crossDissolveSec,
  paletteBg,
  accent,
  textColor,
  bodyFontFamily,
  stageW,
  stageH,
  enableCollageFrames,
  isFirst,
  isLast,
  beatPulse,
  kenBurnsZoom,
  motionBoost = 0,
  cutImpulse = 0,
  lumaFactor = 1,
  parallaxSpeed = 0.05,
  scaleBreath = 0,
  hardCutMode = false,
  motionCurve,
  hookDurationSec = 45,
}) => {
  const t = frame / fps;
  const transitionIn = scene.transitionIn || "hard_cut";
  const sceneBlock = scene.sceneBlock || (enableCollageFrames && scene.foregroundSrc ? "MultiPlaneCollageScene" : "AtmosphericDepthScene");
  const useHardCut = hardCutMode || crossDissolveSec <= 0.16;
  const fade = Math.max(0.14, crossDissolveSec);
  const startDraw = useHardCut ? (isFirst ? 0 : scene.start_sec) : isFirst ? 0 : scene.start_sec - fade * 0.3;
  const endDraw = useHardCut ? (isLast ? scene.end_sec + 0.15 : scene.end_sec) : isLast ? scene.end_sec + 0.15 : scene.end_sec + fade * 0.3;

  if (useHardCut) {
    if (!isFirst && t < startDraw) {
      return null;
    }
    if (!isLast && t >= endDraw) {
      return null;
    }
  } else if (t < startDraw - 0.05 || t > endDraw + 0.05) {
    return null;
  }

  // Align local camera progress and instantaneous gain directly to Drive motion_energy_curve peaks/valleys
  const hasCurve = Boolean(motionCurve && motionCurve.length >= 2);
  const localNorm = hasCurve
    ? computeEnergyWarpedProgress(motionCurve, startDraw, endDraw, t, hookDurationSec, 24)
    : Math.min(1, Math.max(0, (t - startDraw) / Math.max(0.2, endDraw - startDraw)));
  const normEnergy = hasCurve
    ? sampleNormalizedCurve(motionCurve, t, hookDurationSec, scene.sceneEnergy ?? 0.5)
    : Math.max(0, Math.min(1, scene.sceneEnergy ?? 0.55));
  const energyGain = 0.20 + 1.75 * Math.pow(normEnergy, 1.35);
  const entryAgeSec = Math.max(0, t - startDraw);
  const entryProgress = Math.min(1, entryAgeSec / (useHardCut ? 0.30 : 0.52));
  const entrySpring = spring({
    frame: Math.max(0, Math.round(entryAgeSec * fps)),
    fps,
    config: { damping: 13, stiffness: 220, mass: 0.68 },
  });

  const fadeIn = useHardCut
    ? 1
    : isFirst
      ? interpolate(t, [0, 0.22], [0.92, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })
      : interpolate(t, [startDraw, startDraw + fade], [0, 1], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
          easing: Easing.bezier(0.37, 0, 0.63, 1),
        });
  const fadeOut = useHardCut
    ? 1
    : isLast
      ? 1
      : interpolate(t, [endDraw - fade, endDraw], [1, 0], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
          easing: Easing.bezier(0.37, 0, 0.63, 1),
        });
  const opacity = Math.min(fadeIn, fadeOut);

  const zSpan = (Math.max(1.16, Math.min(1.38, (kenBurnsZoom || 1.16) + Math.min(0.14, motionBoost * 0.18))) - 1.04) * Math.max(0.28, Math.min(1.7, energyGain));
  const zMax = Math.max(1.06, Math.min(1.44, 1.04 + zSpan));
  const amp = (0.28 + 1.85 * Math.pow(normEnergy, 1.35)) * (1 + Math.min(0.55, motionBoost * 0.6 + parallaxSpeed * 0.7));
  const motion = scene.camera_motion || "zoom_in";
  let scale = interpolate(localNorm, [0, 1], [1.04, zMax]);
  let tx = 0;
  let ty = 0;
  let rotX = 0;
  let rotY = 0;
  let skewX = 0;
  let blurPx = 0;

  if (motion === "zoom_out") {
    scale = interpolate(localNorm, [0, 1], [zMax, 1.04]);
  } else if (motion === "pan_left") {
    scale = Math.max(1.14, zMax);
    tx = interpolate(localNorm, [0, 1], [5.8 * amp, -5.8 * amp]);
  } else if (motion === "pan_right") {
    scale = Math.max(1.14, zMax);
    tx = interpolate(localNorm, [0, 1], [-5.8 * amp, 5.8 * amp]);
  } else if (motion === "tilt_up") {
    scale = Math.max(1.14, zMax);
    ty = interpolate(localNorm, [0, 1], [4.8 * amp, -4.8 * amp]);
  } else if (motion === "drift_diagonal") {
    scale = interpolate(localNorm, [0, 1], [1.06, zMax]);
    tx = interpolate(localNorm, [0, 1], [-4.6 * amp, 4.6 * amp]);
    ty = interpolate(localNorm, [0, 1], [3.8 * amp, -3.8 * amp]);
  }

  // Transition punch scales with Drive energy so peaks surge and valleys stay serene
  const txPunch = 0.25 + 0.95 * normEnergy;
  let flashOverlayOpacity = 0;
  if (transitionIn === "whip_pan" && entryProgress < 1) {
    const inv = (1 - entrySpring) * txPunch;
    const dir = (scene.index || 1) % 2 === 0 ? 1 : -1;
    tx += inv * 24.0 * dir;
    skewX = inv * 8.5 * dir;
    blurPx = Math.max(0, (1 - entryProgress) * 8.0 * txPunch);
  } else if (transitionIn === "zoom_punch" && entryProgress < 1) {
    scale += (1 - entrySpring) * 0.26 * txPunch;
  } else if (transitionIn === "flash" && entryProgress < 1) {
    flashOverlayOpacity = interpolate(entryProgress, [0, 0.22, 1], [0.78 * txPunch, 0.28 * txPunch, 0], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    });
  } else if (useHardCut && !isFirst && entryProgress < 0.45) {
    scale += (1 - entryProgress / 0.45) * 0.09 * txPunch;
    flashOverlayOpacity = Math.max(flashOverlayOpacity, (1 - entryProgress / 0.45) * 0.24 * txPunch);
  }

  // Scene block breathing / slam modulation scaled by Drive energy
  if (sceneBlock === "EditorialTitleSlam") {
    scale += interpolate(entrySpring, [0, 1], [0.22 * txPunch, 0]);
  } else if (sceneBlock === "AtmosphericDepthScene") {
    scale += Math.sin(localNorm * Math.PI * 2) * 0.048 * energyGain + Math.max(-0.02, Math.min(0.06, scaleBreath * 0.12 * energyGain));
  } else {
    scale += Math.sin(localNorm * Math.PI * 2 + (scene.index || 0)) * 0.036 * energyGain;
  }

  rotX = interpolate(localNorm, [0, 1], [-1.6 * amp, 1.6 * amp]);
  rotY = interpolate(localNorm, [0, 1], [(motion === "pan_left" ? 2.8 : -2.2) * amp, (motion === "pan_left" ? -2.8 : 2.2) * amp]);
  scale += (beatPulse * 0.030 + cutImpulse * 0.048) * txPunch;

  // Exposure polarity stays subtle on valleys and widens on high-energy peaks so cut energy mirrors Drive
  const cutEven = (scene.index || 1) % 2 === 0;
  const polaritySwing = 0.04 + 0.10 * normEnergy;
  const hasInsert = Boolean(enableCollageFrames && scene.foregroundSrc);
  const brightBase = (hasInsert ? 0.80 : 0.96) * (cutEven ? 1 + polaritySwing : 1 - polaritySwing);
  const effBright = Math.max(0.56, Math.min(1.26, brightBase * lumaFactor + cutImpulse * 0.18 * txPunch));
  const satVal = cutEven ? 1.04 + 0.12 * normEnergy : 0.92 - 0.14 * normEnergy;
  const filterStr = [
    `contrast(${cutEven ? "1.14" : "1.08"}) brightness(${effBright.toFixed(2)}) saturate(${satVal.toFixed(2)})`,
    blurPx > 0.2 ? `blur(${blurPx.toFixed(1)}px)` : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <AbsoluteFill style={{ opacity, backgroundColor: paletteBg, overflow: "hidden" }}>
      {/* Plane 1: Background fine-art / archival / clip plane */}
      <AbsoluteFill
        style={{
          transform: `perspective(1400px) scale(${scale.toFixed(4)}) translate3d(${tx.toFixed(2)}%, ${ty.toFixed(2)}%, 0) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) skewX(${skewX.toFixed(2)}deg)`,
          transformOrigin: "center center",
          filter: filterStr,
        }}
      >
        {scene.kind === "video" && scene.src ? (
          <OffthreadVideo
            src={staticFile(scene.src)}
            muted
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        ) : scene.src ? (
          <Img
            src={staticFile(scene.src)}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        ) : null}
      </AbsoluteFill>

      {/* Plane 2: Switchable blueprint-driven scene block */}
      {sceneBlock === "MultiPlaneCollageScene" ? (
        <MultiPlaneCollageScene
          scene={scene}
          localNorm={localNorm}
          beatPulse={beatPulse}
          cutImpulse={cutImpulse}
          accent={accent}
          textColor={textColor}
          bodyFontFamily={bodyFontFamily}
          stageW={stageW}
          stageH={stageH}
          hasInsert={hasInsert}
          parallaxSpeed={parallaxSpeed}
          energyGain={energyGain}
        />
      ) : sceneBlock === "EditorialTitleSlam" ? (
        <EditorialTitleSlam
          accent={accent}
          textColor={textColor}
          entryProgress={entryProgress}
          stageW={stageW}
          stageH={stageH}
          energyGain={energyGain}
        />
      ) : (
        <AtmosphericDepthScene
          accent={accent}
          localNorm={localNorm}
          scaleBreath={scaleBreath}
          energyGain={energyGain}
        />
      )}

      {flashOverlayOpacity > 0.01 ? (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: cutEven ? accent : "#F8F3EA",
            opacity: flashOverlayOpacity,
            mixBlendMode: "screen",
          }}
        />
      ) : null}
    </AbsoluteFill>
  );
};

const PhraseTypography: React.FC<{
  phrases: LyricPhrase[];
  frame: number;
  fps: number;
  displayFontFamily: string;
  scriptFontFamily: string;
  hasNativeOverride: boolean;
  textColor: string;
  accentColor: string;
  fontSize: number;
  beatPulse: number;
  delayFirstStartSec: number;
  wordGapEm: number;
  activeWordScale: number;
  safeZoneLeftPct?: number;
  safeZoneRightPct?: number;
  verticalCenterPct?: number;
}> = ({
  phrases,
  frame,
  fps,
  displayFontFamily,
  scriptFontFamily,
  hasNativeOverride,
  textColor,
  accentColor,
  fontSize,
  beatPulse,
  delayFirstStartSec,
  wordGapEm,
  activeWordScale,
  safeZoneLeftPct = 10,
  safeZoneRightPct = 10,
  verticalCenterPct = 50,
}) => {
  const t = frame / fps;

  const activeIndex = phrases.findIndex((p, idx) => {
    const start = idx === 0 ? Math.max(p.start_sec, delayFirstStartSec) : p.start_sec;
    const nextStart = idx < phrases.length - 1 ? phrases[idx + 1].start_sec : p.end_sec + 0.6;
    const end = Math.min(nextStart, p.end_sec + 0.35);
    return t >= start - 0.14 && t <= end + 0.25;
  });

  if (activeIndex < 0) return null;
  const phrase = phrases[activeIndex];
  const pStart = activeIndex === 0 ? Math.max(phrase.start_sec, delayFirstStartSec) : phrase.start_sec;
  const nextStart = activeIndex < phrases.length - 1 ? phrases[activeIndex + 1].start_sec : phrase.end_sec + 0.6;
  const pEnd = Math.min(nextStart, phrase.end_sec + 0.35);

  const localFrame = Math.max(0, Math.round((t - (pStart - 0.1)) * fps));
  const enterSpring = spring({
    frame: localFrame,
    fps,
    config: { damping: 18, stiffness: 105, mass: 0.9 },
  });
  const enterOpacity = interpolate(t, [pStart - 0.12, pStart + 0.18], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.cubic),
  });
  const exitOpacity = interpolate(t, [pEnd - 0.22, pEnd + 0.18], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.in(Easing.cubic),
  });
  const containerOpacity = Math.min(enterOpacity, exitOpacity);
  const driftY = interpolate(enterSpring, [0, 1], [30, 0]) - interpolate(exitOpacity, [0, 1], [16, 0]);
  const containerScale = 1 + beatPulse * 0.015;

  const words = phrase.words && phrase.words.length > 0
    ? phrase.words
    : phrase.text.split(/\s+/).filter(Boolean).map((w, i, arr) => {
        const dur = (phrase.end_sec - phrase.start_sec) / Math.max(1, arr.length);
        return { word: w, start: phrase.start_sec + i * dur, end: phrase.start_sec + (i + 1) * dur };
      });

  const nonLatin = hasNativeOverride || hasNonLatinScript(phrase.text);
  const scriptIndices = pickScriptAccentIndices(words, phrase.index || activeIndex);

  // Subtle editorial offset inside blueprint-measured safe frame instead of flat centered subtitles
  const alignCycle = activeIndex % 3;
  const alignJustify = alignCycle === 0 ? "center" : alignCycle === 1 ? "flex-start" : "flex-end";
  const textAlign = alignCycle === 0 ? "center" : alignCycle === 1 ? "left" : "right";
  const bandShiftPct = Math.max(-18, Math.min(18, (verticalCenterPct - 50) * 0.75));
  const cycleShiftPct = alignCycle === 1 ? 5 : alignCycle === 2 ? -3 : 1;
  const padLeftPct = Math.max(7, Math.min(18, safeZoneLeftPct));
  const padRightPct = Math.max(7, Math.min(18, safeZoneRightPct));
  const padTop = `${Math.max(0, bandShiftPct + cycleShiftPct).toFixed(1)}%`;

  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
        paddingLeft: `${padLeftPct}%`,
        paddingRight: `${padRightPct}%`,
        paddingTop: padTop,
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          opacity: containerOpacity,
          transform: `translate3d(0, ${driftY.toFixed(1)}px, 0) scale(${containerScale.toFixed(4)})`,
          display: "flex",
          flexWrap: "wrap",
          justifyContent: alignJustify,
          alignItems: "baseline",
          columnGap: Math.round(fontSize * Math.max(0.28, wordGapEm || 0.36)),
          rowGap: Math.round(fontSize * 0.14),
          maxWidth: "88%",
          textAlign,
        }}
      >
        {words.map((w, wi) => {
          const wStart = w.start;
          const wEnd = Math.max(wStart + 0.08, w.end);
          const isActive = t >= wStart - 0.04 && t <= wEnd + 0.1;
          const isPast = t > wEnd + 0.1;
          const wordFrame = Math.max(0, Math.round((t - (wStart - 0.06)) * fps));
          const pop = t >= wStart - 0.06
            ? spring({ frame: wordFrame, fps, config: { damping: 12, stiffness: 230, mass: 0.58 } })
            : 0;
          const isScriptAccent = scriptIndices.has(wi);
          const useCalligraphicScript = isScriptAccent && !nonLatin;

          const wOpacity = isActive ? 1 : isPast ? 0.94 : 0.40;
          const liftScale = Math.max(0.05, Math.min(0.28, (activeWordScale || 1.18) - 1));
          const wScale = isActive ? 1 + liftScale * Math.min(1.12, pop) + beatPulse * 0.032 : 1;
          const wY = isActive ? -7 * Math.min(1.08, pop) : isPast ? 0 : 8;
          const wTilt = useCalligraphicScript ? -1.8 : 0;

          const wordFontSize = useCalligraphicScript
            ? Math.round(fontSize * 1.55)
            : isScriptAccent
              ? Math.round(fontSize * 1.22)
              : fontSize;

          const color = isActive || isScriptAccent ? accentColor : textColor;
          const shadow = isActive || isScriptAccent
            ? `0 0 85px ${hexToRgba(accentColor, 1.0)}, 0 0 42px ${hexToRgba(accentColor, 0.95)}, 0 0 18px ${hexToRgba(accentColor, 0.88)}, 0 8px 38px rgba(0,0,0,0.99)`
            : `0 0 24px ${hexToRgba(accentColor, 0.65)}, 0 4px 16px rgba(0,0,0,0.90)`;

          const displayWord = useCalligraphicScript
            ? w.word.toLowerCase()
            : !nonLatin && !isScriptAccent
              ? w.word.toUpperCase()
              : w.word;

          const underlineWidth = isActive ? Math.min(1, pop * 1.2) : isPast && isScriptAccent ? 1 : 0;

          return (
            <span
              key={`${phrase.index}-${wi}-${w.word}`}
              style={{
                position: "relative",
                display: "inline-block",
                fontFamily: useCalligraphicScript ? scriptFontFamily : displayFontFamily,
                fontSize: wordFontSize,
                fontWeight: useCalligraphicScript ? 400 : isScriptAccent ? 600 : 700,
                fontStyle: isScriptAccent && nonLatin ? "italic" : "normal",
                lineHeight: useCalligraphicScript ? 1.02 : 1.16,
                letterSpacing: useCalligraphicScript ? "0.01em" : nonLatin ? "0em" : "0.055em",
                color,
                opacity: wOpacity,
                transform: `translate3d(0, ${wY.toFixed(1)}px, 0) scale(${wScale.toFixed(4)}) rotate(${wTilt}deg)`,
                textShadow: shadow,
                paddingBottom: 2,
                transition: "none",
              }}
            >
              {displayWord}
              {underlineWidth > 0.02 && (isActive || isScriptAccent) ? (
                <span
                  style={{
                    position: "absolute",
                    left: 0,
                    right: 0,
                    bottom: 0,
                    height: useCalligraphicScript ? 1.5 : 2,
                    borderRadius: 999,
                    background: `linear-gradient(90deg, ${hexToRgba(accentColor, 0)}, ${hexToRgba(accentColor, 0.9)}, ${hexToRgba(accentColor, 0)})`,
                    transform: `scaleX(${underlineWidth.toFixed(3)})`,
                    transformOrigin: "center",
                    opacity: isActive ? 0.92 : 0.42,
                  }}
                />
              ) : null}
            </span>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

const RotatePhoneBadge: React.FC<{ bodyFontFamily: string; frame: number; fps: number }> = ({
  bodyFontFamily,
  frame,
  fps,
}) => {
  const t = frame / fps;
  if (t >= 1.05) return null;
  const op = Math.min(
    interpolate(t, [0, 0.16], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
    interpolate(t, [0.76, 1.02], [1, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
  );
  const angle = interpolate(t, [0.14, 0.72], [0, 90], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.37, 0, 0.63, 1),
  });

  return (
    <AbsoluteFill style={{ justifyContent: "center", alignItems: "center", opacity: op, pointerEvents: "none" }}>
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 18,
        }}
      >
        <div
          style={{
            width: 196,
            height: 196,
            borderRadius: "50%",
            background: "rgba(0,0,0,0.62)",
            border: "2.5px solid rgba(255,255,255,0.78)",
            display: "flex",
            justifyContent: "center",
            alignItems: "center",
            backdropFilter: "blur(6px)",
          }}
        >
          <svg width="120" height="120" viewBox="0 0 120 120">
            <path
              d="M 28 32 A 42 42 0 0 1 92 38"
              fill="none"
              stroke="rgba(255,255,255,0.92)"
              strokeWidth="4"
              strokeLinecap="round"
            />
            <polygon points="86,28 100,42 81,44" fill="rgba(255,255,255,0.95)" />
            <g transform={`rotate(${angle.toFixed(1)} 60 66)`}>
              <rect
                x="41"
                y="34"
                width="38"
                height="64"
                rx="8"
                fill="none"
                stroke="#FFFFFF"
                strokeWidth="4"
              />
              <line x1="53" y1="88" x2="67" y2="88" stroke="#FFFFFF" strokeWidth="4" strokeLinecap="round" />
            </g>
          </svg>
        </div>
        <div
          style={{
            fontFamily: bodyFontFamily,
            fontSize: 28,
            letterSpacing: "0.08em",
            textTransform: "lowercase",
            color: "#FFFFFF",
            background: "rgba(0,0,0,0.68)",
            padding: "10px 24px",
            borderRadius: 999,
          }}
        >
          tilt phone
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const LyricReel: React.FC<LyricReelProps> = (props) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;

  const [fontHandle] = useState(() => delayRender("Loading Google Fonts"));
  useEffect(() => {
    let done = false;
    const finish = () => {
      if (!done) {
        done = true;
        continueRender(fontHandle);
      }
    };
    const timer = setTimeout(finish, 4000);

    if (typeof document !== "undefined") {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = buildGoogleFontsUrl(
        props.fontPairing?.display_font || "Cormorant Garamond",
        props.fontPairing?.body_font || "Plus Jakarta Sans",
        props.fontPairing?.native_script_font,
        props.fontPairing?.script_font || "Pinyon Script",
        props.fontPairing?.display_condensed_font || "Bodoni Moda",
      );
      link.onload = () => {
        if ("fonts" in document) {
          document.fonts.ready.then(finish).catch(finish);
        } else {
          finish();
        }
      };
      link.onerror = finish;
      document.head.appendChild(link);
    } else {
      finish();
    }

    return () => {
      clearTimeout(timer);
      finish();
    };
  }, [
    fontHandle,
    props.fontPairing?.display_font,
    props.fontPairing?.display_condensed_font,
    props.fontPairing?.script_font,
    props.fontPairing?.body_font,
    props.fontPairing?.native_script_font,
  ]);

  const rawPalette = props.palette || {
    bg: "#0D0B0E",
    primary: "#B8944A",
    secondary: "#5B212A",
    text: "#F8F3EA",
    accent: "#E3C070",
  };
  const bpPal = props.driveBlueprint?.dominant_palette?.mapped_palette;
  const palette = {
    bg: rawPalette.bg || bpPal?.bg || "#0D0B0E",
    primary: rawPalette.primary || bpPal?.primary || "#B8944A",
    secondary: rawPalette.secondary || bpPal?.secondary || "#5B212A",
    text: rawPalette.text || bpPal?.text || "#F8F3EA",
    accent: rawPalette.accent || bpPal?.accent || "#E3C070",
  };

  const hasNativeOverride = Boolean(props.fontPairing?.native_script_font);
  const displayName =
    props.fontPairing?.native_script_font ||
    props.fontPairing?.display_condensed_font ||
    props.fontPairing?.display_font ||
    "Cormorant Garamond";
  const scriptName = props.fontPairing?.script_font || "Pinyon Script";
  const bodyName = props.fontPairing?.body_font || "Plus Jakarta Sans";
  const displayFontFamily = `"${displayName}", "${props.fontPairing?.display_font || "Cormorant Garamond"}", Georgia, serif`;
  const scriptFontFamily = `"${scriptName}", "Great Vibes", "${props.fontPairing?.display_font || "Cormorant Garamond"}", cursive, serif`;
  const bodyFontFamily = `"${bodyName}", system-ui, -apple-system, sans-serif`;

  const beatPulse = nearestBeatPulse(t, props.beats || []);
  const hookDur = Number(props.hookDurationSec) || 12;
  const outroDur = Number(props.outroDurationSec) || 1.5;

  // Blueprint-driven pacing, motion energy, cut impulses, luminance breathing, and safe zones
  const pacingBp = props.viralBlueprint || props.driveBlueprint;
  const styleBp = props.driveBlueprint || props.viralBlueprint;
  const bpCutsPerMin = Math.max(17.6, Number(pacingBp?.cuts_per_min || 17.6));
  const baseCrossDissolve = Math.max(0.01, Number(props.crossDissolveSec) || 0.08);
  const crossDissolveSec = 0.14;
  const hardCutMode = false;

  const activeMotionCurve =
    (props.driveBlueprint?.motion_energy_curve && props.driveBlueprint.motion_energy_curve.length > 0
      ? props.driveBlueprint.motion_energy_curve
      : props.viralBlueprint?.motion_energy_curve) || [];
  const motionEnergy = sampleCurve(activeMotionCurve, t, hookDur, 0.04);
  const driveNormEnergy = sampleNormalizedCurve(activeMotionCurve, t, hookDur, 0.5);
  const motionBoost = Math.max(0, Math.min(1.0, motionEnergy * 5.2));

  const pacingRefDur = Number(pacingBp?.analyzed_duration_sec || pacingBp?.duration_sec || 0);
  const scaledBpCuts = (pacingBp?.cut_timestamps || []).map((rawCt) =>
    pacingRefDur > 1 && hookDur > pacingRefDur * 1.15 ? (rawCt / pacingRefDur) * hookDur : rawCt,
  );
  const bpCutTimes = [
    ...scaledBpCuts,
    ...(props.scenes || []).slice(1).map((s) => s.start_sec),
  ];
  const cutImpulse = nearestCutImpulse(t, bpCutTimes);

  const lumaCurve = styleBp?.dominant_palette?.luminance_curve || [];
  const avgLuma = Number(styleBp?.dominant_palette?.avg_luminance || 0);
  const currLuma = sampleCurve(lumaCurve, t, hookDur, avgLuma || 0.32);
  const lumaFactor = avgLuma > 0.04 ? Math.max(0.76, Math.min(1.24, currLuma / avgLuma)) : 1.0;

  const depthProfile = styleBp?.depth_motion_profile || props.viralBlueprint?.depth_motion_profile || {};
  const parallaxSpeed = Math.max(1.35, Math.min(2.45, Number(depthProfile.parallax_speed ?? 1.85)));
  const breathCurve = depthProfile.scale_breathing_curve || [];
  const scaleBreath = sampleCurve(breathCurve, t, hookDur, 0);

  const safeZone = styleBp?.layout_safe_zones || props.viralBlueprint?.layout_safe_zones || {};

  const grainOpacity = Math.min(0.12, Math.max(0.02, (props.grainStrength ?? 0.06) * 0.9));
  const vignetteStrength = Math.min(0.75, Math.max(0.22, props.vignetteStrength ?? 0.42));
  const glowIntensity = Math.min(0.4, Math.max(0.02, props.glowIntensity ?? 0.16));
  const lightLeakOpacity = Math.min(0.35, Math.max(0, props.lightLeakOpacity ?? 0.14));
  const scrimOpacity = Math.min(0.75, Math.max(0.1, props.scrimOpacity ?? 0.36));
  const fontSizeScale = Math.min(1.4, Math.max(0.72, props.fontSizeScale ?? 1.0));
  const wordGapEm = Math.min(0.7, Math.max(0.24, props.wordGapEm ?? 0.36));
  const activeWordScale = Math.min(1.30, Math.max(1.01, props.activeWordScale ?? 1.18));
  const kenBurnsZoom = Math.min(1.26, Math.max(1.06, props.kenBurnsZoom ?? 1.13));
  const particleCount = Math.min(40, Math.max(0, Math.round(props.particleCount ?? 18)));
  const enableCollageFrames = props.enableCollageFrames ?? true;
  const paperTextureOpacity = Math.min(0.45, Math.max(0, props.paperTextureOpacity ?? 0.2));
  const frameStyle = props.frameStyle || (enableCollageFrames ? "ornate_gold" : "none");

  // Smooth cross-dissolve into minimalist outro card (no harsh white flash)
  const outroStart = Math.max(0.5, hookDur - 0.5);
  const outroOpacity = interpolate(t, [outroStart, outroStart + 0.65], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.bezier(0.37, 0, 0.63, 1),
  });
  const outroLineW = interpolate(t, [outroStart + 0.25, outroStart + 0.9], [0, 132], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.out(Easing.cubic),
  });
  // Fade out persistent watermark/credit cleanly before the final white fade-out card so it never bleeds through.
  const watermarkOpacity = interpolate(
    t,
    [Math.max(0, outroStart - 1.2), Math.max(0, outroStart - 0.2)],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );
  const hidePersistentChrome = outroOpacity > 0.0001 || t >= outroStart - 0.15;

  // Micro-hook fade
  const mhDur = Number(props.microHookDurationSec) || 1.9;
  const microHookOpacity = props.microHookText
    ? Math.min(
        interpolate(t, [0.05, 0.3], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
        interpolate(t, [mhDur - 0.35, mhDur], [1, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
      )
    : 0;

  // Soft drifting light leak that swells with scene transitions & Drive energy curve
  let transitionPulse = cutImpulse;
  for (let i = 1; i < (props.scenes || []).length; i += 1) {
    const dist = Math.abs(t - props.scenes[i].start_sec);
    if (dist < crossDissolveSec * 0.9) {
      const n = 1 - dist / (crossDissolveSec * 0.9);
      if (n * n > transitionPulse) transitionPulse = n * n;
    }
  }
  const leakX = 50 + Math.sin(t * 0.38) * 34;
  const leakY = 36 + Math.cos(t * 0.27) * 24;
  const effectiveLeak = Math.min(0.45, lightLeakOpacity * (0.28 + 1.05 * driveNormEnergy + 0.85 * transitionPulse * driveNormEnergy));

  const isLetterbox = props.aspectRatioMode === "letterbox_16_9";
  const isRotated = props.aspectRatioMode === "rotated_16_9";
  const stageW = isRotated ? ROT_W : OUT_W;
  const stageH = isRotated ? ROT_H : isLetterbox ? LETTERBOX_H : OUT_H;
  const baseFontSize = isRotated ? 72 : isLetterbox ? 50 : 64;
  const lyricFontSize = Math.round(baseFontSize * fontSizeScale);
  const grainSeed = (Math.floor(frame / 2) % 97) + 1;
  const scrimScale = scrimOpacity / 0.36;

  // Pick active scene frameStyle if specified, else reel-level frameStyle
  const activeScene = (props.scenes || []).find((s) => t >= s.start_sec - 0.1 && t <= s.end_sec + 0.1);
  const effectiveFrameStyle = enableCollageFrames ? activeScene?.frameStyle || frameStyle : "none";

  const renderStageInner = () => (
    <div style={{ position: "relative", width: stageW, height: stageH, overflow: "hidden", backgroundColor: palette.bg }}>
      {/* Plane 1 + Plane 2: Background media & switchable blueprint scene blocks */}
      {(props.scenes || []).map((scene, idx) => (
        <SceneLayer
          key={`${scene.index}-${scene.src}`}
          scene={scene}
          frame={frame}
          fps={fps}
          crossDissolveSec={crossDissolveSec}
          paletteBg={palette.bg}
          accent={palette.accent}
          textColor={palette.text}
          bodyFontFamily={bodyFontFamily}
          stageW={stageW}
          stageH={stageH}
          enableCollageFrames={enableCollageFrames}
          isFirst={idx === 0}
          isLast={idx === props.scenes.length - 1}
          beatPulse={beatPulse}
          kenBurnsZoom={kenBurnsZoom}
          motionBoost={motionBoost}
          cutImpulse={cutImpulse}
          lumaFactor={lumaFactor}
          parallaxSpeed={parallaxSpeed}
          scaleBreath={scaleBreath}
          hardCutMode={hardCutMode}
          motionCurve={activeMotionCurve}
          hookDurationSec={hookDur}
        />
      ))}

      {/* Mid-depth atmospheric readability scrim & warm glow BEHIND the lyrics */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `linear-gradient(180deg, rgba(0,0,0,${Math.min(0.82, 0.42 * scrimScale).toFixed(2)}) 0%, rgba(0,0,0,${Math.min(0.6, 0.18 * scrimScale).toFixed(2)}) 28%, rgba(0,0,0,${Math.min(0.68, 0.34 * scrimScale).toFixed(2)}) 50%, rgba(0,0,0,${Math.min(0.62, 0.24 * scrimScale).toFixed(2)}) 72%, rgba(0,0,0,${Math.min(0.86, 0.50 * scrimScale).toFixed(2)}) 100%)`,
        }}
      />
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `radial-gradient(ellipse 68% 54% at 50% 48%, ${hexToRgba(palette.accent, Math.min(0.45, glowIntensity + beatPulse * 0.07 + cutImpulse * 0.10))} 0%, ${hexToRgba(palette.primary, glowIntensity * 0.36)} 46%, rgba(0,0,0,0) 78%)`,
          mixBlendMode: "screen",
        }}
      />

      {/* Mid-depth embedded kinetic mixed-font lyrics (beneath foreground texture/grain/frame!) */}
      <PhraseTypography
        phrases={props.phrases || []}
        frame={frame}
        fps={fps}
        displayFontFamily={displayFontFamily}
        scriptFontFamily={scriptFontFamily}
        hasNativeOverride={hasNativeOverride}
        textColor={palette.text}
        accentColor={palette.accent}
        fontSize={lyricFontSize}
        beatPulse={beatPulse}
        delayFirstStartSec={isRotated && props.showRotateIcon ? 0.8 : 0}
        wordGapEm={wordGapEm}
        activeWordScale={activeWordScale}
        safeZoneLeftPct={safeZone.left_pct}
        safeZoneRightPct={safeZone.right_pct}
        verticalCenterPct={safeZone.vertical_center_pct}
      />

      {/* Foreground depth plane: floating dust motes drifting across the text plane */}
      <ParticleField accent={palette.accent} frame={frame} fps={fps} count={particleCount} />

      {/* Foreground soft translucent light-leak veil + seeded warm_light_leak.png */}
      {effectiveLeak > 0.005 ? (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: `radial-gradient(circle 58% at ${leakX.toFixed(1)}% ${leakY.toFixed(1)}%, ${hexToRgba(palette.accent, effectiveLeak * 0.82)} 0%, ${hexToRgba(palette.primary, effectiveLeak * 0.42)} 34%, rgba(0,0,0,0) 72%)`,
            mixBlendMode: "screen",
          }}
        />
      ) : null}
      {props.lightLeakOverlaySrc && effectiveLeak > 0.005 ? (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            opacity: Math.min(0.42, effectiveLeak * 1.15),
            mixBlendMode: "screen",
          }}
        >
          <Img
            src={staticFile(props.lightLeakOverlaySrc)}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              transform: `scale(1.06) translate3d(${(Math.sin(t * 0.35) * 2.5).toFixed(2)}%, ${(Math.cos(t * 0.25) * 1.8).toFixed(2)}%, 0)`,
            }}
          />
        </AbsoluteFill>
      ) : null}

      {/* Foreground tactile parchment/paper texture blending over BOTH artwork and lyrics */}
      {props.paperTextureSrc && paperTextureOpacity > 0.005 ? (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            opacity: paperTextureOpacity,
            mixBlendMode: "soft-light",
          }}
        >
          <Img
            src={staticFile(props.paperTextureSrc)}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        </AbsoluteFill>
      ) : null}

      {/* Foreground subtle continuous film grain unifying text with scene (+ seeded film_grain_overlay.png) */}
      <AbsoluteFill style={{ pointerEvents: "none", opacity: grainOpacity, mixBlendMode: "overlay" }}>
        <svg width="100%" height="100%" style={{ display: "block" }}>
          <filter id={`grain-${grainSeed}`}>
            <feTurbulence
              type="fractalNoise"
              baseFrequency="0.72"
              numOctaves="2"
              seed={grainSeed}
              stitchTiles="stitch"
            />
            <feColorMatrix type="saturate" values="0" />
          </filter>
          <rect width="100%" height="100%" filter={`url(#grain-${grainSeed})`} />
        </svg>
      </AbsoluteFill>
      {props.grainOverlaySrc ? (
        <AbsoluteFill style={{ pointerEvents: "none", opacity: Math.min(0.24, grainOpacity * 1.8), mixBlendMode: "overlay" }}>
          <Img
            src={staticFile(props.grainOverlaySrc)}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              transform: `scale(1.05) translate3d(${((frame % 3) - 1) * 0.8}%, ${((frame % 5) - 2) * 0.5}%, 0)`,
            }}
          />
        </AbsoluteFill>
      ) : null}

      {/* Foreground edge vignette framing embedded typography (+ seeded torn_edge_vignette.png) */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `radial-gradient(ellipse at center, rgba(0,0,0,0) 44%, rgba(0,0,0,${vignetteStrength.toFixed(2)}) 100%)`,
        }}
      />
      {props.vignetteOverlaySrc && !hidePersistentChrome && outroOpacity <= 0.005 ? (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            opacity: Math.min(0.68, vignetteStrength * watermarkOpacity),
          }}
        >
          <Img
            src={staticFile(props.vignetteOverlaySrc)}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        </AbsoluteFill>
      ) : null}

      {/* Foreground ornate editorial frame (fades cleanly out before white outro card) */}
      {!hidePersistentChrome && outroOpacity <= 0.0001 ? (
        <EditorialFrameOverlay
          frameStyle={effectiveFrameStyle}
          accent={palette.accent}
          textColor={palette.text}
          stageW={stageW}
          stageH={stageH}
          opacity={watermarkOpacity}
        />
      ) : null}

      {/* Multi-plane lighting depth and rich character art collage vignette layer */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `radial-gradient(circle at 50% 35%, ${hexToRgba(palette.accent, 0.22)} 0%, rgba(0,0,0,0.45) 75%)`,
          mixBlendMode: "overlay",
        }}
      />
    </div>
  );

  const sfxEvents = props.sfxEvents || [];
  const mainAudioVolume = (f: number) => {
    const sec = f / Math.max(1, fps);
    let duck = 0;
    for (let i = 0; i < sfxEvents.length; i += 1) {
      const dt = sec - (Number(sfxEvents[i].time_sec) || 0);
      if (dt >= -0.04 && dt <= 0.34) {
        const window = dt < 0 ? 1 + dt / 0.04 : 1 - dt / 0.34;
        const depth = Math.max(0, window) * 0.11;
        if (depth > duck) duck = depth;
      }
    }
    return Math.max(0.82, 0.96 - duck);
  };

  return (
    <AbsoluteFill style={{ backgroundColor: palette.bg, overflow: "hidden" }}>
      {props.audioSrc ? <Audio src={staticFile(props.audioSrc)} volume={mainAudioVolume} /> : null}
      {sfxEvents.map((ev, sIdx) => {
        const startFrame = Math.max(0, Math.round((Number(ev.time_sec) || 0) * fps));
        const durFrames = Math.max(6, Math.round(fps * 1.8));
        if (!ev.src || startFrame >= Math.round(hookDur * fps)) return null;
        return (
          <Sequence key={`sfx-${sIdx}-${ev.sfx_kind}-${startFrame}`} from={startFrame} durationInFrames={durFrames}>
            <Audio src={staticFile(ev.src)} volume={Math.min(0.32, Math.max(0.25, Number(ev.volume) || 0.28))} />
          </Sequence>
        );
      })}

      {isRotated ? (
        <AbsoluteFill style={{ justifyContent: "center", alignItems: "center" }}>
          <div style={{ transform: "rotate(90deg)", width: ROT_W, height: ROT_H, position: "relative" }}>
            {renderStageInner()}
            {/* Micro-hook inside landscape rotated canvas */}
            {props.microHookText && microHookOpacity > 0.01 ? (
              <div
                style={{
                  position: "absolute",
                  top: 72,
                  left: 0,
                  right: 0,
                  display: "flex",
                  justifyContent: "center",
                  opacity: microHookOpacity,
                }}
              >
                <div
                  style={{
                    fontFamily: bodyFontFamily,
                    fontSize: 30,
                    color: palette.text,
                    background: "rgba(0,0,0,0.52)",
                    padding: "10px 26px",
                    borderRadius: 999,
                    border: `1px solid ${hexToRgba(palette.accent, 0.35)}`,
                  }}
                >
                  {props.microHookText}
                </div>
              </div>
            ) : null}
            {/* Branding inside landscape frame (hidden on white outro card) */}
            {!hidePersistentChrome && outroOpacity <= 0.005 ? (
              <div
                style={{
                  position: "absolute",
                  bottom: 48,
                  left: 68,
                  right: 68,
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  fontFamily: bodyFontFamily,
                  fontSize: 24,
                  opacity: watermarkOpacity,
                  pointerEvents: "none",
                }}
              >
                <span style={{ color: hexToRgba(palette.accent, 0.86) }}>
                  {props.brandingMode === "watermark_plus_credit" ? `${props.songTitle} · ${props.artist}` : ""}
                </span>
                <span style={{ color: hexToRgba(palette.text, 0.65), letterSpacing: "0.04em" }}>
                  @{props.brandHandle}
                </span>
              </div>
            ) : null}
          </div>
          {props.showRotateIcon ? <RotatePhoneBadge bodyFontFamily={bodyFontFamily} frame={frame} fps={fps} /> : null}
        </AbsoluteFill>
      ) : isLetterbox ? (
        <AbsoluteFill style={{ justifyContent: "center", alignItems: "center", backgroundColor: palette.bg }}>
          {props.microHookText && microHookOpacity > 0.01 ? (
            <div
              style={{
                position: "absolute",
                top: 520,
                left: 0,
                right: 0,
                display: "flex",
                justifyContent: "center",
                opacity: microHookOpacity,
              }}
            >
              <div
                style={{
                  fontFamily: bodyFontFamily,
                  fontSize: 30,
                  color: palette.text,
                  background: "rgba(255,255,255,0.06)",
                  padding: "10px 28px",
                  borderRadius: 999,
                  border: `1px solid ${hexToRgba(palette.accent, 0.32)}`,
                }}
              >
                {props.microHookText}
              </div>
            </div>
          ) : null}

          <div
            style={{
              borderTop: `1.5px solid ${hexToRgba(palette.accent, 0.55)}`,
              borderBottom: `1.5px solid ${hexToRgba(palette.accent, 0.55)}`,
              boxShadow: `0 24px 80px rgba(0,0,0,0.65)`,
            }}
          >
            {renderStageInner()}
          </div>

          {!hidePersistentChrome && outroOpacity <= 0.005 ? (
            <div
              style={{
                position: "absolute",
                bottom: 310,
                left: 0,
                right: 0,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                gap: 10,
                fontFamily: bodyFontFamily,
                opacity: watermarkOpacity,
              }}
            >
              {props.brandingMode === "watermark_plus_credit" ? (
                <div style={{ fontSize: 24, color: hexToRgba(palette.accent, 0.85), letterSpacing: "0.03em" }}>
                  {props.songTitle} · {props.artist}
                </div>
              ) : null}
              <div style={{ fontSize: 26, color: hexToRgba(palette.text, 0.62), letterSpacing: "0.05em" }}>
                @{props.brandHandle}
              </div>
            </div>
          ) : null}
        </AbsoluteFill>
      ) : (
        <AbsoluteFill>
          {renderStageInner()}

          {props.microHookText && microHookOpacity > 0.01 ? (
            <div
              style={{
                position: "absolute",
                top: 320,
                left: 0,
                right: 0,
                display: "flex",
                justifyContent: "center",
                opacity: microHookOpacity,
              }}
            >
              <div
                style={{
                  fontFamily: bodyFontFamily,
                  fontSize: 30,
                  color: palette.text,
                  background: "rgba(0,0,0,0.48)",
                  padding: "11px 28px",
                  borderRadius: 999,
                  border: `1px solid ${hexToRgba(palette.accent, 0.35)}`,
                  backdropFilter: "blur(6px)",
                }}
              >
                {props.microHookText}
              </div>
            </div>
          ) : null}

          {!hidePersistentChrome && props.brandingMode === "watermark_plus_credit" ? (
            <div
              style={{
                position: "absolute",
                top: 225,
                left: 0,
                right: 0,
                textAlign: "center",
                fontFamily: bodyFontFamily,
                fontSize: 24,
                color: hexToRgba(palette.accent, 0.88),
                letterSpacing: "0.04em",
                textShadow: "0 2px 12px rgba(0,0,0,0.65)",
                opacity: watermarkOpacity,
              }}
            >
              {props.songTitle} · {props.artist}
            </div>
          ) : null}

          {!hidePersistentChrome && outroOpacity <= 0.005 ? (
            <div
              style={{
                position: "absolute",
                bottom: 210,
                left: 0,
                right: 0,
                textAlign: "center",
                fontFamily: bodyFontFamily,
                fontSize: 27,
                color: hexToRgba(palette.text, 0.64),
                letterSpacing: "0.05em",
                textShadow: "0 2px 10px rgba(0,0,0,0.6)",
                opacity: watermarkOpacity,
                pointerEvents: "none",
              }}
            >
              @{props.brandHandle}
            </div>
          ) : null}
        </AbsoluteFill>
      )}

      {/* Smooth cross-dissolve into sharp minimalist brand outro card (single centered mark; no bottom watermark) */}
      {outroOpacity > 0.005 ? (
        <AbsoluteFill
          style={{
            zIndex: 50,
            opacity: outroOpacity,
            background: "linear-gradient(180deg, #F8F6F1 0%, #EFECE4 100%)",
            justifyContent: "center",
            alignItems: "center",
            gap: 24,
          }}
        >
          <div
            style={{
              fontFamily: displayFontFamily,
              fontSize: 84,
              fontWeight: 600,
              letterSpacing: "-0.02em",
              color: "#151518",
            }}
          >
            {props.brandHandle}
          </div>
          <div
            style={{
              width: outroLineW,
              height: 3,
              borderRadius: 999,
              backgroundColor: palette.primary || "#151518",
            }}
          />
        </AbsoluteFill>
      ) : null}
    </AbsoluteFill>
  );
};
