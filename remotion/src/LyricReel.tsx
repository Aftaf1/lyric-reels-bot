import React, { useEffect, useMemo, useState } from "react";
import {
  AbsoluteFill,
  Audio,
  Easing,
  Img,
  OffthreadVideo,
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

function buildGoogleFontsUrl(displayFont: string, bodyFont: string, nativeFont?: string): string {
  const families = new Set<string>();
  const add = (name: string | undefined, spec: string) => {
    const clean = (name || "").trim();
    if (!clean) return;
    families.add(`family=${encodeURIComponent(clean).replace(/%20/g, "+")}${spec}`);
  };
  add(displayFont, ":ital,wght@0,400;0,600;0,700;1,400;1,600");
  add("Playfair Display", ":ital,wght@0,600;1,400;1,600");
  add("Italianno", ":wght@400");
  add(bodyFont, ":wght@400;500;600");
  if (nativeFont) add(nativeFont, ":wght@400;600;700");
  return `https://fonts.googleapis.com/css2?${Array.from(families).join("&")}&display=swap`;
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
      const size = 2.5 + (i % 4) * 1.8;
      const sway = 8 + (i % 3) * 6;
      const opacity = 0.14 + (i % 4) * 0.06;
      return { x, baseY, speed, size, sway, opacity, phase: i * 1.13 };
    });
  }, [count]);

  return (
    <AbsoluteFill style={{ pointerEvents: "none", overflow: "hidden" }}>
      {particles.map((p, idx) => {
        const y = ((p.baseY - t * p.speed) % 108 + 108) % 108 - 4;
        const x = p.x + Math.sin(t * 0.8 + p.phase) * (p.sway * 0.12);
        const pulse = 0.75 + 0.25 * Math.sin(t * 1.8 + p.phase);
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
              boxShadow: `0 0 ${p.size * 4}px ${hexToRgba(accent, 0.55)}`,
              filter: "blur(0.4px)",
            }}
          />
        );
      })}
    </AbsoluteFill>
  );
};

const SceneLayer: React.FC<{
  scene: SceneAsset;
  frame: number;
  fps: number;
  crossDissolveSec: number;
  paletteBg: string;
  accent: string;
  isFirst: boolean;
  isLast: boolean;
  beatPulse: number;
  kenBurnsZoom: number;
  particleCount: number;
}> = ({
  scene,
  frame,
  fps,
  crossDissolveSec,
  paletteBg,
  accent,
  isFirst,
  isLast,
  beatPulse,
  kenBurnsZoom,
  particleCount,
}) => {
  const t = frame / fps;
  const fade = Math.max(0.35, crossDissolveSec);
  const startDraw = isFirst ? 0 : scene.start_sec - fade * 0.5;
  const endDraw = isLast ? scene.end_sec + 0.2 : scene.end_sec + fade * 0.5;

  if (t < startDraw - 0.05 || t > endDraw + 0.05) {
    return null;
  }

  const localNorm = Math.min(1, Math.max(0, (t - startDraw) / Math.max(0.2, endDraw - startDraw)));
  const fadeIn = isFirst
    ? interpolate(t, [0, 0.28], [0.92, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })
    : interpolate(t, [startDraw, startDraw + fade], [0, 1], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
        easing: Easing.bezier(0.37, 0, 0.63, 1),
      });
  const fadeOut = isLast
    ? 1
    : interpolate(t, [endDraw - fade, endDraw], [1, 0], {
        extrapolateLeft: "clamp",
        extrapolateRight: "clamp",
        easing: Easing.bezier(0.37, 0, 0.63, 1),
      });
  const opacity = Math.min(fadeIn, fadeOut);

  const zMax = Math.max(1.06, Math.min(1.26, kenBurnsZoom || 1.13));
  const motion = scene.camera_motion || "zoom_in";
  let scale = interpolate(localNorm, [0, 1], [1.03, zMax]);
  let tx = 0;
  let ty = 0;
  let rotX = 0;
  let rotY = 0;

  if (motion === "zoom_out") {
    scale = interpolate(localNorm, [0, 1], [zMax, 1.03]);
  } else if (motion === "pan_left") {
    scale = Math.max(1.12, zMax - 0.01);
    tx = interpolate(localNorm, [0, 1], [2.4, -2.4]);
  } else if (motion === "pan_right") {
    scale = Math.max(1.12, zMax - 0.01);
    tx = interpolate(localNorm, [0, 1], [-2.4, 2.4]);
  } else if (motion === "tilt_up") {
    scale = Math.max(1.12, zMax - 0.01);
    ty = interpolate(localNorm, [0, 1], [2.2, -2.2]);
  } else if (motion === "drift_diagonal") {
    scale = interpolate(localNorm, [0, 1], [1.05, zMax]);
    tx = interpolate(localNorm, [0, 1], [-1.8, 1.8]);
    ty = interpolate(localNorm, [0, 1], [1.4, -1.4]);
  }
  rotX = interpolate(localNorm, [0, 1], [-0.8, 0.8]);
  rotY = interpolate(localNorm, [0, 1], [motion === "pan_left" ? 1.2 : -1.0, motion === "pan_left" ? -1.2 : 1.0]);
  scale += beatPulse * 0.018;

  return (
    <AbsoluteFill style={{ opacity, backgroundColor: paletteBg, overflow: "hidden" }}>
      {/* Plane 1: Multi-plane anime/romance illustration collage background layer with rich textured depth */}
      <AbsoluteFill
        style={{
          transform: `scale(${(scale * 1.22).toFixed(4)})`,
          filter: "blur(12px) brightness(0.65) saturate(1.45)",
          transformOrigin: "center center",
        }}
      >
        {scene.src ? (
          <Img src={staticFile(scene.src)} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        ) : null}
      </AbsoluteFill>

      {/* Plane 2: Layered anime character cutout mask and pop-art framing */}
      <AbsoluteFill
        style={{
          display: "flex",
          justifyContent: "center",
          alignItems: "center",
          padding: "6% 6% 12% 6%",
          pointerEvents: "none",
        }}
      >
        <div
          style={{
            position: "relative",
            width: "92%",
            height: "82%",
            borderRadius: 36,
            overflow: "hidden",
            border: `3px solid ${hexToRgba(accent, 0.75)}`,
            boxShadow: `0 36px 90px rgba(0,0,0,0.85), 0 0 60px ${hexToRgba(accent, 0.35)}`,
            transform: `perspective(1400px) scale(${scale.toFixed(4)}) translate3d(${tx.toFixed(2)}%, ${ty.toFixed(2)}%, 0) rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg)`,
            transformOrigin: "center center",
          }}
        >
          {scene.src ? (
            <Img
              src={staticFile(scene.src)}
              style={{ width: "100%", height: "100%", objectFit: "cover", filter: "contrast(1.15) saturate(1.3)" }}
            />
          ) : null}

          {/* Floating anime character cutout silhouette overlay for multi-plane depth */}
          <div
            style={{
              position: "absolute",
              bottom: -20,
              right: -10,
              width: "65%",
              height: "85%",
              background: `radial-gradient(circle at 70% 30%, ${hexToRgba(accent, 0.45)} 0%, rgba(0,0,0,0.75) 80%)`,
              clipPath: "polygon(20% 0%, 100% 10%, 90% 100%, 0% 90%)",
              mixBlendMode: "screen",
              opacity: 0.85,
            }}
          />

          <AbsoluteFill
            style={{
              background: `radial-gradient(circle at center, rgba(0,0,0,0.05) 20%, rgba(0,0,0,0.65) 90%), linear-gradient(135deg, ${hexToRgba(accent, 0.25)} 0%, rgba(0,0,0,0.5) 100%)`,
              mixBlendMode: "overlay",
              pointerEvents: "none",
            }}
          />
          <div style={{ position: "absolute", top: 24, left: 28, color: hexToRgba(accent, 0.92), fontSize: 16, fontFamily: "monospace", letterSpacing: "0.25em", fontWeight: 700 }}>[ ANIME COLLAGE // 0{scene.index || 1} ]</div>
          <div style={{ position: "absolute", bottom: 24, right: 28, color: "rgba(255,255,255,0.8)", fontSize: 13, fontFamily: "monospace", letterSpacing: "0.3em" }}>@LYRISONGS · VIP</div>
        </div>
      </AbsoluteFill>
      {scene.kind === "image" ? <ParticleField accent={accent} frame={frame} fps={fps} count={particleCount} /> : null}
    </AbsoluteFill>
  );
};

const PhraseTypography: React.FC<{
  phrases: LyricPhrase[];
  frame: number;
  fps: number;
  displayFontFamily: string;
  textColor: string;
  accentColor: string;
  fontSize: number;
  beatPulse: number;
  delayFirstStartSec: number;
  wordGapEm: number;
  activeWordScale: number;
}> = ({
  phrases,
  frame,
  fps,
  displayFontFamily,
  textColor,
  accentColor,
  fontSize,
  beatPulse,
  delayFirstStartSec,
  wordGapEm,
  activeWordScale,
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
  const driftY = interpolate(enterSpring, [0, 1], [28, 0]) - interpolate(exitOpacity, [0, 1], [14, 0]);
  const containerScale = 1 + beatPulse * 0.015;

  const words = phrase.words && phrase.words.length > 0
    ? phrase.words
    : phrase.text.split(/\s+/).filter(Boolean).map((w, i, arr) => {
        const dur = (phrase.end_sec - phrase.start_sec) / Math.max(1, arr.length);
        return { word: w, start: phrase.start_sec + i * dur, end: phrase.start_sec + (i + 1) * dur };
      });

  return (
    <AbsoluteFill
      style={{
        justifyContent: "center",
        alignItems: "center",
        paddingLeft: "8%",
        paddingRight: "8%",
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          opacity: containerOpacity,
          transform: `translate3d(0, ${driftY.toFixed(1)}px, 0) scale(${containerScale.toFixed(4)})`,
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "center",
          alignItems: "center",
          columnGap: Math.round(fontSize * Math.max(0.32, wordGapEm || 0.38)),
          rowGap: Math.round(fontSize * 0.28),
          maxWidth: "90%",
          textAlign: "center",
          padding: `${Math.round(fontSize * 0.5)}px ${Math.round(fontSize * 0.65)}px`,
          borderRadius: 32,
          background: "radial-gradient(ellipse at center, rgba(0,0,0,0.45) 0%, rgba(0,0,0,0.08) 80%)",
        }}
      >
        {words.map((w, wi) => {
          const wStart = w.start;
          const wEnd = Math.max(wStart + 0.08, w.end);
          const isActive = t >= wStart - 0.04 && t <= wEnd + 0.1;
          const isPast = t > wEnd + 0.1;
          const staggerSec = wi * 0.03;
          const wordFrame = Math.max(0, Math.round((t - (wStart - 0.08 - staggerSec)) * fps));
          const pop = t >= wStart - 0.08 - staggerSec
            ? spring({ frame: wordFrame, fps, config: { damping: 16, stiffness: 180, mass: 0.6 } })
            : 0;
          const wOpacity = isActive ? 1 : isPast ? 0.92 : interpolate(pop, [0, 1], [0.2, 0.5]);
          const liftScale = Math.max(0.04, Math.min(0.22, (activeWordScale || 1.1) - 1));
          const wScale = isActive ? 1 + liftScale * Math.min(1, pop) + beatPulse * 0.025 : 1;
          const wY = isActive ? -6 * Math.min(1, pop) : isPast ? 0 : interpolate(pop, [0, 1], [12, 0]);
          const color = isActive ? accentColor : textColor;
          const shadow = isActive
            ? `0 6px 32px ${hexToRgba(accentColor, 0.72)}, 0 4px 16px rgba(0,0,0,0.9)`
            : "0 3px 18px rgba(0,0,0,0.75)";

          const isScriptAccent = wi % 3 === 1;
          const isSerifAccent = wi % 3 === 2;
          const wordFont = isScriptAccent ? `"Italianno", ${displayFontFamily}` : isSerifAccent ? `"Playfair Display", ${displayFontFamily}` : displayFontFamily;
          const wordSize = isScriptAccent ? Math.round(fontSize * 1.32) : isSerifAccent ? Math.round(fontSize * 1.08) : fontSize;
          const wordWeight = isScriptAccent ? 400 : isSerifAccent ? 600 : 700;
          const wordStyle = isScriptAccent ? "italic" : isSerifAccent ? "italic" : "normal";

          return (
            <span
              key={`${phrase.index}-${wi}-${w.word}`}
              style={{
                display: "inline-block",
                fontFamily: wordFont,
                fontSize: wordSize,
                fontStyle: wordStyle as any,
                fontWeight: wordWeight,
                lineHeight: 1.35,
                letterSpacing: isScriptAccent ? "0.03em" : "-0.005em",
                marginRight: Math.round(fontSize * 0.12),
                color,
                opacity: wOpacity,
                transform: `translate3d(0, ${wY.toFixed(1)}px, 0) scale(${wScale.toFixed(4)})`,
                textShadow: shadow,
                transition: "none",
              }}
            >
              {w.word}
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
  }, [fontHandle, props.fontPairing?.display_font, props.fontPairing?.body_font, props.fontPairing?.native_script_font]);

  const palette = props.palette || {
    bg: "#0D0B0E",
    primary: "#B8944A",
    secondary: "#5B212A",
    text: "#F8F3EA",
    accent: "#E3C070",
  };

  const displayName = props.fontPairing?.native_script_font || props.fontPairing?.display_font || "Cormorant Garamond";
  const bodyName = props.fontPairing?.body_font || "Plus Jakarta Sans";
  const displayFontFamily = `"${displayName}", Georgia, "Times New Roman", serif`;
  const bodyFontFamily = `"${bodyName}", system-ui, -apple-system, sans-serif`;

  const beatPulse = nearestBeatPulse(t, props.beats || []);
  const hookDur = Number(props.hookDurationSec) || 12;
  const outroDur = Number(props.outroDurationSec) || 1.5;
  const crossDissolveSec = Math.max(0.35, Number(props.crossDissolveSec) || 0.6);
  const grainOpacity = Math.min(0.12, Math.max(0.02, (props.grainStrength ?? 0.06) * 0.9));
  const vignetteStrength = Math.min(0.75, Math.max(0.22, props.vignetteStrength ?? 0.42));
  const glowIntensity = Math.min(0.4, Math.max(0.02, props.glowIntensity ?? 0.16));
  const lightLeakOpacity = Math.min(0.35, Math.max(0, props.lightLeakOpacity ?? 0.14));
  const scrimOpacity = Math.min(0.75, Math.max(0.1, props.scrimOpacity ?? 0.36));
  const fontSizeScale = Math.min(1.4, Math.max(0.72, props.fontSizeScale ?? 1.0));
  const wordGapEm = Math.min(0.7, Math.max(0.24, props.wordGapEm ?? 0.36));
  const activeWordScale = Math.min(1.25, Math.max(1.01, props.activeWordScale ?? 1.08));
  const kenBurnsZoom = Math.min(1.26, Math.max(1.06, props.kenBurnsZoom ?? 1.13));
  const particleCount = Math.min(40, Math.max(0, Math.round(props.particleCount ?? 18)));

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
  // Fade out persistent watermark/credit cleanly BEFORE the final outro fade.
  const watermarkOpacity = interpolate(
    t,
    [Math.max(0, outroStart - 0.95), Math.max(0, outroStart - 0.35)],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" },
  );
  const hidePersistentChrome = t >= outroStart - 0.35 || outroOpacity > 0.001 || watermarkOpacity <= 0.01;

  // Micro-hook fade
  const mhDur = Number(props.microHookDurationSec) || 1.9;
  const microHookOpacity = props.microHookText
    ? Math.min(
        interpolate(t, [0.05, 0.3], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
        interpolate(t, [mhDur - 0.35, mhDur], [1, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
      )
    : 0;

  // Soft drifting light leak that swells gently across scene transitions
  let transitionPulse = 0;
  for (let i = 1; i < (props.scenes || []).length; i += 1) {
    const dist = Math.abs(t - props.scenes[i].start_sec);
    if (dist < crossDissolveSec * 0.9) {
      const n = 1 - dist / (crossDissolveSec * 0.9);
      if (n * n > transitionPulse) transitionPulse = n * n;
    }
  }
  const leakX = 50 + Math.sin(t * 0.38) * 34;
  const leakY = 36 + Math.cos(t * 0.27) * 24;
  const effectiveLeak = Math.min(0.42, lightLeakOpacity * (0.65 + 0.95 * transitionPulse));

  const isLetterbox = props.aspectRatioMode === "letterbox_16_9";
  const isRotated = props.aspectRatioMode === "rotated_16_9";
  const stageW = isRotated ? ROT_W : OUT_W;
  const stageH = isRotated ? ROT_H : isLetterbox ? LETTERBOX_H : OUT_H;
  const baseFontSize = isRotated ? 72 : isLetterbox ? 50 : 66;
  const lyricFontSize = Math.round(baseFontSize * fontSizeScale);
  const grainSeed = (Math.floor(frame / 2) % 97) + 1;
  const scrimScale = scrimOpacity / 0.36;

  const renderStageInner = () => (
    <div style={{ position: "relative", width: stageW, height: stageH, overflow: "hidden", backgroundColor: palette.bg }}>
      {(props.scenes || []).map((scene, idx) => (
        <SceneLayer
          key={`${scene.index}-${scene.src}`}
          scene={scene}
          frame={frame}
          fps={fps}
          crossDissolveSec={crossDissolveSec}
          paletteBg={palette.bg}
          accent={palette.accent}
          isFirst={idx === 0}
          isLast={idx === props.scenes.length - 1}
          beatPulse={beatPulse}
          kenBurnsZoom={kenBurnsZoom}
          particleCount={particleCount}
        />
      ))}

      {/* Soft warm radial glow breathing with beat */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `radial-gradient(ellipse 68% 54% at 50% 48%, ${hexToRgba(palette.accent, Math.min(0.5, glowIntensity + beatPulse * 0.08))} 0%, ${hexToRgba(palette.primary, glowIntensity * 0.42)} 46%, rgba(0,0,0,0) 78%)`,
          mixBlendMode: "screen",
        }}
      />

      {/* Animated subtle warm light leak drifting across scene transitions */}
      {effectiveLeak > 0.005 ? (
        <AbsoluteFill
          style={{
            pointerEvents: "none",
            background: `radial-gradient(circle 58% at ${leakX.toFixed(1)}% ${leakY.toFixed(1)}%, ${hexToRgba(palette.accent, effectiveLeak)} 0%, ${hexToRgba(palette.primary, effectiveLeak * 0.55)} 34%, rgba(0,0,0,0) 72%)`,
            mixBlendMode: "screen",
          }}
        />
      ) : null}

      {/* Dark readability scrim */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `linear-gradient(180deg, rgba(0,0,0,${Math.min(0.82, 0.44 * scrimScale).toFixed(2)}) 0%, rgba(0,0,0,${Math.min(0.6, 0.16 * scrimScale).toFixed(2)}) 28%, rgba(0,0,0,${Math.min(0.68, 0.28 * scrimScale).toFixed(2)}) 52%, rgba(0,0,0,${Math.min(0.62, 0.22 * scrimScale).toFixed(2)}) 74%, rgba(0,0,0,${Math.min(0.86, 0.52 * scrimScale).toFixed(2)}) 100%)`,
        }}
      />

      {/* Subtle continuous film grain */}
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

      {/* Edge vignette */}
      <AbsoluteFill
        style={{
          pointerEvents: "none",
          background: `radial-gradient(ellipse at center, rgba(0,0,0,0) 46%, rgba(0,0,0,${vignetteStrength.toFixed(2)}) 100%)`,
        }}
      />

      {/* Word-level kinetic lyrics */}
      <PhraseTypography
        phrases={props.phrases || []}
        frame={frame}
        fps={fps}
        displayFontFamily={displayFontFamily}
        textColor={palette.text}
        accentColor={palette.accent}
        fontSize={lyricFontSize}
        beatPulse={beatPulse}
        delayFirstStartSec={isRotated && props.showRotateIcon ? 0.8 : 0}
        wordGapEm={wordGapEm}
        activeWordScale={activeWordScale}
      />
    </div>
  );

  return (
    <AbsoluteFill style={{ backgroundColor: palette.bg, overflow: "hidden" }}>
      {props.audioSrc ? <Audio src={staticFile(props.audioSrc)} /> : null}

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
            {!hidePersistentChrome ? (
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

          {!hidePersistentChrome && watermarkOpacity > 0.01 ? (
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
                pointerEvents: "none",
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

          {!hidePersistentChrome ? (
            <div
              style={{
                position: "absolute",
                bottom: 64,
                left: 0,
                right: 0,
                textAlign: "center",
                fontFamily: bodyFontFamily,
                fontSize: 22,
                color: hexToRgba(palette.text, 0.75),
                letterSpacing: "0.08em",
                textShadow: "0 2px 10px rgba(0,0,0,0.8)",
                opacity: watermarkOpacity,
              }}
            >
              @{props.brandHandle}
            </div>
          ) : null}

          {!hidePersistentChrome ? (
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
              }}
            >
              @{props.brandHandle}
            </div>
          ) : null}
        </AbsoluteFill>
      )}

      {/* Smooth cross-dissolve into sharp minimalist @lyrisongs outro card */}
      {outroOpacity > 0.005 ? (
        <AbsoluteFill
          style={{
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
          <div
            style={{
              fontFamily: bodyFontFamily,
              fontSize: 28,
              color: "#5C5F66",
              letterSpacing: "0.08em",
            }}
          >
            @{props.brandHandle}
          </div>
        </AbsoluteFill>
      ) : null}
    </AbsoluteFill>
  );
};
