/**
 * MiCharacterModel.ts  (v7 — Clean Friendly Eyes, Zero Neck Gap, Project Carousel Edition)
 * ---------------------------------------------------------------------------
 * Bulletproof, self-contained Three.js 3D Character Rig faithfully combining
 * every visual, animation, prop, and expression detail from Project Carousel
 * (Ep 1 through Ep 8.5) with full support for Mi's MoE Neural Brain:
 *
 * 1. VERSION-PROOF TRUE-sRGB HALFTONE CEL SHADERS:
 *    - Runtime-selects `#include <colorspace_fragment>` vs `<encodings_fragment>`
 *      so vibrant twilight-indigo hair (#3f3c7c), royal-indigo cloak (#43478c),
 *      dusty-plum dress (#7d426c), and cream skin (#fdf6ec) NEVER crush to black.
 *    - Subtle rotated 30° comic halftone dot shadows + crack-free smooth outlines.
 * 2. IMPOSSIBLE-TO-VANISH INTEGRATED FACE SHADER:
 *    - Composites the 512x512 dynamic face texture DIRECTLY inside `headMesh`'s
 *      opaque `skinMat` fragment shader (`normal.z > 0.18`). Zero transparent
 *      overlay mesh -> zero z-fighting, zero culling, 100% visible at all times.
 * 3. BIG, EXPRESSIVE, SOULFUL EYES + TYPEWRITER LIP-SYNC:
 *    - Bold vertical ovals (`rx=32, ry=44`, clear of bangs even from 42° camera)
 *      with rich deep indigo-charcoal iris depth, soft lower glow, crisp glint,
 *      sculpted winged upper lash arch, warm rosy cheek blushes, and crisp
 *      speaking 'o'/'D' mouth shapes.
 *    - Full Project Carousel expression set: neutral, happy crescents (∩ ∩),
 *      annoyed/pouty (\ /), sad/worried (/ \), wide surprised/curious, blank
 *      startled shock (○ ○), mischievous cat-smirk, and sleepy closed dashes.
 * 4. SILKY-SMOOTH INCREMENTAL WALKING + SITTING DANGLING LEGS:
 *    - Integrates `walkCyclePhase += dt * speed` incrementally (zero cadence
 *      phase jumps!), smooth exponential walk start/stop easing, rounded cosine
 *      glide-hop, and cute tiny dangling legs & shoes when sitting on the bench!
 * 5. ALL PROJECT CAROUSEL PROPS & BUTTERFLY PERCH ANCHORS:
 *    - `heldProp`: `'none' | 'brush' | 'net' | 'tea' | 'watering_can'`
 *      (plus `isDrawing` auto-equips `'brush'`, `isSwingingNet` swings the net,
 *      `isWindingCarousel` cranks the music box!).
 *    - `hatPerchAnchor` & `handPerchAnchor` `THREE.Object3D`s so butterflies
 *      can literally land right on top of her sun hat or floating puff hand!
 */

import * as THREE from 'three';
import { sharedCarouselUniforms } from '../scene/carouselMaterials';
import {
  createPostureTransitionState,
  sampleOrganicBreath,
  stepPostureTransition,
  type PostureTransitionInput,
  type PostureTransitionOutput,
  type PostureTransitionState,
} from '../scene/yumiSpringRig';
import {
  computeCurvedHandArc,
  createCarouselFaceMorphState,
  createOcularKinematicsOutput,
  createOcularKinematicsState,
  createSecondaryMotionV3Output,
  createSecondaryMotionV3State,
  createSpeakingMicroOutput,
  createSpeakingMicroState,
  stepCarouselFaceMorph,
  stepOcularKinematics,
  stepSecondaryMotionV3,
  stepSpeakingMicroChoreography,
  type CarouselFaceMorphState,
  type CarouselFaceMorphTargets,
  type CurvedHandArcOutput,
  type OcularKinematicsInput,
  type OcularKinematicsOutput,
  type OcularKinematicsState,
  type SecondaryMotionV3Input,
  type SecondaryMotionV3Output,
  type SecondaryMotionV3State,
  type SpeakingMicroOutput,
  type SpeakingMicroState,
} from '../scene/miFluidAnimationV3';
import {
  CH_BLUSH,
  CH_BROW_CURVE,
  CH_BROW_HEIGHT_L,
  CH_BROW_HEIGHT_R,
  CH_BROW_TILT_L,
  CH_BROW_TILT_R,
  CH_BROW_VISIBLE,
  CH_CHEEK_PUFF,
  CH_EYE_OPEN_L,
  CH_EYE_OPEN_R,
  CH_EYE_SPARKLE,
  CH_EYE_TREMBLE,
  CH_GAZE_BIAS_X,
  CH_GAZE_BIAS_Y,
  CH_GLOOM_SHADOW,
  CH_HEAD_PITCH_BIAS,
  CH_HEAD_TILT_BIAS,
  CH_LOWER_LID_RAISE_L,
  CH_LOWER_LID_RAISE_R,
  CH_MOUTH_OPEN,
  CH_MOUTH_SKEW,
  CH_MOUTH_SMILE,
  CH_MOUTH_WIDTH,
  CH_PUPIL_SCALE,
  CH_SWEAT_DROP,
  CH_TEAR_GLINT,
  CH_UPPER_LID_CURVE_L,
  CH_UPPER_LID_CURVE_R,
  type ExpressionRigRenderView,
  type MiEyeGlyphKind,
  type MiHandPoseId,
  type MiMouthStyleKind,
} from '../character/miExpressionRig';

export type MiOutfitTheme =
  | 'plum'
  | 'sage'
  | 'cobalt'
  | 'terracotta'
  | 'charcoal'
  | 'ivory';

export type MiHatStyle = 'sunhat' | 'beret';

export type MiCloakStyle = 'closed' | 'split';

export type MiHeldProp =
  | 'none'
  | 'brush'
  | 'net'
  | 'tea'
  | 'watering_can'
  | 'letter'
  | 'block'
  | 'lantern';

export type MiEmoteGlyphKind =
  | 'none'
  | 'exclaim'
  | 'question'
  | 'exclaim_question'
  | 'bonked'
  | 'sweat'
  | 'heart'
  | 'pink_hearts'
  | 'music'
  | 'anger'
  | 'sleep'
  | 'thought'
  | 'sparkle'
  | 'ellipsis';

export type MiEmotionName =
  | 'neutral'
  | 'happy'
  | 'joyful_giddy'
  | 'tender'
  | 'cozy'
  | 'curious'
  | 'awe_struck'
  | 'mischievous'
  | 'smug'
  | 'shy'
  | 'bashful_flustered'
  | 'lonely'
  | 'wistful'
  | 'sad'
  | 'pouty'
  | 'sulky'
  | 'startled'
  | 'surprised'
  | 'restless'
  | 'sleepy'
  | 'sleepy_drowsy'
  | 'annoyed'
  | 'confused'
  | 'focused'
  | 'proud'
  | 'affectionate'
  | 'relieved'
  | 'playful_cheeky'
  | 'giggling'
  | 'nostalgic'
  | 'melancholy'
  | 'skeptical'
  | 'tsundere'
  | 'vulnerable_teary'
  | 'serene'
  | 'starry_eyed';

export interface MiRigInput {
  // High-level embodied states
  emotion?: MiEmotionName | string;
  isWalking?: boolean;
  walkSpeed?: number;
  isHurrying?: boolean;
  isSitting?: boolean;
  isSittingOnGround?: boolean;
  isCrouching?: boolean;
  isNapping?: boolean;
  isCarouselSwaying?: boolean;
  isInspecting?: boolean;
  isDrawing?: boolean;
  drawingCanvas?: 'floor' | 'easel' | null;
  isCarrying?: boolean;
  isWindingCarousel?: boolean;
  isSwingingNet?: boolean;
  isThinking?: boolean;
  isSpeaking?: boolean;
  speakOpen?: number;
  speechChar?: string;
  speechCharIndex?: number;
  isConversing?: boolean;
  isTrackingMovingTarget?: boolean;
  isWinterBreeze?: boolean;
  heldProp?: MiHeldProp;

  // Appearance overrides
  cloakStyle?: MiCloakStyle;
  wearHat?: boolean;
  hatStyle?: MiHatStyle;
  beretTiltDeg?: number;
  outfitTheme?: MiOutfitTheme | string;
  customAccentHex?: string;
  hairColorHex?: string;
  skinColorHex?: string;
  outlineThickness?: number;
  characterScale?: number;
  nightFactor?: number;
  halftoneEnabled?: boolean;
  showEmoteGlyphs?: boolean;
  emoteGlyphOverride?: MiEmoteGlyphKind;
  emoteTriggerSeq?: number;

  // Continuous MoE Neural Rig Channels
  headYawOffset?: number;
  headPitchOffset?: number;
  headTiltRollZ?: number;
  eyeDartX?: number;
  eyeDartY?: number;
  eyelidDroop?: number;
  eyeSquintHappy?: number;
  browTilt?: number;
  mouthCurve?: number;
  mouthOpen?: number;
  blushIntensity?: number;
  blinkRateScale?: number;
  torsoLeanForward?: number;
  torsoSlump?: number;
  shoulderAngleAway?: number;
  walkBounceAmp?: number;
  walkStrideCadence?: number;
  handHeightOffset?: number;
  handSpread?: number;
  handAsymmetry?: number;
  cloakSwayAmp?: number;
  breathSpeed?: number;

  // Live runtime motion tuning scalars (ZERO mesh/geometry changes)
  headTurnSpeed?: number;
  maxCloakTiltDeg?: number;
  blinkIntervalSec?: number;

  // Upgraded 28-channel continuous asymmetric facial rig & 14 orb-hand choreographies
  expressionRig?: ExpressionRigRenderView;
  handPose?: MiHandPoseId;
  hasActiveTimedReaction?: boolean;
  /** Authentic @moopy33 Project Carousel face, hop-waddle physics, and dizzy-star rig. */
  carouselMode?: boolean;
  /** Secondary nuanced emotion blended softly into Project Carousel micro-expressions. */
  secondaryEmotion?: string;
  /** Blend strength (0..0.42) of secondaryEmotion. */
  secondaryWeight?: number;
  /** Shows 3 orbiting yellow 5-point cartoon stars + @ @ spiral eyes (Ep 6 / Ep 10 / Short "Cheater"). */
  isDizzy?: boolean;
  /** Shows closed-eye peeking blush (`— —`, Short "Cheater" "No peeking."). */
  isPeeking?: boolean;
  /** Raises both white sphere hands high beside Yumi's hat (`^ ^` + `u` victory cheer). */
  isCheering?: boolean;
  /** Real 3D world object Yumi is physically gripping & carrying (drives hand grip & weight feel). */
  carriedWorldObject?: 'none' | 'ball' | 'block' | 'lantern' | 'watering_can';
  /** Normalized physical mass of carried world object (0..0.9). */
  carryWeight?: number;
  /** Physical lift/carry/throw effort phase. */
  carryEffortPhase?: 'none' | 'squat_grab' | 'holding' | 'windup_throw';
  /** Acceleration/deceleration forward/backward momentum lean (radians). */
  bodyAccelPitch?: number;
  /** Context-specific side body lean (contrapposto weight shift, radians). */
  contextLeanSide?: number;
  /** Context-specific forward/back torso lean (leaning in curiously vs. recoiling, radians). */
  contextLeanFwd?: number;
}

export interface MiPalette {
  skin: string;
  hair: string;
  cloak: string;
  dress: string;
  collar: string;
  hand: string;
  bow: string;
  hat: string;
  hatRibbon: string;
  outline: string;
}

export const MI_OUTFIT_PALETTES: Record<MiOutfitTheme, Partial<MiPalette>> = {
  plum: {
    cloak: '#3b3d7a',
    dress: '#754261',
    bow: '#663653',
    hat: '#6e4665',
    hatRibbon: '#f5f1e9',
  },
  sage: {
    cloak: '#557867',
    dress: '#855a50',
    bow: '#614039',
    hat: '#4f6b5c',
    hatRibbon: '#f8f4ec',
  },
  cobalt: {
    cloak: '#375791',
    dress: '#674d7a',
    bow: '#4e395e',
    hat: '#3b5485',
    hatRibbon: '#f8f4ec',
  },
  terracotta: {
    cloak: '#a15a4d',
    dress: '#694254',
    bow: '#523140',
    hat: '#8c4d42',
    hatRibbon: '#f8f4ec',
  },
  charcoal: {
    cloak: '#4a4959',
    dress: '#785064',
    bow: '#593a4a',
    hat: '#4a4959',
    hatRibbon: '#f5f0e6',
  },
  ivory: {
    cloak: '#dcd4c6',
    dress: '#85596b',
    bow: '#664352',
    hat: '#ccc4b6',
    hatRibbon: '#664352',
  },
};

const BASE_PALETTE: MiPalette = {
  skin: '#f6f0e2',
  hair: '#35356d',
  cloak: '#3b3d7a',
  dress: '#754261',
  collar: '#f3efe5',
  hand: '#f5f1e7',
  bow: '#663653',
  hat: '#6e4665',
  hatRibbon: '#f5f1e9',
  outline: '#1e1d20',
};

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * clamp(t, 0, 1);
}

function maxZero(x: number): number {
  return x > 0 ? x : 0;
}

// Runtime-safe color-space chunk (works across every Three.js version!)
const COLOR_SPACE_INCLUDE = (THREE.ShaderChunk as Record<string, string>)
  .colorspace_fragment
  ? '#include <colorspace_fragment>'
  : '#include <encodings_fragment>';

let _emptyFaceTex: THREE.DataTexture | null = null;
function getEmptyFaceTexture(): THREE.DataTexture {
  if (!_emptyFaceTex) {
    _emptyFaceTex = new THREE.DataTexture(
      new Uint8Array([0, 0, 0, 0]),
      1,
      1,
      THREE.RGBAFormat
    );
    _emptyFaceTex.needsUpdate = true;
  }
  return _emptyFaceTex;
}

/**
 * Version-proof True-sRGB Screen-Space Comic Halftone Cel Shader.
 */
function createHalftoneCelMaterial(options: {
  hex: string;
  shadeFactor?: number;
  halftoneStrength?: number;
  dotScale?: number;
  faceMap?: THREE.Texture | null;
}): THREE.ShaderMaterial {
  const baseCol = new THREE.Color(options.hex);
  const hasFaceMap = Boolean(options.faceMap);
  return new THREE.ShaderMaterial({
    uniforms: {
      uBaseColor: { value: baseCol },
      uShadeFactor: { value: options.shadeFactor ?? 0.82 },
      uHalftoneStrength: { value: options.halftoneStrength ?? 0.45 },
      uDotScale: { value: options.dotScale ?? 4.2 },
      uPixelRatio: sharedCarouselUniforms.uPixelRatio,
      uLightDir: sharedCarouselUniforms.uLightDir,
      uNightTint: { value: new THREE.Color('#cfd5f0') },
      uNightMix: { value: 0.0 },
      uHasFaceMap: { value: hasFaceMap ? 1.0 : 0.0 },
      uFaceMap: { value: options.faceMap ?? getEmptyFaceTexture() },
      uLanternPos: sharedCarouselUniforms.uLanternPos,
      uLanternColor: sharedCarouselUniforms.uLanternColor,
      uLanternIntensity: sharedCarouselUniforms.uLanternIntensity,
    },
    vertexShader: /* glsl */ `
      attribute vec2 aFaceUv;
      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec2 vFaceUv;
      varying float vFrontMask;
      void main() {
        vFaceUv = aFaceUv;
        vFrontMask = normal.z;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uBaseColor;
      uniform float uShadeFactor;
      uniform float uHalftoneStrength;
      uniform float uDotScale;
      uniform float uPixelRatio;
      uniform vec3 uLightDir;
      uniform vec3 uNightTint;
      uniform float uNightMix;
      uniform float uHasFaceMap;
      uniform sampler2D uFaceMap;
      uniform vec3 uLanternPos;
      uniform vec3 uLanternColor;
      uniform float uLanternIntensity;

      varying vec3 vWorldNormal;
      varying vec3 vWorldPos;
      varying vec2 vFaceUv;
      varying float vFrontMask;

      void main() {
        vec3 col = mix(uBaseColor, uBaseColor * uNightTint, uNightMix);
        float ndl = dot(normalize(vWorldNormal), normalize(uLightDir));

        // 2-band cel shading aligned identically with Carousel prop halftone cel threshold
        float shadeMask = 1.0 - smoothstep(0.14, 0.28, ndl);
        vec3 shadedCol = col * uShadeFactor;

        // Rotated 30-degree Ben-Day comic halftone dots on shaded side (DPR-normalized to match props)
        if (uHalftoneStrength > 0.01 && shadeMask > 0.02) {
          float angle = 0.5236;
          float s = sin(angle);
          float c = cos(angle);
          float effectiveDotScale = max(2.4, uDotScale * max(1.0, uPixelRatio));
          vec2 rotCoord = vec2(
            gl_FragCoord.x * c - gl_FragCoord.y * s,
            gl_FragCoord.x * s + gl_FragCoord.y * c
          );
          vec2 cell = fract(rotCoord / effectiveDotScale) - 0.5;
          float dist = length(cell);
          float dotRadius = mix(0.24, 0.39, clamp(-ndl * 0.5 + 0.5, 0.0, 1.0));
          float dotHit = 1.0 - smoothstep(dotRadius - 0.06, dotRadius + 0.06, dist);
          shadedCol = mix(shadedCol, col * (uShadeFactor * 0.66), dotHit * uHalftoneStrength);
        }

        vec3 finalCol = mix(col, shadedCol, shadeMask);

        // Integrated Face Overlay directly inside opaque head shader:
        // ZERO z-fighting, ZERO culling, mathematically impossible to vanish!
        if (
          uHasFaceMap > 0.5 &&
          vFrontMask > 0.18 &&
          vFaceUv.x >= 0.0 && vFaceUv.x <= 1.0 &&
          vFaceUv.y >= 0.0 && vFaceUv.y <= 1.0
        ) {
          vec4 faceSample = texture2D(uFaceMap, vFaceUv);
          // Keep ink eyes, lashes & rosy cheek blushes crisp and legible in Twilight as well as bright eras
          vec3 faceRgb = mix(faceSample.rgb, faceSample.rgb * uNightTint, uNightMix * 0.28);
          finalCol = mix(finalCol, faceRgb, faceSample.a);
        }

        // Real-time Ep 10-12 warm amber lantern glow across Yumi's cloak, dress, hat, and face
        if (uLanternIntensity > 0.01) {
          vec3 toLantern = uLanternPos - vWorldPos;
          float lDist = length(toLantern);
          float att = 1.0 / (1.0 + 0.24 * lDist * lDist);
          float lNdl = max(0.22, dot(normalize(vWorldNormal), normalize(toLantern)) * 0.55 + 0.45);
          float glow = clamp(att * lNdl * uLanternIntensity * 0.58, 0.0, 0.62);
          finalCol = finalCol + uLanternColor * glow * 0.46;
        }

        gl_FragColor = vec4(finalCol, 1.0);
        #include <tonemapping_fragment>
        ${COLOR_SPACE_INCLUDE}
      }
    `,
  });
}

function createOutlineMaterial(
  outlineHex: string,
  thickness = 0.0145
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: new THREE.Color(outlineHex) },
      uThickness: { value: thickness },
    },
    vertexShader: /* glsl */ `
      uniform float uThickness;
      void main() {
        vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
        float viewDist = max(0.5, length(mvPos.xyz));
        // Gentle zoom-distance pen compensation so ink weight reads consistently close-up & wide
        float penScale = clamp(pow(viewDist / 5.6, 0.40), 0.76, 1.46);
        vec3 displaced = position + normalize(normal) * (uThickness * penScale);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(displaced, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uColor;
      void main() {
        gl_FragColor = vec4(uColor, 1.0);
        #include <tonemapping_fragment>
        ${COLOR_SPACE_INCLUDE}
      }
    `,
    side: THREE.BackSide,
    depthWrite: true,
  });
}

function ensureDummyFaceUv(geo: THREE.BufferGeometry): THREE.BufferGeometry {
  if (!geo.getAttribute('aFaceUv')) {
    const count = geo.getAttribute('position').count;
    const arr = new Float32Array(count * 2);
    arr.fill(-1);
    geo.setAttribute('aFaceUv', new THREE.BufferAttribute(arr, 2));
  }
  return geo;
}

function createFacetedAndOutlinePair(
  smoothGeo: THREE.BufferGeometry,
  celMat: THREE.Material,
  outlineMat: THREE.Material
): THREE.Group {
  const g = new THREE.Group();
  const flatGeo = smoothGeo.index ? smoothGeo.toNonIndexed() : smoothGeo.clone();
  flatGeo.computeVertexNormals();
  ensureDummyFaceUv(flatGeo);
  g.add(new THREE.Mesh(flatGeo, celMat), new THREE.Mesh(smoothGeo, outlineMat));
  return g;
}

function headProfileRadius(u: number): number {
  const t = (u - 0.5) * 2.0;
  const rSphere = Math.sqrt(maxZero(1.0 - t * t));
  let r = Math.pow(rSphere, 0.85) * 0.296;
  // Softly rounded chibi jaw & chin matching left turnaround sheet
  if (u < 0.28) {
    const k = u / 0.28;
    r *= 0.80 + 0.20 * Math.pow(k, 0.82);
  }
  return r;
}

function evalHeadSurface(
  u: number,
  phi: number,
  radialOffset = 0
): THREE.Vector3 {
  const localY = u * 0.58;
  const r = headProfileRadius(u) + radialOffset;
  const rx = r * 1.04;
  let rz = r * 0.95;
  const frontFactor = maxZero(Math.cos(phi));
  rz = rz * (1.0 - 0.045 * Math.pow(frontFactor, 2.0) * Math.sin(u * Math.PI));
  return new THREE.Vector3(Math.sin(phi) * rx, localY, Math.cos(phi) * rz);
}

function buildInnerHeadGeometry(segU = 10, segPhi = 16): THREE.BufferGeometry {
  const uMin = 0.04;
  const uMax = 0.84;
  const phiMax = 0.82;

  const positions: number[] = [];
  const uvs: number[] = [];
  const faceUvs: number[] = [];
  const indices: number[] = [];

  for (let iu = 0; iu <= segU; iu++) {
    const u = iu / segU;
    const faceV = (u - uMin) / (uMax - uMin);
    for (let ip = 0; ip <= segPhi; ip++) {
      const v = ip / segPhi;
      const phi = (v - 0.5) * Math.PI * 2;
      const p = evalHeadSurface(u, phi, 0);
      positions.push(p.x, p.y, p.z);
      uvs.push(v, u);
      const faceU = (phi / phiMax) * 0.5 + 0.5;
      faceUvs.push(faceU, faceV);
    }
  }

  const stride = segPhi + 1;
  for (let iu = 0; iu < segU; iu++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = iu * stride + ip;
      const b = a + 1;
      const c = (iu + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aFaceUv', new THREE.Float32BufferAttribute(faceUvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function bobHemLocalY(phi: number): number {
  const absP = Math.abs(phi);
  const bangEdge = 0.70;
  const trans = 0.08;

  // Exact straight horizontal bangs with 2 crisp medium symmetrical V-notches (Left reference!)
  let bangY = 0.408;
  for (const nc of [-0.26, 0.26]) {
    const d = Math.abs(phi - nc);
    const hw = 0.092;
    if (d < hw) {
      bangY += 0.084 * (1.0 - d / hw);
    }
  }

  // Side & back bob hem ends neatly right above the cozy cream collar
  const backTilt = maxZero(-Math.cos(phi));
  const sideHemY = 0.022 + backTilt * 0.018;
  if (absP <= bangEdge) return bangY;
  if (absP >= bangEdge + trans) return sideHemY;

  const s = (absP - bangEdge) / trans;
  const smooth = s * s * (3 - 2 * s);
  return lerp(bangY, sideHemY, smooth);
}

// Non-uniform phi vertices: exact crisp V-notch peaks in front + smooth low-poly dome quads around sides & back!
const BOB_PHI_SAMPLES: readonly number[] = [
  -Math.PI, -2.74, -2.32, -1.90, -1.48, -1.08, -0.78, -0.70,
  -0.352, -0.26, -0.168, 0.0, 0.168, 0.26, 0.352,
  0.70, 0.78, 1.08, 1.48, 1.90, 2.32, 2.74, Math.PI,
];

/**
 * True C1-continuous spherical-dome crown + inward-hugging tapered lower bob (MATCHES LEFT REFERENCE 1:1!):
 * Uses exact circular/spherical cross-section `sqrt(1 - cosTheta^2)` above equator with cosine-spaced
 * vertical rings (`segT = 12`) so the crown is a plump, smooth-arched semicircular dome (ZERO pyramid peak,
 * ZERO temple shear!).
 */
function evalBobHairPoint(t: number, phi: number, isInner: boolean): THREE.Vector3 {
  const domeCenterY = 0.330;
  const domeR = 0.372;
  const domeRY = 0.342;
  const crownY = domeCenterY + domeRY; // 0.672
  const thickness = 0.022;
  const hemY = bobHemLocalY(phi);
  const localY = lerp(crownY, hemY, t);

  let rOuter: number;
  if (localY >= domeCenterY) {
    const cosTheta = clamp((localY - domeCenterY) / domeRY, 0, 0.9985);
    rOuter = Math.max(0.014, domeR * Math.sqrt(Math.max(0, 1.0 - cosTheta * cosTheta)));
  } else {
    const uLower = clamp((domeCenterY - localY) / (domeCenterY - 0.02), 0, 1);
    rOuter = domeR * (1.0 - 0.32 * Math.pow(uLower, 1.32));
  }

  const rx = rOuter * 1.03;
  const rzBase = rOuter * 0.97;

  const frontF = maxZero(Math.cos(phi));
  const uHead = clamp(localY / 0.58, 0, 1);
  const headZ = evalHeadSurface(uHead, phi, 0).z;
  const snugZ = frontF > 0.35 ? headZ / Math.max(0.25, Math.cos(phi)) + 0.022 : rzBase;
  const bangMask =
    Math.pow(frontF, 2.4) *
    clamp((localY - 0.34) / 0.10, 0, 1) *
    (1.0 - clamp((localY - 0.58) / 0.11, 0, 1));
  const rz = lerp(rzBase, Math.min(rzBase, snugZ), bangMask);

  const inset = isInner
    ? thickness * Math.sin(clamp(t * 2.2, 0, 1) * (Math.PI * 0.5))
    : 0;

  return new THREE.Vector3(
    Math.sin(phi) * Math.max(0.008, rx - inset),
    isInner && t < 0.03 ? localY - 0.010 : localY,
    Math.cos(phi) * Math.max(0.008, rz - inset)
  );
}

function buildBobRingTs(segT: number): number[] {
  const out: number[] = [];
  for (let it = 0; it <= segT; it++) {
    const u = it / segT;
    // Cosine spacing bunches rings smoothly near the top crown so the dome reads plump & round!
    out.push(1.0 - Math.cos(u * Math.PI * 0.5));
  }
  return out;
}

export function buildHuggingBobHairGeometry(segT = 12): THREE.BufferGeometry {
  const segPhi = BOB_PHI_SAMPLES.length - 1;
  const tVals = buildBobRingTs(segT);
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;
  const crownY = 0.330 + 0.342; // Matches domeCenterY + domeRY in evalBobHairPoint (0.672)

  for (let it = 0; it <= segT; it++) {
    const t = tVals[it];
    for (let ip = 0; ip <= segPhi; ip++) {
      const phi = BOB_PHI_SAMPLES[ip];
      const pf = (phi / (Math.PI * 2)) + 0.5;
      const p = evalBobHairPoint(t, phi, false);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, t);
    }
  }
  const innerOffset = (segT + 1) * stride;
  for (let it = 0; it <= segT; it++) {
    const t = tVals[it];
    for (let ip = 0; ip <= segPhi; ip++) {
      const phi = BOB_PHI_SAMPLES[ip];
      const pf = (phi / (Math.PI * 2)) + 0.5;
      const p = evalBobHairPoint(t, phi, true);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, t);
    }
  }

  // Seal the central crown pole completely (eliminates the small circular hole at top center!)
  const outerCrownApexIdx = positions.length / 3;
  positions.push(0, crownY + 0.0012, 0);
  uvs.push(0.5, 0);

  const innerCrownApexIdx = positions.length / 3;
  positions.push(0, crownY - 0.0108, 0);
  uvs.push(0.5, 0);

  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(outerCrownApexIdx, ip, ip + 1);
  }
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(innerCrownApexIdx, innerOffset + ip + 1, innerOffset + ip);
  }

  for (let it = 0; it < segT; it++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = it * stride + ip;
      const b = a + 1;
      const c = (it + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, c, d);
      indices.push(a, d, b);
    }
  }
  for (let it = 0; it < segT; it++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = innerOffset + it * stride + ip;
      const b = a + 1;
      const c = innerOffset + (it + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, d, c);
      indices.push(a, b, d);
    }
  }
  const oHem = segT * stride;
  const iHem = innerOffset + segT * stride;
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(oHem + ip, iHem + ip, iHem + ip + 1);
    indices.push(oHem + ip, iHem + ip + 1, oHem + ip + 1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

/**
 * Dedicated OUTER-ONLY smooth silhouette geometry for the hair ink outline:
 * Never includes the inner hair shell and caps the crown smoothly with a single
 * outward-facing (+Y) dome pole, eliminating both the crown gap and spider-web lines!
 */
export function buildBobHairOutlineGeometry(segT = 12): THREE.BufferGeometry {
  const segPhi = BOB_PHI_SAMPLES.length - 1;
  const tVals = buildBobRingTs(segT);
  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;
  const crownY = 0.330 + 0.342;

  for (let it = 0; it <= segT; it++) {
    const t = tVals[it];
    for (let ip = 0; ip <= segPhi; ip++) {
      const phi = BOB_PHI_SAMPLES[ip];
      const pf = (phi / (Math.PI * 2)) + 0.5;
      const p = evalBobHairPoint(t, phi, false);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, t);
    }
  }

  const outerCrownApexIdx = positions.length / 3;
  positions.push(0, crownY + 0.0012, 0);
  uvs.push(0.5, 0);
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(outerCrownApexIdx, ip, ip + 1);
  }

  for (let it = 0; it < segT; it++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = it * stride + ip;
      const b = a + 1;
      const c = (it + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, c, d);
      indices.push(a, d, b);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

/**
 * Crisp dark sculpted triangular hair-strand pleats strictly on the BACK of Yumi's bob
 * (exact match to the Back turnaround sheet — zero stray slits on front/cheek hair!).
 */
function buildBobCreaseLinesGroup(): THREE.Group {
  const g = new THREE.Group();
  g.name = 'mi_bob_creases';
  const creaseMat = new THREE.MeshBasicMaterial({
    color: BASE_PALETTE.outline,
    side: THREE.DoubleSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });

  // 4 back tapered vertical pleats strictly behind the head
  const angles: ReadonlyArray<{ phi: number; heightFrac: number; width: number }> = [
    { phi: Math.PI - 0.42, heightFrac: 0.34, width: 0.015 },
    { phi: Math.PI + 0.42, heightFrac: 0.34, width: 0.015 },
    { phi: Math.PI - 0.98, heightFrac: 0.30, width: 0.014 },
    { phi: Math.PI + 0.98, heightFrac: 0.30, width: 0.014 },
  ];

  for (let i = 0; i < angles.length; i++) {
    const { phi, heightFrac, width } = angles[i];
    const pBot = evalBobHairPoint(1.0, phi, false);
    const pMid = evalBobHairPoint(1.0 - heightFrac * 0.5, phi, false);
    const pTop = evalBobHairPoint(1.0 - heightFrac, phi, false);
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    const tx = cosP;
    const tz = -sinP;
    const push = 0.006;

    const verts = new Float32Array([
      pBot.x + sinP * push - tx * width, pBot.y, pBot.z + cosP * push - tz * width,
      pBot.x + sinP * push + tx * width, pBot.y, pBot.z + cosP * push + tz * width,
      pMid.x + sinP * push + tx * (width * 0.52), pMid.y, pMid.z + cosP * push + tz * (width * 0.52),
      pMid.x + sinP * push - tx * (width * 0.52), pMid.y, pMid.z + cosP * push - tz * (width * 0.52),
      pTop.x + sinP * push, pTop.y, pTop.z + cosP * push,
    ]);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.setIndex([0, 1, 2, 0, 2, 3, 3, 2, 4]);
    geo.computeVertexNormals();
    g.add(new THREE.Mesh(geo, creaseMat));
  }
  return g;
}

function dressRadiusAtY(y: number): number {
  const u = clamp(y / 0.73, 0, 1);
  // Subtle pinched upper torso flaring smoothly into wide crisp A-line skirt
  const flare = Math.pow(1.0 - u, 1.15);
  return lerp(0.21, 0.495, flare);
}

function buildFacetedDressGeometry(): THREE.LatheGeometry {
  const pts: THREE.Vector2[] = [new THREE.Vector2(0.001, 0.01)];
  const steps = 6;
  for (let i = 0; i <= steps; i++) {
    const y = lerp(0.01, 0.73, i / steps);
    pts.push(new THREE.Vector2(dressRadiusAtY(y), y));
  }
  pts.push(new THREE.Vector2(0.001, 0.73));
  return new THREE.LatheGeometry(pts, 10);
}

function buildFacetedSplitCloakGeometry(segY = 6, segPhi = 10): THREE.BufferGeometry {
  // Ends cleanly at yMin = 0.13 so the bold burgundy under-dress band shows all around the bottom!
  const yMin = 0.13;
  const yMax = 0.735;
  const cloakThickness = 0.022;

  function evalCloak(iyFrac: number, ipFrac: number, isInner: boolean): THREE.Vector3 {
    const y = lerp(yMin, yMax, iyFrac);
    const halfGap = lerp(0.54, 0.20, iyFrac);
    const phi = lerp(halfGap, Math.PI * 2 - halfGap, ipFrac);
    const rBase = dressRadiusAtY(y) + 0.022;
    const r = isInner ? rBase - cloakThickness : rBase;
    return new THREE.Vector3(Math.sin(phi) * r, y, Math.cos(phi) * r);
  }

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;

  for (let iy = 0; iy <= segY; iy++) {
    const yf = iy / segY;
    for (let ip = 0; ip <= segPhi; ip++) {
      const pf = ip / segPhi;
      const p = evalCloak(yf, pf, false);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, yf);
    }
  }
  const innerOffset = (segY + 1) * stride;
  for (let iy = 0; iy <= segY; iy++) {
    const yf = iy / segY;
    for (let ip = 0; ip <= segPhi; ip++) {
      const pf = ip / segPhi;
      const p = evalCloak(yf, pf, true);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, yf);
    }
  }

  for (let iy = 0; iy < segY; iy++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = iy * stride + ip;
      const b = a + 1;
      const c = (iy + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }
  for (let iy = 0; iy < segY; iy++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = innerOffset + iy * stride + ip;
      const b = a + 1;
      const c = innerOffset + (iy + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, d, b);
      indices.push(a, c, d);
    }
  }
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(ip, innerOffset + ip + 1, innerOffset + ip);
    indices.push(ip, ip + 1, innerOffset + ip + 1);
  }
  const topO = segY * stride;
  const topI = innerOffset + segY * stride;
  for (let ip = 0; ip < segPhi; ip++) {
    indices.push(topO + ip, topI + ip, topI + ip + 1);
    indices.push(topO + ip, topI + ip + 1, topO + ip + 1);
  }
  for (let iy = 0; iy < segY; iy++) {
    const o0 = iy * stride;
    const o1 = (iy + 1) * stride;
    const i0 = innerOffset + iy * stride;
    const i1 = innerOffset + (iy + 1) * stride;
    indices.push(o0, i0, i1);
    indices.push(o0, i1, o1);

    const ro0 = iy * stride + segPhi;
    const ro1 = (iy + 1) * stride + segPhi;
    const ri0 = innerOffset + iy * stride + segPhi;
    const ri1 = innerOffset + (iy + 1) * stride + segPhi;
    indices.push(ro0, ri1, ri0);
    indices.push(ro0, ro1, ri1);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function buildSmoothShawlCollarGeometry(segSa = 8, segPhi = 14): THREE.BufferGeometry {
  // Cozy rounded-faceted cream shawl collar hugging neatly around shoulders (Left turnaround!)
  const gap = 0.28;

  function evalCollar(sa: number, phi: number): THREE.Vector3 {
    const tipDist = Math.min(Math.abs(phi - gap), Math.abs(Math.PI * 2 - gap - phi));
    const tipTaper = clamp(0.55 + tipDist * 1.3, 0.55, 1.0);
    const dr = Math.cos(sa) * 0.062 * tipTaper;
    const dy = Math.sin(sa) * 0.044 * tipTaper - dr * 0.16;
    const rx = 0.222 + dr;
    const rz = 0.210 + dr;
    const frontDip = maxZero(Math.cos(phi)) * 0.022;
    return new THREE.Vector3(
      Math.sin(phi) * rx,
      0.732 + dy - frontDip,
      Math.cos(phi) * rz
    );
  }

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  const stride = segPhi + 1;

  for (let isa = 0; isa <= segSa; isa++) {
    const saf = isa / segSa;
    const sa = saf * Math.PI * 2;
    for (let ip = 0; ip <= segPhi; ip++) {
      const pf = ip / segPhi;
      const phi = lerp(gap, Math.PI * 2 - gap, pf);
      const p = evalCollar(sa, phi);
      positions.push(p.x, p.y, p.z);
      uvs.push(pf, saf);
    }
  }

  for (let isa = 0; isa < segSa; isa++) {
    for (let ip = 0; ip < segPhi; ip++) {
      const a = isa * stride + ip;
      const b = a + 1;
      const c = (isa + 1) * stride + ip;
      const d = c + 1;
      indices.push(a, b, d);
      indices.push(a, d, c);
    }
  }

  const leftCenterIdx = positions.length / 3;
  const lc = evalCollar(0, gap);
  const lcIn = evalCollar(Math.PI, gap);
  positions.push((lc.x + lcIn.x) * 0.5, (lc.y + lcIn.y) * 0.5, (lc.z + lcIn.z) * 0.5);
  uvs.push(0, 0.5);

  const rightCenterIdx = positions.length / 3;
  const rc = evalCollar(0, Math.PI * 2 - gap);
  const rcIn = evalCollar(Math.PI, Math.PI * 2 - gap);
  positions.push((rc.x + rcIn.x) * 0.5, (rc.y + rcIn.y) * 0.5, (rc.z + rcIn.z) * 0.5);
  uvs.push(1, 0.5);

  for (let isa = 0; isa < segSa; isa++) {
    indices.push(leftCenterIdx, (isa + 1) * stride, isa * stride);
    indices.push(rightCenterIdx, isa * stride + segPhi, (isa + 1) * stride + segPhi);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return ensureDummyFaceUv(geo);
}

function buildWideBrimSunHatGroup(
  hatMat: THREE.Material,
  ribbonMat: THREE.Material,
  outlineMat: THREE.Material,
  fineOutlineMat: THREE.Material
): THREE.Group {
  const g = new THREE.Group();
  g.name = 'mi_sunhat';

  const brimPts: THREE.Vector2[] = [
    new THREE.Vector2(0.001, 0.21),
    new THREE.Vector2(0.18, 0.205),
    new THREE.Vector2(0.26, 0.175),
    new THREE.Vector2(0.285, 0.065),
    new THREE.Vector2(0.30, 0.028),
    new THREE.Vector2(0.43, 0.015),
    new THREE.Vector2(0.515, -0.025),
    new THREE.Vector2(0.510, -0.048),
    new THREE.Vector2(0.40, -0.005),
    new THREE.Vector2(0.26, 0.015),
  ];
  const hatGeo = new THREE.LatheGeometry(brimPts, 16);
  g.add(createFacetedAndOutlinePair(hatGeo, hatMat, outlineMat));

  const bandGeo = ensureDummyFaceUv(new THREE.CylinderGeometry(0.288, 0.304, 0.050, 16));
  const bandMesh = new THREE.Mesh(bandGeo, ribbonMat);
  bandMesh.position.y = 0.056;
  const bandOut = new THREE.Mesh(bandGeo, fineOutlineMat);
  bandOut.position.copy(bandMesh.position);
  g.add(bandMesh, bandOut);

  const knotGeo = ensureDummyFaceUv(new THREE.SphereGeometry(0.036, 8, 6));
  const knot = new THREE.Mesh(knotGeo, ribbonMat);
  knot.position.set(0, 0.048, -0.305);
  const knotOut = new THREE.Mesh(knotGeo, fineOutlineMat);
  knotOut.position.copy(knot.position);
  g.add(knot, knotOut);

  const loopGeo = ensureDummyFaceUv(new THREE.BoxGeometry(0.085, 0.048, 0.022));
  for (const side of [-1, 1]) {
    const loop = new THREE.Mesh(loopGeo, ribbonMat);
    loop.position.set(side * 0.062, 0.052, -0.305);
    loop.rotation.set(0, -side * 0.22, -side * 0.18);
    const loopOut = new THREE.Mesh(loopGeo, fineOutlineMat);
    loopOut.position.copy(loop.position);
    loopOut.rotation.copy(loop.rotation);
    g.add(loop, loopOut);
  }

  const tailGeo = ensureDummyFaceUv(new THREE.BoxGeometry(0.048, 0.32, 0.014));
  for (const side of [-1, 1]) {
    const tail = new THREE.Mesh(tailGeo, ribbonMat);
    tail.position.set(side * 0.056, -0.115, -0.355);
    tail.rotation.set(0.20, side * 0.10, side * 0.14);
    const tailOut = new THREE.Mesh(tailGeo, fineOutlineMat);
    tailOut.position.copy(tail.position);
    tailOut.rotation.copy(tail.rotation);
    g.add(tail, tailOut);
  }

  return g;
}

function buildBeretGroup(
  hatMat: THREE.Material,
  outlineMat: THREE.Material,
  fineOutlineMat: THREE.Material
): THREE.Group {
  const g = new THREE.Group();
  g.name = 'mi_beret';
  const beretCapGeo = new THREE.SphereGeometry(0.24, 14, 10);
  beretCapGeo.scale(1.14, 0.35, 1.06);
  g.add(createFacetedAndOutlinePair(beretCapGeo, hatMat, outlineMat));

  const stemGeo = ensureDummyFaceUv(new THREE.CylinderGeometry(0.012, 0.015, 0.06, 6));
  const stem = new THREE.Mesh(stemGeo, hatMat);
  stem.position.set(0, 0.09, 0);
  stem.rotation.z = -0.15;
  const stemOut = new THREE.Mesh(stemGeo, fineOutlineMat);
  stemOut.position.copy(stem.position);
  stemOut.rotation.copy(stem.rotation);
  g.add(stem, stemOut);
  return g;
}

/**
 * Cute tiny dangling legs & dark shoes shown cleanly beneath her skirt when
 * sitting on the wooden park bench (matches Ep 6 04:25 & Ep 8 05:08!).
 */
function buildSittingLegsGroup(
  outlineMat: THREE.Material
): { group: THREE.Group; leftLeg: THREE.Group; rightLeg: THREE.Group } {
  const group = new THREE.Group();
  group.name = 'mi_sitting_legs';
  group.visible = false;

  const legMat = new THREE.MeshBasicMaterial({ color: '#463f54' });
  const shoeMat = new THREE.MeshBasicMaterial({ color: '#2b2633' });
  const legGeo = new THREE.CylinderGeometry(0.022, 0.019, 0.24, 8);
  const shoeGeo = new THREE.SphereGeometry(0.044, 10, 8);
  shoeGeo.scale(0.88, 0.65, 1.32);

  const makeLeg = (x: number): THREE.Group => {
    const pivot = new THREE.Group();
    pivot.position.set(x, 0.08, 0.14);
    const calf = new THREE.Mesh(legGeo, legMat);
    calf.position.set(0, -0.11, 0);
    const calfOut = new THREE.Mesh(legGeo, outlineMat);
    calfOut.position.copy(calf.position);

    const shoe = new THREE.Mesh(shoeGeo, shoeMat);
    shoe.position.set(0, -0.23, 0.022);
    const shoeOut = new THREE.Mesh(shoeGeo, outlineMat);
    shoeOut.position.copy(shoe.position);
    pivot.add(calf, calfOut, shoe, shoeOut);
    return pivot;
  };

  const leftLeg = makeLeg(-0.115);
  const rightLeg = makeLeg(0.115);
  group.add(leftLeg, rightLeg);
  return { group, leftLeg, rightLeg };
}

/**
 * High-Detail, Big & Soulful 512x512 Project Carousel Face Renderer (v6).
 */
class MiFaceCanvas {
  public readonly canvas: HTMLCanvasElement;
  public readonly ctx: CanvasRenderingContext2D;
  public readonly texture: THREE.CanvasTexture;
  private lastDrawKey = '';
  private readonly morphState: CarouselFaceMorphState = createCarouselFaceMorphState();
  private readonly morphTargets: CarouselFaceMorphTargets = {
    lidDropL: 0,
    lidDropR: 0,
    lidTiltL: 0,
    lidTiltR: 0,
    lashLiftL: 0,
    lashLiftR: 0,
    eyeScaleY: 1,
    smugPupilX: 1,
    speakMouthOpen: 0,
    blushAlpha: 0.58,
    blinkClosed: 0,
    isSharpTransition: false,
  };

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 512;
    this.canvas.height = 512;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('MiFaceCanvas: 2D context unavailable');
    this.ctx = ctx;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
  }

  public render(params: {
    emotion: string;
    inkHex: string;
    eyeDartX: number;
    eyeDartY: number;
    eyelidDroop: number;
    eyeSquintHappy: number;
    browTilt: number;
    mouthCurve: number;
    mouthOpen: number;
    speakOpen: number;
    blushIntensity: number;
    blinkClosed: number;
    rigView?: ExpressionRigRenderView;
    carouselMode?: boolean;
    secondaryEmotion?: string;
    secondaryWeight?: number;
    isDizzy?: boolean;
    isPeeking?: boolean;
    isCheering?: boolean;
    dt?: number;
    gazeLidDrop?: number;
    gazeLashLiftPx?: number;
    gazeEyeScaleY?: number;
    leftRxScale?: number;
    rightRxScale?: number;
    speakLashLiftPx?: number;
  }): void {
    // Always render Yumi's authentic Project Carousel face (ZERO white pupil dots, ZERO floating grey eyebrows!)
    this.renderCarouselFace(params);
    return;

    const key = [
      params.emotion,
      Math.round(params.eyeDartX * 30),
      Math.round(params.eyeDartY * 30),
      Math.round(params.eyeSquintHappy * 12),
      Math.round(params.mouthCurve * 12),
      Math.round(params.mouthOpen * 16),
      Math.round(params.speakOpen * 16),
      Math.round(params.blushIntensity * 16),
      Math.round(params.blinkClosed * 10),
    ].join('|');

    if (key === this.lastDrawKey) return;
    this.lastDrawKey = key;

    const ctx = this.ctx;
    const W = 512;
    const H = 512;
    ctx.clearRect(0, 0, W, H);

    // Soft warm chin depth
    const chinGrad = ctx.createLinearGradient(0, 360, 0, 512);
    chinGrad.addColorStop(0, 'rgba(184, 160, 138, 0.0)');
    chinGrad.addColorStop(0.55, 'rgba(184, 160, 138, 0.11)');
    chinGrad.addColorStop(1, 'rgba(184, 160, 138, 0.17)');
    ctx.fillStyle = chinGrad;
    ctx.fillRect(0, 360, W, 152);

    const emo = (params.emotion || 'neutral').toLowerCase();
    const gx = clamp(params.eyeDartX, -1, 1) * 22;
    const gy = clamp(params.eyeDartY, -1, 1) * 14;

    const eyeSpan = 108;
    const eyeY = 276 + gy;
    const leftX = W * 0.5 - eyeSpan + gx;
    const rightX = W * 0.5 + eyeSpan + gx;

    // Signature resting states always stay in her open big-oval + kissed-lash default
    const isDefaultResting =
      emo === 'neutral' ||
      emo === 'content' ||
      emo === 'cozy' ||
      emo === 'focused' ||
      emo === 'exploring' ||
      emo === 'investigating';

    const isDeepSleep = emo === 'sleepy_drowsy';
    const isHeavySleepy = emo === 'sleepy';
    const isGiddy = emo === 'joyful_giddy';
    const isTender = emo === 'tender';
    const isHappyArc =
      !isDefaultResting &&
      (emo === 'happy' || isTender || params.eyeSquintHappy > 0.86);
    const isAweSparkle = emo === 'awe_struck' || emo === 'surprised';
    const isStartled = emo === 'startled';
    const isCurious = emo === 'curious';
    const isConfused = emo === 'confused' || emo === 'restless';
    const isShy = emo === 'shy' || emo === 'bashful_flustered';
    const isFlustered = emo === 'bashful_flustered';
    const isSmug = emo === 'smug';
    const isMischievous = emo === 'mischievous';
    const isAnnoyed = emo === 'annoyed';
    const isPouty = emo === 'pouty' || emo === 'sulky';
    const isSad = emo === 'sad' || emo === 'lonely';
    const isWistful = emo === 'wistful';

    // Soft pastel peach-pink cheek blushes
    const baseBlush = isFlustered
      ? 0.72
      : isShy
      ? 0.60
      : isGiddy || isHappyArc || isTender
      ? 0.46
      : isPouty
      ? 0.40
      : 0.28;
    const blushAlpha = clamp(Math.max(baseBlush, params.blushIntensity * 0.58), 0.20, 0.74);
    const showBlushLines = isShy || isFlustered || isGiddy || params.blushIntensity > 0.76;
    this.drawBlush(leftX - 32, eyeY + 72, blushAlpha, showBlushLines);
    this.drawBlush(rightX + 32, eyeY + 72, blushAlpha, showBlushLines);

    const ink = '#23202c';
    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const sides: Array<{ x: number; sign: number }> = [
      { x: leftX, sign: 1 },  // +sign = inner (toward nose), -sign = outer (toward cheek)
      { x: rightX, sign: -1 },
    ];

    // Gently top-connected curved lash arch:
    // Kisses the top crown of the oval (-63) while staying crisp & airy along both sides
    const drawKissedLash = (cx: number, cy: number, sign: number, liftY = 0) => {
      ctx.strokeStyle = ink;
      ctx.lineWidth = 8.5;
      ctx.beginPath();
      ctx.moveTo(cx + sign * 39, cy - 46 + liftY);
      ctx.quadraticCurveTo(cx + sign * 2, cy - 74 + liftY, cx - sign * 34, cy - 64 + liftY);
      ctx.quadraticCurveTo(cx - sign * 48, cy - 62 + liftY, cx - sign * 61, cy - 70 + liftY);
      ctx.stroke();
    };

    // Half-lidded eye clipped cleanly below a straight/angled bar
    const drawHalfLidEye = (
      cx: number,
      cy: number,
      sign: number,
      rx: number,
      ry: number,
      dropFrac: number,
      tiltRad: number,
      withTearShine = false
    ) => {
      const lidY = cy - ry + dropFrac * (ry * 2.0);
      ctx.save();
      ctx.translate(cx, lidY);
      ctx.rotate(tiltRad * sign);

      ctx.save();
      ctx.beginPath();
      ctx.rect(-rx - 30, 0, (rx + 30) * 2, ry * 2.5);
      ctx.clip();
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.ellipse(0, cy - lidY, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();

      if (withTearShine) {
        ctx.fillStyle = 'rgba(255, 253, 248, 0.86)';
        ctx.beginPath();
        ctx.ellipse(-rx * 0.24, cy - lidY + ry * 0.42, 7.5, 5.5, 0.15, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      ctx.strokeStyle = ink;
      ctx.lineWidth = 10.5;
      ctx.beginPath();
      ctx.moveTo(-rx - 14, 0);
      ctx.lineTo(rx + 14, 0);
      ctx.stroke();
      ctx.restore();
    };

    if (params.blinkClosed > 0.5 || isDeepSleep) {
      // Crisp closed horizontal blink / deep sleep dashes
      ctx.lineWidth = 10.0;
      for (const s of sides) {
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * 34, eyeY + 14);
        ctx.quadraticCurveTo(s.x, eyeY + 19, s.x - s.sign * 38, eyeY + 12);
        ctx.stroke();
      }
    } else if (isGiddy) {
      // Extra-joyful high curved happy crescents + cute outer sparkles
      ctx.lineWidth = 12.5;
      for (const s of sides) {
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * 36, eyeY + 18);
        ctx.quadraticCurveTo(s.x, eyeY - 34, s.x - s.sign * 38, eyeY + 16);
        ctx.stroke();
      }
      this.drawTinyStar(leftX - 54, eyeY - 34, 11, '#fff9ec');
      this.drawTinyStar(rightX + 54, eyeY - 34, 11, '#fff9ec');
    } else if (isHappyArc) {
      // Warm smooth upward crescents (∩ ∩); tender is slightly softer & gentler
      ctx.lineWidth = isTender ? 10.5 : 11.5;
      const archPeak = isTender ? -20 : -26;
      for (const s of sides) {
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * 36, eyeY + 16);
        ctx.quadraticCurveTo(s.x, eyeY + archPeak, s.x - s.sign * 38, eyeY + 14);
        ctx.stroke();
      }
    } else if (isAweSparkle) {
      // Big sparkling awe / surprised ovals with twin highlights + outer stars
      const rx = 43;
      const ry = 64;
      for (const s of sides) {
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.ellipse(s.x, eyeY, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.ellipse(s.x - 12, eyeY - 17, 11, 16, -0.15, 0, Math.PI * 2);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(s.x + 14, eyeY + 24, 6.0, 0, Math.PI * 2);
        ctx.fill();
      }
      this.drawTinyStar(leftX - 52, eyeY - 48, 10, '#fff9ec');
      this.drawTinyStar(rightX + 52, eyeY - 48, 10, '#fff9ec');
    } else if (isStartled) {
      // Wide startled ovals with connected lifted lashes + crisp catchlight dot
      const rx = 42;
      const ry = 67;
      for (const s of sides) {
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.ellipse(s.x, eyeY, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.arc(s.x - 10, eyeY - 18, 7.5, 0, Math.PI * 2);
        ctx.fill();

        drawKissedLash(s.x, eyeY, s.sign, -4);
      }
    } else if (isCurious) {
      // Curious look: symmetrical big ovals + bright glint + neatly connected lashes
      const rx = 43;
      const ry = 63;
      for (const s of sides) {
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.ellipse(s.x, eyeY, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.arc(s.x - 11, eyeY - 16, 6.8, 0, Math.PI * 2);
        ctx.fill();

        drawKissedLash(s.x, eyeY, s.sign, 0);
      }
    } else if (isConfused) {
      // Asymmetric puzzled look: one wide oval with connected lash, one slight squint
      const rx = 42;
      const ry = 60;
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.ellipse(leftX, eyeY, rx, ry + 2, 0, 0, Math.PI * 2);
      ctx.fill();
      drawKissedLash(leftX, eyeY, 1, -2);

      drawHalfLidEye(rightX, eyeY, -1, rx, ry, 0.36, 0.14);
    } else if (isShy) {
      // Shy / bashful: big ovals glancing gently aside & down with soft kissed lashes
      const rx = 42;
      const ry = 61;
      const shyShiftX = isFlustered ? 12 : 8;
      const shyShiftY = 6;
      for (const s of sides) {
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.ellipse(s.x + shyShiftX, eyeY + shyShiftY, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        if (isFlustered) {
          ctx.fillStyle = '#fffdf8';
          ctx.beginPath();
          ctx.arc(s.x + shyShiftX - 10, eyeY + shyShiftY - 14, 7.0, 0, Math.PI * 2);
          ctx.fill();
        }
        drawKissedLash(s.x + shyShiftX * 0.5, eyeY + shyShiftY * 0.5, s.sign, 2);
      }
    } else if (isHeavySleepy) {
      // Heavy drowsy low lids
      for (const s of sides) {
        drawHalfLidEye(s.x, eyeY, s.sign, 42, 56, 0.60, -0.04);
      }
    } else if (isAnnoyed || isPouty) {
      // Sharp inward-slanted lids (\ /)
      for (const s of sides) {
        drawHalfLidEye(s.x, eyeY, s.sign, 42, 58, isPouty ? 0.40 : 0.44, isPouty ? 0.30 : 0.38);
      }
    } else if (isSad || isWistful) {
      // Outward-drooping sad / lonely / wistful lids (/ \) + subtle glossy tear sheen on sad/lonely
      for (const s of sides) {
        drawHalfLidEye(
          s.x,
          eyeY,
          s.sign,
          42,
          58,
          isWistful ? 0.34 : 0.44,
          isWistful ? -0.20 : -0.34,
          isSad
        );
      }
    } else if (isSmug || isMischievous) {
      // Flat horizontal half-lid (smug) or playful slightly cocked half-lid (mischievous)
      for (const s of sides) {
        const tilt = isMischievous ? (s.sign === 1 ? 0.12 : 0.0) : 0.0;
        drawHalfLidEye(s.x, eyeY, s.sign, 42, 58, 0.43, tilt);
      }
    } else {
      // SIGNATURE RESTING EXPRESSION (Neutral / Content / Cozy / Focused / Exploring / Investigating):
      // Big plump uncut vertical dark ovals + gently TOP-CONNECTED curved eyelash arch!
      const rx = 43;
      const ry = 63;
      for (const s of sides) {
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.ellipse(s.x, eyeY, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        drawKissedLash(s.x, eyeY, s.sign, 0);
      }
    }

    // Versatile Comic Mouth + Typewriter Speaking Lip-Sync
    const mouthX = W * 0.5 + gx * 0.34;
    const mouthY = 382 + gy * 0.36;
    const openAmt = Math.max(clamp(params.speakOpen, 0, 1), clamp(params.mouthOpen, 0, 1) * 0.65);

    ctx.strokeStyle = ink;
    ctx.lineWidth = 7.0;

    if (openAmt > 0.16) {
      // Crisp dark-ringed comic speaking 'o' / 'D'
      const mRx = lerp(11.0, 18.5, openAmt);
      const mRy = lerp(11.0, 19.0, openAmt);
      ctx.fillStyle = openAmt < 0.56 ? '#ece3d8' : '#c97886';
      ctx.lineWidth = openAmt < 0.56 ? 8.5 : 7.0;
      ctx.beginPath();
      if (openAmt < 0.58) {
        ctx.ellipse(mouthX, mouthY, mRx, mRy, 0, 0, Math.PI * 2);
      } else {
        ctx.moveTo(mouthX - mRx, mouthY - mRy * 0.35);
        ctx.lineTo(mouthX + mRx, mouthY - mRy * 0.35);
        ctx.quadraticCurveTo(mouthX + mRx, mouthY + mRy * 1.15, mouthX, mouthY + mRy * 1.15);
        ctx.quadraticCurveTo(mouthX - mRx, mouthY + mRy * 1.15, mouthX - mRx, mouthY - mRy * 0.35);
        ctx.closePath();
      }
      ctx.fill();
      ctx.stroke();
    } else if (isGiddy) {
      // Joyful open laughing 'D' mouth
      ctx.fillStyle = '#cf7f8d';
      ctx.lineWidth = 6.5;
      ctx.beginPath();
      ctx.moveTo(mouthX - 15, mouthY - 4);
      ctx.lineTo(mouthX + 15, mouthY - 4);
      ctx.quadraticCurveTo(mouthX + 15, mouthY + 16, mouthX, mouthY + 16);
      ctx.quadraticCurveTo(mouthX - 15, mouthY + 16, mouthX - 15, mouthY - 4);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (isStartled || isAweSparkle) {
      // Neat tiny open 'o' gasp
      ctx.fillStyle = '#ece3d8';
      ctx.lineWidth = 7.5;
      ctx.beginPath();
      ctx.ellipse(mouthX, mouthY, 9.0, 10.5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (isMischievous) {
      // Cute cheeky cat-mouth smirk (ω)
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 16, mouthY);
      ctx.quadraticCurveTo(mouthX - 8, mouthY + 10, mouthX, mouthY + 1);
      ctx.quadraticCurveTo(mouthX + 8, mouthY + 10, mouthX + 16, mouthY);
      ctx.stroke();
    } else if (isSmug) {
      // Lopsided smug smirk
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 10, mouthY + 2);
      ctx.quadraticCurveTo(mouthX + 2, mouthY + 5, mouthX + 13, mouthY - 4);
      ctx.stroke();
    } else if (isFlustered || isConfused) {
      // Cute little wavy mouth (~)
      ctx.lineWidth = 5.5;
      ctx.beginPath();
      ctx.moveTo(mouthX - 13, mouthY + 2);
      ctx.quadraticCurveTo(mouthX - 6, mouthY - 4, mouthX, mouthY + 2);
      ctx.quadraticCurveTo(mouthX + 6, mouthY + 8, mouthX + 13, mouthY + 2);
      ctx.stroke();
    } else if (isSad) {
      // Tiny downturned sad arc (︵)
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 11, mouthY + 6);
      ctx.quadraticCurveTo(mouthX, mouthY - 5, mouthX + 11, mouthY + 6);
      ctx.stroke();
    } else if (isPouty) {
      // Offset stubborn little pout
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 8, mouthY + 5);
      ctx.quadraticCurveTo(mouthX + 2, mouthY - 4, mouthX + 12, mouthY + 5);
      ctx.stroke();
    } else if (isAnnoyed) {
      // Small flat stern dash
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 10, mouthY + 2);
      ctx.lineTo(mouthX + 10, mouthY + 2);
      ctx.stroke();
    } else if (isWistful || isHeavySleepy) {
      // Soft quiet tiny dash
      ctx.lineWidth = 5.5;
      ctx.beginPath();
      ctx.moveTo(mouthX - 6, mouthY + 2);
      ctx.lineTo(mouthX + 6, mouthY + 2);
      ctx.stroke();
    } else if (isHappyArc) {
      // Sweet warm smile (◡)
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 13, mouthY - 1);
      ctx.quadraticCurveTo(mouthX, mouthY + 10, mouthX + 13, mouthY - 1);
      ctx.stroke();
    }
    // Neutral / Content / Cozy / Curious / Shy silent face stays clean & peaceful!

    this.texture.needsUpdate = true;
  }

  /**
   * 1:1 Pixel-Faithful `@moopy33` Project Carousel Face Renderer (rebuilt directly from forensic
   * close-ups across Ep 1–12 & Shorts: `Cheater`, `Shes mad.`, `Don't look at me`, `Blocks are mean.`,
   * `you and me(2/2)`, `Question`, `Garden`, `at some point.`, `parallels`, `Tomorrow`):
   * - Clean matte warm ivory face (ZERO muddy chin shadow, ZERO anime lashes, ZERO catchlights,
   *   ZERO separate eyebrows, ZERO flapping talking mouth!)
   * - Compact solid matte `#1d1a2b` vertical rounded pill eyes (`rx=22, ry=35`) spaced wide below bangs
   * - Full 11 canonical swapped expressions:
   *   1. Dizzy (`@ @` ink spirals + tiny `o` dot mouth + pink oval cheek blush)
   *   2. Blink / Peeking / Sleepy (`— —` crisp flat dashes + optional rosy blush)
   *   3. Cheeky Closed-Eye Grin (`— —` + wide solid filled dark `D` grin + pink blush)
   *   4. Happy / Cheering (`◠ ◠` compact gentle arches + tiny centered `u` smile + pink blush)
   *   5. Flustered (`> <` crisp chevrons + pink blush)
   *   6. Smug / Side-Glance (**ONLY expression with WHITE SCLERA**: flat top lid + white sclera + shifted dark pupil)
   *   7. Half-Lidded Deadpan (`⌒ ⌒` flat horizontal cut across top of compact pills + optional blush)
   *   8. Angry / Grumpy (`\ /` inward diagonal top cut + pink blush; mouthless or tiny `︵` frown when huffy)
   *   9. Sad / Somber (`/ \` outward drooping diagonal top cut + tiny centered downward `︵` frown)
   *  10. Surprised / Startled (slightly taller solid dark `#1d1a2b` pills, ZERO hollow rings, ZERO mouth)
   *  11. Neutral / Idle / Curious (compact solid matte `#1d1a2b` vertical rounded pills, ZERO mouth, ZERO blush)
   */
  private renderCarouselFace(params: {
    emotion: string;
    eyeDartX: number;
    eyeDartY: number;
    eyeSquintHappy: number;
    mouthOpen: number;
    speakOpen: number;
    blushIntensity: number;
    blinkClosed: number;
    rigView?: ExpressionRigRenderView;
    secondaryEmotion?: string;
    secondaryWeight?: number;
    isDizzy?: boolean;
    isPeeking?: boolean;
    isCheering?: boolean;
    dt?: number;
    gazeLidDrop?: number;
    gazeLashLiftPx?: number;
    gazeEyeScaleY?: number;
    leftRxScale?: number;
    rightRxScale?: number;
    speakLashLiftPx?: number;
  }): void {
    const emo = (params.emotion || 'neutral').toLowerCase();
    const secEmo = (params.secondaryEmotion || '').toLowerCase();
    const secW = clamp(params.secondaryWeight ?? 0, 0, 0.45);
    const rigBlink = params.rigView ? params.rigView.blinkClosed : 0;
    const blinkAmt = clamp(Math.max(params.blinkClosed, rigBlink), 0, 1);
    const isDizzy = Boolean(params.isDizzy || emo === 'dizzy_overwhelmed');
    const isPeeking = Boolean(params.isPeeking);
    const isCheering = Boolean(params.isCheering);
    const ch = params.rigView ? params.rigView.channels : null;
    const sweatAmt = ch ? clamp(ch[CH_SWEAT_DROP], 0, 1) : 0;
    const tearAmt = ch ? clamp(ch[CH_TEAR_GLINT], 0, 1) : 0;
    const gloomAmt = ch ? clamp(ch[CH_GLOOM_SHADOW], 0, 1) : 0;
    const puffAmt = ch ? clamp(ch[CH_CHEEK_PUFF], 0, 1) : 0;

    // Authentic `@moopy33` Project Carousel Yumi Expression Classification:
    // - Real Yumi is MOUTHLESS on neutral, curious, calm, warm/soft_content, deadpan, shy, and sleepy.
    // - Smug / Scheming / Mischievous pairs her side-glance eyes with a crisp little smug smirk or cat-grin (ω)!
    // - Closed happy arches (`◠ ◠`) + tiny `u` smile ONLY on genuine joy/cheering — NEVER on calm/content or lonely!
    // - ZERO giant anime D-mouths!
    const isSleepingClosed = emo === 'sleepy_heavy';
    const isDrowsyLidded = emo === 'sleepy' || emo === 'sleepy_drowsy';
    const isCheekyBlep = !isCheering && (emo === 'cheeky_blep' || emo === 'playful_cheeky');
    const isPlayfulWink = !isCheering && (emo === 'teasing_wink' || emo === 'playful_wink');
    const isProudPuff = !isCheering && (emo === 'proud_puff' || emo === 'proud');
    const isGigglingSquint = !isCheering && (emo === 'giggling_squint' || emo === 'giggling');
    const isAdoreWarm =
      !isCheering &&
      (emo === 'adore_brief' ||
        emo === 'cozy_warm' ||
        emo === 'tender' ||
        emo === 'affectionate' ||
        emo === 'relieved');
    const isWarmFond =
      !isCheering &&
      (emo === 'gentle_smile' ||
        emo === 'soft_content' ||
        emo === 'cozy' ||
        emo === 'zen_peaceful' ||
        emo === 'serene');
    const isCuriousTilt =
      !isCheering && (emo === 'curious_headtilt' || emo === 'listening_intently');
    const isHappyJoy =
      isCheering ||
      emo === 'happy' ||
      emo === 'beaming_joy' ||
      emo === 'joyful_giddy' ||
      emo === 'playful_spark' ||
      params.eyeSquintHappy > 0.84;
    const isEmbarrassedHide = emo === 'embarrassed_hide';
    const isFlusteredChevron =
      emo === 'bashful_flustered' || emo === 'flustered_blush' || isEmbarrassedHide;
    const isShyOpen = emo === 'shy' || emo === 'shy_avert';
    const isSmugSideGlance =
      emo === 'smug' ||
      emo === 'smug_cat' ||
      emo === 'scheming_grin' ||
      emo === 'mischievous' ||
      emo === 'skeptical_squint' ||
      emo === 'skeptical' ||
      emo === 'detective_peer' ||
      emo === 'awkward_sweat';
    const isQuizzical = emo === 'quizzical_onebrow' || emo === 'confused_tilt' || emo === 'confused';
    const isDeadpan =
      emo === 'focused' ||
      emo === 'pondering_hmm' ||
      emo === 'spacing_out' ||
      emo === 'bored';
    const isMad =
      emo === 'annoyed' ||
      emo === 'pouty' ||
      emo === 'pouty_cheeks' ||
      emo === 'sulky' ||
      emo === 'huffy_glare' ||
      emo === 'tsundere_avert' ||
      emo === 'tsundere';
    const isVeryMad = emo === 'sulky' || emo === 'huffy_glare';
    const isSad =
      emo === 'sad' ||
      emo === 'lonely' ||
      emo === 'wistful' ||
      emo === 'lonely_wistful' ||
      emo === 'gloomy_shadow' ||
      emo === 'melancholy' ||
      emo === 'nostalgic' ||
      emo === 'touched_teary' ||
      emo === 'vulnerable_teary';
    const isSurprised =
      emo === 'surprised' ||
      emo === 'startled' ||
      emo === 'startled_pinprick' ||
      emo === 'awe_struck' ||
      emo === 'dramatic_gasp' ||
      emo === 'fascinated_sparkle' ||
      emo === 'starry_eyed' ||
      emo === 'eureka_aha';

    const isSkeptical = emo === 'skeptical_squint' || emo === 'skeptical' || emo === 'detective_peer';
    const isAwkward = emo === 'awkward_sweat';
    const isTsundere = emo === 'tsundere_avert' || emo === 'tsundere';
    const isPoutCheeks = emo === 'pouty_cheeks';
    const isTeary = emo === 'touched_teary' || emo === 'vulnerable_teary';
    const isGloomy = emo === 'gloomy_shadow' || emo === 'melancholy';
    const isDaydream = emo === 'daydreaming' || emo === 'spacing_out' || emo === 'nostalgic';
    const isAweWonder =
      emo === 'awe_struck' ||
      emo === 'fascinated_sparkle' ||
      emo === 'starry_eyed' ||
      emo === 'eureka_aha';

    // Nuanced secondary emotion undertone tweaks (subtle, faithful to @moopy33!)
    const secShy = secEmo === 'shy' || secEmo === 'bashful_flustered';
    const secWistful = secEmo === 'wistful' || secEmo === 'lonely' || secEmo === 'sad';
    const secSmug = secEmo === 'smug' || secEmo === 'mischievous';
    const secCurious = secEmo === 'curious';

    // Compute continuous spring-morph targets for silky liquid eyelid, pupil, lash, blush & speech transitions
    const gazeLidDrop = clamp(params.gazeLidDrop ?? 0, 0, 0.26);
    const gazeLashLift = clamp(params.gazeLashLiftPx ?? 0, -6.5, 2.5);
    const speakLashLift = clamp(params.speakLashLiftPx ?? 0, -6.5, 2.5);
    const extraLashLift = gazeLashLift + speakLashLift;

    let tDropL = gazeLidDrop;
    let tDropR = gazeLidDrop;
    let tTiltL = 0;
    let tTiltR = 0;
    let tLiftL = extraLashLift;
    let tLiftR = extraLashLift;
    let tScaleY = 1.0;

    if (isDrowsyLidded) {
      tDropL = 0.60;
      tDropR = 0.60;
      tTiltL = -0.04;
      tTiltR = -0.04;
    } else if (isSkeptical) {
      tDropL = 0.48;
      tDropR = 0.30;
      tTiltL = 0.08;
      tTiltR = -0.02;
    } else if (isMad) {
      const drop = isVeryMad ? 0.42 : isTsundere ? 0.37 : 0.35;
      const tilt = isVeryMad ? 0.33 : isTsundere ? 0.28 : 0.25;
      tDropL = drop;
      tDropR = drop;
      tTiltL = tilt;
      tTiltR = tilt;
    } else if (isSad) {
      const drop = isTeary ? 0.24 : isGloomy ? 0.42 : 0.34;
      const tilt = isTeary ? -0.18 : -0.26;
      tDropL = drop;
      tDropR = drop;
      tTiltL = tilt;
      tTiltR = tilt;
    } else if (isDaydream) {
      tDropL = 0.26;
      tDropR = 0.26;
      tTiltL = -0.05;
      tTiltR = -0.05;
    } else if (isQuizzical) {
      tDropL = gazeLidDrop * 0.5;
      tDropR = 0.40;
      tTiltR = 0.05;
      tLiftL = -2 + extraLashLift;
    } else if (isDeadpan) {
      tDropL = 0.42;
      tDropR = 0.42;
      tTiltL = 0.02;
      tTiltR = 0.02;
    } else if (isSurprised) {
      tDropL = 0;
      tDropR = 0;
      tLiftL = -7 + extraLashLift;
      tLiftR = -7 + extraLashLift;
      tScaleY = emo === 'dramatic_gasp' ? 1.135 : 1.095;
    } else if (isAdoreWarm) {
      tDropL = gazeLidDrop * 0.65;
      tDropR = gazeLidDrop * 0.65;
      tLiftL = -3 + extraLashLift;
      tLiftR = -3 + extraLashLift;
    } else if (isWarmFond) {
      const lf = secWistful ? 1.5 : -2.5;
      tDropL = gazeLidDrop * 0.75;
      tDropR = gazeLidDrop * 0.75;
      tLiftL = lf + extraLashLift;
      tLiftR = lf + extraLashLift;
    } else if (isCuriousTilt) {
      tDropL = gazeLidDrop * 0.55;
      tDropR = gazeLidDrop * 0.85;
      tLiftL = -6.5 + extraLashLift;
      tLiftR = 1.5 + extraLashLift;
      tScaleY = 1.02;
    } else if (isShyOpen) {
      tDropL = Math.max(gazeLidDrop, 0.10);
      tDropR = Math.max(gazeLidDrop, 0.10);
      tLiftL = 2 + extraLashLift;
      tLiftR = 2 + extraLashLift;
      tScaleY = 0.96;
    } else {
      tLiftL = (secCurious ? -2.5 * secW : secWistful ? 2.0 * secW : 0) + extraLashLift;
      tLiftR = (secWistful ? 2.0 * secW : 0) + extraLashLift;
      if (secSmug && secW >= 0.22) {
        tDropR = Math.max(gazeLidDrop, 0.24 + secW * 0.22);
        tTiltR = 0.04;
      }
    }

    const blushBaseAlpha = isSad
      ? 0.31
      : isDizzy ||
          isPeeking ||
          isHappyJoy ||
          isGigglingSquint ||
          isProudPuff ||
          isCheekyBlep ||
          isFlusteredChevron ||
          isShyOpen ||
          isWarmFond ||
          isAdoreWarm ||
          isMad ||
          isTeary
        ? 0.80
        : 0.58;
    const secBlushBoost = secShy ? secW * 0.26 : secWistful ? -secW * 0.20 : 0;
    const targetBlush = clamp(
      blushBaseAlpha * 0.78 + clamp(params.blushIntensity, 0, 1) * 0.26 + secBlushBoost,
      0.26,
      0.90,
    );

    const mt = this.morphTargets;
    mt.lidDropL = tDropL;
    mt.lidDropR = tDropR;
    mt.lidTiltL = tTiltL;
    mt.lidTiltR = tTiltR;
    mt.lashLiftL = tLiftL;
    mt.lashLiftR = tLiftR;
    mt.eyeScaleY = tScaleY;
    // Continuous smooth side-glance pupil target inside white sclera (no harsh left/right jump!)
    mt.smugPupilX =
      Math.abs(params.eyeDartX) > 0.10 ? clamp(params.eyeDartX * 1.15, -1, 1) : 0.88;
    mt.speakMouthOpen = clamp(params.speakOpen, 0, 1);
    mt.blushAlpha = targetBlush;
    mt.blinkClosed = blinkAmt;
    mt.isSharpTransition = isSurprised || isVeryMad;
    stepCarouselFaceMorph(this.morphState, mt, params.dt ?? 0.016);

    const ms = this.morphState;
    const liveDropL = clamp(ms.lidDropL.pos, 0, 0.85);
    const liveDropR = clamp(ms.lidDropR.pos, 0, 0.85);
    const liveTiltL = clamp(ms.lidTiltL.pos, -0.45, 0.45);
    const liveTiltR = clamp(ms.lidTiltR.pos, -0.45, 0.45);
    const reboundPx = clamp(ms.blinkRebound.pos, -4.5, 2.0);
    const liveLiftL = clamp(ms.lashLiftL.pos + reboundPx, -12, 9);
    const liveLiftR = clamp(ms.lashLiftR.pos + reboundPx, -12, 9);
    const liveScaleY = clamp(ms.eyeScaleY.pos * (params.gazeEyeScaleY ?? 1), 0.78, 1.18);
    const liveSmugPupilX = clamp(ms.smugPupilX.pos, -1, 1);
    const liveSpeakMouth = clamp(ms.speakMouthOpen.pos, 0, 1);
    const continuousBlush = clamp(ms.blushAlpha, 0.24, 0.92);

    // Wider, silky-smooth high-resolution eye travel (±26px horiz, ±16px vert)
    const gx = clamp(params.eyeDartX, -1.05, 1.05) * 26;
    const gy = clamp(params.eyeDartY, -1.0, 1.0) * 16;
    const leftRxScale = clamp(params.leftRxScale ?? 1, 0.88, 1.06);
    const rightRxScale = clamp(params.rightRxScale ?? 1, 0.88, 1.06);

    const key = [
      'carousel_v12_fluid_eyes',
      emo,
      secEmo,
      Math.round(secW * 10),
      isDizzy ? 1 : 0,
      isPeeking ? 1 : 0,
      isCheering ? 1 : 0,
      Math.round(gx * 2),
      Math.round(gy * 2),
      Math.round(blinkAmt * 28),
      Math.round(liveDropL * 36),
      Math.round(liveDropR * 36),
      Math.round(liveTiltL * 28),
      Math.round(liveTiltR * 28),
      Math.round(liveLiftL * 2),
      Math.round(liveLiftR * 2),
      Math.round(liveScaleY * 30),
      Math.round(liveSmugPupilX * 24),
      Math.round(liveSpeakMouth * 18),
      Math.round(continuousBlush * 24),
      Math.round(sweatAmt * 8),
      Math.round(tearAmt * 8),
      Math.round(gloomAmt * 8),
      Math.round(puffAmt * 8),
    ].join('|');

    if (key === this.lastDrawKey) return;
    this.lastDrawKey = key;

    const ctx = this.ctx;
    const W = 512;
    const H = 512;
    ctx.clearRect(0, 0, W, H);

    const ink = '#1d1a2b';

    // Approved canonical Yumi eye & blush geometry (`rx=37, ry=52`, `eyeSpan=100`, `eyeY=240`)
    // Cheeks stay anchored on the face with gentle 14% parallax so eyes clearly glide across the face!
    const eyeSpan = 100;
    const eyeY = 240 + gy;
    const leftX = W * 0.5 - eyeSpan + gx;
    const rightX = W * 0.5 + eyeSpan + gx;
    const pillRx = 37;
    const pillRy = 52;
    const rxL = pillRx * leftRxScale;
    const rxR = pillRx * rightRxScale;
    const ryLive = pillRy * liveScaleY;
    const sides: ReadonlyArray<{ x: number; sign: 1 | -1; rx: number; drop: number; tilt: number; lift: number }> = [
      { x: leftX, sign: 1, rx: rxL, drop: liveDropL, tilt: liveTiltL, lift: liveLiftL },
      { x: rightX, sign: -1, rx: rxR, drop: liveDropR, tilt: liveTiltR, lift: liveLiftR },
    ];

    const blushLeftX = W * 0.5 - eyeSpan - 28 + gx * 0.14;
    const blushRightX = W * 0.5 + eyeSpan + 28 + gx * 0.14;
    const blushY = 240 + 76 + gy * 0.14 - blinkAmt * 2.5;

    const drawPinkOvalBlush = () => {
      ctx.save();
      ctx.fillStyle = `rgba(238, 138, 152, ${continuousBlush.toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(blushLeftX, blushY, 37, 17.5, 0, 0, Math.PI * 2);
      ctx.ellipse(blushRightX, blushY, 37, 17.5, 0, 0, Math.PI * 2);
      ctx.fill();

      // Delicate hand-drawn diagonal blush hash lines (///) when deeply flustered/embarrassed/adoring!
      if (isFlusteredChevron || isAdoreWarm || (isShyOpen && continuousBlush > 0.78)) {
        const hatchAlpha = isFlusteredChevron ? 0.68 : 0.42;
        ctx.strokeStyle = `rgba(198, 76, 100, ${hatchAlpha.toFixed(2)})`;
        ctx.lineWidth = 4.4;
        ctx.lineCap = 'round';
        for (const bx of [blushLeftX, blushRightX]) {
          for (let h = -1; h <= 1; h++) {
            const hx = bx + h * 11.5;
            const hy = blushY;
            ctx.beginPath();
            ctx.moveTo(hx - 5, hy + 8.5);
            ctx.lineTo(hx + 6, hy - 8.5);
            ctx.stroke();
          }
        }
      }
      ctx.restore();
    };
    drawPinkOvalBlush();

    // Subtle upper-forehead indigo vertical shade lines for gloomy_shadow / deep sulk
    if (isGloomy || gloomAmt > 0.35) {
      const gAlpha = isGloomy ? 0.34 : clamp(gloomAmt * 0.32, 0.12, 0.34);
      ctx.save();
      ctx.strokeStyle = `rgba(42, 46, 86, ${gAlpha.toFixed(3)})`;
      ctx.lineWidth = 4.2;
      ctx.lineCap = 'round';
      for (let i = 0; i < 9; i++) {
        const lx = 104 + i * 38;
        const len = 34 + (i % 3) * 14;
        ctx.beginPath();
        ctx.moveTo(lx, 128);
        ctx.lineTo(lx - 4, 128 + len);
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const drawSolidOvalEye = (cx: number, cy: number, rx: number, ry: number) => {
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    };

    // Approved canonical upper lash hugging right on top of the oval with a soft upturned outer wing
    const drawHuggedLash = (cx: number, cy: number, sign: 1 | -1, liftY = 0, rx = pillRx, ry = ryLive) => {
      const rxRatio = rx / pillRx;
      const ryDiff = ry - pillRy;
      ctx.save();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 13.5;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(cx + sign * 37 * rxRatio, cy - 35 - ryDiff * 0.72 + liftY);
      ctx.quadraticCurveTo(cx, cy - 58 - ryDiff + liftY, cx - sign * 39 * rxRatio, cy - 47 - ryDiff * 0.82 + liftY);
      ctx.quadraticCurveTo(cx - sign * 49 * rxRatio, cy - 46 - ryDiff * 0.8 + liftY, cx - sign * 56 * rxRatio, cy - 55 - ryDiff * 0.82 + liftY);
      ctx.stroke();
      ctx.restore();
    };

    // Smooth continuous top-sliced oval supporting liquid blink curtains & morphed expression lids
    const drawSlicedPill = (
      cx: number,
      cy: number,
      sign: 1 | -1,
      dropFrac: number,
      tiltRad: number,
      outerFlickUp = 5,
      rx = pillRx,
      ry = ryLive,
    ) => {
      const lidY = cy - ry + dropFrac * (ry * 2.0);
      ctx.save();
      ctx.translate(cx, lidY);
      ctx.rotate(tiltRad * sign);
      ctx.save();
      ctx.beginPath();
      ctx.rect(-rx - 18, 0, (rx + 18) * 2, ry * 2.4);
      ctx.clip();
      ctx.fillStyle = ink;
      drawSolidOvalEye(0, cy - lidY, rx, ry);
      ctx.restore();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 13.2;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(sign * (rx + 3), 0);
      ctx.quadraticCurveTo(0, 1.2, -sign * (rx + 6), 0);
      ctx.quadraticCurveTo(-sign * (rx + 13), -0.5, -sign * (rx + 18), -outerFlickUp);
      ctx.stroke();
      ctx.restore();
    };

    // Unified liquid oval/lid eye drawer combining smooth expression morph + gaze lid + liquid blink curtain!
    const blinkCurve = blinkAmt > 0.02 ? Math.pow(clamp(blinkAmt / 0.86, 0, 1), 0.82) : 0;
    const drawLiquidOvalEye = (
      cx: number,
      cy: number,
      sign: 1 | -1,
      rx: number,
      ry: number,
      baseDrop: number,
      baseTilt: number,
      lashLift: number,
      outerFlickUp = 4.5,
    ) => {
      const effDrop = lerp(baseDrop, 0.94, blinkCurve);
      const effTilt = lerp(baseTilt, -0.02, blinkCurve);
      const effFlick = lerp(outerFlickUp, 1.8, blinkCurve);
      if (effDrop > 0.045) {
        drawSlicedPill(cx, cy + blinkCurve * 3.0, sign, effDrop, effTilt, effFlick, rx, ry);
      } else {
        drawSolidOvalEye(cx, cy, rx, ry);
        drawHuggedLash(cx, cy, sign, lashLift, rx, ry);
      }
    };

    const mouthX = W * 0.5 + gx * 0.24;
    const mouthY = 240 + 72 + gy * 0.24;
    let mouthOccupied = false;

    const drawFourPointSparkle = (cx: number, cy: number, r: number, fillHex: string) => {
      ctx.save();
      ctx.fillStyle = fillHex;
      ctx.beginPath();
      ctx.moveTo(cx, cy - r);
      ctx.quadraticCurveTo(cx + r * 0.16, cy - r * 0.16, cx + r, cy);
      ctx.quadraticCurveTo(cx + r * 0.16, cy + r * 0.16, cx, cy + r);
      ctx.quadraticCurveTo(cx - r * 0.16, cy + r * 0.16, cx - r, cy);
      ctx.quadraticCurveTo(cx - r * 0.16, cy - r * 0.16, cx, cy - r);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };

    if (isDizzy) {
      // 1. Dizzy (@ @): hand-drawn dark ink spirals + tiny 'o' dot mouth (Short "Cheater" & block bonks)
      mouthOccupied = true;
      ctx.lineWidth = 7.5;
      for (const s of sides) {
        ctx.beginPath();
        const turns = 2.45;
        const steps = 42;
        for (let k = 0; k <= steps; k++) {
          const u = k / steps;
          const a = u * turns * Math.PI * 2;
          const r = 4 + u * 35;
          const px = s.x + Math.cos(a) * r;
          const py = eyeY + Math.sin(a) * r;
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.arc(mouthX, mouthY - 4, 7.5, 0, Math.PI * 2);
      ctx.fill();
    } else if (isPeeking || blinkAmt >= 0.86 || isSleepingClosed) {
      // 2. Full Blink / Peeking / Napping: smooth calm closed ink lashes with soft outer wing, mouthless
      ctx.lineWidth = 11.5;
      for (const s of sides) {
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * 33, eyeY + 8);
        ctx.quadraticCurveTo(s.x, eyeY + 15.5, s.x - s.sign * 35, eyeY + 7);
        ctx.quadraticCurveTo(s.x - s.sign * 43, eyeY + 5, s.x - s.sign * 48, eyeY - 1);
        ctx.stroke();
      }
    } else if (isDrowsyLidded) {
      // 3. Sleepy / Drowsy (awake): smoothly morphed low-lidded flat ovals with liquid blink curtain
      for (const s of sides) {
        drawLiquidOvalEye(s.x, eyeY + 4, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 2.0);
      }
    } else if (isProudPuff) {
      // 4a. Proud Puff: confident upturned closed happy-smug arches + rosy cheek puffs + tiny proud smirk + gold sparkle!
      mouthOccupied = true;
      ctx.lineWidth = 11.8;
      for (const s of sides) {
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * 31, eyeY + 6);
        ctx.quadraticCurveTo(s.x, eyeY - 26, s.x - s.sign * 35, eyeY + 3);
        ctx.quadraticCurveTo(s.x - s.sign * 43, eyeY + 1, s.x - s.sign * 49, eyeY - 6);
        ctx.stroke();
      }
      // Confident upturned proud smile + subtle puffed cheek arcs
      ctx.lineWidth = 6.6;
      ctx.beginPath();
      ctx.moveTo(mouthX - 11, mouthY - 1);
      ctx.quadraticCurveTo(mouthX + 1, mouthY + 6, mouthX + 14, mouthY - 7);
      ctx.stroke();
      ctx.lineWidth = 4.4;
      ctx.beginPath();
      ctx.arc(mouthX - 28, mouthY - 3, 6.5, Math.PI * 0.65, Math.PI * 1.35);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(mouthX + 28, mouthY - 3, 6.5, -Math.PI * 0.35, Math.PI * 0.35);
      ctx.stroke();
      drawFourPointSparkle(rightX + 58, eyeY - 46, 15, '#f2c14e');
    } else if (isGigglingSquint) {
      // 4b. Giggling Squint: tight joyful laughing arcs + tiny lively laughing 'ᴗ' mouth!
      mouthOccupied = true;
      ctx.lineWidth = 11.6;
      ctx.beginPath();
      ctx.moveTo(leftX - 30, eyeY + 13);
      ctx.quadraticCurveTo(leftX + 3, eyeY - 22, leftX + 28, eyeY + 6);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(rightX + 30, eyeY + 13);
      ctx.quadraticCurveTo(rightX - 3, eyeY - 22, rightX - 28, eyeY + 6);
      ctx.stroke();
      // Cute tiny open giggle 'ᴗ' mouth
      ctx.save();
      ctx.fillStyle = '#e18b98';
      ctx.strokeStyle = ink;
      ctx.lineWidth = 5.6;
      ctx.beginPath();
      ctx.moveTo(mouthX - 11, mouthY - 5);
      ctx.quadraticCurveTo(mouthX, mouthY - 1, mouthX + 11, mouthY - 5);
      ctx.quadraticCurveTo(mouthX + 9, mouthY + 10, mouthX, mouthY + 10);
      ctx.quadraticCurveTo(mouthX - 9, mouthY + 10, mouthX - 11, mouthY - 5);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    } else if (isHappyJoy) {
      // 4c. Genuine Joy / Cheering (`Cheater` victory): smooth curved arches (◠ ◠) + delicate tiny 'u' smile
      mouthOccupied = true;
      ctx.lineWidth = 11.8;
      for (const s of sides) {
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * 32, eyeY + 11);
        ctx.quadraticCurveTo(s.x, eyeY - 24, s.x - s.sign * 35, eyeY + 9);
        ctx.quadraticCurveTo(s.x - s.sign * 42, eyeY + 6, s.x - s.sign * 47, eyeY);
        ctx.stroke();
      }
      ctx.lineWidth = 6.6;
      ctx.beginPath();
      ctx.moveTo(mouthX - 10, mouthY - 6);
      ctx.quadraticCurveTo(mouthX, mouthY + 7, mouthX + 10, mouthY - 6);
      ctx.stroke();
      if (emo === 'playful_spark' || emo === 'beaming_joy') {
        drawFourPointSparkle(leftX - 56, eyeY - 40, 11, '#f5c962');
      }
    } else if (isCheekyBlep) {
      // 5a. Cheeky Blep: one bright matte oval + one playful wink arch + miniature rosy peeking tongue blep!
      mouthOccupied = true;
      drawSolidOvalEye(leftX, eyeY, pillRx, pillRy);
      drawHuggedLash(leftX, eyeY, 1, -2);
      ctx.lineWidth = 11.6;
      ctx.beginPath();
      ctx.moveTo(rightX - 31, eyeY + 9);
      ctx.quadraticCurveTo(rightX, eyeY - 22, rightX + 34, eyeY + 7);
      ctx.quadraticCurveTo(rightX + 41, eyeY + 4, rightX + 46, eyeY - 2);
      ctx.stroke();
      // Cute little curved upper lip + rosy peeking tongue blep
      ctx.save();
      ctx.fillStyle = '#e98899';
      ctx.strokeStyle = ink;
      ctx.lineWidth = 5.4;
      ctx.beginPath();
      ctx.moveTo(mouthX - 8, mouthY - 1);
      ctx.quadraticCurveTo(mouthX - 9, mouthY + 15, mouthX + 1, mouthY + 15);
      ctx.quadraticCurveTo(mouthX + 10, mouthY + 15, mouthX + 9, mouthY - 1);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mouthX - 14, mouthY - 3);
      ctx.quadraticCurveTo(mouthX, mouthY + 2, mouthX + 14, mouthY - 4);
      ctx.stroke();
      ctx.restore();
    } else if (isPlayfulWink) {
      // 5b. Playful Wink / Tease: one open matte oval + one smooth curved happy wink arch + cheeky tilted half-smile
      mouthOccupied = true;
      drawSolidOvalEye(leftX, eyeY, pillRx, pillRy);
      drawHuggedLash(leftX, eyeY, 1, 0);
      ctx.lineWidth = 11.5;
      ctx.beginPath();
      ctx.moveTo(rightX - 32, eyeY + 10);
      ctx.quadraticCurveTo(rightX, eyeY - 20, rightX + 34, eyeY + 8);
      ctx.quadraticCurveTo(rightX + 41, eyeY + 5, rightX + 46, eyeY - 1);
      ctx.stroke();
      ctx.lineWidth = 6.2;
      ctx.beginPath();
      ctx.moveTo(mouthX - 10, mouthY - 3);
      ctx.quadraticCurveTo(mouthX + 1, mouthY + 6.5, mouthX + 13, mouthY - 6);
      ctx.stroke();
    } else if (isFlusteredChevron) {
      // 6. Bashful Flustered / Embarrassed Hide (> <): compact chevrons + rosy blush hash + delicate wavy '~' mouth!
      mouthOccupied = true;
      const pinch = isEmbarrassedHide ? 5 : 0;
      ctx.lineWidth = 10.5;
      ctx.beginPath();
      ctx.moveTo(leftX - 21 + pinch, eyeY - 16);
      ctx.quadraticCurveTo(leftX + 18, eyeY + 1, leftX + 16, eyeY + 2);
      ctx.quadraticCurveTo(leftX + 18, eyeY + 3, leftX - 21 + pinch, eyeY + 19);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(rightX + 21 - pinch, eyeY - 16);
      ctx.quadraticCurveTo(rightX - 18, eyeY + 1, rightX - 16, eyeY + 2);
      ctx.quadraticCurveTo(rightX - 18, eyeY + 3, rightX + 21 - pinch, eyeY + 19);
      ctx.stroke();
      // Expressive miniature wavy flustered mouth (~)
      ctx.lineWidth = 5.4;
      ctx.beginPath();
      ctx.moveTo(mouthX - 13, mouthY + 1);
      ctx.quadraticCurveTo(mouthX - 6.5, mouthY - 5, mouthX, mouthY + 1);
      ctx.quadraticCurveTo(mouthX + 6.5, mouthY + 7, mouthX + 13, mouthY + 1);
      ctx.stroke();
    } else if (isShyOpen) {
      // 7. Authentic Yumi Shy / Avert: open matte ovals looking slightly down-and-aside + rosy cheeks, mouthless
      const shyShiftX = gx < -2 ? -8 : 8;
      for (const s of sides) {
        drawLiquidOvalEye(s.x + shyShiftX, eyeY + 4, s.sign, s.rx - 1, ryLive - 1.5, s.drop, s.tilt, s.lift, 3.5);
      }
    } else if (isSkeptical) {
      // 8b. Skeptical Squint / Detective Peer: sharp asymmetric half-lid scrutiny with liquid morph & blink
      drawLiquidOvalEye(leftX, eyeY + 2, 1, rxL, ryLive, liveDropL, liveTiltL, liveLiftL, 3);
      drawLiquidOvalEye(rightX, eyeY, -1, rxR, ryLive, liveDropR, liveTiltR, liveLiftR, 6);
    } else if (isSmugSideGlance) {
      // 8. Smug Side-Glance (Short "Cheater"): crisp white sclera + smoothly gliding dark pupil + winged upper lid
      const pupilSlide = liveSmugPupilX;
      for (const s of sides) {
        const lidY = eyeY - 14 + blinkCurve * 34;
        const wRx = 37 * (s.rx / pillRx);
        const wRy = 36;

        ctx.save();
        ctx.beginPath();
        ctx.rect(s.x - wRx - 6, lidY, (wRx + 6) * 2, Math.max(2, wRy * 2.2 - blinkCurve * 34));
        ctx.clip();

        ctx.beginPath();
        ctx.ellipse(s.x, eyeY - 6, wRx, wRy, 0, 0, Math.PI * 2);
        ctx.fillStyle = '#ffffff';
        ctx.fill();

        ctx.save();
        ctx.clip();
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.ellipse(s.x + pupilSlide * 14.5, eyeY, 19.5, 25, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        ctx.beginPath();
        ctx.ellipse(s.x, eyeY - 6, wRx, wRy, 0, 0, Math.PI * 2);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 5.5;
        ctx.stroke();
        ctx.restore();

        ctx.strokeStyle = ink;
        ctx.lineWidth = 11.8;
        ctx.beginPath();
        ctx.moveTo(s.x + s.sign * (wRx + 3), lidY);
        ctx.quadraticCurveTo(s.x, lidY + 1 + blinkCurve * 3, s.x - s.sign * (wRx + 5), lidY);
        ctx.quadraticCurveTo(
          s.x - s.sign * (wRx + 12),
          lidY - 1,
          s.x - s.sign * (wRx + 17),
          lidY - lerp(7, 2, blinkCurve),
        );
        ctx.stroke();
      }
      // Draw a crisp smug grin / cheeky cat-smirk for smug, smug_cat, scheming_grin & mischievous
      // (while keeping awkward_sweat / skeptical_squint cleanly mouthless)
      const isCatSmirk = emo === 'smug_cat' || emo === 'mischievous';
      const isSmugGrin = emo === 'smug' || emo === 'scheming_grin';
      if (isCatSmirk) {
        mouthOccupied = true;
        ctx.save();
        ctx.strokeStyle = ink;
        ctx.lineWidth = 7.4;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(mouthX - 17, mouthY - 2);
        ctx.quadraticCurveTo(mouthX - 8.5, mouthY + 11.5, mouthX, mouthY + 0.5);
        ctx.quadraticCurveTo(mouthX + 8.5, mouthY + 11.5, mouthX + 17, mouthY - 2);
        ctx.stroke();
        ctx.restore();
      } else if (isSmugGrin) {
        mouthOccupied = true;
        ctx.save();
        ctx.strokeStyle = ink;
        ctx.lineWidth = 7.6;
        ctx.lineCap = 'round';
        const smirkDir = pupilSlide >= 0 ? 1 : -1;
        ctx.beginPath();
        ctx.moveTo(mouthX - smirkDir * 14, mouthY + 4);
        ctx.quadraticCurveTo(
          mouthX + smirkDir * 4,
          mouthY + 7.5,
          mouthX + smirkDir * 18,
          mouthY - 7,
        );
        ctx.stroke();
        ctx.restore();
      }
    } else if (isMad) {
      // 9. Grumpy / Pouty / Sulky / Tsundere Avert (Ep 2–4):
      //    Smoothly morphed eyelid drop & tilt + liquid blink curtain!
      const avertShiftX = isTsundere ? (gx < -2 ? -10 : 10) : secShy ? Math.round(secW * 8) : 0;
      for (const s of sides) {
        drawLiquidOvalEye(s.x + avertShiftX, eyeY + 1, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 4);
      }
      if (isVeryMad) {
        mouthOccupied = true;
        ctx.lineWidth = 6.2;
        ctx.beginPath();
        ctx.moveTo(mouthX - 10, mouthY + 3);
        ctx.quadraticCurveTo(mouthX, mouthY - 6.5, mouthX + 10, mouthY + 3);
        ctx.stroke();
      } else if (isTsundere) {
        mouthOccupied = true;
        ctx.lineWidth = 5.6;
        const tsShift = avertShiftX * 0.25;
        ctx.beginPath();
        ctx.moveTo(mouthX + tsShift - 9, mouthY + 1);
        ctx.quadraticCurveTo(mouthX + tsShift, mouthY - 5, mouthX + tsShift + 9, mouthY + 2);
        ctx.stroke();
      } else if (isPoutCheeks || puffAmt > 0.35) {
        mouthOccupied = true;
        // Distinct puffed cheek arcs + tiny stubborn flat-curved pout
        ctx.lineWidth = 4.8;
        ctx.beginPath();
        ctx.arc(mouthX - 25, mouthY - 2, 7.5, Math.PI * 0.65, Math.PI * 1.35);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(mouthX + 25, mouthY - 2, 7.5, -Math.PI * 0.35, Math.PI * 0.35);
        ctx.stroke();
        ctx.lineWidth = 5.2;
        ctx.beginPath();
        ctx.moveTo(mouthX - 7, mouthY + 1);
        ctx.quadraticCurveTo(mouthX, mouthY - 2.5, mouthX + 7, mouthY + 1);
        ctx.stroke();
      }
    } else if (isSad) {
      // 10. Lonely / Sad / Wistful / Touched Teary / Gloomy Shadow: smoothly morphed outward-drooping (/ \) soft lids
      mouthOccupied = true;
      for (const s of sides) {
        drawLiquidOvalEye(s.x, eyeY + 5, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 1.8);
        if ((isTeary || tearAmt > 0.35) && blinkCurve < 0.65) {
          ctx.save();
          ctx.fillStyle = 'rgba(210, 232, 255, 0.92)';
          ctx.beginPath();
          ctx.ellipse(s.x - s.sign * 13, eyeY + 42, 12, 6, 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#ffffff';
          ctx.beginPath();
          ctx.arc(s.x - s.sign * 16, eyeY + 40, 3.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
      ctx.lineWidth = 6.4;
      ctx.beginPath();
      if (isTeary) {
        ctx.moveTo(mouthX - 10, mouthY - 3);
        ctx.quadraticCurveTo(mouthX, mouthY + 6.5, mouthX + 10, mouthY - 3);
      } else {
        ctx.moveTo(mouthX - 10, mouthY + 4);
        ctx.quadraticCurveTo(mouthX, mouthY - 5, mouthX + 10, mouthY + 4);
      }
      ctx.stroke();
    } else if (isDaydream) {
      // 10b. Daydreaming / Spacing Out: soft slightly raised dreamy gaze & relaxed morphed lids
      for (const s of sides) {
        drawLiquidOvalEye(s.x + 5, eyeY - 3, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 4);
      }
    } else if (isQuizzical) {
      // 11. Confused / Quizzical (Ep 11 Mirror): one open matte oval + one morphed half-lidded eye, mouthless
      drawLiquidOvalEye(leftX, eyeY, 1, rxL, ryLive, liveDropL, liveTiltL, liveLiftL, 4.5);
      drawLiquidOvalEye(rightX, eyeY + 1, -1, rxR, ryLive, liveDropR, liveTiltR, liveLiftR, 5);
    } else if (isDeadpan) {
      // 12. Half-Lidded Deadpan / Focused (Ep 6 `until it stops`): clean flat horizontal top-sliced dark ovals
      for (const s of sides) {
        drawLiquidOvalEye(s.x, eyeY + 1, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 5);
      }
    } else if (isSurprised) {
      // 13. Surprised / Startled / Awe / Fascinated Sparkle / Eureka:
      //     Awe/Eureka/Fascinated get taller matte ovals + crisp 4-point star sparkles inside (✦)!
      const surpRy = Math.max(ryLive, emo === 'dramatic_gasp' ? 59 : 57);
      for (const s of sides) {
        drawLiquidOvalEye(s.x, eyeY - 2, s.sign, s.rx * 1.04, surpRy, s.drop, s.tilt, s.lift, 5);
        if (isAweWonder && blinkCurve < 0.45) {
          drawFourPointSparkle(s.x - 9, eyeY - 15, emo === 'fascinated_sparkle' ? 14 : 11.5, '#fff8dc');
          ctx.save();
          ctx.fillStyle = '#fffdf8';
          ctx.beginPath();
          ctx.arc(s.x + 12, eyeY + 16, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
      if (emo === 'eureka_aha') {
        drawFourPointSparkle(rightX + 58, eyeY - 48, 16, '#f2c14e');
      }
      if (emo === 'dramatic_gasp') {
        mouthOccupied = true;
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.arc(mouthX, mouthY - 2, 8.2, 0, Math.PI * 2);
        ctx.fill();
      } else if (emo === 'startled' || emo === 'startled_pinprick' || emo === 'awe_struck') {
        mouthOccupied = true;
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.arc(mouthX, mouthY - 2, emo === 'awe_struck' ? 6.2 : 5.6, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (isAdoreWarm) {
      // 14a. Cozy Warm / Adore / Tender: open matte ovals + soft warm eye glints + delicate fond smile!
      mouthOccupied = true;
      for (const s of sides) {
        drawLiquidOvalEye(s.x, eyeY, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 4.5);
        if (blinkCurve < 0.45) {
          ctx.save();
          ctx.fillStyle = 'rgba(255, 250, 240, 0.82)';
          ctx.beginPath();
          ctx.arc(s.x - 10, eyeY - 15, 5.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
      ctx.lineWidth = 5.6;
      ctx.beginPath();
      ctx.moveTo(mouthX - 8.5, mouthY - 4);
      ctx.quadraticCurveTo(mouthX, mouthY + 4.5, mouthX + 8.5, mouthY - 4);
      ctx.stroke();
    } else if (isWarmFond) {
      // 14b. Warm / Soft Content / Gentle Smile: authentic open matte Yumi ovals + warm uplifted lashes, mouthless!
      for (const s of sides) {
        drawLiquidOvalEye(s.x, eyeY, s.sign, s.rx, ryLive, s.drop, s.tilt, s.lift, 4.8);
      }
    } else if (isCuriousTilt) {
      // 14c. Curious Headtilt / Listening Intently: attentive asymmetric brow-lash lift + liquid gaze lids
      drawLiquidOvalEye(leftX, eyeY - 1, 1, rxL, ryLive + 1.5, liveDropL, liveTiltL, liveLiftL, 5.2);
      drawLiquidOvalEye(rightX, eyeY + 1, -1, rxR, ryLive - 1, liveDropR, liveTiltR, liveLiftR, 4.2);
    } else {
      // 15. CANONICAL TARGET NEUTRAL FACE (with liquid spring-morphed eyelids, gaze-coupled droop,
      //     rebound lashes & perspective foreshortening — strictly mouthless at rest!)
      const shiftX = secShy ? Math.round(secW * 7) : 0;
      drawLiquidOvalEye(leftX + shiftX, eyeY, 1, rxL, ryLive, liveDropL, liveTiltL, liveLiftL, 4.5);
      drawLiquidOvalEye(rightX + shiftX, eyeY, -1, rxR, ryLive, liveDropR, liveTiltR, liveLiftR, 4.5);
    }

    // Living Subtle Spring-Eased Lip-Sync Micro-Pulse during typewriter voice blips (tasteful miniature
    // hand-drawn ink syllable dot/oval; strictly mouthless at rest!)
    if (liveSpeakMouth > 0.14 && !mouthOccupied && blinkAmt < 0.86 && !isSleepingClosed) {
      const m = clamp((liveSpeakMouth - 0.14) / 0.86, 0, 1);
      const mRx = 3.2 + m * 3.8;
      const mRy = 2.0 + m * 4.4;
      ctx.save();
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.ellipse(mouthX, mouthY - 2, mRx, mRy, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Subtle hand-drawn comic sweat drop on temple for awkward_sweat / embarrassed_hide / high sweat channel
    if (isAwkward || isEmbarrassedHide || sweatAmt > 0.35) {
      ctx.save();
      const sx = rightX + 64;
      const sy = eyeY - 46;
      ctx.fillStyle = '#d7e9f8';
      ctx.strokeStyle = ink;
      ctx.lineWidth = 4.2;
      ctx.beginPath();
      ctx.moveTo(sx, sy - 16);
      ctx.quadraticCurveTo(sx + 13, sy + 4, sx, sy + 16);
      ctx.quadraticCurveTo(sx - 13, sy + 4, sx, sy - 16);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    this.texture.needsUpdate = true;
  }

  private render28Channel(
    rig: ExpressionRigRenderView,
    eyeDartX: number,
    eyeDartY: number,
    speakOpenFallback: number,
  ): void {
    // Epsilon dirty gate (> 0.002 handled inside MiExpressionRigEngine)
    if (!rig.dirty && speakOpenFallback <= 0.01) return;

    const ch = rig.channels;
    const ctx = this.ctx;
    const W = 512;
    const H = 512;
    ctx.clearRect(0, 0, W, H);

    // 1. Soft warm chin depth
    const chinGrad = ctx.createLinearGradient(0, 360, 0, 512);
    chinGrad.addColorStop(0, 'rgba(184, 160, 138, 0.0)');
    chinGrad.addColorStop(0.55, 'rgba(184, 160, 138, 0.11)');
    chinGrad.addColorStop(1, 'rgba(184, 160, 138, 0.17)');
    ctx.fillStyle = chinGrad;
    ctx.fillRect(0, 360, W, 152);

    // 2. Forehead gloom shadow + delicate diagonal sketchbook cross-hatch
    const gloom = clamp(ch[CH_GLOOM_SHADOW], 0, 1);
    if (gloom > 0.04) {
      const gGrad = ctx.createLinearGradient(0, 48, 0, 278);
      gGrad.addColorStop(0, `rgba(42, 48, 92, ${0.44 * gloom})`);
      gGrad.addColorStop(0.6, `rgba(48, 56, 102, ${0.22 * gloom})`);
      gGrad.addColorStop(1, 'rgba(48, 56, 102, 0)');
      ctx.fillStyle = gGrad;
      ctx.fillRect(0, 48, W, 230);

      ctx.save();
      ctx.strokeStyle = `rgba(30, 36, 66, ${0.26 * gloom})`;
      ctx.lineWidth = 2.6;
      ctx.lineCap = 'round';
      for (let x = 76; x <= 436; x += 22) {
        ctx.beginPath();
        ctx.moveTo(x, 82);
        ctx.lineTo(x - 16, 198 + (x % 3) * 10);
        ctx.stroke();
      }
      ctx.restore();
    }

    const ink = '#1E2442';
    const rawGx = clamp(eyeDartX + rig.microSaccadeX + ch[CH_GAZE_BIAS_X] * 0.65, -1.1, 1.1);
    const rawGy = clamp(eyeDartY + rig.microSaccadeY + ch[CH_GAZE_BIAS_Y] * 0.65, -1.1, 1.1);
    const gx = rawGx * 22;
    const gy = rawGy * 14;

    const tremble = clamp(ch[CH_EYE_TREMBLE], 0, 1);
    const trembleX = tremble > 0.04 ? Math.sin(rig.tremblePhase) * 2.4 * tremble : 0;
    const trembleY = tremble > 0.04 ? Math.cos(rig.tremblePhase * 1.27) * 1.8 * tremble : 0;

    const eyeSpan = 108;
    const eyeY = 276 + gy;
    const leftX = W * 0.5 - eyeSpan + gx;
    const rightX = W * 0.5 + eyeSpan + gx;

    // 3. Soft coral cheek blush + crisp diagonal /// ink marks above 0.55 + cheek puff marks
    const blush = clamp(ch[CH_BLUSH], 0, 1);
    const blushAlpha = clamp(0.18 + blush * 0.58, 0.16, 0.78);
    const showHatch = blush > 0.55;
    this.drawBlush(leftX - 32, eyeY + 72, blushAlpha, showHatch);
    this.drawBlush(rightX + 32, eyeY + 72, blushAlpha, showHatch);

    const cheekPuff = clamp(ch[CH_CHEEK_PUFF], 0, 1);
    if (cheekPuff > 0.12) {
      ctx.save();
      ctx.strokeStyle = `rgba(30, 36, 66, ${0.72 * cheekPuff})`;
      ctx.lineWidth = 4.6;
      ctx.lineCap = 'round';
      // Left outer cheek puff arc
      ctx.beginPath();
      ctx.arc(leftX - 46, eyeY + 76, 15, Math.PI * 0.65, Math.PI * 1.32);
      ctx.stroke();
      // Right outer cheek puff arc
      ctx.beginPath();
      ctx.arc(rightX + 46, eyeY + 76, 15, -Math.PI * 0.32, Math.PI * 0.35);
      ctx.stroke();
      ctx.restore();
    }

    // 4. Independent Left & Right Eyes (all 9 glyphs + continuous lid/pupil/sparkle/tears)
    const blinkClosed = clamp(rig.blinkClosed, 0, 1);
    const pupilScale = clamp(ch[CH_PUPIL_SCALE], 0.55, 1.35);
    const eyeSparkle = clamp(ch[CH_EYE_SPARKLE], 0, 1);
    const tearGlint = clamp(ch[CH_TEAR_GLINT], 0, 1);

    this.drawParametricEye({
      cx: leftX + trembleX,
      cy: eyeY + trembleY,
      sign: 1,
      open: clamp(ch[CH_EYE_OPEN_L], 0, 1.35),
      upperCurve: clamp(ch[CH_UPPER_LID_CURVE_L], -1, 1),
      lowerRaise: clamp(ch[CH_LOWER_LID_RAISE_L], 0, 1),
      pupilScale,
      sparkle: eyeSparkle,
      tearGlint,
      glyph: rig.eyeGlyphL,
      blinkClosed,
      ink,
    });

    this.drawParametricEye({
      cx: rightX - trembleX * 0.8,
      cy: eyeY + trembleY,
      sign: -1,
      open: clamp(ch[CH_EYE_OPEN_R], 0, 1.35),
      upperCurve: clamp(ch[CH_UPPER_LID_CURVE_R], -1, 1),
      lowerRaise: clamp(ch[CH_LOWER_LID_RAISE_R], 0, 1),
      pupilScale,
      sparkle: eyeSparkle,
      tearGlint,
      glyph: rig.eyeGlyphR,
      blinkClosed,
      ink,
    });

    // 5. Independent Left & Right Hand-Drawn Sketchbook Ink Eyebrows (supports single raised brow!)
    const browVis = clamp(ch[CH_BROW_VISIBLE], 0, 1);
    if (browVis > 0.08) {
      const browCurve = clamp(ch[CH_BROW_CURVE], -1, 1);
      this.drawParametricBrow(
        leftX,
        eyeY - 82,
        1,
        clamp(ch[CH_BROW_HEIGHT_L], -1, 1),
        clamp(ch[CH_BROW_TILT_L], -1, 1),
        browCurve,
        browVis,
        ink,
      );
      this.drawParametricBrow(
        rightX,
        eyeY - 82,
        -1,
        clamp(ch[CH_BROW_HEIGHT_R], -1, 1),
        clamp(ch[CH_BROW_TILT_R], -1, 1),
        browCurve,
        browVis,
        ink,
      );
    }

    // 6. Single crisp hand-drawn ink sweat drop on temple
    const sweat = clamp(ch[CH_SWEAT_DROP], 0, 1);
    if (sweat > 0.12) {
      const sx = rightX + 68;
      const sy = eyeY - 56 + (1 - sweat) * 6;
      ctx.save();
      ctx.globalAlpha = clamp(sweat * 1.15, 0, 1);
      ctx.beginPath();
      ctx.moveTo(sx, sy - 24);
      ctx.bezierCurveTo(sx + 13, sy - 2, sx + 14, sy + 18, sx, sy + 20);
      ctx.bezierCurveTo(sx - 14, sy + 18, sx - 13, sy - 2, sx, sy - 24);
      ctx.closePath();
      ctx.fillStyle = '#92c9f7';
      ctx.fill();
      ctx.strokeStyle = ink;
      ctx.lineWidth = 4.6;
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.ellipse(sx - 3.5, sy + 2, 2.5, 5.2, -0.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // 7. Parametric Sketchbook Ink Mouth (all 9 styles + character-synced speaking open)
    const mouthX = W * 0.5 + gx * 0.34;
    const mouthY = 382 + gy * 0.36;
    const openAmt = Math.max(clamp(ch[CH_MOUTH_OPEN], 0, 1), clamp(speakOpenFallback, 0, 1) * 0.85);
    this.drawParametricMouth({
      mx: mouthX,
      my: mouthY,
      smile: clamp(ch[CH_MOUTH_SMILE], -1, 1),
      open: openAmt,
      width: clamp(ch[CH_MOUTH_WIDTH], 0.3, 1.35),
      skew: clamp(ch[CH_MOUTH_SKEW], -1, 1),
      style: rig.mouthStyle,
      ink,
    });

    this.texture.needsUpdate = true;
  }

  private drawParametricEye(opts: {
    cx: number;
    cy: number;
    sign: 1 | -1;
    open: number;
    upperCurve: number;
    lowerRaise: number;
    pupilScale: number;
    sparkle: number;
    tearGlint: number;
    glyph: MiEyeGlyphKind;
    blinkClosed: number;
    ink: string;
  }): void {
    const ctx = this.ctx;
    const { cx, cy, sign, open, upperCurve, lowerRaise, pupilScale, sparkle, tearGlint, glyph, blinkClosed, ink } = opts;

    ctx.save();
    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const drawKissedLash = (liftY = 0, archBoost = 0) => {
      ctx.strokeStyle = ink;
      ctx.lineWidth = 8.5;
      ctx.beginPath();
      ctx.moveTo(cx + sign * 39, cy - 46 + liftY);
      ctx.quadraticCurveTo(cx + sign * 2, cy - 74 + liftY - archBoost, cx - sign * 34, cy - 64 + liftY);
      ctx.quadraticCurveTo(cx - sign * 48, cy - 62 + liftY, cx - sign * 61, cy - 70 + liftY);
      ctx.stroke();
    };

    // Full blink or closed eyes
    if (blinkClosed > 0.55 || glyph === 'gentle_closed' || open < 0.14) {
      const smileDip = upperCurve > 0.25 ? -10 * upperCurve : 6;
      ctx.lineWidth = 10.0;
      ctx.beginPath();
      ctx.moveTo(cx + sign * 35, cy + 12);
      ctx.quadraticCurveTo(cx, cy + 12 + smileDip, cx - sign * 38, cy + 10);
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (glyph === 'arc_happy') {
      const peak = -22 - Math.max(0, upperCurve) * 14;
      ctx.lineWidth = 11.8;
      ctx.beginPath();
      ctx.moveTo(cx + sign * 36, cy + 16);
      ctx.quadraticCurveTo(cx, cy + peak, cx - sign * 38, cy + 14);
      ctx.stroke();
      if (sparkle > 0.55) {
        this.drawTinyStar(cx - sign * 52, cy - 32, 10.5, '#fff9ec');
      }
      ctx.restore();
      return;
    }

    if (glyph === 'wink_arc') {
      ctx.lineWidth = 10.8;
      ctx.beginPath();
      ctx.moveTo(cx + sign * 34, cy + 10);
      ctx.quadraticCurveTo(cx, cy - 16, cx - sign * 38, cy + 8);
      ctx.stroke();
      // Cute wink corner flick
      ctx.lineWidth = 7.0;
      ctx.beginPath();
      ctx.moveTo(cx - sign * 34, cy + 6);
      ctx.lineTo(cx - sign * 50, cy - 4);
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (glyph === 'spiral_dizzy') {
      ctx.lineWidth = 7.2;
      ctx.beginPath();
      for (let t = 0; t < Math.PI * 5.2; t += 0.25) {
        const r = 3.5 + t * 2.35;
        const px = cx + Math.cos(t * sign) * r;
        const py = cy + Math.sin(t * sign) * r * 1.1;
        if (t === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (glyph === 'squiggly_fluster') {
      ctx.lineWidth = 9.0;
      ctx.beginPath();
      ctx.moveTo(cx + sign * 32, cy + 12);
      ctx.quadraticCurveTo(cx + sign * 12, cy - 16, cx, cy + 2);
      ctx.quadraticCurveTo(cx - sign * 14, cy + 18, cx - sign * 36, cy - 4);
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (glyph === 'dot_blank') {
      // Crisp white ring + tiny pinprick / blank-stare pupil
      const rx = 38;
      const ry = 52 * clamp(open, 0.72, 1.25);
      ctx.fillStyle = '#fcf8f1';
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 7.5;
      ctx.strokeStyle = ink;
      ctx.stroke();

      ctx.fillStyle = ink;
      const dotR = clamp(10.5 * pupilScale, 5.5, 16);
      ctx.beginPath();
      ctx.arc(cx, cy, dotR, 0, Math.PI * 2);
      ctx.fill();
      drawKissedLash(-4, 0);
      ctx.restore();
      return;
    }

    // Standard open / half-lidded / star_awe / crescent_smug matte-ink oval
    const openScale = clamp(open * (1 - blinkClosed * 0.75), 0.25, 1.32);
    const rx = 43 * lerp(0.95, 1.05, clamp(pupilScale - 0.5, 0, 1));
    const ry = 63 * lerp(0.76, 1.12, clamp((openScale - 0.35) / 0.95, 0, 1));

    const needsTopClip =
      glyph === 'crescent_smug' || openScale < 0.86 || upperCurve < -0.22;
    const needsBottomClip = lowerRaise > 0.14;

    ctx.save();
    if (needsTopClip || needsBottomClip) {
      const topDrop = needsTopClip
        ? clamp(
            (1.0 - Math.min(openScale, 1.0)) * 1.15 +
              Math.max(0, -upperCurve) * 0.36 +
              (glyph === 'crescent_smug' ? 0.28 : 0),
            0.08,
            0.66,
          )
        : 0;
      const topY = cy - ry + topDrop * (ry * 2.0);
      const botY = cy + ry - lowerRaise * ry * 0.62;
      const tiltRad = upperCurve < -0.15 ? -upperCurve * 0.36 * sign : 0;

      ctx.save();
      ctx.translate(cx, topY);
      ctx.rotate(tiltRad);
      ctx.beginPath();
      ctx.rect(-rx - 30, 0, (rx + 30) * 2, Math.max(12, botY - topY + 24));
      ctx.clip();

      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.ellipse(0, cy - topY, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();

      // Catchlights / sparkles inside clipped oval
      if (glyph === 'star_awe') {
        this.drawTinyStar(-6, cy - topY - 12, 16 * pupilScale, '#fffdf8');
        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.arc(13, cy - topY + 22, 6.2, 0, Math.PI * 2);
        ctx.fill();
      } else if (sparkle > 0.22) {
        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.ellipse(-11, cy - topY - 15, 7.5 + sparkle * 3.5, 9.5 + sparkle * 4.5, -0.15, 0, Math.PI * 2);
        ctx.fill();
        if (sparkle > 0.62) {
          ctx.beginPath();
          ctx.arc(13, cy - topY + 20, 5.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (tearGlint > 0.14) {
        ctx.fillStyle = `rgba(220, 242, 255, ${0.86 * tearGlint})`;
        ctx.beginPath();
        ctx.ellipse(0, cy - topY + ry * 0.66, rx * 0.56, 8.5 * tearGlint + 3, 0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();

      // Crisp upper lid ink bar
      if (needsTopClip) {
        ctx.save();
        ctx.translate(cx, topY);
        ctx.rotate(tiltRad);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 10.2;
        ctx.beginPath();
        ctx.moveTo(-rx - 14, 0);
        ctx.lineTo(rx + 14, 0);
        ctx.stroke();
        ctx.restore();
      } else {
        drawKissedLash(0, Math.max(0, upperCurve) * 8);
      }

      // Soft curved lower lid rim if smiling/smug cheek push
      if (needsBottomClip) {
        ctx.strokeStyle = ink;
        ctx.lineWidth = 6.2;
        ctx.beginPath();
        ctx.moveTo(cx - rx * 0.78, botY + 3);
        ctx.quadraticCurveTo(cx, botY - 9 * lowerRaise, cx + rx * 0.78, botY + 3);
        ctx.stroke();
      }
    } else {
      // Pure plump matte-ink oval + signature top-connected kissed lash arch!
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();

      if (glyph === 'star_awe') {
        this.drawTinyStar(cx - 5, cy - 12, 16 * pupilScale, '#fffdf8');
        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.arc(cx + 14, cy + 23, 6.2, 0, Math.PI * 2);
        ctx.fill();
        this.drawTinyStar(cx - sign * 52, cy - 48, 10.5, '#fff9ec');
      } else if (sparkle > 0.22) {
        ctx.fillStyle = '#fffdf8';
        ctx.beginPath();
        ctx.ellipse(cx - 11, cy - 16, 6.5 + sparkle * 4.5, 8.2 + sparkle * 6.5, -0.15, 0, Math.PI * 2);
        ctx.fill();
        if (sparkle > 0.62) {
          ctx.beginPath();
          ctx.arc(cx + 13, cy + 22, 5.4, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (tearGlint > 0.14) {
        ctx.fillStyle = `rgba(220, 242, 255, ${0.88 * tearGlint})`;
        ctx.beginPath();
        ctx.ellipse(cx, cy + ry * 0.68, rx * 0.55, 8.5 * tearGlint + 2.5, 0, 0, Math.PI * 2);
        ctx.fill();
      }

      const lashLift = openScale > 1.06 ? -(openScale - 1.0) * 24 : 0;
      drawKissedLash(lashLift, Math.max(0, upperCurve) * 8);
    }

    ctx.restore();
    ctx.restore();
  }

  private drawParametricBrow(
    cx: number,
    baseY: number,
    sign: 1 | -1,
    height: number,
    tilt: number,
    curve: number,
    alpha: number,
    ink: string,
  ): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.globalAlpha = clamp(alpha, 0, 1);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 6.8;
    ctx.lineCap = 'round';
    const y = baseY - height * 22;
    // +sign = inner (toward nose), -sign = outer (toward temple)
    // tilt > 0 => worried inner-up; tilt < 0 => stern inner-down
    const innerY = y - tilt * 14;
    const outerY = y + tilt * 10;
    const midY = (innerY + outerY) * 0.5 - curve * 11;

    ctx.beginPath();
    ctx.moveTo(cx + sign * 30, innerY);
    ctx.quadraticCurveTo(cx, midY, cx - sign * 34, outerY);
    ctx.stroke();
    ctx.restore();
  }

  private drawParametricMouth(opts: {
    mx: number;
    my: number;
    smile: number;
    open: number;
    width: number;
    skew: number;
    style: MiMouthStyleKind;
    ink: string;
  }): void {
    const ctx = this.ctx;
    const { mx, my, smile, open, width, skew, style, ink } = opts;

    ctx.save();
    ctx.strokeStyle = ink;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const wScale = clamp(width, 0.3, 1.35);
    const skewShift = skew * 6.5;

    // Active speaking or wide open gasp/laugh/yawn
    if (open > 0.16 && style !== 'blep_tongue' && style !== 'happy_D') {
      const mRx = lerp(8.5, 19.0, open) * lerp(0.7, 1.15, wScale);
      const mRy = lerp(8.5, 19.5, open);
      ctx.fillStyle = open < 0.54 ? '#ece3d8' : '#c97886';
      ctx.lineWidth = open < 0.54 ? 7.8 : 6.8;
      ctx.beginPath();
      if (open < 0.56 || style === 'oval_o') {
        ctx.ellipse(mx + skewShift * 0.4, my, mRx, mRy, 0, 0, Math.PI * 2);
      } else {
        ctx.moveTo(mx - mRx, my - mRy * 0.35);
        ctx.lineTo(mx + mRx, my - mRy * 0.35);
        ctx.quadraticCurveTo(mx + mRx, my + mRy * 1.15, mx, my + mRy * 1.15);
        ctx.quadraticCurveTo(mx - mRx, my + mRy * 1.15, mx - mRx, my - mRy * 0.35);
        ctx.closePath();
      }
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'happy_D') {
      const hw = 15 * wScale;
      const hh = 15 + open * 8;
      ctx.fillStyle = '#cf7f8d';
      ctx.lineWidth = 6.5;
      ctx.beginPath();
      ctx.moveTo(mx - hw, my - 4);
      ctx.lineTo(mx + hw, my - 4);
      ctx.quadraticCurveTo(mx + hw, my + hh, mx, my + hh);
      ctx.quadraticCurveTo(mx - hw, my + hh, mx - hw, my - 4);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'cat_w') {
      const hw = 16 * wScale;
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mx - hw, my - smile * 3);
      ctx.quadraticCurveTo(mx - hw * 0.5, my + 10, mx, my + 1);
      ctx.quadraticCurveTo(mx + hw * 0.5, my + 10, mx + hw, my - smile * 3 - skew * 3);
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'blep_tongue') {
      const hw = 14 * wScale;
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mx - hw, my);
      ctx.quadraticCurveTo(mx, my + 7, mx + hw, my - 1);
      ctx.stroke();
      // Cute tiny pink blep tongue peeking out!
      ctx.fillStyle = '#eb8ea0';
      ctx.lineWidth = 4.6;
      ctx.beginPath();
      ctx.moveTo(mx - 6, my + 3);
      ctx.quadraticCurveTo(mx + 2, my + 20, mx + 9, my + 3);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'wavy_fluster') {
      const hw = 14 * wScale;
      ctx.lineWidth = 5.6;
      ctx.beginPath();
      ctx.moveTo(mx - hw, my + 2);
      ctx.quadraticCurveTo(mx - hw * 0.48, my - 5, mx, my + 2);
      ctx.quadraticCurveTo(mx + hw * 0.48, my + 9, mx + hw, my + 2);
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'pout_puff') {
      const hw = 11 * wScale;
      ctx.lineWidth = 6.0;
      ctx.beginPath();
      ctx.moveTo(mx - hw + skewShift * 0.4, my + 5);
      ctx.quadraticCurveTo(mx + skewShift * 0.5, my - 4, mx + hw + skewShift * 0.4, my + 5);
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'oval_o') {
      ctx.fillStyle = '#ece3d8';
      ctx.lineWidth = 7.2;
      ctx.beginPath();
      ctx.ellipse(mx, my, 8.5 * wScale, 10.0, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return;
    }

    if (style === 'tiny_dot') {
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.arc(mx + skewShift * 0.3, my + 2, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return;
    }

    if (style === 'lip_bite') {
      const hw = 12 * wScale;
      ctx.lineWidth = 5.8;
      ctx.beginPath();
      ctx.moveTo(mx - hw, my + 2);
      ctx.quadraticCurveTo(mx - 2, my + 5, mx + hw, my);
      ctx.stroke();
      ctx.fillStyle = '#fffdf8';
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.roundRect(mx + 1, my + 1, 7, 5.5, 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      return;
    }

    // clean_curve: silent neutral stays clean & peaceful when smile ≈ 0 & skew ≈ 0!
    if (Math.abs(smile) < 0.08 && Math.abs(skew) < 0.08) {
      ctx.restore();
      return;
    }

    const hw = 13 * wScale;
    const midY = my + smile * 11;
    const leftEndY = my - smile * 2 + skew * 4;
    const rightEndY = my - smile * 2 - skew * 5;
    ctx.lineWidth = 6.0;
    ctx.beginPath();
    ctx.moveTo(mx - hw, leftEndY);
    ctx.quadraticCurveTo(mx + skewShift * 0.3, midY, mx + hw, rightEndY);
    ctx.stroke();
    ctx.restore();
  }

  private drawTinyStar(cx: number, cy: number, r: number, color: string): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(cx, cy - r);
    ctx.quadraticCurveTo(cx, cy, cx + r * 0.85, cy);
    ctx.quadraticCurveTo(cx, cy, cx, cy + r);
    ctx.quadraticCurveTo(cx, cy, cx - r * 0.85, cy);
    ctx.quadraticCurveTo(cx, cy, cx, cy - r);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  private drawBlush(cx: number, cy: number, alpha: number, withHatch: boolean): void {
    const ctx = this.ctx;
    ctx.save();
    const grad = ctx.createRadialGradient(cx, cy, 4, cx, cy, 40);
    grad.addColorStop(0, `rgba(242, 166, 174, ${alpha})`);
    grad.addColorStop(0.62, `rgba(242, 166, 174, ${alpha * 0.48})`);
    grad.addColorStop(1, 'rgba(242, 166, 174, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.ellipse(cx, cy, 38, 19, 0, 0, Math.PI * 2);
    ctx.fill();

    if (withHatch) {
      ctx.strokeStyle = `rgba(224, 122, 138, ${alpha * 0.62})`;
      ctx.lineWidth = 3.0;
      ctx.lineCap = 'round';
      for (const dx of [-7, 4]) {
        ctx.beginPath();
        ctx.moveTo(cx + dx + 3, cy - 5);
        ctx.lineTo(cx + dx - 3, cy + 5);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  public dispose(): void {
    this.texture.dispose();
  }
}

class MiEmoteGlyphSprite {
  public readonly sprite: THREE.Sprite;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly texture: THREE.CanvasTexture;
  private lastKey = '';

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 256;
    this.canvas.height = 256;
    this.ctx = this.canvas.getContext('2d')!;
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({
      map: this.texture,
      transparent: true,
      depthWrite: false,
    });
    this.sprite = new THREE.Sprite(mat);
    this.sprite.scale.set(0.46, 0.46, 1);
    this.sprite.visible = false;
  }

  public update(kind: MiEmoteGlyphKind, elapsed: number, inkHex: string): void {
    if (kind === 'none') {
      this.sprite.visible = false;
      return;
    }
    this.sprite.visible = true;
    const boilFrame = Math.floor(elapsed * 6.0) % 3;
    const key = `${kind}|${boilFrame}|${inkHex}`;
    if (key === this.lastKey) return;
    this.lastKey = key;

    const ctx = this.ctx;
    ctx.clearRect(0, 0, 256, 256);
    ctx.save();
    const jx = boilFrame === 1 ? 2.5 : boilFrame === 2 ? -2.0 : 0;
    const jy = boilFrame === 1 ? -2.0 : boilFrame === 2 ? 2.5 : 0;
    const rot = boilFrame === 1 ? 0.035 : boilFrame === 2 ? -0.03 : 0;
    ctx.translate(128 + jx, 128 + jy);
    ctx.rotate(rot);

    ctx.strokeStyle = inkHex;
    ctx.fillStyle = inkHex;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    const drawOutlineText = (txt: string, x: number, y: number, font: string, fill = inkHex) => {
      ctx.font = font;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = 14;
      ctx.strokeStyle = '#faf6ef';
      ctx.strokeText(txt, x, y);
      ctx.fillStyle = fill;
      ctx.fillText(txt, x, y);
    };

    const drawHeart = (hx: number, hy: number, s: number, fill: string) => {
      ctx.save();
      ctx.translate(hx, hy);
      ctx.scale(s, s);
      ctx.beginPath();
      ctx.moveTo(0, 18);
      ctx.bezierCurveTo(-22, -2, -25, -24, -10, -25);
      ctx.bezierCurveTo(-2, -25, 0, -15, 0, -11);
      ctx.bezierCurveTo(0, -15, 2, -25, 10, -25);
      ctx.bezierCurveTo(25, -24, 22, -2, 0, 18);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = fill;
      ctx.stroke();
      ctx.restore();
    };

    if (kind === 'exclaim') {
      drawOutlineText('!', 0, 0, '800 132px "DM Sans", system-ui, sans-serif');
    } else if (kind === 'question') {
      drawOutlineText('?', 0, 0, '700 124px "DM Sans", system-ui, sans-serif', '#7a7c84');
    } else if (kind === 'exclaim_question' || kind === 'bonked') {
      drawOutlineText('!?', 0, 0, '800 112px "DM Sans", system-ui, sans-serif');
    } else if (kind === 'sweat') {
      // Exact Ep 2 / Ep 9 / Short "Don't look at me" 3 radial sky-blue sweatdrops!
      const drops: ReadonlyArray<{ x: number; y: number; rot: number; sc: number }> = [
        { x: -34, y: 12, rot: -0.45, sc: 0.72 },
        { x: 0, y: -14, rot: -0.1, sc: 0.92 },
        { x: 34, y: -2, rot: 0.35, sc: 0.74 },
      ];
      for (const d of drops) {
        ctx.save();
        ctx.translate(d.x, d.y);
        ctx.rotate(d.rot);
        ctx.scale(d.sc, d.sc);
        ctx.beginPath();
        ctx.moveTo(0, -28);
        ctx.bezierCurveTo(16, -2, 18, 22, 0, 26);
        ctx.bezierCurveTo(-18, 22, -16, -2, 0, -28);
        ctx.closePath();
        ctx.fillStyle = '#7bb8f0';
        ctx.fill();
        ctx.lineWidth = 7;
        ctx.strokeStyle = inkHex;
        ctx.stroke();
        ctx.restore();
      }
    } else if (kind === 'music') {
      drawOutlineText('♪', -22, 10, '900 92px ui-rounded, system-ui, sans-serif');
      drawOutlineText('♫', 36, -24, '900 66px ui-rounded, system-ui, sans-serif');
    } else if (kind === 'heart') {
      drawHeart(0, 2, 1.35, '#ec6d8b');
    } else if (kind === 'pink_hearts') {
      // Ep 6 & Ep 12 floating crayon-pink hearts
      drawHeart(-36, 18, 0.96, '#ec6d8b');
      drawHeart(30, -24, 1.15, '#ec6d8b');
      drawHeart(-8, -52, 0.72, '#f28aa3');
    } else if (kind === 'anger') {
      // Hand-scribbled dark frustration knot matching Short "Shes mad."
      ctx.strokeStyle = inkHex;
      ctx.lineWidth = 8.5;
      ctx.beginPath();
      for (let i = 0; i < 18; i++) {
        const a = i * 1.15;
        const r = 16 + (i % 3) * 14;
        const px = Math.cos(a) * r * 1.1;
        const py = Math.sin(a) * r * 0.85;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    } else if (kind === 'sleep') {
      drawOutlineText('Z', -34, 26, '900 72px ui-rounded, system-ui, sans-serif');
      drawOutlineText('z', 14, -6, '900 58px ui-rounded, system-ui, sans-serif');
      drawOutlineText('z', 48, -36, '900 44px ui-rounded, system-ui, sans-serif');
    } else if (kind === 'thought') {
      ctx.fillStyle = '#faf6ef';
      ctx.strokeStyle = inkHex;
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.arc(-32, 0, 26, 0, Math.PI * 2);
      ctx.arc(0, -14, 34, 0, Math.PI * 2);
      ctx.arc(34, 0, 26, 0, Math.PI * 2);
      ctx.arc(0, 10, 30, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#faf6ef';
      ctx.fillRect(-36, -20, 72, 34);
      ctx.fillStyle = inkHex;
      for (const dx of [-24, 0, 24]) {
        ctx.beginPath();
        ctx.arc(dx, 0, 6.5, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = '#faf6ef';
      ctx.beginPath();
      ctx.arc(-18, 48, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(-28, 68, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (kind === 'sparkle') {
      // Crisp 4-point storybook sparkle (✦) + tiny twin glint
      const draw4Star = (sx: number, sy: number, r: number, fill: string) => {
        ctx.save();
        ctx.translate(sx, sy);
        ctx.beginPath();
        ctx.moveTo(0, -r);
        ctx.quadraticCurveTo(0, 0, r * 0.78, 0);
        ctx.quadraticCurveTo(0, 0, 0, r);
        ctx.quadraticCurveTo(0, 0, -r * 0.78, 0);
        ctx.quadraticCurveTo(0, 0, 0, -r);
        ctx.closePath();
        ctx.lineWidth = 10;
        ctx.strokeStyle = '#faf6ef';
        ctx.stroke();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.restore();
      };
      draw4Star(-8, 4, 50, '#f3c85c');
      draw4Star(42, -34, 24, inkHex);
    } else if (kind === 'ellipsis') {
      // Three crisp storybook dots (...)
      for (const dx of [-40, 0, 40]) {
        ctx.beginPath();
        ctx.arc(dx, 6, 13, 0, Math.PI * 2);
        ctx.lineWidth = 12;
        ctx.strokeStyle = '#faf6ef';
        ctx.stroke();
        ctx.fillStyle = inkHex;
        ctx.fill();
      }
    }

    ctx.restore();
    this.texture.needsUpdate = true;
  }

  public dispose(): void {
    this.texture.dispose();
    (this.sprite.material as THREE.SpriteMaterial).dispose();
  }
}

/**
 * Builds Mi's detached puff hand + ALL 4 Project Carousel hand-held props
 * (paintbrush, butterfly net, cozy ceramic tea mug, and garden watering can!).
 */
function buildDetachedPuffHandGroup(
  side: -1 | 1,
  handMat: THREE.Material,
  outlineMat: THREE.Material,
  fineOutlineMat: THREE.Material
): THREE.Group {
  const g = new THREE.Group();
  // Chunky low-poly faceted octagonal/icosahedral ivory-white puff hands (Front & Side turnarounds!)
  const puffGeo = new THREE.IcosahedronGeometry(0.102, 1);
  g.add(createFacetedAndOutlinePair(puffGeo, handMat, outlineMat));

  if (side === 1) {
    const propsRoot = new THREE.Group();
    propsRoot.name = 'mi_hand_props';
    g.add(propsRoot);

    // 1. White-handled Paintbrush (Ep 6 easel & Tic-Tac-Toe!)
    const brushGroup = new THREE.Group();
    brushGroup.name = 'mi_prop_brush';
    const handleGeo = new THREE.CylinderGeometry(0.013, 0.010, 0.30, 6);
    const whiteMat = new THREE.MeshBasicMaterial({ color: '#f2eee7' });
    const inkMat = new THREE.MeshBasicMaterial({ color: '#2b2633' });
    const handle = new THREE.Mesh(handleGeo, whiteMat);
    const handleOut = new THREE.Mesh(handleGeo, fineOutlineMat);
    handle.rotation.x = Math.PI * 0.44;
    handle.position.set(0.0, 0.0, 0.13);
    handleOut.rotation.copy(handle.rotation);
    handleOut.position.copy(handle.position);
    const tipGeo = new THREE.ConeGeometry(0.017, 0.058, 6);
    const tip = new THREE.Mesh(tipGeo, inkMat);
    tip.rotation.x = Math.PI * 0.44;
    tip.position.set(0.0, -0.036, 0.295);
    brushGroup.add(handle, handleOut, tip);
    brushGroup.visible = false;
    propsRoot.add(brushGroup);

    // 2. Ep 8 Long-Handled Butterfly Net!
    const netGroup = new THREE.Group();
    netGroup.name = 'mi_prop_net';
    const poleGeo = new THREE.CylinderGeometry(0.011, 0.011, 0.72, 6);
    const pole = new THREE.Mesh(poleGeo, whiteMat);
    const poleOut = new THREE.Mesh(poleGeo, fineOutlineMat);
    pole.rotation.x = Math.PI * 0.40;
    pole.position.set(0.0, 0.08, 0.30);
    poleOut.rotation.copy(pole.rotation);
    poleOut.position.copy(pole.position);

    const hoopGeo = new THREE.TorusGeometry(0.115, 0.013, 8, 16);
    const hoop = new THREE.Mesh(hoopGeo, inkMat);
    hoop.position.set(0.0, 0.19, 0.69);
    hoop.rotation.x = Math.PI * 0.40;

    const bagGeo = new THREE.ConeGeometry(0.112, 0.24, 12, 1, true);
    const bagMat = new THREE.MeshBasicMaterial({
      color: '#f5f1ea',
      transparent: true,
      opacity: 0.62,
      side: THREE.DoubleSide,
    });
    const bag = new THREE.Mesh(bagGeo, bagMat);
    bag.position.set(0.0, 0.095, 0.72);
    bag.rotation.x = Math.PI * 0.90;
    // Ep 8 White Crescent Motion-Arc VFX around Butterfly Net when swinging (`step_722_shot_3`)
    const slashGeo = new THREE.RingGeometry(0.24, 0.36, 18, 1, -0.8, 2.2);
    const slashMat = new THREE.MeshBasicMaterial({
      color: '#ffffff',
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const netSlash = new THREE.Mesh(slashGeo, slashMat);
    netSlash.name = 'mi_prop_net_slash';
    netSlash.position.set(0.0, 0.18, 0.62);
    netSlash.rotation.set(0.25, 0.2, 0);
    netSlash.visible = false;
    netGroup.add(netSlash);

    netGroup.add(pole, poleOut, hoop, bag);
    netGroup.visible = false;
    propsRoot.add(netGroup);

    // 3. Ep 8 Cozy White Ceramic Tea Mug!
    const teaGroup = new THREE.Group();
    teaGroup.name = 'mi_prop_tea';
    const mugGeo = new THREE.CylinderGeometry(0.055, 0.048, 0.105, 10);
    const mug = new THREE.Mesh(mugGeo, whiteMat);
    const mugOut = new THREE.Mesh(mugGeo, fineOutlineMat);
    mug.position.set(-0.08, 0.02, 0.05);
    mugOut.position.copy(mug.position);
    const teaTopGeo = new THREE.CircleGeometry(0.047, 10);
    const teaTop = new THREE.Mesh(
      teaTopGeo,
      new THREE.MeshBasicMaterial({ color: '#9c6c4e' })
    );
    teaTop.rotation.x = -Math.PI / 2;
    teaTop.position.set(-0.08, 0.074, 0.05);
    const earGeo = new THREE.TorusGeometry(0.026, 0.008, 6, 10);
    const ear = new THREE.Mesh(earGeo, inkMat);
    ear.position.set(-0.025, 0.02, 0.05);
    teaGroup.add(mug, mugOut, teaTop, ear);
    teaGroup.visible = false;
    propsRoot.add(teaGroup);

    // 4. Ep 8.5 Cute Garden Watering Can!
    const canGroup = new THREE.Group();
    canGroup.name = 'mi_prop_watering_can';
    const canMat = new THREE.MeshBasicMaterial({ color: '#d8cfc4' });
    const canBodyGeo = new THREE.CylinderGeometry(0.062, 0.072, 0.12, 10);
    const canBody = new THREE.Mesh(canBodyGeo, canMat);
    const canBodyOut = new THREE.Mesh(canBodyGeo, fineOutlineMat);
    canBody.position.set(0.0, -0.02, 0.12);
    canBodyOut.position.copy(canBody.position);
    const spoutGeo = new THREE.CylinderGeometry(0.012, 0.020, 0.14, 6);
    const spout = new THREE.Mesh(spoutGeo, canMat);
    const spoutOut = new THREE.Mesh(spoutGeo, fineOutlineMat);
    spout.rotation.x = Math.PI * 0.34;
    spout.position.set(0.0, 0.02, 0.21);
    spoutOut.rotation.copy(spout.rotation);
    spoutOut.position.copy(spout.position);
    canGroup.add(canBody, canBodyOut, spout, spoutOut);
    canGroup.visible = false;
    propsRoot.add(canGroup);

    // 5. Ep 4 Folded Paper Envelope (`!mail` held flat between both white hands, `step_753_shot_2`)
    const letterGroup = new THREE.Group();
    letterGroup.name = 'mi_prop_letter';
    const envGeo = new THREE.BoxGeometry(0.24, 0.025, 0.16);
    const envMat = new THREE.MeshBasicMaterial({ color: '#faf6ec' });
    const envMesh = new THREE.Mesh(envGeo, envMat);
    envMesh.position.set(-0.11, 0.01, 0.02);
    envMesh.rotation.x = 0.25;
    const envOut = new THREE.Mesh(envGeo, fineOutlineMat);
    envOut.position.copy(envMesh.position);
    envOut.rotation.copy(envMesh.rotation);
    const sealGeo = new THREE.CircleGeometry(0.024, 8);
    const sealMesh = new THREE.Mesh(sealGeo, new THREE.MeshBasicMaterial({ color: '#d85c6c' }));
    sealMesh.rotation.x = -Math.PI / 2 + 0.25;
    sealMesh.position.set(-0.11, 0.026, 0.025);
    letterGroup.add(envMesh, envOut, sealMesh);
    letterGroup.visible = false;
    propsRoot.add(letterGroup);

    // 6. Ep 2 Halftone Block carried between both floating hands (`step_738_shot_4`)
    const blockHoldGroup = new THREE.Group();
    blockHoldGroup.name = 'mi_prop_block';
    const blkGeo = new THREE.BoxGeometry(0.22, 0.22, 0.22);
    const blkMat = new THREE.MeshBasicMaterial({ color: '#e2e4e1' });
    const blkMesh = new THREE.Mesh(blkGeo, blkMat);
    blkMesh.position.set(-0.12, 0.01, 0.03);
    const blkOut = new THREE.Mesh(blkGeo, fineOutlineMat);
    blkOut.position.copy(blkMesh.position);
    blockHoldGroup.add(blkMesh, blkOut);
    blockHoldGroup.visible = false;
    propsRoot.add(blockHoldGroup);
  }

  return g;
}

function buildFrontRibbonBowGroup(
  bowMat: THREE.Material,
  outlineMat: THREE.Material
): THREE.Group {
  const g = new THREE.Group();
  g.name = 'mi_collar_bow';

  // Neat crisp square knot + balanced butterfly wings + clean hanging tails (Left turnaround!)
  const knotGeo = new THREE.BoxGeometry(0.062, 0.056, 0.046);
  g.add(createFacetedAndOutlinePair(knotGeo, bowMat, outlineMat));

  const wingGeo = new THREE.ConeGeometry(0.058, 0.125, 4);
  for (const side of [-1, 1]) {
    const wing = createFacetedAndOutlinePair(wingGeo, bowMat, outlineMat);
    wing.rotation.z = side * Math.PI * 0.46;
    wing.scale.set(1.06, 1.0, 0.35);
    wing.position.set(side * 0.074, 0.002, 0.004);
    g.add(wing);
  }

  const tailGeo = ensureDummyFaceUv(new THREE.BoxGeometry(0.036, 0.165, 0.016));
  for (const side of [-1, 1]) {
    const tail = new THREE.Mesh(tailGeo, bowMat);
    tail.position.set(side * 0.030, -0.085, 0.002);
    tail.rotation.z = side * 0.18;
    const tailOut = new THREE.Mesh(tailGeo, outlineMat);
    tailOut.position.copy(tail.position);
    tailOut.rotation.copy(tail.rotation);
    g.add(tail, tailOut);
  }

  return g;
}

export class MiCharacterRig {
  public readonly root: THREE.Group;
  public readonly bodyGroup: THREE.Group;
  public readonly headPivot: THREE.Group;
  public readonly leftHand: THREE.Group;
  public readonly rightHand: THREE.Group;
  public readonly hatContainer: THREE.Group;
  public readonly sunHatGroup: THREE.Group;
  public readonly beretGroup: THREE.Group;
  public readonly sittingLegsGroup: THREE.Group;
  public readonly hatPerchAnchor: THREE.Object3D;
  public readonly handPerchAnchor: THREE.Object3D;
  public readonly contactShadow: THREE.Mesh;
  public readonly hitboxes: THREE.Mesh[] = [];

  private readonly contactShadowMat: THREE.MeshBasicMaterial;
  private readonly cloakSwayGroup: THREE.Group;
  private readonly collarBreathGroup: THREE.Group;
  private readonly bowGroup: THREE.Group;
  private readonly hairSwayGroup: THREE.Group;
  private readonly leftSitLeg: THREE.Group;
  private readonly rightSitLeg: THREE.Group;
  private readonly walkFeetGroup: THREE.Group;
  private readonly leftWalkFoot: THREE.Mesh;
  private readonly rightWalkFoot: THREE.Mesh;
  private readonly dizzyStarsGroup: THREE.Group;
  private readonly dizzyStarTex: THREE.CanvasTexture;
  private readonly dizzyStarMat: THREE.SpriteMaterial;
  private readonly faceCanvas: MiFaceCanvas;
  private readonly emoteGlyph: MiEmoteGlyphSprite;

  private readonly skinMat: THREE.ShaderMaterial;
  private readonly hairMat: THREE.ShaderMaterial;
  private readonly cloakMat: THREE.ShaderMaterial;
  private readonly dressMat: THREE.ShaderMaterial;
  private readonly collarMat: THREE.ShaderMaterial;
  private readonly handMat: THREE.ShaderMaterial;
  private readonly bowMat: THREE.ShaderMaterial;
  private readonly hatMat: THREE.ShaderMaterial;
  private readonly hatRibbonMat: THREE.ShaderMaterial;
  private readonly outlineMat: THREE.ShaderMaterial;
  private readonly fineOutlineMat: THREE.ShaderMaterial;

  // Silky-smooth incremental animation states
  private elapsed = 0;
  private walkCyclePhase = 0;
  private smoothWalkBlend = 0;
  private smoothWalkCadence = 1.0;
  private smoothWalkAmp = 0.65;
  private smoothSitBlend = 0;
  private breathPhase = 0;
  private blinkTimer = 2.6;
  private blinkClosed = 0;
  private springPop = 0;
  private springPopVel = 0;
  private hatBounceY = 0;
  private hatBounceVel = 0;
  private prevWalkHop = 0;
  private carrySagY = 0;
  private carrySagVel = 0;
  private headLagPitch = 0;
  private headLagPitchVel = 0;
  private smoothAccelPitch = 0;
  private prevStepIdx = 0;
  private lastAutoPopTime = -10;
  private lastEmotion = 'neutral';
  private lastEmotionCategory = 'neutral';
  private wasSpeaking = false;
  private prevSpeakOpen = 0;
  private speakBeatSide = 1;
  private smoothHeadYaw = 0;
  private headYawVel = 0;
  private smoothHeadPitch = 0;
  private headPitchVel = 0;
  private smoothHeadRoll = 0;
  private headRollVel = 0;
  private smoothBodyYaw = 0;
  private prevBodyYaw = 0;
  // 2nd-order contrapposto torso lean springs (organic occasional leans, NOT robotic sine waves!)
  private bodyLeanX = 0;
  private bodyLeanXVel = 0;
  private bodyLeanZ = 0;
  private bodyLeanZVel = 0;
  // Secondary hair-bob & collar/bow follow-through springs (zero per-frame allocations)
  private hairRoll = 0;
  private hairRollVel = 0;
  private hairPitch = 0;
  private hairPitchVel = 0;
  private hairBounceY = 0;
  private hairBounceVel = 0;
  private bowPitch = 0;
  private bowPitchVel = 0;
  // Unified activity posture transition solver & pre-allocated scratch buffers
  private readonly postureState: PostureTransitionState = createPostureTransitionState();
  private readonly postureIn: PostureTransitionInput = {
    dt: 0.016,
    isWalking: false,
    isSitting: false,
    isSittingOnGround: false,
    isCrouching: false,
    isDrawing: false,
    drawingCanvas: null,
    isNapping: false,
    carryWeight: 0,
    carryEffortPhase: 'none',
    hasCarriedObject: false,
  };
  private readonly postureOut: PostureTransitionOutput = {
    activity: 'standing',
    dropY: 0,
    squashY: 0,
    pitchRad: 0,
    crouchBlend: 0,
    impulsePop: 0,
  };
  private readonly breathSample = { chestRise: 0.5, wave: 0 };
  // Organic posture & hand micro-state (holds calmly for 4.5–9.5s before naturally shifting weight)
  private postureHoldTimer = 3.2;
  private postureLeanXTarget = 0;
  private postureLeanZTarget = 0;
  private postureHeadTiltTarget = 0;
  private restHandPoseIdx = 0;
  private restHandPoseTimer = 4.6;
  // Micro-saccade eye hold (holds steady 2.2–5.2s then makes tiny natural darts)
  private microEyeX = 0;
  private microEyeY = 0;
  private microEyeTargetX = 0;
  private microEyeTargetY = 0;
  private microEyeHoldTimer = 2.8;
  // Weighted 3-phase blink envelope (closing -> hold -> relaxed open + occasional double-blink)
  private blinkPhaseTimer = 0;
  private blinkActive = false;
  private blinkDoublePending = false;
  // Pre-allocated v3 fluid ocular kinematics, speaking micro-choreography, secondary motion & curved hand arcs (ZERO GC)
  private readonly ocularState: OcularKinematicsState = createOcularKinematicsState();
  private readonly ocularIn: OcularKinematicsInput = {
    dt: 0.016,
    targetGazeX: 0,
    targetGazeY: 0,
    headYawVel: 0,
    headPitchVel: 0,
    isConversing: false,
    isTrackingMovingTarget: false,
    isLowEnergy: false,
    microFixationScale: 1,
  };
  private readonly ocularOut: OcularKinematicsOutput = createOcularKinematicsOutput();
  private readonly speakingMicroState: SpeakingMicroState = createSpeakingMicroState();
  private readonly speakingMicroOut: SpeakingMicroOutput = createSpeakingMicroOutput();
  private readonly secondaryV3State: SecondaryMotionV3State = createSecondaryMotionV3State();
  private readonly secondaryV3In: SecondaryMotionV3Input = {
    dt: 0.016,
    headYawVel: 0,
    headRollVel: 0,
    bodyYawRate: 0,
    walkWaddle: 0,
    walkBlend: 0,
    hopVel: 0,
    elapsed: 0,
    isCarouselWaltzing: false,
    isWinterBreeze: false,
  };
  private readonly secondaryV3Out: SecondaryMotionV3Output = createSecondaryMotionV3Output();
  private readonly leftHandArcOut: CurvedHandArcOutput = { arcOffsetX: 0, arcOffsetY: 0, arcOffsetZ: 0, rollZ: 0 };
  private readonly rightHandArcOut: CurvedHandArcOutput = { arcOffsetX: 0, arcOffsetY: 0, arcOffsetZ: 0, rollZ: 0 };
  // Independent 2nd-order 3D mass-spring-damper per hand (natural left/right asymmetry & turn lag!)
  private smoothLeftHand = new THREE.Vector3(-0.33, 0.47, 0.23);
  private leftHandVel = new THREE.Vector3(0, 0, 0);
  private smoothRightHand = new THREE.Vector3(0.33, 0.47, 0.23);
  private rightHandVel = new THREE.Vector3(0, 0, 0);
  private currentPalette: MiPalette = { ...BASE_PALETTE };

  constructor() {
    this.root = new THREE.Group();
    this.root.name = 'mi_character_root';

    this.faceCanvas = new MiFaceCanvas();
    this.emoteGlyph = new MiEmoteGlyphSprite();

    // Version-proof True-sRGB halftone cel materials (face integrated in skinMat — pure matte ivory in Carousel!)
    this.skinMat = createHalftoneCelMaterial({
      hex: BASE_PALETTE.skin,
      shadeFactor: 0.95,
      halftoneStrength: 0.0,
      dotScale: 6.0,
      faceMap: this.faceCanvas.texture,
    });
    this.hairMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.hair, shadeFactor: 0.78, halftoneStrength: 0.56, dotScale: 4.2 });
    this.cloakMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.cloak, shadeFactor: 0.76, halftoneStrength: 0.62, dotScale: 4.2 });
    this.dressMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.dress, shadeFactor: 0.78, halftoneStrength: 0.54, dotScale: 4.2 });
    this.collarMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.collar, shadeFactor: 0.86, halftoneStrength: 0.36, dotScale: 4.2 });
    this.handMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.hand, shadeFactor: 0.86, halftoneStrength: 0.44, dotScale: 4.2 });
    this.bowMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.bow, shadeFactor: 0.78, halftoneStrength: 0.42, dotScale: 4.2 });
    this.hatMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.hat, shadeFactor: 0.76, halftoneStrength: 0.64, dotScale: 4.2 });
    this.hatRibbonMat = createHalftoneCelMaterial({ hex: BASE_PALETTE.hatRibbon, shadeFactor: 0.84, halftoneStrength: 0.52, dotScale: 4.2 });

    this.outlineMat = createOutlineMaterial(BASE_PALETTE.outline, 0.0145);
    this.fineOutlineMat = createOutlineMaterial(BASE_PALETTE.outline, 0.010);

    // 1. Soft floor contact shadow
    const shadowCanvas = document.createElement('canvas');
    shadowCanvas.width = 128;
    shadowCanvas.height = 128;
    const sctx = shadowCanvas.getContext('2d')!;
    const sgrad = sctx.createRadialGradient(64, 64, 10, 64, 64, 60);
    sgrad.addColorStop(0, 'rgba(43, 38, 51, 0.22)');
    sgrad.addColorStop(0.7, 'rgba(43, 38, 51, 0.10)');
    sgrad.addColorStop(1, 'rgba(43, 38, 51, 0)');
    sctx.fillStyle = sgrad;
    sctx.fillRect(0, 0, 128, 128);
    const shadowTex = new THREE.CanvasTexture(shadowCanvas);
    this.contactShadowMat = new THREE.MeshBasicMaterial({
      map: shadowTex,
      transparent: true,
      opacity: 1,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -3,
      polygonOffsetUnits: -3,
    });
    this.contactShadow = new THREE.Mesh(
      new THREE.PlaneGeometry(1.16, 1.16),
      this.contactShadowMat,
    );
    this.contactShadow.rotation.x = -Math.PI / 2;
    this.contactShadow.position.y = 0.018;
    this.contactShadow.renderOrder = 2;
    this.root.add(this.contactShadow);

    // 2. Body group
    this.bodyGroup = new THREE.Group();
    this.bodyGroup.name = 'mi_body_group';
    this.root.add(this.bodyGroup);

    // 2a. 10-sided faceted dusty-plum inner dress & royal-indigo split cloak inside secondary twist/sway group
    this.cloakSwayGroup = new THREE.Group();
    this.cloakSwayGroup.name = 'mi_cloak_sway_group';
    this.cloakSwayGroup.add(
      createFacetedAndOutlinePair(buildFacetedDressGeometry(), this.dressMat, this.outlineMat),
      createFacetedAndOutlinePair(buildFacetedSplitCloakGeometry(), this.cloakMat, this.outlineMat)
    );
    this.bodyGroup.add(this.cloakSwayGroup);

    // 2b. Living breathing shawl collar + front ribbon bow group (subtle chest rise & inertial bow bob!)
    this.collarBreathGroup = new THREE.Group();
    this.collarBreathGroup.name = 'mi_collar_breath_group';
    this.bodyGroup.add(this.collarBreathGroup);

    const collarGeo = buildSmoothShawlCollarGeometry();
    this.collarBreathGroup.add(
      createFacetedAndOutlinePair(collarGeo, this.collarMat, this.fineOutlineMat)
    );

    // 2b2. Neat dark indigo inner neckline peeking cleanly inside the open front collar V
    const neckGeo = ensureDummyFaceUv(new THREE.CylinderGeometry(0.11, 0.125, 0.11, 8));
    const neckMesh = new THREE.Mesh(neckGeo, this.cloakMat);
    neckMesh.position.set(0, 0.725, 0.01);
    this.bodyGroup.add(neckMesh);

    // 2c. Neat plum-burgundy front ribbon bow + hanging tails snugly at collar V
    this.bowGroup = buildFrontRibbonBowGroup(this.bowMat, this.fineOutlineMat);
    this.bowGroup.position.set(0, 0.648, 0.258);
    this.collarBreathGroup.add(this.bowGroup);

    // 2d. Cute dangling legs & dark shoes when sitting on the park bench!
    const legs = buildSittingLegsGroup(this.fineOutlineMat);
    this.sittingLegsGroup = legs.group;
    this.leftSitLeg = legs.leftLeg;
    this.rightSitLeg = legs.rightLeg;
    this.bodyGroup.add(this.sittingLegsGroup);

    // 2e. Ep 1–12 Tiny White Oval Walking Feet peeking out from beneath the burgundy hem (`step_744_shot_3`)!
    this.walkFeetGroup = new THREE.Group();
    this.walkFeetGroup.name = 'mi_walk_feet';
    this.walkFeetGroup.visible = false;
    const footGeo = ensureDummyFaceUv(new THREE.SphereGeometry(0.064, 10, 8));
    footGeo.scale(0.88, 0.56, 1.32);
    this.leftWalkFoot = new THREE.Mesh(footGeo, this.handMat);
    this.leftWalkFoot.position.set(-0.12, 0.042, 0.22);
    const lFootOut = new THREE.Mesh(footGeo, this.fineOutlineMat);
    this.leftWalkFoot.add(lFootOut);
    this.rightWalkFoot = new THREE.Mesh(footGeo, this.handMat);
    this.rightWalkFoot.position.set(0.12, 0.042, 0.22);
    const rFootOut = new THREE.Mesh(footGeo, this.fineOutlineMat);
    this.rightWalkFoot.add(rFootOut);
    this.walkFeetGroup.add(this.leftWalkFoot, this.rightWalkFoot);
    this.bodyGroup.add(this.walkFeetGroup);

    // 3. Head pivot (snugly nestled right above the cozy cream collar — zero neck gap, zero clipping!)
    this.headPivot = new THREE.Group();
    this.headPivot.name = 'mi_head_pivot';
    this.headPivot.position.set(0, 0.768, 0);
    this.bodyGroup.add(this.headPivot);

    // 3a. Clean faceted inner head with INTEGRATED 512x512 face shader (never vanishes!)
    const headGeo = buildInnerHeadGeometry();
    const headPair = createFacetedAndOutlinePair(headGeo, this.skinMat, this.outlineMat);
    headPair.name = 'mi_head_with_face';
    this.headPivot.add(headPair);

    // 3b. Clean faceted indigo bob hair + OUTER-ONLY smooth outline hull inside a crown-pivoted
    //     secondary follow-through group (exact rest geometry preserved; subtle hair sway on turns/stops!)
    const hairGeo = buildHuggingBobHairGeometry();
    const hairFlatGeo = hairGeo.index ? hairGeo.toNonIndexed() : hairGeo.clone();
    hairFlatGeo.computeVertexNormals();
    ensureDummyFaceUv(hairFlatGeo);
    const hairOutlineGeo = buildBobHairOutlineGeometry();
    this.hairSwayGroup = new THREE.Group();
    this.hairSwayGroup.name = 'mi_hair_sway_pivot';
    this.hairSwayGroup.position.set(0, 0.52, 0);
    const hairOffsetGroup = new THREE.Group();
    hairOffsetGroup.position.set(0, -0.52, 0);
    hairOffsetGroup.add(
      new THREE.Mesh(hairFlatGeo, this.hairMat),
      new THREE.Mesh(hairOutlineGeo, this.outlineMat),
      buildBobCreaseLinesGroup()
    );
    this.hairSwayGroup.add(hairOffsetGroup);
    this.headPivot.add(this.hairSwayGroup);

    // 3c. Hat container (Ep 8 Sun Hat + optional Beret)
    this.hatContainer = new THREE.Group();
    this.hatContainer.name = 'mi_hat_container';
    this.hatContainer.position.set(0, 0.565, -0.015);
    this.hatContainer.visible = false;
    this.headPivot.add(this.hatContainer);

    this.sunHatGroup = buildWideBrimSunHatGroup(
      this.hatMat,
      this.hatRibbonMat,
      this.outlineMat,
      this.fineOutlineMat
    );
    this.sunHatGroup.rotation.x = -0.08;
    this.hatContainer.add(this.sunHatGroup);

    this.beretGroup = buildBeretGroup(this.hatMat, this.outlineMat, this.fineOutlineMat);
    this.beretGroup.position.set(0.03, 0.10, 0);
    this.beretGroup.rotation.z = -0.18;
    this.beretGroup.visible = false;
    this.hatContainer.add(this.beretGroup);

    // 3d. Butterfly Perch Anchor on top of hat/head (Ep 8: "one's on my hat!")
    this.hatPerchAnchor = new THREE.Object3D();
    this.hatPerchAnchor.name = 'mi_hat_perch_anchor';
    this.hatPerchAnchor.position.set(0, 0.68, 0.02);
    this.headPivot.add(this.hatPerchAnchor);

    // 3e. Floating 6 FPS comic emote glyph billboard + orbiting yellow cartoon dizzy stars (Short "Cheater")
    this.emoteGlyph.sprite.position.set(0.28, 0.88, 0.06);
    this.headPivot.add(this.emoteGlyph.sprite);

    const starCanvas = document.createElement('canvas');
    starCanvas.width = 128;
    starCanvas.height = 128;
    const starCtx = starCanvas.getContext('2d');
    if (starCtx) {
      starCtx.translate(64, 64);
      starCtx.beginPath();
      for (let i = 0; i < 10; i++) {
        const a = (i / 10) * Math.PI * 2 - Math.PI / 2;
        const r = i % 2 === 0 ? 48 : 22;
        const px = Math.cos(a) * r;
        const py = Math.sin(a) * r;
        if (i === 0) starCtx.moveTo(px, py);
        else starCtx.lineTo(px, py);
      }
      starCtx.closePath();
      starCtx.fillStyle = '#ffd846';
      starCtx.fill();
      starCtx.lineWidth = 8;
      starCtx.strokeStyle = '#1e1d20';
      starCtx.lineJoin = 'round';
      starCtx.stroke();
    }
    this.dizzyStarTex = new THREE.CanvasTexture(starCanvas);
    this.dizzyStarTex.colorSpace = THREE.SRGBColorSpace;
    this.dizzyStarMat = new THREE.SpriteMaterial({
      map: this.dizzyStarTex,
      transparent: true,
      depthWrite: false,
    });
    this.dizzyStarsGroup = new THREE.Group();
    this.dizzyStarsGroup.name = 'mi_dizzy_stars';
    this.dizzyStarsGroup.position.set(0, 0.66, 0);
    this.dizzyStarsGroup.visible = false;
    // 3 orbiting yellow 5-point stars evenly spaced 120° (`step_695_shot_2`)
    for (let i = 0; i < 3; i++) {
      const sp = new THREE.Sprite(this.dizzyStarMat);
      sp.scale.set(0.24, 0.24, 1);
      const ang = (i / 3) * Math.PI * 2;
      sp.position.set(Math.cos(ang) * 0.44, 0, Math.sin(ang) * 0.44);
      this.dizzyStarsGroup.add(sp);
    }
    this.headPivot.add(this.dizzyStarsGroup);

    // 4. Detached puff hands + butterfly hand-perch anchor + 4 props
    this.leftHand = buildDetachedPuffHandGroup(-1, this.handMat, this.fineOutlineMat, this.fineOutlineMat);
    this.leftHand.position.copy(this.smoothLeftHand);
    this.rightHand = buildDetachedPuffHandGroup(1, this.handMat, this.fineOutlineMat, this.fineOutlineMat);
    this.rightHand.position.copy(this.smoothRightHand);
    this.bodyGroup.add(this.leftHand, this.rightHand);

    this.handPerchAnchor = new THREE.Object3D();
    this.handPerchAnchor.name = 'mi_hand_perch_anchor';
    this.handPerchAnchor.position.set(0, 0.095, 0);
    this.rightHand.add(this.handPerchAnchor);

    // 5. Multi-zone touch hitboxes
    this.buildTouchHitboxes();

    // Enable real directional cast shadows on Yumi's solid outer body/head/hat/hand meshes
    // (skip thin DoubleSide hair crease strips to prevent mobile shadow-map shimmer!)
    this.root.traverse((obj) => {
      if (
        obj instanceof THREE.Mesh &&
        obj !== this.contactShadow &&
        !obj.name.startsWith('hitbox_') &&
        obj.parent?.name !== 'mi_bob_creases' &&
        obj.material !== this.outlineMat &&
        obj.material !== this.fineOutlineMat
      ) {
        obj.castShadow = true;
      }
    });

    this.faceCanvas.render({
      emotion: 'neutral',
      inkHex: BASE_PALETTE.outline,
      eyeDartX: 0,
      eyeDartY: 0,
      eyelidDroop: 0,
      eyeSquintHappy: 0,
      browTilt: 0,
      mouthCurve: 0,
      mouthOpen: 0,
      speakOpen: 0,
      blushIntensity: 0.30,
      blinkClosed: 0,
    });
  }

  private buildTouchHitboxes(): void {
    const hitMat = new THREE.MeshBasicMaterial({
      visible: false,
      transparent: true,
      opacity: 0,
    });

    const addZone = (
      parent: THREE.Object3D,
      zone: 'head' | 'beret' | 'face' | 'hands' | 'body',
      geo: THREE.BufferGeometry,
      pos: [number, number, number]
    ) => {
      const m = new THREE.Mesh(geo, hitMat);
      m.position.set(pos[0], pos[1], pos[2]);
      m.userData.touchZone = zone;
      m.name = `hitbox_${zone}`;
      parent.add(m);
      this.hitboxes.push(m);
    };

    addZone(this.headPivot, 'head', new THREE.SphereGeometry(0.38, 10, 8), [0, 0.36, -0.02]);
    addZone(this.headPivot, 'face', new THREE.BoxGeometry(0.44, 0.36, 0.16), [0, 0.25, 0.27]);
    addZone(this.hatContainer, 'beret', new THREE.SphereGeometry(0.34, 8, 6), [0, 0.08, 0]);
    addZone(this.bodyGroup, 'body', new THREE.CylinderGeometry(0.24, 0.48, 0.75, 10), [0, 0.38, 0]);
    addZone(this.leftHand, 'hands', new THREE.SphereGeometry(0.11, 8, 6), [0, 0, 0]);
    addZone(this.rightHand, 'hands', new THREE.SphereGeometry(0.11, 8, 6), [0, 0, 0]);
  }

  public triggerPop(strength = 0.075): void {
    this.springPopVel += clamp(strength, -0.14, 0.18) * 12.0;
  }

  public triggerHop(strength = 1.0): void {
    this.triggerPop(0.11 * clamp(strength, 0.4, 1.5));
  }

  public isEmoteActive(): boolean {
    return this.emoteGlyph.sprite.visible;
  }

  private resolveEmoteGlyph(input: MiRigInput): MiEmoteGlyphKind {
    if (input.showEmoteGlyphs === false) return 'none';
    if (input.emoteGlyphOverride) return input.emoteGlyphOverride;
    if (input.isThinking) return 'thought';
    if (input.hasActiveTimedReaction && input.expressionRig && input.expressionRig.emoteCue !== 'none') {
      return input.expressionRig.emoteCue;
    }
    const emo = (input.emotion ?? 'neutral').toLowerCase();
    if (emo === 'startled' || emo === 'startled_pinprick' || emo === 'dramatic_gasp') return 'exclaim_question';
    if (emo === 'surprised' || emo === 'awe_struck' || emo === 'eureka_aha') return 'exclaim';
    if (emo === 'confused' || emo === 'confused_tilt' || emo === 'quizzical_onebrow') return 'question';
    if (emo === 'annoyed' || emo === 'sulky' || emo === 'huffy_glare') return 'anger';
    if (emo === 'sleepy_heavy') return 'sleep';
    if (emo === 'awkward_sweat' || emo === 'dizzy_overwhelmed') return 'sweat';
    if (
      emo === 'fascinated_sparkle' ||
      emo === 'starry_eyed' ||
      emo === 'proud_puff' ||
      emo === 'proud' ||
      emo === 'playful_spark'
    ) {
      return 'sparkle';
    }
    return 'none';
  }

  public update(dtRaw: number, input: MiRigInput = {}): void {
    const dt = clamp(dtRaw, 0.001, 0.05);
    this.elapsed += dt;

    this.applyAppearance(input);

    const emo = input.emotion ?? 'neutral';
    const emoLower = emo.toLowerCase();
    const isSpeaking = Boolean(input.isSpeaking);

    // Emotion-category physical weight impulses (every expression change physically moves her mass!)
    const emoCategory =
      emoLower === 'surprised' || emoLower === 'startled' || emoLower === 'startled_pinprick' || emoLower === 'dramatic_gasp' || emoLower === 'awe_struck' || emoLower === 'starry_eyed'
        ? 'surprised'
        : emoLower === 'annoyed' || emoLower === 'pouty' || emoLower === 'pouty_cheeks' || emoLower === 'sulky' || emoLower === 'huffy_glare' || emoLower === 'tsundere_avert' || emoLower === 'tsundere'
          ? 'mad'
          : emoLower === 'sad' || emoLower === 'lonely' || emoLower === 'wistful' || emoLower === 'lonely_wistful' || emoLower === 'gloomy_shadow' || emoLower === 'melancholy' || emoLower === 'nostalgic' || emoLower === 'touched_teary' || emoLower === 'vulnerable_teary'
            ? 'sad'
            : emoLower === 'happy' || emoLower === 'beaming_joy' || emoLower === 'joyful_giddy' || emoLower === 'giggling_squint' || emoLower === 'giggling' || emoLower === 'playful_spark' || emoLower === 'proud_puff' || emoLower === 'proud' || emoLower === 'affectionate'
              ? 'happy'
              : emoLower === 'smug' || emoLower === 'smug_cat' || emoLower === 'scheming_grin' || emoLower === 'mischievous' || emoLower === 'playful_cheeky'
                ? 'smug'
                : emoLower === 'shy' || emoLower === 'shy_avert' || emoLower === 'bashful_flustered' || emoLower === 'flustered_blush' || emoLower === 'embarrassed_hide'
                  ? 'shy'
                  : emoLower === 'sleepy' || emoLower === 'sleepy_drowsy' || emoLower === 'sleepy_heavy'
                    ? 'sleepy'
                    : emoLower === 'curious' || emoLower === 'curious_headtilt' || emoLower === 'confused' || emoLower === 'confused_tilt' || emoLower === 'quizzical_onebrow' || emoLower === 'pondering_hmm' || emoLower === 'skeptical' || emoLower === 'skeptical_squint'
                      ? 'curious'
                      : 'neutral';

    if (emoCategory !== this.lastEmotionCategory) {
      this.lastEmotionCategory = emoCategory;
      const tiltDir = this.elapsed % 2 > 1 ? 1 : -1;
      if (emoCategory === 'surprised') {
        this.triggerPop(0.088);
        this.headPitchVel -= 2.3;
        this.headRollVel += tiltDir * 1.4;
        this.bodyLeanXVel -= 1.35;
        this.leftHandVel.x -= 0.7;
        this.rightHandVel.x += 0.7;
        this.leftHandVel.y += 0.55;
        this.rightHandVel.y += 0.55;
      } else if (emoCategory === 'mad') {
        this.triggerPop(-0.072);
        this.headPitchVel += 1.55;
        this.headRollVel -= 1.75;
        this.bodyLeanZVel -= 0.85;
      } else if (emoCategory === 'sad') {
        this.triggerPop(-0.048);
        this.headPitchVel += 1.05;
        this.headRollVel += 1.15;
        this.bodyLeanXVel += 0.65;
        this.leftHandVel.y -= 0.45;
        this.rightHandVel.y -= 0.45;
      } else if (emoCategory === 'happy') {
        this.triggerPop(0.068);
        this.headRollVel += tiltDir * 1.55;
        this.leftHandVel.y += 0.42;
        this.rightHandVel.y += 0.48;
      } else if (emoCategory === 'smug') {
        this.headPitchVel -= 1.15;
        this.headRollVel -= 1.55;
        this.bodyLeanZVel += 0.95;
      } else if (emoCategory === 'curious') {
        // Weighted gravity fall into curious head tilt + gentle lean in!
        this.headRollVel += tiltDir * 1.95;
        this.bodyLeanXVel += 0.85;
      } else if (emoCategory === 'shy') {
        this.triggerPop(-0.038);
        this.headPitchVel += 1.25;
        this.leftHandVel.x += 0.45;
        this.rightHandVel.x -= 0.45;
      } else if (emoCategory === 'sleepy') {
        this.headPitchVel += 1.15;
      }
      this.lastAutoPopTime = this.elapsed;
    } else if (emo !== this.lastEmotion) {
      if (this.elapsed - this.lastAutoPopTime > 0.85) {
        this.triggerPop(0.032);
        this.lastAutoPopTime = this.elapsed;
      }
    }
    this.lastEmotion = emo;
    if (isSpeaking && !this.wasSpeaking) {
      if (this.elapsed - this.lastAutoPopTime > 0.45) {
        this.triggerPop(0.042);
        this.lastAutoPopTime = this.elapsed;
      }
    }
    this.wasSpeaking = isSpeaking;

    const accel = -165.0 * this.springPop - 18.0 * this.springPopVel;
    this.springPopVel += accel * dt;
    this.springPop += this.springPopVel * dt;
    const popY = 1.0 + clamp(this.springPop, -0.08, 0.10);
    const popXZ = 1.0 / Math.sqrt(popY);

    // Silky-smooth incremental walking
    const isWalking = Boolean(input.isWalking);
    const isSitting = Boolean(input.isSitting);
    const walkEase = 1.0 - Math.exp(-8.5 * dt);
    this.smoothWalkBlend = lerp(this.smoothWalkBlend, isWalking ? 1.0 : 0.0, walkEase);
    this.smoothSitBlend = lerp(this.smoothSitBlend, isSitting ? 1.0 : 0.0, walkEase);

    const targetCadence = clamp(input.walkStrideCadence ?? 1.0, 0.7, 1.45);
    const targetAmp = clamp(input.walkBounceAmp ?? 0.65, 0.15, 1.2);
    this.smoothWalkCadence = lerp(this.smoothWalkCadence, targetCadence, 1.0 - Math.exp(-4.0 * dt));
    this.smoothWalkAmp = lerp(this.smoothWalkAmp, targetAmp, 1.0 - Math.exp(-4.0 * dt));

    const isCarouselMode = Boolean(input.carouselMode);
    const carriedWorldObj = input.carriedWorldObject ?? 'none';
    const carryWeight = clamp(input.carryWeight ?? 0, 0, 1.0);
    const carryEffortPhase = input.carryEffortPhase ?? 'none';
    const walkRateScale = 1.0 - carryWeight * 0.18;
    this.walkCyclePhase +=
      dt *
      ((isCarouselMode ? 7.2 : 6.8) * this.smoothWalkCadence * walkRateScale) *
      Math.max(0.25, this.smoothWalkBlend);
    const breathSpeed = clamp(input.breathSpeed ?? 1.0, 0.6, 1.5);
    this.breathPhase += dt * 2.0 * breathSpeed;

    // Grounded Gravity-Weighted Step Physics (parabolic gravity arc + crisp foot-plant impact squash!)
    const stepIndex = Math.floor(this.walkCyclePhase / Math.PI);
    const stepFrac = ((this.walkCyclePhase % Math.PI) + Math.PI) % Math.PI / Math.PI; // 0..1 per footstep
    const gravityParabola = 4.0 * stepFrac * (1.0 - stepFrac); // true v0*t - 0.5*g*t^2 arc
    const stepWave = isCarouselMode
      ? Math.pow(gravityParabola, 0.82)
      : 0.5 - 0.5 * Math.cos(this.walkCyclePhase * 2.0);
    // Crisp foot-plant weight impact right as each foot touches down (first 26% of stride)
    const plantPulse =
      isCarouselMode && stepFrac < 0.26
        ? Math.sin((stepFrac / 0.26) * Math.PI)
        : 0;
    const plantImpactSquash =
      -this.smoothWalkBlend * plantPulse * (0.056 + carryWeight * 0.036) * this.smoothWalkAmp;
    if (isCarouselMode && this.smoothWalkBlend > 0.35 && stepIndex !== this.prevStepIdx) {
      this.prevStepIdx = stepIndex;
      // Inject tactile downward mass impulse into head, carried object, AND floating hand springs on each footfall!
      this.headLagPitchVel += (0.55 + carryWeight * 0.45) * this.smoothWalkAmp;
      this.carrySagVel -= (0.42 + carryWeight * 0.65) * this.smoothWalkAmp;
      this.leftHandVel.y -= (0.28 + carryWeight * 0.25) * this.smoothWalkAmp;
      this.rightHandVel.y -= (0.31 + carryWeight * 0.25) * this.smoothWalkAmp;
    }

    const walkHop =
      this.smoothWalkBlend *
      stepWave *
      (isCarouselMode ? 0.062 * (1.0 - carryWeight * 0.32) : 0.042) *
      this.smoothWalkAmp;
    const walkWaddle =
      this.smoothWalkBlend *
      Math.sin(this.walkCyclePhase) *
      (isCarouselMode ? 0.076 * (1.0 + carryWeight * 0.28) : 0.052) *
      this.smoothWalkAmp;
    const walkStepSquash =
      isCarouselMode
        ? plantImpactSquash + this.smoothWalkBlend * (stepWave - 0.38) * 0.022 * this.smoothWalkAmp
        : this.smoothWalkBlend * (stepWave - 0.45) * 0.028 * this.smoothWalkAmp;

    // Secondary critically-damped mass springs (hat brim, carried-load sag, head vertical bobble lag)
    const hopVel = (walkHop - this.prevWalkHop) / Math.max(dt, 0.004);
    this.prevWalkHop = walkHop;
    const hatAccel = -165.0 * this.hatBounceY - 15.0 * this.hatBounceVel - hopVel * 0.28;
    this.hatBounceVel += hatAccel * dt;
    this.hatBounceY = clamp(this.hatBounceY + this.hatBounceVel * dt, -0.052, 0.072);
    this.hatContainer.position.y = 0.565 + this.hatBounceY;

    const carryTargetSag = -carryWeight * 0.045;
    const carryAccel = -135.0 * (this.carrySagY - carryTargetSag) - 14.5 * this.carrySagVel - hopVel * (0.22 + carryWeight * 0.25);
    this.carrySagVel += carryAccel * dt;
    this.carrySagY = clamp(this.carrySagY + this.carrySagVel * dt, -0.11, 0.055);

    const headLagAccel = -120.0 * this.headLagPitch - 14.0 * this.headLagPitchVel - hopVel * 0.48;
    this.headLagPitchVel += headLagAccel * dt;
    this.headLagPitch = clamp(this.headLagPitch + this.headLagPitchVel * dt, -0.14, 0.16);

    // Unified Critically-Damped Activity Posture Transition Blending (standing <-> crouch <-> draw <-> sit <-> grab/throw)
    const pIn = this.postureIn;
    pIn.dt = dt;
    pIn.isWalking = isWalking;
    pIn.isSitting = isSitting;
    pIn.isSittingOnGround = Boolean(input.isSittingOnGround);
    pIn.isCrouching = Boolean(input.isCrouching);
    pIn.isDrawing = Boolean(input.isDrawing);
    pIn.drawingCanvas = input.drawingCanvas ?? null;
    pIn.isNapping = Boolean(input.isNapping);
    pIn.carryWeight = carryWeight;
    pIn.carryEffortPhase = carryEffortPhase;
    pIn.hasCarriedObject = carriedWorldObj !== 'none';
    const posture = stepPostureTransition(this.postureState, pIn, this.postureOut);
    if (posture.impulsePop !== 0) {
      this.triggerPop(posture.impulsePop);
    }
    const squatDropY = posture.dropY;
    const squatScaleY = posture.squashY;
    const effortPitch = posture.pitchRad;

    // Smooth acceleration/deceleration momentum pitch
    const accelPitchTarget = clamp(input.bodyAccelPitch ?? 0, -0.16, 0.18);
    this.smoothAccelPitch = lerp(this.smoothAccelPitch, accelPitchTarget, 1.0 - Math.exp(-9.0 * dt));

    // Organic occasional contrapposto weight shifts & leans (holds steadily 4.8–9.8s, NOT robotic sine waves!)
    if (!isWalking && !isSitting && carriedWorldObj === 'none') {
      this.postureHoldTimer -= dt;
      if (this.postureHoldTimer <= 0) {
        this.postureHoldTimer = 4.8 + Math.random() * 5.2;
        const rollPick = Math.random();
        if (rollPick < 0.32) {
          // Serene centered stillness
          this.postureLeanZTarget = 0;
          this.postureLeanXTarget = 0.01;
          this.postureHeadTiltTarget = 0;
        } else if (rollPick < 0.68) {
          // Gentle contrapposto weight shift onto one foot + opposite soft head balance
          const side = Math.random() < 0.5 ? -1 : 1;
          this.postureLeanZTarget = side * (0.032 + Math.random() * 0.026);
          this.postureLeanXTarget = (Math.random() - 0.35) * 0.035;
          this.postureHeadTiltTarget = -side * (0.045 + Math.random() * 0.045);
        } else {
          // Subtle attentive forward lean
          this.postureLeanZTarget = (Math.random() - 0.5) * 0.024;
          this.postureLeanXTarget = 0.042 + Math.random() * 0.028;
          this.postureHeadTiltTarget = (Math.random() - 0.5) * 0.075;
        }
      }
    } else {
      this.postureLeanXTarget = 0;
      this.postureLeanZTarget = 0;
      this.postureHeadTiltTarget = 0;
    }

    // 2nd-order heavy torso lean springs (combines context lean + contrapposto shift with true mass!)
    const targetBodyLeanX = clamp((input.contextLeanFwd ?? 0) + this.postureLeanXTarget, -0.14, 0.18);
    const targetBodyLeanZ = clamp((input.contextLeanSide ?? 0) + this.postureLeanZTarget, -0.11, 0.11);
    this.bodyLeanXVel += (-38.0 * (this.bodyLeanX - targetBodyLeanX) - 10.6 * this.bodyLeanXVel) * dt;
    this.bodyLeanX = clamp(this.bodyLeanX + this.bodyLeanXVel * dt, -0.18, 0.22);
    this.bodyLeanZVel += (-34.0 * (this.bodyLeanZ - targetBodyLeanZ) - 10.2 * this.bodyLeanZVel) * dt;
    this.bodyLeanZ = clamp(this.bodyLeanZ + this.bodyLeanZVel * dt, -0.14, 0.14);

    // Orbiting yellow cartoon dizzy stars around Yumi's hat brim (Short "Cheater" & block bonks)
    const showDizzyStars = Boolean(input.isDizzy);
    this.dizzyStarsGroup.visible = showDizzyStars;
    if (showDizzyStars) {
      this.dizzyStarsGroup.position.y = input.wearHat ? 0.68 : 0.58;
      this.dizzyStarsGroup.rotation.y = this.elapsed * 3.8;
      this.dizzyStarsGroup.rotation.z = Math.sin(this.elapsed * 2.6) * 0.12;
    }

    const breathSample = sampleOrganicBreath(this.breathPhase, this.breathSample);
    const breath = breathSample.wave * 0.0095;
    const idleSway =
      (1.0 - this.smoothWalkBlend * 0.6) *
      Math.sin(this.elapsed * 1.25) *
      (isCarouselMode ? 0.0025 : 0.012) *
      clamp(input.cloakSwayAmp ?? 1.0, 0, 1.4);

    const waltzActive = Boolean(input.isCarouselSwaying) && !isWalking && emoCategory !== 'mad';

    // Speaking micro-choreography (punctuation ?/! lash lift & head tilt, soft syllable nods, natural think-glances)
    const speakMicro = stepSpeakingMicroChoreography(
      this.speakingMicroState,
      isSpeaking,
      input.speechChar ?? '',
      input.speechCharIndex ?? -1,
      dt,
      this.speakingMicroOut,
    );

    // Subtle living chest rise on collar & 2-axis inertial ribbon-bow micro-flutter
    const chestRise = breathSample.chestRise;
    this.collarBreathGroup.position.y = chestRise * 0.0056;
    this.collarBreathGroup.rotation.x = (0.5 - chestRise) * 0.022;
    const bowTargetPitch = chestRise * 0.042 + clamp(this.smoothAccelPitch * 0.42, -0.06, 0.06);
    const bowAccel = -125.0 * (this.bowPitch - bowTargetPitch) - 12.2 * this.bowPitchVel - hopVel * 0.42;
    this.bowPitchVel += bowAccel * dt;
    this.bowPitch = clamp(this.bowPitch + this.bowPitchVel * dt, -0.12, 0.14);

    // Secondary fluid motion v3 (3-axis hair yaw lag, 2-axis bow roll, cloak skirt twist/sway & 3/4 waltz pulse)
    const secIn = this.secondaryV3In;
    secIn.dt = dt;
    secIn.headYawVel = this.headYawVel;
    secIn.headRollVel = this.headRollVel;
    secIn.bodyYawRate = (this.smoothBodyYaw - this.prevBodyYaw) / Math.max(dt, 0.004);
    secIn.walkWaddle = walkWaddle;
    secIn.walkBlend = this.smoothWalkBlend;
    secIn.hopVel = hopVel;
    secIn.elapsed = this.elapsed;
    secIn.isCarouselWaltzing = waltzActive;
    secIn.isWinterBreeze = Boolean(input.isWinterBreeze);
    const secV3 = stepSecondaryMotionV3(this.secondaryV3State, secIn, this.secondaryV3Out);

    this.bowGroup.rotation.set(this.bowPitch, 0, secV3.bowRollRad);
    this.cloakSwayGroup.rotation.set(0, secV3.cloakTwistYRad, secV3.cloakSwayZRad);

    const slump = clamp(input.torsoSlump ?? 0, 0, 1);
    const leanFwd =
      clamp(input.torsoLeanForward ?? 0, -0.16, 0.20) +
      slump * 0.05 +
      effortPitch +
      this.smoothAccelPitch +
      this.bodyLeanX;

    const scaleBase = clamp(input.characterScale ?? 1.0, 0.75, 1.35);
    const finalScaleY = scaleBase * popY * (1.0 + breath + walkStepSquash + squatScaleY - slump * 0.025);
    const finalScaleXZ = scaleBase * popXZ * (1.0 - (breath + walkStepSquash + squatScaleY) * 0.48);
    this.bodyGroup.scale.set(finalScaleXZ, finalScaleY, finalScaleXZ);
    this.bodyGroup.position.y = Math.max(-0.115, walkHop + squatDropY + secV3.waltzLiftY);
    const maxTiltRad = (clamp(input.maxCloakTiltDeg ?? 9.5, 4.0, 14.0) * Math.PI) / 180;
    this.bodyGroup.rotation.z = clamp(walkWaddle + idleSway + this.bodyLeanZ + secV3.waltzRollRad * 0.35, -maxTiltRad, maxTiltRad);
    this.bodyGroup.rotation.x = clamp(leanFwd, -0.22, 0.34);

    // Show & gently swing cute dangling legs while sitting on the bench!
    this.sittingLegsGroup.visible = this.smoothSitBlend > 0.35;
    if (this.sittingLegsGroup.visible) {
      this.leftSitLeg.rotation.x = -0.15 + Math.sin(this.elapsed * 2.3) * 0.14;
      this.rightSitLeg.rotation.x = -0.15 + Math.sin(this.elapsed * 2.3 + Math.PI) * 0.14;
    }

    // Ep 1–12 Tiny White Oval Feet peeking beneath dress hem while walking (`step_744_shot_3`)
    const showWalkFeet = isCarouselMode && this.smoothWalkBlend > 0.12 && this.smoothSitBlend < 0.35;
    this.walkFeetGroup.visible = showWalkFeet;
    if (showWalkFeet) {
      const strideSin = Math.sin(this.walkCyclePhase);
      const strideCos = Math.cos(this.walkCyclePhase);
      this.leftWalkFoot.position.set(
        -0.12,
        0.04 + Math.max(0, strideSin) * 0.055,
        0.16 + strideSin * 0.18,
      );
      this.rightWalkFoot.position.set(
        0.12,
        0.04 + Math.max(0, -strideSin) * 0.055,
        0.16 - strideSin * 0.18,
      );
      this.leftWalkFoot.rotation.x = -strideCos * 0.24;
      this.rightWalkFoot.rotation.x = strideCos * 0.24;
    }

    // Smooth head-first turns (exact bodyGroup yaw compensation so local +Z aligns dead-center)
    const rigCh = input.expressionRig?.channels;
    const exprTiltRoll = rigCh ? clamp(rigCh[CH_HEAD_TILT_BIAS], -1, 1) * 0.14 : 0;
    const exprPitchBias = rigCh ? clamp(rigCh[CH_HEAD_PITCH_BIAS], -1, 1) * 0.12 : 0;
    const activeHandPose: MiHandPoseId = input.handPose ?? input.expressionRig?.handPose ?? 'hands_rest';
    const tsundereYawBias = activeHandPose === 'hands_tsundere_turn' ? 0.34 : 0;
    const isHugging = activeHandPose === 'hands_hug_embrace';
    const hugPitchBias = isHugging ? 0.055 + Math.sin(this.breathPhase * 0.9) * 0.014 : 0;
    const hugRollBias = isHugging ? 0.115 + Math.sin(this.breathPhase * 0.7) * 0.018 : 0;

    const targetHeadYaw = clamp((input.headYawOffset ?? 0) + tsundereYawBias, -0.95, 0.95);
    const isSadHead =
      emoLower === 'sad' || emoLower === 'lonely' || emoLower === 'wistful' || emoLower === 'lonely_wistful' || emoLower === 'gloomy_shadow' || emoLower === 'melancholy';
    const isProudHead = emoLower === 'proud_puff' || emoLower === 'proud';
    const isGiggleHead = emoLower === 'giggling_squint' || emoLower === 'giggling' || emoLower === 'beaming_joy';
    const isBlepOrSmugHead = emoLower === 'cheeky_blep' || emoLower === 'playful_cheeky' || emoLower === 'smug_cat' || emoLower === 'scheming_grin';
    const waltzRoll = secV3.waltzRollRad;
    const waltzPitch = secV3.waltzPitchRad;
    const emotionPitchDelta =
      (isSadHead ? 0.095 : 0) +
      (isProudHead ? -0.075 : 0) +
      (isGiggleHead ? Math.sin(this.elapsed * 11.2) * 0.024 : 0) +
      waltzPitch +
      speakMicro.headNodPitchRad;
    const emotionRollDelta =
      (isBlepOrSmugHead ? -0.085 : 0) +
      (isProudHead ? 0.055 : 0) +
      (isGiggleHead ? Math.sin(this.elapsed * 5.6) * 0.042 : 0) +
      waltzRoll +
      speakMicro.headTiltRollRad;
    const targetHeadPitch =
      clamp((input.headPitchOffset ?? 0) + exprPitchBias + hugPitchBias + emotionPitchDelta, -0.34, 0.40) + slump * 0.05;
    const targetHeadRoll = clamp(
      (input.headTiltRollZ ?? 0) + exprTiltRoll + hugRollBias + this.postureHeadTiltTarget + emotionRollDelta,
      -0.36,
      0.36,
    );
    const targetShoulderYaw = clamp(
      (input.shoulderAngleAway ?? 0) + (activeHandPose === 'hands_tsundere_turn' ? -0.18 : 0),
      -0.32,
      0.32,
    );

    // True 2nd-Order Weighted Chibi Head Springs (real rotational mass + soft organic settle overshoot!)
    const headSpeedScale = clamp((input.headTurnSpeed ?? 10.5) / 10.5, 0.55, 1.65);
    const kYaw = 82.0 * headSpeedScale;
    const dYaw = 14.8 * Math.sqrt(headSpeedScale);
    const kTilt = (isSadHead || emoCategory === 'sleepy' ? 48.0 : 68.0) * headSpeedScale;
    const dTilt = (isSadHead || emoCategory === 'sleepy' ? 11.8 : 12.6) * Math.sqrt(headSpeedScale);

    this.headYawVel += (-kYaw * (this.smoothHeadYaw - targetHeadYaw) - dYaw * this.headYawVel) * dt;
    this.smoothHeadYaw = clamp(this.smoothHeadYaw + this.headYawVel * dt, -1.05, 1.05);

    this.headPitchVel += (-kTilt * (this.smoothHeadPitch - targetHeadPitch) - dTilt * this.headPitchVel) * dt;
    this.smoothHeadPitch = clamp(this.smoothHeadPitch + this.headPitchVel * dt, -0.42, 0.48);

    this.headRollVel += (-kTilt * (this.smoothHeadRoll - targetHeadRoll) - dTilt * this.headRollVel) * dt;
    this.smoothHeadRoll = clamp(this.smoothHeadRoll + this.headRollVel * dt, -0.38, 0.38);

    const bodyLerp = 1.0 - Math.exp(-4.8 * dt);
    this.prevBodyYaw = this.smoothBodyYaw;
    this.smoothBodyYaw = lerp(
      this.smoothBodyYaw,
      targetShoulderYaw + targetHeadYaw * 0.22,
      bodyLerp
    );
    const bodyYawRate = (this.smoothBodyYaw - this.prevBodyYaw) / Math.max(dt, 0.004);

    this.bodyGroup.rotation.y = this.smoothBodyYaw;
    this.headPivot.rotation.set(
      this.smoothHeadPitch + this.headLagPitch,
      this.smoothHeadYaw - this.smoothBodyYaw,
      this.smoothHeadRoll - walkWaddle * 0.42 - this.bodyLeanZ * 0.35
    );

    // Fluid 3-Axis Hair-Bob Secondary Follow-Through (reacts organically to head turns, tilts, walk stops & hops; zero cheek clipping!)
    const hairTurnImpulse = clamp(-(this.headYawVel * 0.024 + this.headRollVel * 0.032 + bodyYawRate * 0.020), -0.58, 0.58);
    const hairPitchImpulse = clamp(-(this.headPitchVel * 0.022 + this.smoothAccelPitch * 0.36), -0.44, 0.44);
    this.hairRollVel += (-132.0 * this.hairRoll - 13.4 * this.hairRollVel + hairTurnImpulse * 18.0) * dt;
    this.hairRoll = clamp(this.hairRoll + this.hairRollVel * dt, -0.056, 0.056);
    this.hairPitchVel += (-126.0 * this.hairPitch - 13.0 * this.hairPitchVel + hairPitchImpulse * 16.0) * dt;
    this.hairPitch = clamp(this.hairPitch + this.hairPitchVel * dt, -0.046, 0.046);
    this.hairBounceVel += (-162.0 * this.hairBounceY - 14.2 * this.hairBounceVel - hopVel * 0.22) * dt;
    this.hairBounceY = clamp(this.hairBounceY + this.hairBounceVel * dt, -0.024, 0.028);
    this.hairSwayGroup.rotation.set(this.hairPitch, secV3.hairYawRad, this.hairRoll);
    this.hairSwayGroup.scale.set(1.0 - this.hairBounceY * 0.35, 1.0 + this.hairBounceY, 1.0 - this.hairBounceY * 0.35);

    // Update butterfly hat perch anchor height smoothly based on hat state
    this.hatPerchAnchor.position.y = input.wearHat ? 0.785 : 0.675;

    // Resolve active hand-held prop
    const activeProp: MiHeldProp = input.isDrawing
      ? 'brush'
      : input.heldProp ?? 'none';
    const propsRoot = this.rightHand.getObjectByName('mi_hand_props');
    if (propsRoot) {
      const setVis = (name: string, v: boolean) => {
        const o = propsRoot.getObjectByName(name);
        if (o) o.visible = v;
      };
      setVis('mi_prop_brush', activeProp === 'brush');
      setVis('mi_prop_net', activeProp === 'net');
      setVis('mi_prop_tea', activeProp === 'tea');
      setVis('mi_prop_watering_can', activeProp === 'watering_can');
      setVis('mi_prop_letter', activeProp === 'letter');
      setVis('mi_prop_block', activeProp === 'block');
      const netSlash = propsRoot.getObjectByName('mi_prop_net_slash');
      if (netSlash) {
        netSlash.visible = activeProp === 'net' && Boolean(input.isSwingingNet);
        if (netSlash.visible) {
          netSlash.rotation.z = Math.sin(this.elapsed * 16.0) * 0.9;
        }
      }
    }

    // Organic Non-Scripted Hand Motion (hold-based micro-postures + phrase-beat impulses + independent 2nd-order mass springs!)
    const spread = clamp(input.handSpread ?? 0, -0.08, 0.22);
    const hHeight = clamp(input.handHeightOffset ?? 0, -0.08, 0.16);
    const asym = clamp(input.handAsymmetry ?? 0, -1, 1);
    // Tiny organic breath lift ONLY (70% quieter than old scripted sine wave!)
    const bobL = Math.sin(this.breathPhase * 0.92) * (isCarouselMode ? 0.0055 : 0.014);
    const bobR = Math.sin(this.breathPhase * 0.87 + 1.45) * (isCarouselMode ? 0.0055 : 0.014);

    // Slowly cycle organic resting hand micro-postures every 4.6–9.8s and HOLD calmly (never oscillating!)
    if (!isWalking && carriedWorldObj === 'none' && activeProp === 'none') {
      this.restHandPoseTimer -= dt;
      if (this.restHandPoseTimer <= 0) {
        this.restHandPoseTimer = 4.6 + Math.random() * 5.4;
        const nextPose = Math.floor(Math.random() * 6);
        this.restHandPoseIdx = nextPose === this.restHandPoseIdx ? (nextPose + 1) % 6 : nextPose;
      }
    }

    // Phrase-punctuated speaking hand beat impulses driven by REAL speech cadence (NOT Math.sin(t * 7.2)!)
    const liveSpeakOpen = clamp(input.speakOpen ?? 0, 0, 1);
    if (isSpeaking && liveSpeakOpen > 0.36 && this.prevSpeakOpen <= 0.36 && carriedWorldObj === 'none') {
      this.speakBeatSide = -this.speakBeatSide;
      const beatAmp = 0.28 + Math.random() * 0.22;
      if (this.speakBeatSide > 0) {
        this.rightHandVel.y += beatAmp;
        this.rightHandVel.z += beatAmp * 0.55;
      } else {
        this.leftHandVel.y += beatAmp * 0.85;
        this.leftHandVel.z += beatAmp * 0.45;
      }
    }
    this.prevSpeakOpen = liveSpeakOpen;

    const isCarrying = Boolean(input.isCarrying);
    const isWinding = Boolean(input.isWindingCarousel);
    const isSwingingNet = Boolean(input.isSwingingNet);
    const isCheering =
      Boolean(input.isCheering) || (emoLower === 'joyful_giddy' && activeProp === 'none');
    const isStartled = emoLower === 'startled' || emoLower === 'surprised';
    const isShyOrSad =
      emoLower === 'shy' || emoLower === 'bashful_flustered' || isSadHead;

    const speakGest = isCarouselMode ? 0 : isSpeaking ? Math.sin(this.elapsed * 7.2) * 0.024 : 0;

    let lx: number, ly: number, lz: number;
    let rx: number, ry: number, rz: number;
    let rightRotX = 0;
    let rightRotY = 0;

    if (activeProp === 'brush') {
      lx = -0.22;
      ly = 0.50 + bobL;
      lz = 0.29;
      rx = 0.18 + Math.sin(this.elapsed * 9.0) * 0.055;
      ry = 0.58 + Math.cos(this.elapsed * 7.4) * 0.035;
      rz = 0.44;
    } else if (activeProp === 'net') {
      lx = -0.32;
      ly = 0.46 + bobL;
      lz = 0.23;
      const swing = isSwingingNet ? Math.sin(this.elapsed * 14.0) : Math.sin(this.elapsed * 2.2) * 0.15;
      rx = 0.28 + swing * 0.10;
      ry = 0.54 + (isSwingingNet ? Math.abs(swing) * 0.12 : bobR);
      rz = 0.34;
      rightRotX = isSwingingNet ? -0.35 + swing * 0.65 : -0.10;
      rightRotY = isSwingingNet ? swing * 0.45 : 0.15;
    } else if (activeProp === 'tea') {
      // Cozy two-handed mug hold right in front of chest (Ep 8 04:58!)
      lx = -0.10;
      ly = 0.53 + bobL * 0.4;
      lz = 0.35;
      rx = 0.10;
      ry = 0.53 + bobR * 0.4;
      rz = 0.35;
    } else if (activeProp === 'watering_can') {
      lx = -0.30;
      ly = 0.46 + bobL;
      lz = 0.24;
      rx = 0.24;
      ry = 0.52 + bobR;
      rz = 0.38;
      rightRotX = 0.38 + Math.sin(this.elapsed * 5.0) * 0.12;
    } else if (isWinding) {
      // Winding the Carousel Music Box crank in cute small circles (Ep 6 03:30!)
      const crank = this.elapsed * 9.0;
      lx = -0.28;
      ly = 0.46 + bobL;
      lz = 0.26;
      rx = 0.20 + Math.cos(crank) * 0.065;
      ry = 0.48 + Math.sin(crank) * 0.065;
      rz = 0.39;
    } else if (carriedWorldObj === 'ball') {
      // Physically cradling the actual 3D white halftone ball (r=0.25) between BOTH hands with real weight sag!
      const isSquat = carryEffortPhase === 'squat_grab';
      const liftY = isSquat ? 0.34 : 0.56 + this.carrySagY;
      const liftZ = isSquat ? 0.48 : 0.44;
      lx = -0.255;
      ly = liftY + bobL * 0.3;
      lz = liftZ;
      rx = 0.255;
      ry = liftY + bobR * 0.3;
      rz = liftZ;
    } else if (carriedWorldObj === 'block') {
      // Physically gripping & lifting a heavy 0.36m halftone cube with BOTH white sphere hands!
      const isSquat = carryEffortPhase === 'squat_grab';
      const liftY = isSquat ? 0.33 : 0.59 + this.carrySagY;
      const liftZ = isSquat ? 0.46 : 0.42;
      lx = -0.225;
      ly = liftY + bobL * 0.25;
      lz = liftZ;
      rx = 0.225;
      ry = liftY + bobR * 0.25;
      rz = liftZ;
    } else if (carriedWorldObj === 'lantern') {
      // Carrying the real glowing amber lantern out in front on right hand with pendulum weight!
      lx = -0.30;
      ly = 0.44 + bobL * 0.6;
      lz = 0.24;
      rx = 0.24;
      ry = 0.60 + this.carrySagY + bobR * 0.35;
      rz = 0.42;
    } else if (carriedWorldObj === 'watering_can') {
      // Physically lifting & tilting the real 3D halftone watering can to pour over crayon flowers!
      lx = -0.20;
      ly = 0.52 + this.carrySagY;
      lz = 0.36;
      rx = 0.20;
      ry = 0.55 + this.carrySagY;
      rz = 0.42;
      rightRotX = 0.48 + Math.sin(this.elapsed * 5.2) * 0.14;
    } else if (carryEffortPhase === 'windup_throw') {
      // Crisp follow-through lunge right after tossing a ball or block!
      lx = -0.24;
      ly = 0.66;
      lz = 0.48;
      rx = 0.24;
      ry = 0.66;
      rz = 0.48;
    } else if (isCarrying) {
      lx = -0.16;
      ly = 0.50 + bobL * 0.4;
      lz = 0.39;
      rx = 0.16;
      ry = 0.50 + bobR * 0.4;
      rz = 0.39;
    } else if (activeProp === 'letter' || activeProp === 'block') {
      // Ep 2 & Ep 4 Two-handed front hold for folded envelope (`!mail`) or halftone block (`step_738_shot_4`)
      lx = -0.12;
      ly = 0.50 + bobL * 0.4;
      lz = 0.36;
      rx = 0.12;
      ry = 0.50 + bobR * 0.4;
      rz = 0.36;
    } else if (isCarouselMode && isCheering && activeProp === 'none') {
      // Exact Short "Cheater" / Ep 10 victory cheer: BOTH white sphere hands raised high beside her plum hat (`step_560.png`)!
      const cheerBob = Math.sin(this.elapsed * 10.5) * 0.045;
      lx = -0.34;
      ly = 1.18 + cheerBob;
      lz = 0.16;
      rx = 0.34;
      ry = 1.18 - cheerBob;
      rz = 0.16;
    } else if (activeHandPose === 'hands_happy_clap' || (isCheering && !input.expressionRig)) {
      // Rhythmic delighted orb-clapping near chest (engine enforces <= 2.2s auto-return!)
      const clap = Math.abs(Math.sin(this.elapsed * 11.5));
      const gap = 0.07 + clap * 0.13;
      lx = -gap;
      ly = 0.68 + clap * 0.05;
      lz = 0.32;
      rx = gap;
      ry = 0.68 + clap * 0.05;
      rz = 0.32;
    } else if (activeHandPose === 'hands_startled_flinch' || (isStartled && !input.expressionRig)) {
      // Both orbs snap outward & slightly up in crisp recoil (snugly within sleeve tether)
      lx = -0.37;
      ly = 0.64 + bobL;
      lz = 0.23;
      rx = 0.37;
      ry = 0.64 + bobR;
      rz = 0.23;
    } else if (activeHandPose === 'hands_chin_think') {
      // One orb rises gently beneath chin, the other rests calmly by side
      lx = -0.30;
      ly = 0.46 + bobL;
      lz = 0.24;
      rx = 0.11;
      ry = 0.72 + bobR * 0.45;
      rz = 0.35;
    } else if (activeHandPose === 'hands_shy_fidget') {
      // Both orbs pulled close together at chest with tiny nervous counter-bob
      const fidget = Math.sin(this.elapsed * 5.6) * 0.014;
      lx = -0.11 - fidget * 0.5;
      ly = 0.49 + fidget;
      lz = 0.34;
      rx = 0.11 + fidget * 0.5;
      ry = 0.49 - fidget;
      rz = 0.34;
    } else if (activeHandPose === 'hands_embarrassed_peek') {
      // Both orbs lift near lower cheeks so she peeks bashfully over them
      lx = -0.17;
      ly = 0.76 + bobL * 0.4;
      lz = 0.35;
      rx = 0.17;
      ry = 0.76 + bobR * 0.4;
      rz = 0.35;
    } else if (activeHandPose === 'hands_hips_pout') {
      // Both orbs tucked firmly against cloak waist
      lx = -0.29;
      ly = 0.43 + bobL * 0.3;
      lz = 0.16;
      rx = 0.29;
      ry = 0.43 + bobR * 0.3;
      rz = 0.16;
    } else if (activeHandPose === 'hands_wave_greet') {
      // Friendly side-to-side wave on right orb (stays organically tethered to right sleeve)
      const wave = Math.sin(this.elapsed * 9.0) * 0.068;
      lx = -0.30;
      ly = 0.46 + bobL;
      lz = 0.24;
      rx = 0.31 + wave;
      ry = 0.78 + Math.abs(wave) * 0.18;
      rz = 0.26;
    } else if (activeHandPose === 'hands_point_prop') {
      // One orb extends smoothly forward-right to gesture toward a prop
      lx = -0.29;
      ly = 0.47 + bobL;
      lz = 0.24;
      rx = 0.25;
      ry = 0.61 + bobR * 0.5;
      rz = 0.40;
    } else if (activeHandPose === 'hands_shrug_idk') {
      // Both orbs float outward & slightly higher with gentle bob (snugly near sleeve cuffs)
      lx = -0.37;
      ly = 0.57 + bobL * 1.1;
      lz = 0.26;
      rx = 0.37;
      ry = 0.57 + bobR * 1.1;
      rz = 0.26;
    } else if (activeHandPose === 'hands_scheming_rub') {
      // Both orbs hover close in front of chest in tiny mischievous circles
      const spin = this.elapsed * 7.8;
      lx = -0.10 + Math.cos(spin) * 0.022;
      ly = 0.55 + Math.sin(spin) * 0.02;
      lz = 0.36;
      rx = 0.10 - Math.cos(spin) * 0.022;
      ry = 0.55 - Math.sin(spin) * 0.02;
      rz = 0.36;
    } else if (activeHandPose === 'hands_yawn_rub') {
      // One orb softly rises toward cheek/eye in sleepy rub
      const rub = Math.sin(this.elapsed * 3.8) * 0.018;
      lx = -0.30;
      ly = 0.44 + bobL * 0.5;
      lz = 0.23;
      rx = 0.16 + rub;
      ry = 0.78 + Math.cos(this.elapsed * 3.8) * 0.014;
      rz = 0.34;
    } else if (activeHandPose === 'hands_wistful_clutch') {
      // Orbs tucked gently against heart
      lx = -0.13;
      ly = 0.52 + bobL * 0.45;
      lz = 0.33;
      rx = 0.13;
      ry = 0.52 + bobR * 0.45;
      rz = 0.33;
    } else if (activeHandPose === 'hands_tsundere_turn') {
      // Crossed-tight near waist while head turns slightly away
      lx = -0.20;
      ly = 0.46 + bobL * 0.35;
      lz = 0.28;
      rx = 0.20;
      ry = 0.46 + bobR * 0.35;
      rz = 0.28;
    } else if (activeHandPose === 'hands_hug_embrace') {
      // Soft affectionate embrace: orb hands reach gently forward and inward around the user
      const hugSway = Math.sin(this.breathPhase * 0.95) * 0.015;
      lx = -0.25 - hugSway * 0.4;
      ly = 0.56 + bobL * 0.55;
      lz = 0.44 + hugSway * 0.3;
      rx = 0.25 + hugSway * 0.4;
      ry = 0.56 + bobR * 0.55;
      rz = 0.44 - hugSway * 0.3;
    } else if (isShyOrSad && !input.expressionRig) {
      lx = -0.25;
      ly = 0.40 + bobL * 0.5;
      lz = 0.28;
      rx = 0.25;
      ry = 0.40 + bobR * 0.5;
      rz = 0.28;
    } else {
      // Organic Living Resting Hands (asymmetric contrapposto micro-postures + emotion weight, zero sine loops!)
      const restX = isCarouselMode ? 0.27 : 0.33;
      const restY = isCarouselMode ? 0.44 : 0.47;
      const restZ = isCarouselMode ? 0.31 : 0.23;
      const baseX = clamp(restX + spread * 0.42 + this.smoothWalkBlend * 0.04, 0.21, 0.46);
      const baseY = restY + hHeight - slump * 0.045;
      const baseZ = restZ + this.smoothSitBlend * 0.08 + (isSpeaking ? 0.035 : 0);
      const swingZ = this.smoothWalkBlend * Math.sin(this.walkCyclePhase) * 0.095;

      // Subtle hold-based asymmetric resting hand offsets when standing calmly in Project Carousel
      let pLx = 0, pLy = 0, pLz = 0, pRx = 0, pRy = 0, pRz = 0;
      if (isCarouselMode && !isWalking) {
        if (emoCategory === 'sad') {
          // Heavy low inward droop when lonely/sad
          pLx = 0.07; pLy = -0.055; pLz = -0.01;
          pRx = -0.06; pRy = -0.062; pRz = 0.0;
        } else if (emoCategory === 'mad') {
          // Stubborn firm waist tuck when grumpy/pouty
          pLx = -0.03; pLy = -0.02; pLz = -0.10;
          pRx = 0.03; pRy = -0.01; pRz = -0.10;
        } else if (emoCategory === 'smug') {
          // Casual cocked hip-rest on right, loose on left
          pLx = 0.02; pLy = 0.025; pLz = 0.04;
          pRx = 0.04; pRy = -0.03; pRz = -0.09;
        } else if (emoCategory === 'curious') {
          // Attentive slight forward poise
          pLx = 0.02; pLy = 0.01; pLz = 0.04;
          pRx = -0.01; pRy = 0.05; pRz = 0.075;
        } else if (this.restHandPoseIdx === 0) {
          // Grounded natural asymmetric rest
          pLx = -0.01; pLy = -0.022; pLz = -0.015;
          pRx = 0.015; pRy = 0.018; pRz = 0.035;
        } else if (this.restHandPoseIdx === 1) {
          // Tender bow-tuck (left near burgundy ribbon, right relaxed low)
          pLx = 0.11; pLy = 0.095; pLz = 0.06;
          pRx = 0.01; pRy = -0.025; pRz = -0.01;
        } else if (this.restHandPoseIdx === 2) {
          // Cozy demure front clasp in front of skirt
          pLx = 0.125; pLy = 0.02; pLz = 0.055;
          pRx = -0.125; pRy = 0.014; pRz = 0.05;
        } else if (this.restHandPoseIdx === 3) {
          // Quiet curious poise (right poised gently forward, left resting)
          pLx = -0.02; pLy = -0.015; pLz = -0.02;
          pRx = -0.01; pRy = 0.068; pRz = 0.085;
        } else if (this.restHandPoseIdx === 4) {
          // Grounded winter cloak tuck (low & snug!)
          pLx = 0.035; pLy = -0.048; pLz = -0.02;
          pRx = -0.03; pRy = -0.042; pRz = -0.02;
        } else {
          // Reflective collar hover (right lightly raised, left resting low)
          pLx = 0.02; pLy = -0.03; pLz = -0.01;
          pRx = -0.085; pRy = 0.125; pRz = 0.065;
        }
      }

      lx = -baseX + asym * 0.022 + pLx;
      ly = baseY + bobL + asym * 0.022 + speakGest * 0.5 + pLy;
      lz = baseZ + swingZ + pLz;

      rx = baseX + asym * 0.022 + pRx;
      ry = baseY + bobR - asym * 0.022 - speakGest * 0.5 + pRy;
      rz = baseZ - swingZ + pRz;
    }

    // Curved Non-Linear Hand Transition Arcs + Independent 2nd-Order 3D Mass-Spring-Damper per Hand
    const allowArcFlare = carriedWorldObj === 'none' && activeProp === 'none' && !isWinding;
    const lArc = allowArcFlare
      ? computeCurvedHandArc(
          this.smoothLeftHand.x,
          this.smoothLeftHand.y,
          this.smoothLeftHand.z,
          lx,
          ly,
          lz,
          this.leftHandVel.x,
          -1,
          this.leftHandArcOut,
        )
      : ((this.leftHandArcOut.arcOffsetX = 0),
        (this.leftHandArcOut.arcOffsetY = 0),
        (this.leftHandArcOut.arcOffsetZ = 0),
        (this.leftHandArcOut.rollZ = 0),
        this.leftHandArcOut);
    const rArc = allowArcFlare
      ? computeCurvedHandArc(
          this.smoothRightHand.x,
          this.smoothRightHand.y,
          this.smoothRightHand.z,
          rx,
          ry,
          rz,
          this.rightHandVel.x,
          1,
          this.rightHandArcOut,
        )
      : ((this.rightHandArcOut.arcOffsetX = 0),
        (this.rightHandArcOut.arcOffsetY = 0),
        (this.rightHandArcOut.arcOffsetZ = 0),
        (this.rightHandArcOut.rollZ = 0),
        this.rightHandArcOut);

    const waltzHandLiftL = waltzActive ? secV3.waltzRollRad * 0.18 + secV3.waltzLiftY * 1.4 : 0;
    const waltzHandLiftR = waltzActive ? -secV3.waltzRollRad * 0.18 + secV3.waltzLiftY * 1.4 : 0;

    const handWeightScale = emoCategory === 'sad' || emoCategory === 'sleepy' ? 0.68 : 1.0 - carryWeight * 0.25;
    const kHandL = 56.0 * handWeightScale;
    const dHandL = 10.6 * Math.sqrt(handWeightScale);
    const kHandR = 64.0 * handWeightScale;
    const dHandR = 11.4 * Math.sqrt(handWeightScale);

    // Centrifugal/inertial trail when Yumi turns her cloak!
    const turnDragX = clamp(-bodyYawRate * 0.048, -0.52, 0.52);
    this.leftHandVel.x += (-kHandL * (this.smoothLeftHand.x - (lx + lArc.arcOffsetX)) - dHandL * this.leftHandVel.x + turnDragX) * dt;
    this.leftHandVel.y += (-kHandL * (this.smoothLeftHand.y - (ly + lArc.arcOffsetY + waltzHandLiftL)) - dHandL * this.leftHandVel.y) * dt;
    this.leftHandVel.z += (-kHandL * (this.smoothLeftHand.z - (lz + lArc.arcOffsetZ)) - dHandL * this.leftHandVel.z) * dt;
    this.smoothLeftHand.x += this.leftHandVel.x * dt;
    this.smoothLeftHand.y += this.leftHandVel.y * dt;
    this.smoothLeftHand.z += this.leftHandVel.z * dt;

    this.rightHandVel.x += (-kHandR * (this.smoothRightHand.x - (rx + rArc.arcOffsetX)) - dHandR * this.rightHandVel.x + turnDragX) * dt;
    this.rightHandVel.y += (-kHandR * (this.smoothRightHand.y - (ry + rArc.arcOffsetY + waltzHandLiftR)) - dHandR * this.rightHandVel.y) * dt;
    this.rightHandVel.z += (-kHandR * (this.smoothRightHand.z - (rz + rArc.arcOffsetZ)) - dHandR * this.rightHandVel.z) * dt;
    this.smoothRightHand.x += this.rightHandVel.x * dt;
    this.smoothRightHand.y += this.rightHandVel.y * dt;
    this.smoothRightHand.z += this.rightHandVel.z * dt;

    // Soft anatomical cloak-sleeve tether (keeps puff hands naturally attached to her cloak silhouette
    // during sharp turns, waves, and hugs without breaking high cheering or world-object carrying!)
    if (!isCheering && carriedWorldObj === 'none') {
      this.smoothLeftHand.x = clamp(this.smoothLeftHand.x, -0.39, 0.08);
      this.smoothLeftHand.y = clamp(this.smoothLeftHand.y, 0.33, 0.88);
      this.smoothLeftHand.z = clamp(this.smoothLeftHand.z, 0.12, 0.46);
      this.smoothRightHand.x = clamp(this.smoothRightHand.x, -0.08, 0.39);
      this.smoothRightHand.y = clamp(this.smoothRightHand.y, 0.33, 0.88);
      this.smoothRightHand.z = clamp(this.smoothRightHand.z, 0.12, 0.46);
    }

    const handRotLerp = 1.0 - Math.exp(-9.5 * dt);
    this.leftHand.position.copy(this.smoothLeftHand);
    this.leftHand.rotation.z = lerp(this.leftHand.rotation.z, lArc.rollZ, handRotLerp);
    this.rightHand.position.copy(this.smoothRightHand);
    this.rightHand.rotation.x = lerp(this.rightHand.rotation.x, rightRotX, handRotLerp);
    this.rightHand.rotation.y = lerp(this.rightHand.rotation.y, rightRotY, handRotLerp);
    this.rightHand.rotation.z = lerp(this.rightHand.rotation.z, rArc.rollZ, handRotLerp);

    // Floating 6 FPS comic emote glyph
    const glyphKind = this.resolveEmoteGlyph(input);
    this.emoteGlyph.update(glyphKind, this.elapsed, this.currentPalette.outline);
    const hatLift = input.wearHat ? 0.17 : 0;
    this.emoteGlyph.sprite.position.set(
      0.27,
      0.86 + hatLift + Math.sin(this.elapsed * 3.0) * 0.022,
      0.06
    );

    // Smooth grounded contact shadow: fades cleanly on bench sit (no abrupt pop!) & grounds on crouch/carry
    const sitFade = input.isSittingOnGround ? 1.0 : clamp(1.0 - this.smoothSitBlend * 1.15, 0, 1);
    const hopFade = clamp(1.0 - walkHop * 3.2, 0.45, 1.0);
    const shadowAlpha = sitFade * hopFade;
    this.contactShadow.visible = shadowAlpha > 0.02;
    this.contactShadowMat.opacity = shadowAlpha;
    const groundedPress =
      1.0 +
      carryWeight * 0.12 +
      posture.crouchBlend * 0.08 -
      squatDropY * 0.65 -
      plantImpactSquash * 1.4;
    const shadowScale = scaleBase * clamp(groundedPress - walkHop * 2.1, 0.72, 1.26);
    this.contactShadow.scale.set(shadowScale, shadowScale, 1);

    // Single authoritative blink clock: when `expressionRig` supplies `stepBlinkCadence` blinks,
    // use it directly instead of running a second competing random blink timer!
    let effectiveBlink = 0;
    if (input.expressionRig) {
      effectiveBlink = clamp(input.expressionRig.blinkClosed, 0, 1);
      this.blinkActive = false;
      this.blinkClosed = 0;
    } else {
      const blinkRate = clamp(input.blinkRateScale ?? 1.0, 0.3, 2.2);
      const baseBlinkInterval = clamp(input.blinkIntervalSec ?? 3.8, 1.5, 8.0);
      const heavyBlinkDur = isSadHead || emoCategory === 'sleepy' ? 0.24 : 0.175;
      if (!this.blinkActive) {
        this.blinkTimer -= dt * blinkRate;
        this.blinkClosed = 0;
        if (this.blinkTimer <= 0) {
          this.blinkActive = true;
          this.blinkPhaseTimer = 0;
        }
      } else {
        this.blinkPhaseTimer += dt;
        const u = this.blinkPhaseTimer / heavyBlinkDur;
        if (u < 0.24) {
          this.blinkClosed = u / 0.24;
        } else if (u < 0.54) {
          this.blinkClosed = 1.0;
        } else if (u < 1.0) {
          this.blinkClosed = 1.0 - (u - 0.54) / 0.46;
        } else {
          this.blinkActive = false;
          this.blinkClosed = 0;
          if (!this.blinkDoublePending && Math.random() < 0.18) {
            this.blinkDoublePending = true;
            this.blinkTimer = 0.14;
          } else {
            this.blinkDoublePending = false;
            this.blinkTimer = baseBlinkInterval * (0.65 + Math.random() * 0.85);
          }
        }
      }
      effectiveBlink = this.blinkClosed;
    }

    // Ballistic Ocular Kinematics (fast saccades + rock-steady micro-fixations + smooth pursuit + VOR + gaze-coupled lids)
    const oIn = this.ocularIn;
    oIn.dt = dt;
    oIn.targetGazeX = clamp((input.eyeDartX ?? 0) + speakMicro.eyeGlanceX, -1, 1);
    oIn.targetGazeY = clamp((input.eyeDartY ?? 0) + speakMicro.eyeGlanceY, -1, 1);
    oIn.headYawVel = this.headYawVel;
    oIn.headPitchVel = this.headPitchVel;
    oIn.isConversing = Boolean(input.isConversing || isSpeaking);
    oIn.isTrackingMovingTarget = Boolean(input.isTrackingMovingTarget);
    oIn.isLowEnergy = emoCategory === 'sleepy' || emoCategory === 'sad';
    oIn.microFixationScale = input.isDrawing ? 0.25 : 1.0;
    const oOut = stepOcularKinematics(this.ocularState, oIn, this.ocularOut);

    let speakOpen = clamp(input.speakOpen ?? 0, 0, 1);
    if (isSpeaking && input.speakOpen === undefined) {
      const syl = Math.sin(this.elapsed * 21.0) * 0.5 + 0.5;
      const mod = Math.sin(this.elapsed * 7.1) * 0.5 + 0.5;
      speakOpen = syl * (0.35 + 0.65 * mod);
    }
    this.faceCanvas.render({
      emotion: emo,
      inkHex: this.currentPalette.outline,
      eyeDartX: oOut.gazeX,
      eyeDartY: oOut.gazeY,
      eyelidDroop: input.eyelidDroop ?? 0,
      eyeSquintHappy: input.eyeSquintHappy ?? 0,
      browTilt: input.browTilt ?? 0,
      mouthCurve: input.mouthCurve ?? 0,
      mouthOpen: input.mouthOpen ?? 0,
      speakOpen: isSpeaking ? speakOpen : 0,
      blushIntensity: input.blushIntensity ?? 0.30,
      blinkClosed: effectiveBlink,
      rigView: input.expressionRig,
      carouselMode: isCarouselMode,
      secondaryEmotion: input.secondaryEmotion,
      secondaryWeight: input.secondaryWeight,
      isDizzy: showDizzyStars,
      isPeeking: Boolean(input.isPeeking),
      isCheering: Boolean(input.isCheering),
      dt,
      gazeLidDrop: oOut.gazeLidDrop,
      gazeLashLiftPx: oOut.gazeLashLiftPx,
      gazeEyeScaleY: oOut.gazeEyeScaleY,
      leftRxScale: oOut.leftRxScale,
      rightRxScale: oOut.rightRxScale,
      speakLashLiftPx: speakMicro.lashLiftPx,
    });
  }

  private applyAppearance(input: MiRigInput): void {
    const themeKey = (input.outfitTheme ?? 'plum') as MiOutfitTheme;
    const theme = MI_OUTFIT_PALETTES[themeKey] ?? MI_OUTFIT_PALETTES.plum;

    this.currentPalette.skin = input.skinColorHex ?? BASE_PALETTE.skin;
    this.currentPalette.hair = input.hairColorHex ?? BASE_PALETTE.hair;
    this.currentPalette.cloak = input.customAccentHex || theme.cloak || BASE_PALETTE.cloak;
    this.currentPalette.dress = theme.dress || BASE_PALETTE.dress;
    this.currentPalette.bow = theme.bow || BASE_PALETTE.bow;
    this.currentPalette.hat = theme.hat || BASE_PALETTE.hat;
    this.currentPalette.hatRibbon = theme.hatRibbon || BASE_PALETTE.hatRibbon;

    const night = clamp(input.nightFactor ?? 0, 0, 1);
    // Tasteful comic halftone dots strictly in shadows while keeping crisp low-poly flat facets dominant!
    const halftoneMul = input.halftoneEnabled === false ? 0.0 : input.carouselMode ? 0.58 : 1.0;

    const setCel = (mat: THREE.ShaderMaterial, hex: string, nightStrength: number, htBase: number) => {
      mat.uniforms.uBaseColor.value.set(hex);
      mat.uniforms.uNightMix.value = night * nightStrength;
      mat.uniforms.uHalftoneStrength.value = clamp(htBase * halftoneMul, 0, 0.85);
    };

    setCel(this.skinMat, this.currentPalette.skin, 0.20, 0.0);
    setCel(this.hairMat, this.currentPalette.hair, 0.14, 0.28);
    setCel(this.cloakMat, this.currentPalette.cloak, 0.14, 0.32);
    setCel(this.dressMat, this.currentPalette.dress, 0.14, 0.28);
    setCel(this.collarMat, this.currentPalette.collar, 0.20, 0.12);
    setCel(this.handMat, this.currentPalette.hand, 0.20, 0.14);
    setCel(this.bowMat, this.currentPalette.bow, 0.14, 0.42);
    setCel(this.hatMat, this.currentPalette.hat, 0.14, 0.40);
    setCel(this.hatRibbonMat, this.currentPalette.hatRibbon, 0.20, 0.22);

    const outMul = clamp(input.outlineThickness ?? 1.0, 0.6, 1.6);
    this.outlineMat.uniforms.uThickness.value = (input.carouselMode ? 0.017 : 0.0145) * outMul;
    this.fineOutlineMat.uniforms.uThickness.value = (input.carouselMode ? 0.012 : 0.010) * outMul;

    const wearHat = Boolean(input.wearHat);
    const hatStyle: MiHatStyle = input.hatStyle ?? 'sunhat';
    this.hatContainer.visible = wearHat;
    this.sunHatGroup.visible = hatStyle === 'sunhat';
    this.beretGroup.visible = hatStyle === 'beret';
    if (input.beretTiltDeg !== undefined) {
      const rad = THREE.MathUtils.degToRad(clamp(input.beretTiltDeg, -25, 25));
      this.beretGroup.rotation.z = rad;
      this.sunHatGroup.rotation.z = rad * 0.45;
    }
  }

  public dispose(): void {
    this.faceCanvas.dispose();
    this.emoteGlyph.dispose();
    this.dizzyStarTex.dispose();
    this.dizzyStarMat.dispose();
    this.root.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.geometry?.dispose();
        const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const m of mats) m?.dispose();
      }
    });
  }
}
