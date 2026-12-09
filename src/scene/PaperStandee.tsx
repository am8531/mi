import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { WorldProp } from '../types';
import { sanitizeStandeeSvg } from '../utils/svgSanitizer';
import {
  ESPRESSO_INK,
  getHalftonePaperTexture,
  getInkOutlineMaterial,
  getSoftContactShadowTexture,
  getToonGradientMap,
} from './StudioMaterials';

interface PaperStandeeProps {
  prop: WorldProp;
  selected: boolean;
  onTap?: (prop: WorldProp) => void;
}

/**
 * Safely renders a sanitized inline SVG onto a crisp white paper-and-ink cutout card
 * mounted inside a pale ink-outlined standee block.
 */
export function PaperStandee({ prop, selected }: PaperStandeeProps) {
  const groupRef = useRef<THREE.Group>(null);
  const spawnAgeRef = useRef(0);

  const halftoneTex = useMemo(() => getHalftonePaperTexture(), []);
  const shadowTex = useMemo(() => getSoftContactShadowTexture(), []);
  const outlineMat = useMemo(() => getInkOutlineMaterial(), []);
  const toonGrad = useMemo(() => getToonGradientMap(), []);

  const baseMat = useMemo(
    () =>
      new THREE.MeshToonMaterial({
        color: '#e3e1da',
        map: halftoneTex,
        gradientMap: toonGrad,
      }),
    [halftoneTex, toonGrad],
  );

  const texture = useMemo(() => {
    const c = document.createElement('canvas');
    c.width = 512;
    c.height = 512;
    const ctx = c.getContext('2d')!;
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;

    const cleanSvg = sanitizeStandeeSvg(prop.svg || '', prop.accentColor);
    const blob = new Blob([cleanSvg], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);

    const img = new Image();
    img.onload = () => {
      ctx.clearRect(0, 0, 512, 512);
      ctx.save();
      ctx.fillStyle = '#fcfbf7';
      ctx.strokeStyle = ESPRESSO_INK;
      ctx.lineWidth = 8;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.roundRect(26, 26, 460, 460, 32);
      ctx.fill();
      ctx.stroke();

      ctx.drawImage(img, 56, 48, 400, 400);

      ctx.fillStyle = ESPRESSO_INK;
      ctx.font = '500 22px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(prop.name.slice(0, 20), 256, 468);
      ctx.restore();

      tex.needsUpdate = true;
      URL.revokeObjectURL(url);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
    };
    img.src = url;

    return tex;
  }, [prop.svg, prop.accentColor, prop.name]);

  useEffect(() => {
    return () => {
      texture.dispose();
      baseMat.dispose();
    };
  }, [texture, baseMat]);

  useFrame((_, rawDelta) => {
    const dt = Math.min(rawDelta, 0.08);
    spawnAgeRef.current += dt;
    if (!groupRef.current) return;

    const age = spawnAgeRef.current;
    if (age < 0.75) {
      const p = age / 0.75;
      const bounceY = Math.abs(Math.sin(p * Math.PI * 2.5)) * (1 - p) * 0.65;
      const scalePop = Math.min(1, p * 2.2);
      groupRef.current.position.y = bounceY;
      groupRef.current.scale.setScalar(scalePop);
    } else {
      groupRef.current.position.y = 0;
      const targetScale = selected ? 1.07 : 1.0;
      const s = THREE.MathUtils.damp(groupRef.current.scale.x, targetScale, 10, dt);
      groupRef.current.scale.setScalar(s);
    }
  });

  return (
    <group
      position={[prop.position[0], 0, prop.position[2]]}
      rotation={[0, prop.rotationY, 0]}
    >
      <mesh position={[0, 0.012, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.56, 20]} />
        <meshBasicMaterial map={shadowTex} transparent opacity={0.4} depthWrite={false} />
      </mesh>

      <group ref={groupRef}>
        <mesh position={[0, 0.04, 0]} material={baseMat} castShadow>
          <boxGeometry args={[0.66, 0.075, 0.34]} />
        </mesh>
        <mesh position={[0, 0.04, 0]} material={outlineMat} scale={[1.05, 1.25, 1.08]}>
          <boxGeometry args={[0.66, 0.075, 0.34]} />
        </mesh>

        <mesh position={[0, 0.62, 0]} castShadow>
          <planeGeometry args={[1.08, 1.08]} />
          <meshBasicMaterial
            map={texture}
            transparent
            alphaTest={0.08}
            side={THREE.DoubleSide}
            toneMapped={false}
          />
        </mesh>

        {selected && (
          <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.52, 0.56, 28]} />
            <meshBasicMaterial color={ESPRESSO_INK} toneMapped={false} />
          </mesh>
        )}
      </group>
    </group>
  );
}
