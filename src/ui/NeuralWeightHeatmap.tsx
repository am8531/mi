import { useEffect, useRef, type MouseEvent } from 'react';
import { miCortexRuntime, UNIFIED_LAYER_MAP } from '../brain/miCortexRuntime';

interface NeuralWeightHeatmapProps {
  layerId: string;
  selectedRow: number;
  selectedCol: number;
  weightRevision: number;
  onSelectCell: (row: number, col: number) => void;
}

/**
 * Interactive 2D Color-Coded Weight Heatmap Canvas (only mounted & redrawn when Weights Lab is open).
 * Supports ALL 5 local neural brains (Embodied MoE, Neural Ears, Neural Eyes, Sketch Hand RNN, Game Policy Net).
 * Blue = negative weights, neutral sketchbook cream = 0, red = positive weights.
 */
export function NeuralWeightHeatmap({
  layerId,
  selectedRow,
  selectedCol,
  weightRevision,
  onSelectCell,
}: NeuralWeightHeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const desc = UNIFIED_LAYER_MAP[layerId];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !desc) return;
    const slice = miCortexRuntime.getLayerSlice(layerId);
    if (!slice) return;

    const { rows, cols } = desc;
    // Fixed crisp bitmap resolution scaled cleanly to canvas display size
    const width = 360;
    const height = Math.max(92, Math.min(200, Math.round((rows / Math.max(1, cols)) * 360)));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Find scale range (auto-scales smoothly even for fine-magnitude direct-synapse layers)
    let maxAbs = 0.001;
    for (let i = 0; i < slice.length; i++) {
      const a = Math.abs(slice[i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scaleMax = Math.min(4.0, Math.max(0.015, maxAbs));

    const img = ctx.createImageData(width, height);
    const data = img.data;

    for (let py = 0; py < height; py++) {
      const r = Math.min(rows - 1, Math.floor((py / height) * rows));
      const rowOff = r * cols;
      for (let px = 0; px < width; px++) {
        const c = Math.min(cols - 1, Math.floor((px / width) * cols));
        const w = slice[rowOff + c];
        const norm = Math.max(-1, Math.min(1, w / scaleMax));

        // Diverging sketchbook palette:
        // Negative (-1): deep slate cobalt (38, 72, 168)
        // Zero      (0): warm paper cream  (245, 243, 237)
        // Positive (+1): warm vermilion    (194, 58, 52)
        let red = 245;
        let green = 243;
        let blue = 237;
        if (norm < 0) {
          const t = Math.pow(-norm, 0.78);
          red = Math.round(245 + (38 - 245) * t);
          green = Math.round(243 + (72 - 243) * t);
          blue = Math.round(237 + (168 - 237) * t);
        } else if (norm > 0) {
          const t = Math.pow(norm, 0.78);
          red = Math.round(245 + (194 - 245) * t);
          green = Math.round(243 + (58 - 243) * t);
          blue = Math.round(237 + (52 - 237) * t);
        }

        const idx = (py * width + px) * 4;
        data[idx] = red;
        data[idx + 1] = green;
        data[idx + 2] = blue;
        data[idx + 3] = 255;
      }
    }

    ctx.putImageData(img, 0, 0);

    // Draw crisp dark-ink selection highlight for (selectedRow, selectedCol)
    const cellW = width / Math.max(1, cols);
    const cellH = height / Math.max(1, rows);
    const cx = selectedCol * cellW;
    const cy = selectedRow * cellH;
    const boxW = Math.max(5, cellW);
    const boxH = Math.max(5, cellH);

    // Subtle crosshair guides
    ctx.strokeStyle = 'rgba(36, 35, 41, 0.28)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx + cellW * 0.5, 0);
    ctx.lineTo(cx + cellW * 0.5, height);
    ctx.moveTo(0, cy + cellH * 0.5);
    ctx.lineTo(width, cy + cellH * 0.5);
    ctx.stroke();

    // High-contrast ink & cream highlight square
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2.5;
    ctx.strokeRect(
      Math.max(1, Math.min(width - boxW - 1, cx)),
      Math.max(1, Math.min(height - boxH - 1, cy)),
      boxW,
      boxH,
    );
    ctx.strokeStyle = '#242329';
    ctx.lineWidth = 1.25;
    ctx.strokeRect(
      Math.max(1, Math.min(width - boxW - 1, cx)),
      Math.max(1, Math.min(height - boxH - 1, cy)),
      boxW,
      boxH,
    );
  }, [layerId, desc, selectedRow, selectedCol, weightRevision]);

  if (!desc) return null;

  const handleClick = (e: MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / rect.height));
    const col = Math.floor(nx * desc.cols);
    const row = Math.floor(ny * desc.rows);
    onSelectCell(row, col);
  };

  return (
    <div className="space-y-1.5">
      <div className="rounded-lg overflow-hidden border border-[#242329]/30 bg-[#f5f3ed]">
        <canvas
          ref={canvasRef}
          data-testid="weight-heatmap-canvas"
          onClick={handleClick}
          aria-label={`Weight matrix heatmap for ${desc.label}. Click any cell to inspect or edit.`}
          className="block w-full h-auto cursor-crosshair"
        />
      </div>
      <div className="flex items-center justify-between font-sketch-mono text-[10px] text-[#6c6a74]">
        <span className="flex items-center gap-1">
          <span className="inline-block w-2.5 h-2.5 rounded-sm bg-[#2648a8] border border-[#242329]/25" />
          <span>neg</span>
          <span className="inline-block w-2.5 h-2.5 rounded-sm bg-[#f5f3ed] border border-[#242329]/25 ml-1" />
          <span>0</span>
          <span className="inline-block w-2.5 h-2.5 rounded-sm bg-[#c23a34] border border-[#242329]/25 ml-1" />
          <span>pos</span>
        </span>
        <span className="tabular-nums">
          {desc.rows}×{desc.cols} ({(desc.rows * desc.cols).toLocaleString()} w)
        </span>
      </div>
    </div>
  );
}
