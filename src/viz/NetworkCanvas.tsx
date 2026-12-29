import React, { useEffect, useRef } from 'react';
import type { LayerSnapshot, SampleTrace, StepTrace, TimeScaleMode } from '../engine/types';
import { clamp01, divergingColor, easeInOutCubic, formatNum, lerp } from './easing';

export interface InspectedNeuron {
  layerIndex: number;
  neuronIndex: number;
  label: string;
  z?: number;
  a?: number;
  grad?: number;
  bias?: number;
}

interface NetworkCanvasProps {
  layerSizes: number[];
  snapshots: LayerSnapshot[];
  sampleTrace: SampleTrace | null;
  activeStep: StepTrace | null;
  activeStepIndex: number;
  timeScale: TimeScaleMode;
  isPlaying: boolean;
  speed: number;
  isDark: boolean;
  selectedLayerIndex?: number | null;
  selectedNeuronIndex?: number | null;
  onInspectNeuron?: (neuron: InspectedNeuron | null) => void;
}

const MAX_DRAWN_NODES = 8;

interface NodePos {
  x: number;
  y: number;
  layerIdx: number;
  neuronIdx: number;
  radius: number;
}

export const NetworkCanvas: React.FC<NetworkCanvasProps> = ({
  layerSizes,
  snapshots,
  sampleTrace,
  activeStep,
  activeStepIndex,
  timeScale,
  isPlaying,
  speed,
  isDark,
  selectedLayerIndex,
  selectedNeuronIndex,
  onInspectNeuron,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const nodesRef = useRef<NodePos[][]>([]);
  const stateRef = useRef({
    layerSizes,
    snapshots,
    sampleTrace,
    activeStep,
    activeStepIndex,
    timeScale,
    isPlaying,
    speed,
    isDark,
    selectedLayerIndex,
    selectedNeuronIndex,
  });

  stateRef.current = {
    layerSizes,
    snapshots,
    sampleTrace,
    activeStep,
    activeStepIndex,
    timeScale,
    isPlaying,
    speed,
    isDark,
    selectedLayerIndex,
    selectedNeuronIndex,
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastTime = performance.now();
    let clock = 0;
    let stepStartTime = performance.now();
    let lastSeenStepKey = '';

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(300, Math.floor(rect.width));
      const h = Math.max(320, Math.floor(rect.height));
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;

      const s = stateRef.current;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = canvas.width / dpr;
      const H = canvas.height / dpr;

      const stepKey = `${s.activeStepIndex}-${s.activeStep?.layerId ?? ''}-${s.activeStep?.phase ?? ''}-${s.sampleTrace?.loss ?? ''}`;
      if (stepKey !== lastSeenStepKey) {
        lastSeenStepKey = stepKey;
        stepStartTime = now;
      }

      if (s.isPlaying || s.timeScale === 'pass') {
        clock += dt * (0.7 + s.speed * 0.45);
      } else {
        clock += dt * 0.4;
      }

      const stepDuration = Math.max(0.28, 1.05 / Math.max(0.4, s.speed * 0.65));
      const pulseT = easeInOutCubic(clamp01((now - stepStartTime) / 1000 / stepDuration));

      // Clear background
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = s.isDark ? '#0b1220' : '#f8fafc';
      ctx.fillRect(0, 0, W, H);

      // Subtle architectural dot grid
      ctx.fillStyle = s.isDark ? 'rgba(148,163,184,0.08)' : 'rgba(15,23,42,0.06)';
      const gridStep = 28;
      for (let gx = gridStep / 2; gx < W; gx += gridStep) {
        for (let gy = gridStep / 2; gy < H; gy += gridStep) {
          ctx.beginPath();
          ctx.arc(gx, gy, 1, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      const sizes = s.layerSizes;
      const numLayers = sizes.length;
      if (numLayers < 2) {
        rafId = requestAnimationFrame(draw);
        return;
      }

      const padX = Math.min(76, W * 0.1);
      const padTop = 58;
      const padBottom = 46;
      const usableW = Math.max(120, W - padX * 2);
      const usableH = Math.max(140, H - padTop - padBottom);

      const layout: NodePos[][] = [];
      for (let l = 0; l < numLayers; l++) {
        const realCount = sizes[l];
        const drawCount = Math.min(realCount, MAX_DRAWN_NODES);
        const x = padX + (numLayers === 1 ? usableW / 2 : (usableW * l) / (numLayers - 1));
        const maxGap = 62;
        const span = Math.min(usableH, Math.max(0, (drawCount - 1) * maxGap));
        const startY = padTop + (usableH - span) / 2;
        const radius = drawCount >= 7 ? 16 : drawCount >= 5 ? 19 : 22;

        const col: NodePos[] = [];
        for (let n = 0; n < drawCount; n++) {
          const y = drawCount === 1 ? padTop + usableH / 2 : startY + (span * n) / (drawCount - 1);
          col.push({ x, y, layerIdx: l, neuronIdx: n, radius });
        }
        layout.push(col);
      }
      nodesRef.current = layout;

      // Determine active layer index from StepTrace
      const activePhase = s.activeStep?.phase ?? null;
      const activeLayerIdx =
        s.activeStep?.stepIndex !== undefined && s.activeStep.stepIndex < numLayers
          ? s.activeStep.stepIndex
          : null;

      // Helper to read activation / gradient for any drawn node from precomputed trace
      const getForwardTrace = (layerIdx: number): StepTrace | undefined =>
        s.sampleTrace?.forwardSteps.find((st) => st.stepIndex === layerIdx);
      const getBackwardTrace = (layerIdx: number): StepTrace | undefined =>
        s.sampleTrace?.backwardSteps.find((st) => st.stepIndex === layerIdx);

      // 1) Draw edges between adjacent layers
      for (let l = 0; l < numLayers - 1; l++) {
        const fromNodes = layout[l];
        const toNodes = layout[l + 1];
        const snap = s.snapshots[l];
        const fwdPrev = getForwardTrace(l);
        const fwdCurr = getForwardTrace(l + 1);
        const bwdCurr = getBackwardTrace(l + 1);

        const isActiveForwardEdge =
          activePhase === 'forward' && activeLayerIdx !== null && activeLayerIdx === l + 1;
        const isActiveBackwardEdge =
          activePhase === 'backward' && activeLayerIdx !== null && activeLayerIdx === l + 1;
        const isActiveUpdateEdge =
          activePhase === 'update' && activeLayerIdx !== null && activeLayerIdx === l + 1;

        for (let r = 0; r < toNodes.length; r++) {
          const dst = toNodes[r];
          const neuronFocused =
            s.timeScale === 'neuron' &&
            activeLayerIdx === l + 1 &&
            (s.selectedLayerIndex === null ||
              s.selectedLayerIndex === undefined ||
              s.selectedLayerIndex === l + 1) &&
            s.selectedNeuronIndex !== null &&
            s.selectedNeuronIndex !== undefined;
          const isFocusedTarget = neuronFocused && s.selectedNeuronIndex === r;

          for (let c = 0; c < fromNodes.length; c++) {
            const src = fromNodes[c];
            const wVal = snap?.weights?.[r]?.[c] ?? fwdCurr?.weights?.[r]?.[c] ?? 0;
            const absW = Math.abs(wVal);
            const width = Math.min(5.2, 0.9 + absW * 1.65);

            let alpha = s.isDark ? 0.42 : 0.36;
            if (isActiveForwardEdge || isActiveBackwardEdge || isActiveUpdateEdge) {
              alpha = isFocusedTarget || !neuronFocused ? 0.85 : 0.18;
            } else if (s.timeScale === 'epoch' && s.isPlaying) {
              alpha = 0.55;
            }

            ctx.beginPath();
            ctx.moveTo(src.x, src.y);
            ctx.lineTo(dst.x, dst.y);
            if (isActiveUpdateEdge) {
              const flash = Math.sin(pulseT * Math.PI);
              ctx.strokeStyle = `rgba(52, 211, 153, ${lerp(0.45, 0.95, flash)})`;
              ctx.lineWidth = width + flash * 1.8;
            } else if (isActiveBackwardEdge) {
              const gradVal = Math.abs(bwdCurr?.gradients?.[r] ?? 0.2);
              const gBoost = clamp01(gradVal * 2.2);
              ctx.strokeStyle = `rgba(251, 146, 60, ${lerp(0.35, 0.92, gBoost)})`;
              ctx.lineWidth = width + gBoost * 3.0;
            } else {
              ctx.strokeStyle = divergingColor(wVal, 1.8, alpha, s.isDark);
              ctx.lineWidth = width;
            }
            ctx.stroke();

            // Animated data-flow pulses!
            if (isActiveForwardEdge && (!neuronFocused || isFocusedTarget)) {
              const srcAct = Math.abs(fwdPrev?.activations?.[c] ?? 0.6);
              const flowStrength = clamp01(Math.abs(wVal * srcAct) * 0.95 + 0.2);
              const px = lerp(src.x, dst.x, pulseT);
              const py = lerp(src.y, dst.y, pulseT);
              const pr = 2.6 + flowStrength * 4.4;
              ctx.beginPath();
              ctx.arc(px, py, pr, 0, Math.PI * 2);
              ctx.fillStyle = `rgba(56, 189, 248, ${0.4 + flowStrength * 0.6})`;
              ctx.fill();
            }

            if (isActiveBackwardEdge && (!neuronFocused || isFocusedTarget)) {
              const gradVal = Math.abs(bwdCurr?.gradients?.[r] ?? 0.2);
              const gStrength = clamp01(gradVal * 2.2 + 0.18);
              const px = lerp(dst.x, src.x, pulseT);
              const py = lerp(dst.y, src.y, pulseT);
              const pr = 2.6 + gStrength * 4.8;
              ctx.beginPath();
              ctx.arc(px, py, pr, 0, Math.PI * 2);
              ctx.fillStyle = `rgba(251, 146, 60, ${0.42 + gStrength * 0.58})`;
              ctx.fill();
            }

            // Fast shimmer in epoch mode
            if (s.timeScale === 'epoch' && s.isPlaying && (r + c + l) % 2 === 0) {
              const waveT = (clock * 1.3 + l * 0.25 + (r + c) * 0.08) % 1;
              const isBack = Math.floor(clock * 0.65) % 2 === 1;
              const px = isBack ? lerp(dst.x, src.x, waveT) : lerp(src.x, dst.x, waveT);
              const py = isBack ? lerp(dst.y, src.y, waveT) : lerp(src.y, dst.y, waveT);
              ctx.beginPath();
              ctx.arc(px, py, 2.3, 0, Math.PI * 2);
              ctx.fillStyle = isBack
                ? 'rgba(251, 146, 60, 0.55)'
                : 'rgba(56, 189, 248, 0.55)';
              ctx.fill();
            }
          }
        }
      }

      // 2) Draw layer headers above columns
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let l = 0; l < numLayers; l++) {
        const x = layout[l][0].x;
        const count = sizes[l];
        const title = l === 0 ? 'Input' : l === numLayers - 1 ? 'Output' : `Hidden ${l}`;
        const isCurrent = activeLayerIdx === l;
        ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = isCurrent
          ? activePhase === 'backward'
            ? '#fb923c'
            : activePhase === 'update'
              ? '#34d399'
              : '#38bdf8'
          : s.isDark
            ? '#cbd5e1'
            : '#334155';
        ctx.fillText(title, x, 20);

        ctx.font = '500 10.5px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = s.isDark ? '#64748b' : '#64748b';
        ctx.fillText(`n = ${count}`, x, 36);

        if (count > MAX_DRAWN_NODES) {
          ctx.font = '500 10px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = s.isDark ? '#94a3b8' : '#475569';
          ctx.fillText(`+${count - MAX_DRAWN_NODES} more`, x, H - 18);
        }
      }

      // 3) Draw neuron nodes
      for (let l = 0; l < numLayers; l++) {
        const fwd = getForwardTrace(l);
        const bwd = getBackwardTrace(l);
        const snap = l > 0 ? s.snapshots[l - 1] : undefined;
        const isLayerActive = activeLayerIdx === l;

        for (const node of layout[l]) {
          const { x, y, radius, neuronIdx } = node;
          const actVal =
            fwd?.activations?.[neuronIdx] ?? snap?.lastActivation?.[neuronIdx] ?? 0;
          const gradVal = bwd?.gradients?.[neuronIdx];

          const isSelected =
            (s.selectedLayerIndex === null ||
              s.selectedLayerIndex === undefined ||
              s.selectedLayerIndex === l) &&
            s.selectedNeuronIndex !== null &&
            s.selectedNeuronIndex !== undefined &&
            s.selectedNeuronIndex === neuronIdx;

          // Outer glow ring when layer is active
          if (isLayerActive) {
            const matchesSelectedLayer =
              s.selectedLayerIndex === l && s.selectedNeuronIndex != null;
            if (!matchesSelectedLayer || isSelected) {
              const ringColor =
                activePhase === 'backward'
                  ? 'rgba(251, 146, 60, 0.45)'
                  : activePhase === 'update'
                    ? 'rgba(52, 211, 153, 0.5)'
                    : 'rgba(56, 189, 248, 0.45)';
              ctx.beginPath();
              ctx.arc(x, y, radius + 6 + Math.sin(clock * 4) * 1.5, 0, Math.PI * 2);
              ctx.fillStyle = ringColor;
              ctx.fill();
            }
          }

          // Node body filled by activation value
          ctx.beginPath();
          ctx.arc(x, y, radius, 0, Math.PI * 2);
          ctx.fillStyle =
            actVal !== 0
              ? divergingColor(actVal, 1.0, s.isDark ? 0.88 : 0.9, s.isDark)
              : s.isDark
                ? '#1e293b'
                : '#ffffff';
          ctx.fill();

          ctx.lineWidth = isSelected ? 3 : isLayerActive ? 2.4 : 1.5;
          ctx.strokeStyle = isSelected
            ? '#facc15'
            : isLayerActive
              ? activePhase === 'backward'
                ? '#fb923c'
                : activePhase === 'update'
                  ? '#34d399'
                  : '#38bdf8'
              : s.isDark
                ? '#475569'
                : '#94a3b8';
          ctx.stroke();

          // Numeric value inside neuron
          const textVal =
            activePhase === 'backward' && isLayerActive && gradVal !== undefined
              ? gradVal
              : actVal;
          ctx.font = `600 ${radius >= 19 ? 10 : 9}px ui-monospace, SFMono-Regular, monospace`;
          ctx.fillStyle =
            Math.abs(actVal) > 0.55 ? (s.isDark ? '#0b1220' : '#ffffff') : s.isDark ? '#f1f5f9' : '#0f172a';
          ctx.fillText(formatNum(textVal, 2), x, y + 0.5);
        }
      }

      // 4) Bottom phase legend pill
      const legendY = H - 18;
      ctx.font = '500 10.5px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'left';
      const drawDotLegend = (lx: number, color: string, label: string) => {
        ctx.beginPath();
        ctx.arc(lx, legendY, 4, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.fillStyle = s.isDark ? '#94a3b8' : '#475569';
        ctx.fillText(label, lx + 8, legendY + 0.5);
      };
      drawDotLegend(16, '#38bdf8', 'Forward');
      drawDotLegend(82, '#fb923c', 'Backprop');
      drawDotLegend(154, '#34d399', 'Update');

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onInspectNeuron || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    for (const col of nodesRef.current) {
      for (const node of col) {
        if (Math.hypot(mx - node.x, my - node.y) <= node.radius + 5) {
          const fwd = sampleTrace?.forwardSteps.find((st) => st.stepIndex === node.layerIdx);
          const bwd = sampleTrace?.backwardSteps.find((st) => st.stepIndex === node.layerIdx);
          const label =
            node.layerIdx === 0
              ? `Input x_${node.neuronIdx}`
              : node.layerIdx === layerSizes.length - 1
                ? `Output y_${node.neuronIdx}`
                : `Hidden ${node.layerIdx} · Neuron ${node.neuronIdx}`;
          onInspectNeuron({
            layerIndex: node.layerIdx,
            neuronIndex: node.neuronIdx,
            label,
            z: fwd?.preActivations?.[node.neuronIdx],
            a: fwd?.activations?.[node.neuronIdx],
            bias: fwd?.biases?.[node.neuronIdx],
            grad: bwd?.gradients?.[node.neuronIdx],
          });
          return;
        }
      }
    }
    onInspectNeuron(null);
  };

  return (
    <canvas
      ref={canvasRef}
      onClick={handleClick}
      className="w-full h-full block cursor-pointer select-none"
      aria-label="Animated neural network architecture diagram"
    />
  );
};
