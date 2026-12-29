import React, { useEffect, useRef } from 'react';
import type { SampleTrace, StepTrace, TimeScaleMode } from '../engine/types';
import { clamp01, divergingColor, easeInOutCubic, formatNum, gateColor, lerp } from './easing';

interface GateAnimationProps {
  mode: 'rnn' | 'lstm';
  seqLen: number;
  sampleTrace: SampleTrace | null;
  activeStep: StepTrace | null;
  activeStepIndex: number;
  timeScale: TimeScaleMode;
  isPlaying: boolean;
  speed: number;
  isDark: boolean;
  inputLabels?: string[];
  targetLabel?: string;
}

function mean(arr?: number[]): number {
  if (!arr || arr.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return sum / arr.length;
}

/**
 * Unrolled-through-time Canvas renderer shared by RNN and LSTM modules.
 * - RNN: shows horizontal hidden-state unrolling + gradient-magnitude bar shrinking during BPTT.
 * - LSTM: draws the horizontal cell-state conveyor belt + 4 animated gate valves (f, i, c̃, o).
 */
export const GateAnimation: React.FC<GateAnimationProps> = ({
  mode,
  seqLen,
  sampleTrace,
  activeStep,
  activeStepIndex,
  timeScale,
  isPlaying,
  speed,
  isDark,
  inputLabels,
  targetLabel,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef({
    mode,
    seqLen,
    sampleTrace,
    activeStep,
    activeStepIndex,
    timeScale,
    isPlaying,
    speed,
    isDark,
    inputLabels,
    targetLabel,
  });

  stateRef.current = {
    mode,
    seqLen,
    sampleTrace,
    activeStep,
    activeStepIndex,
    timeScale,
    isPlaying,
    speed,
    isDark,
    inputLabels,
    targetLabel,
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
    let lastStepKey = '';

    const resize = () => {
      const parent = canvas.parentElement;
      if (!parent) return;
      const rect = parent.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(320, Math.floor(rect.width));
      const h = Math.max(340, Math.floor(rect.height));
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    if (canvas.parentElement) ro.observe(canvas.parentElement);

    const drawRoundRect = (x: number, y: number, w: number, h: number, r: number) => {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + w - r, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + r);
      ctx.lineTo(x + w, y + h - r);
      ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      ctx.lineTo(x + r, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - r);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.closePath();
    };

    const draw = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;
      const s = stateRef.current;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const W = canvas.width / dpr;
      const H = canvas.height / dpr;

      const stepKey = `${s.activeStepIndex}-${s.activeStep?.layerId ?? ''}-${s.activeStep?.phase ?? ''}-${s.sampleTrace?.loss ?? ''}`;
      if (stepKey !== lastStepKey) {
        lastStepKey = stepKey;
        stepStartTime = now;
      }

      clock += dt * (s.isPlaying ? 0.8 + s.speed * 0.45 : 0.35);
      const pulseDur = Math.max(0.28, 0.95 / Math.max(0.4, s.speed * 0.65));
      const pulseT = easeInOutCubic(clamp01((now - stepStartTime) / 1000 / pulseDur));

      // Background
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = s.isDark ? '#0b1220' : '#f8fafc';
      ctx.fillRect(0, 0, W, H);

      const T = Math.max(2, s.sampleTrace?.forwardSteps.length || s.seqLen);
      const padX = 28;
      const usableW = Math.max(200, W - padX * 2);
      const gap = Math.min(20, Math.max(8, usableW * 0.025));
      const cellW = Math.min(92, (usableW - gap * (T - 1)) / T);
      const totalRowW = T * cellW + (T - 1) * gap;
      const startX = (W - totalRowW) / 2;

      const isLSTM = s.mode === 'lstm';
      const conveyorY = isLSTM ? Math.max(66, H * 0.21) : 0;
      const cellH = isLSTM ? Math.min(126, Math.max(92, H * 0.31)) : Math.min(76, Math.max(58, H * 0.22));
      const cellY = isLSTM ? conveyorY + 34 : Math.max(84, H * 0.3);
      const barTop = cellY + cellH + 54;
      const barMaxH = Math.max(38, Math.min(76, H - barTop - 34));

      const activePhase = s.activeStep?.phase ?? null;
      const activeT =
        s.activeStep?.stepIndex !== undefined && s.activeStep.stepIndex < T
          ? s.activeStep.stepIndex
          : null;

      // Precompute max gradient norms for clean normalized bars
      const gradByT: number[] = new Array(T).fill(0);
      const cellGradByT: number[] = new Array(T).fill(0);
      let maxGrad = 1e-6;
      if (s.sampleTrace) {
        for (const st of s.sampleTrace.backwardSteps) {
          const t = st.stepIndex;
          if (t !== undefined && t >= 0 && t < T) {
            gradByT[t] = st.gradNorm ?? 0;
            cellGradByT[t] = st.cellGradNorm ?? 0;
            if (gradByT[t] > maxGrad) maxGrad = gradByT[t];
            if (cellGradByT[t] > maxGrad) maxGrad = cellGradByT[t];
          }
        }
      }

      // Header label
      ctx.font = '600 12px ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = s.isDark ? '#cbd5e1' : '#334155';
      ctx.fillText(
        isLSTM
          ? 'Unrolled LSTM — Cell-State Conveyor & 4 Gate Valves'
          : 'Unrolled Vanilla RNN — Hidden State & Vanishing-Gradient BPTT',
        16,
        20,
      );

      // 1) LSTM Cell-State Conveyor Belt
      if (isLSTM) {
        const lineStartX = Math.max(18, startX - 18);
        const lineEndX = Math.min(W - 18, startX + totalRowW + 18);

        // Conveyor track
        ctx.strokeStyle = s.isDark ? 'rgba(52, 211, 153, 0.25)' : 'rgba(16, 185, 129, 0.28)';
        ctx.lineWidth = 8;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(lineStartX, conveyorY);
        ctx.lineTo(lineEndX, conveyorY);
        ctx.stroke();

        // Inner flowing highway line
        ctx.strokeStyle = s.isDark ? '#34d399' : '#059669';
        ctx.lineWidth = 2.5;
        ctx.setLineDash([8, 6]);
        ctx.lineDashOffset =
          activePhase === 'backward' ? clock * 42 : -clock * 42;
        ctx.beginPath();
        ctx.moveTo(lineStartX, conveyorY);
        ctx.lineTo(lineEndX, conveyorY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Label
        ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = s.isDark ? '#6ee7b7' : '#047857';
        ctx.fillText('CELL STATE CONVEYOR  c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t', 16, conveyorY - 22);
      }

      // 2) Draw horizontal connections between timesteps
      for (let t = 0; t < T - 1; t++) {
        const x1 = startX + t * (cellW + gap) + cellW;
        const x2 = startX + (t + 1) * (cellW + gap);
        const cy = cellY + cellH / 2;

        const isFwdEdge = activePhase === 'forward' && activeT === t + 1;
        const isBwdEdge = activePhase === 'backward' && activeT === t;

        ctx.beginPath();
        ctx.moveTo(x1, cy);
        ctx.lineTo(x2, cy);
        ctx.strokeStyle = isBwdEdge
          ? '#fb923c'
          : isFwdEdge
            ? '#38bdf8'
            : s.isDark
              ? '#475569'
              : '#94a3b8';
        ctx.lineWidth = isFwdEdge || isBwdEdge ? 2.8 : 1.8;
        ctx.stroke();

        // Arrowhead
        const dir = isBwdEdge ? -1 : 1;
        const ax = isBwdEdge ? x1 + 4 : x2 - 4;
        ctx.beginPath();
        ctx.moveTo(ax, cy);
        ctx.lineTo(ax - dir * 5, cy - 3.5);
        ctx.lineTo(ax - dir * 5, cy + 3.5);
        ctx.closePath();
        ctx.fillStyle = isBwdEdge ? '#fb923c' : isFwdEdge ? '#38bdf8' : s.isDark ? '#64748b' : '#94a3b8';
        ctx.fill();

        if (isFwdEdge) {
          const px = lerp(x1, x2, pulseT);
          ctx.beginPath();
          ctx.arc(px, cy, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = '#38bdf8';
          ctx.fill();
        } else if (isBwdEdge) {
          const px = lerp(x2, x1, pulseT);
          ctx.beginPath();
          ctx.arc(px, cy, 4.5, 0, Math.PI * 2);
          ctx.fillStyle = '#fb923c';
          ctx.fill();
          if (isLSTM) {
            ctx.beginPath();
            ctx.arc(px, conveyorY, 4.8, 0, Math.PI * 2);
            ctx.fillStyle = '#34d399';
            ctx.fill();
          }
        }
      }

      // 3) Draw each timestep cell
      for (let t = 0; t < T; t++) {
        const x = startX + t * (cellW + gap);
        const cx = x + cellW / 2;
        const fwd = s.sampleTrace?.forwardSteps[t];
        const isCurrent = activeT === t;

        // Cell card
        drawRoundRect(x, cellY, cellW, cellH, 10);
        ctx.fillStyle = s.isDark ? '#111b2e' : '#ffffff';
        ctx.fill();
        ctx.lineWidth = isCurrent ? 2.6 : 1.4;
        ctx.strokeStyle = isCurrent
          ? activePhase === 'backward'
            ? '#fb923c'
            : activePhase === 'update'
              ? '#34d399'
              : '#38bdf8'
          : s.isDark
            ? '#334155'
            : '#cbd5e1';
        ctx.stroke();

        // Top timestep badge
        ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillStyle = isCurrent
          ? activePhase === 'backward'
            ? '#fb923c'
            : '#38bdf8'
          : s.isDark
            ? '#94a3b8'
            : '#475569';
        ctx.fillText(`t=${t}`, cx, cellY + 13);

        if (isLSTM) {
          const fVal = mean(fwd?.gateValues?.forget);
          const iVal = mean(fwd?.gateValues?.input);
          const gVal = mean(fwd?.gateValues?.candidate);
          const oVal = mean(fwd?.gateValues?.output);
          const cVal = mean(fwd?.gateValues?.cell);

          // Conveyor connector node + value badge
          ctx.strokeStyle = s.isDark ? 'rgba(52,211,153,0.45)' : 'rgba(5,150,105,0.45)';
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(cx, conveyorY + 6);
          ctx.lineTo(cx, cellY);
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(cx, conveyorY, isCurrent ? 10 : 8, 0, Math.PI * 2);
          ctx.fillStyle = s.isDark ? '#064e3b' : '#d1fae5';
          ctx.fill();
          ctx.strokeStyle = '#10b981';
          ctx.lineWidth = 1.8;
          ctx.stroke();

          ctx.font = '600 8.5px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = s.isDark ? '#a7f3d0' : '#065f46';
          ctx.fillText(formatNum(cVal, 1), cx, conveyorY + 0.5);

          // 4 Gate valves in a crisp 2x2 grid inside the LSTM cell
          const gates: Array<{ label: string; val: number; rgb: [number, number, number] }> = [
            { label: 'f', val: fVal, rgb: [244, 63, 94] },   // forget: rose
            { label: 'i', val: iVal, rgb: [56, 189, 248] },  // input: sky
            { label: 'c̃', val: clamp01((gVal + 1) / 2), rgb: [168, 85, 247] }, // candidate: purple
            { label: 'o', val: oVal, rgb: [52, 211, 153] },  // output: emerald
          ];

          const gvW = Math.max(22, (cellW - 18) / 2);
          const gvH = Math.max(24, (cellH - 36) / 2);
          for (let k = 0; k < 4; k++) {
            const col = k % 2;
            const row = Math.floor(k / 2);
            const gx = x + 6 + col * (gvW + 6);
            const gy = cellY + 24 + row * (gvH + 6);
            const g = gates[k];

            drawRoundRect(gx, gy, gvW, gvH, 5);
            ctx.fillStyle = gateColor(g.val, g.rgb, s.isDark);
            ctx.fill();
            ctx.strokeStyle = s.isDark ? 'rgba(255,255,255,0.16)' : 'rgba(15,23,42,0.15)';
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.font = '700 8.5px ui-monospace, SFMono-Regular, monospace';
            ctx.fillStyle = g.val > 0.55 ? '#0f172a' : s.isDark ? '#e2e8f0' : '#1e293b';
            ctx.fillText(g.label, gx + gvW / 2, gy + gvH * 0.36);
            ctx.font = '500 8px ui-monospace, SFMono-Regular, monospace';
            ctx.fillText(g.val.toFixed(2).replace('0.', '.'), gx + gvW / 2, gy + gvH * 0.72);
          }
        } else {
          // Vanilla RNN hidden-state summary circle inside cell
          const hAvg = mean(fwd?.activations);
          ctx.beginPath();
          ctx.arc(cx, cellY + cellH * 0.56, Math.min(20, cellW * 0.25), 0, Math.PI * 2);
          ctx.fillStyle = divergingColor(hAvg, 0.8, 0.9, s.isDark);
          ctx.fill();
          ctx.strokeStyle = s.isDark ? '#64748b' : '#94a3b8';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.font = '600 9.5px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = Math.abs(hAvg) > 0.45 ? (s.isDark ? '#0f172a' : '#fff') : s.isDark ? '#f8fafc' : '#0f172a';
          ctx.fillText(formatNum(hAvg, 2), cx, cellY + cellH * 0.56 + 0.5);
        }

        // Input token chip beneath cell
        const inpText =
          s.inputLabels?.[t] ??
          (fwd?.inputs?.[0] !== undefined ? formatNum(fwd.inputs[0], 2) : `x_${t}`);
        ctx.font = '500 10px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = s.isDark ? '#cbd5e1' : '#334155';
        ctx.fillText(inpText, cx, cellY + cellH + 16);

        // Final prediction badge above last cell (right-aligned in LSTM mode to avoid conveyor label overlap)
        if (t === T - 1 && s.sampleTrace?.prediction?.length) {
          const predStr = s.targetLabel
            ? s.targetLabel
            : `ŷ=${formatNum(s.sampleTrace.prediction[0], 2)}`;
          ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = s.isDark ? '#38bdf8' : '#0284c7';
          if (isLSTM) {
            ctx.textAlign = 'right';
            ctx.fillText(predStr, W - 16, conveyorY - 22);
            ctx.textAlign = 'center';
          } else {
            ctx.fillText(predStr, cx, cellY - 14);
          }
        }

        // 4) Gradient Magnitude Bar per timestep (THE signature vanishing-gradient visual!)
        const barW = Math.min(28, Math.max(12, cellW * 0.36));
        const hRatio = clamp01(gradByT[t] / maxGrad);
        const hBarH = Math.max(2, hRatio * barMaxH);
        const bx = isLSTM ? cx - barW - 2 : cx - barW / 2;
        const by = barTop + (barMaxH - hBarH);

        // Background track
        ctx.fillStyle = s.isDark ? 'rgba(30,41,59,0.75)' : 'rgba(226,232,240,0.9)';
        drawRoundRect(bx, barTop, barW, barMaxH, 3);
        ctx.fill();

        // Orange ||dL/dh_t|| bar
        ctx.fillStyle =
          isCurrent && activePhase === 'backward' ? '#fb923c' : 'rgba(249, 115, 22, 0.8)';
        drawRoundRect(bx, by, barW, hBarH, 3);
        ctx.fill();

        if (isLSTM) {
          const cRatio = clamp01(cellGradByT[t] / maxGrad);
          const cBarH = Math.max(2, cRatio * barMaxH);
          const cbx = cx + 2;
          const cby = barTop + (barMaxH - cBarH);

          ctx.fillStyle = s.isDark ? 'rgba(30,41,59,0.75)' : 'rgba(226,232,240,0.9)';
          drawRoundRect(cbx, barTop, barW, barMaxH, 3);
          ctx.fill();

          ctx.fillStyle =
            isCurrent && activePhase === 'backward' ? '#34d399' : 'rgba(16, 185, 129, 0.85)';
          drawRoundRect(cbx, cby, barW, cBarH, 3);
          ctx.fill();
        }

        // Exact tiny grad norm label under bar
        ctx.font = '500 8.5px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = s.isDark ? '#94a3b8' : '#475569';
        const normLabel = isLSTM
          ? `${cellGradByT[t] > 0 ? cellGradByT[t].toFixed(2) : '0'}`
          : `${gradByT[t] > 0 ? gradByT[t].toFixed(2) : '0'}`;
        ctx.fillText(normLabel, cx, barTop + barMaxH + 12);
      }

      // Bar chart section label
      ctx.textAlign = 'left';
      ctx.font = '600 10px ui-sans-serif, system-ui, sans-serif';
      ctx.fillStyle = s.isDark ? '#94a3b8' : '#475569';
      ctx.fillText(
        isLSTM
          ? 'BPTT gradient norm:  ■ ||∂L/∂h_t||   ■ ||∂L/∂c_t|| (highway)'
          : 'BPTT gradient magnitude ||∂L/∂h_t||  (watch it shrink leftwards)',
        16,
        barTop - 12,
      );

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      className="w-full h-full block select-none"
      aria-label={mode === 'lstm' ? 'Unrolled LSTM gate animation' : 'Unrolled RNN animation'}
    />
  );
};
