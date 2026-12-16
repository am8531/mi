import type { ReactNode } from 'react';
import { RotateCcw } from 'lucide-react';

export function CategoryHeader({
  title,
  subtitle,
  onReset,
  resetTestId,
}: {
  title: string;
  subtitle: string;
  onReset?: () => void;
  resetTestId?: string;
}) {
  return (
    <div className="flex items-start justify-between gap-2 px-0.5 pb-1">
      <div className="min-w-0">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-[#27315A]">
          {title}
        </h3>
        <p className="font-sketch-mono text-[10.5px] text-[#6c6a74] leading-snug">
          {subtitle}
        </p>
      </div>
      {onReset && (
        <button
          type="button"
          data-testid={resetTestId}
          onClick={onReset}
          className="px-2 py-1 rounded-lg border border-[#242329]/22 bg-white hover:bg-[#ebe7dc] text-[10.5px] font-sketch-mono text-[#27315A] flex items-center gap-1 shrink-0 cursor-pointer transition-colors"
          title={`Reset ${title} to defaults`}
        >
          <RotateCcw className="w-3 h-3" />
          <span>Reset</span>
        </button>
      )}
    </div>
  );
}

export function SectionCard({
  title,
  subtitle,
  children,
  testId,
}: {
  title?: string;
  subtitle?: string;
  children: ReactNode;
  testId?: string;
}) {
  return (
    <section
      data-testid={testId}
      className="p-3.5 rounded-xl bg-white border border-[#242329]/20 space-y-3"
    >
      {(title || subtitle) && (
        <div>
          {title && <div className="text-xs font-semibold text-[#242329]">{title}</div>}
          {subtitle && (
            <p className="font-sketch-mono text-[10.5px] text-[#6c6a74] leading-snug">
              {subtitle}
            </p>
          )}
        </div>
      )}
      {children}
    </section>
  );
}

export function TuneSlider({
  id,
  label,
  value,
  valueText,
  min,
  max,
  step,
  onChange,
  hint,
  testId,
}: {
  id: string;
  label: string;
  value: number;
  valueText: string;
  min: number;
  max: number;
  step: number;
  onChange: (next: number) => void;
  hint?: string;
  testId?: string;
}) {
  return (
    <div className="space-y-1">
      <label
        htmlFor={id}
        className="flex items-center justify-between gap-2 font-sketch-mono text-[11px] text-[#4a4854]"
      >
        <span className="truncate">{label}</span>
        <span className="tabular-nums font-semibold text-[#27315A] shrink-0">{valueText}</span>
      </label>
      <input
        id={id}
        data-testid={testId}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-[#27315A] cursor-pointer"
      />
      {hint && <div className="font-sketch-mono text-[9.5px] text-[#7c7985]">{hint}</div>}
    </div>
  );
}

export function TuneToggle({
  label,
  subtitle,
  checked,
  onToggle,
  onLabel = 'On',
  offLabel = 'Off',
  testId,
}: {
  label: string;
  subtitle?: string;
  checked: boolean;
  onToggle: () => void;
  onLabel?: string;
  offLabel?: string;
  testId?: string;
}) {
  return (
    <div className="flex items-center justify-between gap-2">
      <div className="min-w-0">
        <div className="text-xs font-medium text-[#242329]">{label}</div>
        {subtitle && (
          <div className="font-sketch-mono text-[10px] text-[#6c6a74] leading-snug">
            {subtitle}
          </div>
        )}
      </div>
      <button
        type="button"
        role="switch"
        aria-label={label}
        aria-checked={checked}
        data-testid={testId}
        onClick={onToggle}
        className={`px-3 py-1 rounded-lg text-xs font-sketch-mono border cursor-pointer shrink-0 transition-colors ${
          checked
            ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
            : 'bg-[#e5e2da] text-[#242329] border-[#242329]/25'
        }`}
      >
        {checked ? onLabel : offLabel}
      </button>
    </div>
  );
}

export function TuneSegmented<T extends string>({
  label,
  subtitle,
  value,
  options,
  onChange,
  testIdPrefix,
}: {
  label?: string;
  subtitle?: string;
  value: T;
  options: ReadonlyArray<{ value: T; label: string }>;
  onChange: (next: T) => void;
  testIdPrefix?: string;
}) {
  return (
    <div className="space-y-1.5">
      {label && <div className="text-xs font-medium text-[#242329]">{label}</div>}
      {subtitle && <div className="font-sketch-mono text-[10px] text-[#6c6a74]">{subtitle}</div>}
      <div
        className="grid gap-1"
        style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}
      >
        {options.map((opt) => {
          const active = value === opt.value;
          return (
            <button
              key={opt.value}
              type="button"
              data-testid={testIdPrefix ? `${testIdPrefix}-${opt.value}` : undefined}
              aria-pressed={active}
              onClick={() => onChange(opt.value)}
              className={`py-1.5 px-1.5 rounded-lg text-[11px] font-sketch-mono border cursor-pointer transition-colors truncate ${
                active
                  ? 'bg-[#27315A] text-[#FAF8F3] border-[#27315A]'
                  : 'bg-[#FAF8F3] text-[#242329] border-[#242329]/20 hover:bg-[#e5e2da]'
              }`}
            >
              {opt.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}
