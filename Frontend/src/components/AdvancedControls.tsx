import React from 'react';
import { ProcessOptions } from '@/lib/api';

interface AdvancedControlsProps {
  options: ProcessOptions;
  setOptions: React.Dispatch<React.SetStateAction<ProcessOptions>>;
}

export const AdvancedControls = ({ options, setOptions }: AdvancedControlsProps) => {
  const handleChange = (e: React.ChangeEvent<HTMLSelectElement>, key: string) => {
    setOptions((prev) => ({ ...prev, [key]: e.target.value }));
  };

  return (
    <div className="space-y-6 animate-fade-in-up">
      {/* Row 1: Processing pipeline controls */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        {/* Noise Mode */}
        <div className="space-y-2">
          <label className="text-white font-mono text-xs uppercase tracking-wider block">
            Denoising Strategy
          </label>
          <select
            className="w-full bg-slate-900 border border-slate-700 text-white rounded-md p-3"
            value={options.noise_mode}
            onChange={(e) => handleChange(e, 'noise_mode')}
          >
            <option value="none">None (Raw)</option>
            <option value="auto">Auto Detect</option>
            <option value="median">Median Filter</option>
            <option value="gaussian">Gaussian Blur</option>
            <option value="bilateral">Bilateral Filter</option>
            <option value="nlm">Non-Local Means (Heavy)</option>
          </select>
        </div>

        {/* Enhance Mode */}
        <div className="space-y-2">
          <label className="text-white font-mono text-xs uppercase tracking-wider block">
            Enhancement
          </label>
          <select
            className="w-full bg-slate-900 border border-slate-700 text-white rounded-md p-3"
            value={options.enhance_mode}
            onChange={(e) => handleChange(e, 'enhance_mode')}
          >
            <option value="none">None</option>
            <option value="auto">Auto Enhance</option>
            <option value="clahe">CLAHE (Contrast)</option>
            <option value="gamma">Gamma Correction</option>
            <option value="unsharp">Unsharp Masking</option>
            <option value="hist">Histogram Eq</option>
          </select>
        </div>

        {/* Segment Mode */}
        <div className="space-y-2">
          <label className="text-white font-mono text-xs uppercase tracking-wider block">
            Segmentation
          </label>
          <select
            className="w-full bg-slate-900 border border-slate-700 text-white rounded-md p-3"
            value={options.segment_mode}
            onChange={(e) => handleChange(e, 'segment_mode')}
          >
            <option value="none">None</option>
            <option value="unet">🤖 AI U-Net (Pretrained CNN)</option>
            <option value="auto">Auto (ROI/Tumor)</option>
            <option value="grabcut">GrabCut (Foreground)</option>
          </select>
        </div>
      </div>

      {/* Row 2: Parallel computing controls */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-4 border-t border-white/5">
        {/* Executor Type */}
        <div className="space-y-2">
          <label className="text-white font-mono text-xs uppercase tracking-wider block">
            CPU Executor Type
          </label>
          <select
            className="w-full bg-slate-900 border border-slate-700 text-white rounded-md p-3"
            value={options.executor_type}
            onChange={(e) => handleChange(e, 'executor_type')}
          >
            <option value="thread">ThreadPool (I/O bound)</option>
            <option value="process">ProcessPool (CPU bound)</option>
          </select>
        </div>

        {/* Worker Count */}
        <div className="space-y-2">
          <label className="text-white font-mono text-xs uppercase tracking-wider block">
            Parallel Workers (CPU / CUDA Streams)
          </label>
          <select
            className="w-full bg-slate-900 border border-slate-700 text-white rounded-md p-3"
            value={options.max_workers}
            onChange={(e) => handleChange(e, 'max_workers')}
          >
            <option value="auto">Auto (Max Cores / 4 Streams)</option>
            <option value="1">1 Worker (Serial GPU / 1 CPU)</option>
            <option value="2">2 Workers / Streams</option>
            <option value="4">4 Workers / Streams</option>
            <option value="8">8 Workers / Streams</option>
          </select>
        </div>

        {/* Benchmark Toggle */}
        <div className="space-y-2">
          <label className="text-white font-mono text-xs uppercase tracking-wider block">
            Serial Benchmark
          </label>
          <div
            className="flex items-center gap-3 bg-slate-900 border border-slate-700 rounded-md p-3 cursor-pointer select-none"
            onClick={() => setOptions(prev => ({ ...prev, benchmark: !prev.benchmark }))}
          >
            <div className={`w-10 h-5 rounded-full transition-colors duration-200 relative ${options.benchmark ? 'bg-cyan-600' : 'bg-slate-700'}`}>
              <div className={`absolute top-0.5 w-4 h-4 rounded-full bg-white shadow transition-transform duration-200 ${options.benchmark ? 'translate-x-5' : 'translate-x-0.5'}`} />
            </div>
            <span className="text-sm text-slate-300">
              {options.benchmark ? 'Compare Serial vs Parallel' : 'Parallel Only'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
