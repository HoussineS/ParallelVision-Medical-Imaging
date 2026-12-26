import { useEffect, useState } from 'react';
import { getSystemCapabilities, SystemCapabilities, API_BASE_URL } from '@/lib/api';
import { CheckCircle2, Cpu, Loader2, Settings, Sparkles } from 'lucide-react';
import { Button } from '@/components/ui/button';

interface ApiStatusProps {
  onStatusChange?: (status: 'checking' | 'connected' | 'disconnected') => void;
}

export function ApiStatus({ onStatusChange }: ApiStatusProps) {
  const [status, setStatus] = useState<'checking' | 'connected' | 'disconnected'>('checking');
  const [caps, setCaps] = useState<SystemCapabilities | null>(null);

  const checkAll = async () => {
    setStatus('checking');
    onStatusChange?.('checking');
    try {
      const c = await getSystemCapabilities();
      setCaps(c);
      // Always ready because Browser Engine (Web Workers + WebGPU) runs right on user hardware
      setStatus('connected');
      onStatusChange?.('connected');
    } catch {
      setStatus('disconnected');
      onStatusChange?.('disconnected');
    }
  };

  useEffect(() => {
    checkAll();
    const interval = setInterval(checkAll, 30000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="w-full">
      <div className="flex items-center gap-2 mb-4 px-1">
        <Settings className="w-4 h-4 text-muted-foreground" />
        <h3 className="text-base font-semibold text-foreground">Compute Engine Status</h3>
      </div>

      <div className="space-y-3">
        {/* Browser Client-Side Engine Status (always works on user hardware) */}
        <div className="flex items-start gap-3 p-4 bg-secondary/50 rounded-xl border border-white/5">
          <div className="flex-shrink-0 mt-0.5">
            {status === 'checking' ? (
              <Loader2 className="w-5 h-5 text-muted-foreground animate-spin" />
            ) : (
              <CheckCircle2 className="w-5 h-5 text-green-500" />
            )}
          </div>

          <div className="min-w-0 flex-1 space-y-1">
            <p className="text-sm font-medium text-foreground">
              Browser Edge Engine (Your Device)
            </p>
            {caps ? (
              <div className="text-xs text-muted-foreground font-mono space-y-0.5">
                <p className="flex items-center gap-1.5">
                  <Cpu className="w-3 h-3 text-blue-400" />
                  <span>{caps.cpu_cores} CPU Cores (Web Workers)</span>
                </p>
                <p className="flex items-center gap-1.5">
                  <Sparkles className="w-3 h-3 text-green-400" />
                  <span>
                    {caps.browser_gpu_available
                      ? `WebGPU: ${caps.browser_gpu_name}`
                      : 'WebGPU unavailable (CPU mode)'}
                  </span>
                </p>
              </div>
            ) : (
              <p className="text-xs text-muted-foreground font-mono">Detecting CPU & GPU...</p>
            )}
          </div>
        </div>

        {/* Optional Local Python CUDA Backend */}
        {caps?.backend_online ? (
          <div className="p-3 bg-emerald-500/10 border border-emerald-500/20 rounded-xl">
            <p className="text-xs text-emerald-300 font-medium">
              Python CUDA Backend Connected ({API_BASE_URL})
            </p>
            <p className="text-[11px] text-slate-400 font-mono mt-0.5">
              {caps.backend_gpu_available
                ? `CUDA: ${caps.backend_gpu_name}`
                : 'CPU FastAPI mode'}
            </p>
          </div>
        ) : (
          <div className="p-3 bg-cyan-500/5 border border-cyan-500/15 rounded-xl">
            <p className="text-xs text-cyan-300 font-medium">
              Zero-Server Web Mode Active
            </p>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Scans run privately on your own CPU & GPU inside your browser.
            </p>
          </div>
        )}

        <Button
          variant="outline"
          className="w-full h-10 border-white/10 hover:bg-white/5 hover:text-white transition-colors"
          onClick={checkAll}
        >
          Refresh Hardware Detection
        </Button>
      </div>
    </div>
  );
}
