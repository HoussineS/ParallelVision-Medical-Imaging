import { useState, useCallback } from 'react';
import { Upload, X, Sparkles, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';

const SAMPLE_SCANS = [
  'mri_brain_1.jpg',
  'mri_brain_2.jpg',
  'mri_brain_3.jpg',
  'ct_brain_1.jpg',
  'ct_brain_2.jpg',
  'ct_brain_3.jpg',
];

interface ImageUploaderProps {
  onFilesSelected: (files: File[]) => void;
  maxFiles?: number;
}

export function ImageUploader({ onFilesSelected, maxFiles = 10 }: ImageUploaderProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [loadingSamples, setLoadingSamples] = useState(false);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    
    const files = Array.from(e.dataTransfer.files).filter(
      file => file.type.startsWith('image/')
    ).slice(0, maxFiles);
    
    addFiles(files);
  }, [maxFiles]);

  const handleFileInput = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const files = Array.from(e.target.files).slice(0, maxFiles);
      addFiles(files);
    }
  }, [maxFiles]);

  const addFiles = (files: File[]) => {
    const newFiles = [...selectedFiles, ...files].slice(0, maxFiles);
    setSelectedFiles(newFiles);
    
    const newPreviews = files.map(file => URL.createObjectURL(file));
    setPreviews(prev => [...prev, ...newPreviews].slice(0, maxFiles));
    
    onFilesSelected(newFiles);
  };

  const removeFile = (index: number) => {
    URL.revokeObjectURL(previews[index]);
    const newFiles = selectedFiles.filter((_, i) => i !== index);
    const newPreviews = previews.filter((_, i) => i !== index);
    setSelectedFiles(newFiles);
    setPreviews(newPreviews);
    onFilesSelected(newFiles);
  };

  const clearAll = () => {
    previews.forEach(url => URL.revokeObjectURL(url));
    setSelectedFiles([]);
    setPreviews([]);
    onFilesSelected([]);
  };

  const loadSampleScans = async () => {
    setLoadingSamples(true);
    try {
      const base = import.meta.env.BASE_URL || '/';
      const prefix = base.endsWith('/') ? base : `${base}/`;
      const loaded = await Promise.all(
        SAMPLE_SCANS.map(async (name) => {
          const res = await fetch(`${prefix}samples/${name}`);
          if (!res.ok) throw new Error(`Failed to fetch ${name}`);
          const blob = await res.blob();
          return new File([blob], name, { type: blob.type || 'image/jpeg' });
        })
      );
      addFiles(loaded);
    } catch (err) {
      console.error('Failed to load sample scans:', err);
    } finally {
      setLoadingSamples(false);
    }
  };

  return (
    <div className="space-y-4">
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={cn(
          "relative border-2 border-dashed rounded-xl p-8 transition-all duration-300 cursor-pointer group",
          isDragging 
            ? "border-primary bg-primary/5 scale-[1.02]" 
            : "border-border hover:border-primary/50 hover:bg-secondary/30",
          selectedFiles.length > 0 && "border-solid border-primary/30"
        )}
      >
        <input
          type="file"
          multiple
          accept="image/*"
          onChange={handleFileInput}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        />
        
        <div className="flex flex-col items-center gap-4 text-center">
          <div className={cn(
            "w-16 h-16 rounded-2xl flex items-center justify-center transition-all duration-300",
            isDragging 
              ? "bg-primary/20 text-primary scale-110" 
              : "bg-secondary text-muted-foreground group-hover:bg-primary/10 group-hover:text-primary"
          )}>
            <Upload className="w-8 h-8" />
          </div>
          
          <div>
            <p className="text-lg font-medium text-foreground">
              {isDragging ? "Drop images here" : "Drag & drop images"}
            </p>
            <p className="text-sm text-muted-foreground mt-1">
              or click to browse • Max {maxFiles} images
            </p>
          </div>
          
          <div className="flex gap-2 text-xs text-muted-foreground">
            <span className="px-2 py-1 bg-secondary rounded">PNG</span>
            <span className="px-2 py-1 bg-secondary rounded">JPG</span>
            <span className="px-2 py-1 bg-secondary rounded">WEBP</span>
          </div>
        </div>
      </div>

      {selectedFiles.length === 0 && (
        <div className="flex justify-center">
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={loadingSamples}
            onClick={loadSampleScans}
            className="border-cyan-500/30 bg-cyan-950/20 hover:bg-cyan-900/30 text-cyan-300 gap-2"
          >
            {loadingSamples ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Sparkles className="w-4 h-4" />
            )}
            {loadingSamples ? 'Loading sample scans...' : 'Try with 6 Sample MRI & CT Scans'}
          </Button>
        </div>
      )}

      {selectedFiles.length > 0 && (
        <div className="space-y-3 animate-fade-in">
          <div className="flex items-center justify-between">
            <p className="text-sm font-medium text-foreground">
              {selectedFiles.length} image{selectedFiles.length !== 1 ? 's' : ''} selected
            </p>
            <Button variant="ghost" size="sm" onClick={clearAll}>
              Clear all
            </Button>
          </div>
          
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
            {previews.map((preview, index) => (
              <div
                key={index}
                className="relative group aspect-square rounded-lg overflow-hidden bg-secondary animate-scale-in"
                style={{ animationDelay: `${index * 50}ms` }}
              >
                <img
                  src={preview}
                  alt={`Preview ${index + 1}`}
                  className="w-full h-full object-cover"
                />
                <div className="absolute inset-0 bg-background/60 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                  <button
                    onClick={() => removeFile(index)}
                    className="p-2 bg-destructive rounded-full text-destructive-foreground hover:bg-destructive/80 transition-colors"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-background/80 to-transparent p-2">
                  <p className="text-xs text-foreground truncate">
                    {selectedFiles[index]?.name}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
