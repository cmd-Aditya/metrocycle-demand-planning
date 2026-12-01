"use client";

import {
  ChangeEvent,
  DragEvent,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  ApiError,
  MODEL_LABELS,
  ResetResponse,
  UploadResponse,
  isAbortError,
  resetDataset,
  uploadDataset,
} from "@/lib/api";

export interface UploadPanelProps {
  hasCustomDataset: boolean;
  onUploadSuccess: (result: UploadResponse | null) => void;
  onResetSuccess?: (result: ResetResponse) => void;
}

interface UploadErrorState {
  title: string;
  detail: string;
  errors?: string[];
}

function toErrorState(
  title: string,
  fallbackDetail: string,
  err: unknown,
): UploadErrorState {
  if (err instanceof ApiError) {
    return {
      title,
      detail: err.status > 0 && err.detail ? err.detail : err.message,
      errors: err.errors,
    };
  }
  if (err instanceof Error) {
    return { title, detail: err.message };
  }
  return { title, detail: fallbackDetail };
}

function formatByteSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  const kilobytes = bytes / 1024;
  if (kilobytes < 1024) {
    return `${kilobytes.toFixed(1)} KB`;
  }
  const megabytes = kilobytes / 1024;
  return `${megabytes.toFixed(2)} MB`;
}

export default function UploadPanel({
  hasCustomDataset,
  onUploadSuccess,
  onResetSuccess,
}: UploadPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isResetting, setIsResetting] = useState<boolean>(false);
  const [errorState, setErrorState] = useState<UploadErrorState | null>(null);
  const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);

  const isBusy = isUploading || isResetting;

  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  const handleSelectFile = (file: File | null) => {
    if (!file) {
      return;
    }
    setSelectedFile(file);
    setErrorState(null);
    setUploadResult(null);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    handleSelectFile(file);
    event.target.value = "";
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!isBusy && !isDragging) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    const nextTarget = event.relatedTarget as Node | null;
    if (!nextTarget || !event.currentTarget.contains(nextTarget)) {
      setIsDragging(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (isBusy) {
      return;
    }
    const droppedFile = event.dataTransfer.files?.[0] ?? null;
    handleSelectFile(droppedFile);
  };

  const handleUpload = async () => {
    if (!selectedFile || isBusy) {
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsUploading(true);
    setErrorState(null);

    try {
      const result = await uploadDataset(selectedFile, controller.signal);
      if (controller.signal.aborted) {
        return;
      }
      setUploadResult(result);
      onUploadSuccess(result);
    } catch (err: unknown) {
      if (controller.signal.aborted || isAbortError(err)) {
        return;
      }
      setErrorState(
        toErrorState("Upload rejected", "Failed to upload CSV dataset.", err),
      );
    } finally {
      if (!controller.signal.aborted) {
        setIsUploading(false);
      }
    }
  };

  const handleReset = async () => {
    if (isBusy) {
      return;
    }

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsResetting(true);
    setErrorState(null);

    try {
      const result = await resetDataset(controller.signal);
      if (controller.signal.aborted) {
        return;
      }
      setSelectedFile(null);
      setUploadResult(null);
      setErrorState(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      if (onResetSuccess) {
        onResetSuccess(result);
      } else {
        onUploadSuccess(null);
      }
    } catch (err: unknown) {
      if (controller.signal.aborted || isAbortError(err)) {
        return;
      }
      setErrorState(
        toErrorState(
          "Reset failed",
          "Failed to reset to the default sample dataset.",
          err,
        ),
      );
    } finally {
      if (!controller.signal.aborted) {
        setIsResetting(false);
      }
    }
  };

  return (
    <section
      aria-labelledby="upload-panel-heading"
      className="bg-surface border border-border rounded-card shadow-card p-6 space-y-4"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2
          id="upload-panel-heading"
          className="font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary"
        >
          Client dataset upload
        </h2>
        <span className="font-mono text-xs text-text-secondary tabular-nums">
          Daily CSV · min 21 rows · max 10 MiB
        </span>
      </div>

      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`rounded-control border border-dashed min-h-[44px] p-4 sm:p-5 transition-colors flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
          isDragging
            ? "border-primary bg-accent/20"
            : "border-text-secondary/30 bg-background"
        }`}
      >
        <div className="min-w-0">
          <label htmlFor="dataset-csv-input" className="sr-only">
            Choose daily CSV dataset
          </label>
          <input
            ref={fileInputRef}
            id="dataset-csv-input"
            type="file"
            accept=".csv,text/csv"
            disabled={isBusy}
            onChange={handleFileChange}
            className="sr-only"
          />

          {selectedFile ? (
            <>
              <p className="text-[14px] font-medium text-text-primary break-all">
                {selectedFile.name}
              </p>
              <p className="mt-0.5 font-mono text-xs text-text-secondary tabular-nums">
                {formatByteSize(selectedFile.size)} (
                {selectedFile.size.toLocaleString("en-US")} bytes)
              </p>
            </>
          ) : (
            <>
              <p className="text-[14px] font-medium text-text-primary">
                Drag and drop a daily bike-share CSV file here
              </p>
              <p className="mt-0.5 text-[13px] text-text-secondary">
                Requires dteday (DD-MM-YYYY), weather/calendar fields, and casual
                + registered = cnt.
              </p>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => fileInputRef.current?.click()}
            className="min-h-[44px] px-4 rounded-control border border-border bg-background text-[14px] font-medium text-text-primary hover:bg-accent/20 hover:border-primary/40 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            Choose CSV
          </button>

          <button
            type="button"
            disabled={!selectedFile || isBusy}
            onClick={handleUpload}
            className="min-h-[44px] px-5 rounded-control bg-primary text-white text-[14px] font-medium hover:bg-primary-hover transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            Upload and Retrain
          </button>

          {hasCustomDataset ? (
            <button
              type="button"
              disabled={isBusy}
              onClick={handleReset}
              className="min-h-[44px] px-4 rounded-control border border-border bg-background text-[14px] font-medium text-text-primary hover:bg-accent/20 hover:border-primary/40 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              Reset to sample data
            </button>
          ) : null}
        </div>
      </div>

      {isUploading ? (
        <div
          aria-live="polite"
          className="rounded-control border border-border bg-background px-4 py-3 text-[14px] text-text-primary"
        >
          Validating and retraining models... this may take 10 seconds
        </div>
      ) : null}

      {isResetting ? (
        <div
          aria-live="polite"
          className="rounded-control border border-border bg-background px-4 py-3 text-[14px] text-text-primary"
        >
          Reverting to the default sample dataset...
        </div>
      ) : null}

      {errorState ? (
        <div
          role="alert"
          className="rounded-control border border-red-700/30 bg-background px-4 py-3.5 space-y-2"
        >
          <p className="text-[14px] font-semibold text-text-primary">
            {errorState.title}
          </p>
          <p className="text-[14px] text-red-800">{errorState.detail}</p>
          {errorState.errors && errorState.errors.length > 0 ? (
            <ul className="list-disc list-inside space-y-1 text-[13px] text-text-secondary">
              {errorState.errors.map((item, idx) => (
                <li key={`${idx}-${item}`}>{item}</li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : null}

      {uploadResult ? (
        <div
          aria-live="polite"
          className="rounded-control border border-emerald-700/25 bg-background px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-[14px]"
        >
          <p className="font-medium text-text-primary">
            Loaded <span className="font-semibold">{uploadResult.filename}</span>
          </p>
          <p className="font-mono text-xs text-text-secondary tabular-nums">
            {uploadResult.rows_loaded.toLocaleString("en-US")} rows ·{" "}
            {uploadResult.date_start} to {uploadResult.date_end} · Selected
            model:{" "}
            <span className="font-semibold text-text-primary">
              {MODEL_LABELS[uploadResult.selected_model]}
            </span>
          </p>
        </div>
      ) : null}
    </section>
  );
}
