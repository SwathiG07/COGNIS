"use client";

import { useEffect } from "react";
import { AlertTriangle, RefreshCcw } from "lucide-react";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <html lang="en" className="dark">
      <body className="bg-zinc-950 text-zinc-50 min-h-screen flex items-center justify-center p-6">
        <div className="bg-zinc-900/40 border border-red-500/20 rounded-2xl p-8 max-w-md w-full backdrop-blur-xl flex flex-col items-center text-center space-y-4 shadow-2xl">
          <div className="w-12 h-12 bg-red-500/10 rounded-full flex items-center justify-center">
            <AlertTriangle className="w-6 h-6 text-red-400" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white tracking-tight">Something went wrong</h2>
            <p className="text-sm text-zinc-400 mt-2">
              An unexpected error occurred in the application.
            </p>
          </div>
          
          <div className="bg-zinc-950 border border-zinc-800 rounded-lg p-4 w-full text-left overflow-x-auto">
            <code className="text-xs text-red-400 font-mono">{error.message}</code>
          </div>

          <button
            onClick={() => reset()}
            className="w-full bg-white text-black hover:bg-zinc-200 font-medium rounded-lg px-4 py-3 flex items-center justify-center gap-2 transition-all mt-4"
          >
            <RefreshCcw className="w-4 h-4" />
            Try Again
          </button>
        </div>
      </body>
    </html>
  );
}
