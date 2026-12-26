import { defineConfig, Plugin } from "vite";
import react from "@vitejs/plugin-react-swc";
import path from "path";
import fs from "fs";
import { componentTagger } from "lovable-tagger";

const ORT_DIST = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");
const ORT_FILES = [
  "ort-wasm-simd-threaded.jsep.mjs",
  "ort-wasm-simd-threaded.jsep.wasm",
  "ort-wasm-simd-threaded.asyncify.mjs",
  "ort-wasm-simd-threaded.asyncify.wasm",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
];

function onnxRuntimeAssetsPlugin(basePath: string): Plugin {
  return {
    name: "onnxruntime-web-assets",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const cleanUrl = (req.url || "").split("?")[0];
        const prefix = `${basePath.endsWith("/") ? basePath : `${basePath}/`}ort/`;
        if (cleanUrl.startsWith(prefix)) {
          const filename = cleanUrl.slice(prefix.length);
          if (ORT_FILES.includes(filename)) {
            const fullPath = path.join(ORT_DIST, filename);
            if (fs.existsSync(fullPath)) {
              res.setHeader(
                "Content-Type",
                filename.endsWith(".wasm") ? "application/wasm" : "application/javascript"
              );
              fs.createReadStream(fullPath).pipe(res);
              return;
            }
          }
        }
        next();
      });
    },
    writeBundle(outputOptions) {
      const targetRoot = outputOptions.dir || path.resolve(__dirname, "dist");
      const outDir = path.join(targetRoot, "ort");
      fs.mkdirSync(outDir, { recursive: true });
      for (const file of ORT_FILES) {
        const src = path.join(ORT_DIST, file);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, path.join(outDir, file));
        }
      }
    },
  };
}

export default defineConfig(({ mode }) => {
  const isGhPages = process.env.GITHUB_PAGES === "true";
  const base = isGhPages ? "/ParallelVision-Medical-Imaging/" : "/";

  return {
    base,
    server: {
      host: "::",
      port: 8080,
    },
    worker: {
      format: "es",
    },
    optimizeDeps: {
      exclude: ["onnxruntime-web"],
    },
    plugins: [
      react(),
      onnxRuntimeAssetsPlugin(base),
      mode === "development" && componentTagger(),
    ].filter(Boolean),
    resolve: {
      alias: {
        "@": path.resolve(__dirname, "./src"),
      },
    },
  };
});
