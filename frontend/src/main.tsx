/**
 * @file main.tsx
 * @description React application bootstrapper. Mounts the root <App /> component
 * into #root and loads the global dark-space stylesheets (index.css).
 */

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
