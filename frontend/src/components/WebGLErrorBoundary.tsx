/**
 * @file components/WebGLErrorBoundary.tsx
 * @description React error boundary providing a clean non-WebGL fallback card if a
 * browser lacks WebGL support or loses its GPU context during 3D rendering.
 */

import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
  fallbackTitle?: string;
}

interface State {
  hasError: boolean;
  message: string;
}

export class WebGLErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error?.message || "WebGL rendering context unavailable." };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error state is rendered gracefully in the fallback card
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          className="obs-webgl-fallback"
          role="alert"
          style={{
            minHeight: 360,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            gap: "0.6rem",
            padding: "2rem",
            background: "#04060a",
            border: "1px solid #22303e",
            borderRadius: 10,
            color: "#9db0c4",
            textAlign: "center",
          }}
        >
          <div style={{ fontSize: "0.95rem", fontWeight: 600, color: "#e2e8f0" }}>
            {this.props.fallbackTitle || "3D WebGL Viewport Unavailable"}
          </div>
          <div style={{ fontSize: "0.8rem", maxWidth: 460 }}>{this.state.message}</div>
          <button
            className="btn btn-secondary"
            onClick={() => this.setState({ hasError: false, message: "" })}
          >
            Retry 3D Renderer
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
