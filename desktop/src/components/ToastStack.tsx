import type { ReactElement } from "react";
import type { ToastNotice } from "../models/harnessTypes";

export interface ToastStackProps {
  readonly toasts: readonly ToastNotice[];
}

export function ToastStack({ toasts }: ToastStackProps): ReactElement {
  return (
    <div id="toast-stack" className="toast-stack" aria-live="polite" aria-atomic="true">
      {toasts.map((toast) => (
        <div key={toast.id} className={`toast toast--${toast.kind}`}>
          <div className="toast-title">{toast.title}</div>
          {toast.detail ? <div className="toast-detail">{toast.detail}</div> : null}
        </div>
      ))}
    </div>
  );
}
