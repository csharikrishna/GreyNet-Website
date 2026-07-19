import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Inference Lab — GrayNet",
  description:
    "Run any of GrayNet's 9 compressed checkpoints on a brain MRI slice, entirely on-device via WebAssembly. No server round trip.",
};

export default function LabLayout({ children }: { children: React.ReactNode }) {
  return children;
}
