// Adapted from shadcn/ui new-york-v4 Card. See LICENSE.txt.
import type { ComponentProps } from "react";
import { twMerge } from "tailwind-merge";
export function Card({ className, ...props }: ComponentProps<"div">) {
  return (
    <div
      data-slot="card"
      className={twMerge(
        "flex flex-col gap-4 rounded-2xl border border-slate-200 bg-white p-6 text-slate-800 shadow-sm",
        className,
      )}
      {...props}
    />
  );
}
